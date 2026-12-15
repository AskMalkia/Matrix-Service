//! CoinGecko xStocks feed and the background poller that runs the whole
//! pipeline: fetch -> SEC filter -> Solana addresses -> Jupiter filter ->
//! merge -> commit.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use jiff::Timestamp;
use reqwest::Client;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tokio::time::{self, MissedTickBehavior};
use tracing::{debug, error, info, warn};
use turso::Database;

use crate::{
    db,
    jupiter::{self, JupToken, JupiterTokens},
    sec::SecTickers,
};

/// `Send + Sync` is required so errors can live inside a spawned tokio task.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

const BASE_URL: &str = "https://pro-api.coingecko.com/api/v3";
const XSTOCKS_CATEGORY: &str = "xstocks-ecosystem";
const PER_PAGE: usize = 250;
const MAX_PAGES: usize = 5;

/// How often prices are refreshed. Each tick costs one credit per page (one
/// page while the category holds fewer than 250 coins), so tune this against
/// your plan's monthly credits.
const PRICE_POLL_INTERVAL: Duration = Duration::from_secs(60);

/// How often the (large) coins/list response is re-downloaded to refresh the
/// Solana addresses. It is also refreshed as soon as a new xStock id appears.
const ADDRESS_REFRESH_INTERVAL: Duration = Duration::from_secs(6 * 60 * 60);

/// How often Jupiter is re-queried. Jupiter is rate limited and each refresh
/// costs one request per 50 mints, so this is slower than the price poll.
const JUPITER_REFRESH_INTERVAL: Duration = Duration::from_secs(10 * 60);

/// How often the SEC ticker lists are re-downloaded. They only change when a
/// company lists, delists or renames itself, and the SEC blocks clients that
/// request too often, so this is daily rather than per tick.
const SEC_REFRESH_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

/// How soon to try again after a failed SEC refresh, instead of waiting a
/// whole day. The previous lists stay in use until one succeeds.
const SEC_RETRY_INTERVAL: Duration = Duration::from_secs(60 * 60);

// ---------------------------------------------------------------------------
// HTTP helper
// ---------------------------------------------------------------------------

/// Sends a GET request with the Pro API key header and parses the JSON body.
/// Unlike `error_for_status()`, a non-2xx response includes CoinGecko's error
/// body in the error message, so you can see which parameter was rejected.
pub async fn get_json<T: DeserializeOwned>(
    client: &Client,
    api_key: &str,
    path: &str,
    query: &[(&str, &str)],
) -> Result<T, BoxError> {
    let resp = client
        .get(format!("{BASE_URL}{path}"))
        .header("x-cg-pro-api-key", api_key)
        .query(query)
        .send()
        .await?;

    let status = resp.status();
    let body = resp.text().await?;

    if !status.is_success() {
        let preview: String = body.chars().take(300).collect();
        return Err(format!("{status} from {path}: {preview}").into());
    }

    serde_json::from_str(&body).map_err(|e| format!("failed to parse {path}: {e}").into())
}

// ---------------------------------------------------------------------------
// Step 1: /coins/markets?category=xstocks-ecosystem
// ---------------------------------------------------------------------------

/// One row from `/coins/markets`. Fields CoinGecko may return as null are
/// `Option`. Any extra fields in the JSON are ignored by serde.
#[derive(Debug, Deserialize)]
pub struct MarketCoin {
    pub id: String,
    pub symbol: String,
    pub name: String,
    pub current_price: Option<f64>,
    pub market_cap: Option<f64>,
    pub market_cap_rank: Option<u32>,
    pub total_volume: Option<f64>,
    pub price_change_percentage_24h: Option<f64>,
    pub last_updated: Option<String>,
}

/// Fetches every coin in the xStocks category, paging until a short page.
pub async fn fetch_xstocks(client: &Client, api_key: &str) -> Result<Vec<MarketCoin>, BoxError> {
    let per_page = PER_PAGE.to_string();
    let mut all = Vec::new();

    for page in 1..=MAX_PAGES {
        let page = page.to_string();
        let batch: Vec<MarketCoin> = get_json(
            client,
            api_key,
            "/coins/markets",
            &[
                ("vs_currency", "usd"),
                ("category", XSTOCKS_CATEGORY),
                ("order", "market_cap_desc"),
                ("per_page", per_page.as_str()),
                ("page", page.as_str()),
            ],
        )
        .await?;

        let count = batch.len();
        all.extend(batch);
        if count < PER_PAGE {
            break;
        }
    }

    Ok(all)
}

/// Debug helper: list valid category IDs (used if the markets call fails).
#[derive(Debug, Deserialize)]
pub struct CategoryListEntry {
    pub category_id: String,
    pub name: String,
}

pub async fn fetch_categories(
    client: &Client,
    api_key: &str,
) -> Result<Vec<CategoryListEntry>, BoxError> {
    get_json(client, api_key, "/coins/categories/list", &[]).await
}

// ---------------------------------------------------------------------------
// Step 4: /coins/list?include_platform=true
// ---------------------------------------------------------------------------

/// One row from `/coins/list?include_platform=true`.
/// `platforms` maps chain name -> contract address, e.g. "solana" -> mint.
/// Addresses can be empty strings or null, so they are `Option<String>`.
#[derive(Debug, Deserialize)]
pub struct CoinListEntry {
    pub id: String,
    #[serde(default)]
    pub platforms: HashMap<String, Option<String>>,
}

impl CoinListEntry {
    /// The Solana mint address, if this coin has one.
    pub fn solana_mint(&self) -> Option<&str> {
        self.platforms
            .get("solana")
            .and_then(|addr| addr.as_deref())
            .filter(|addr| !addr.is_empty())
    }
}

pub async fn fetch_coin_list_with_platforms(
    client: &Client,
    api_key: &str,
) -> Result<Vec<CoinListEntry>, BoxError> {
    get_json(
        client,
        api_key,
        "/coins/list",
        &[("include_platform", "true")],
    )
    .await
}

/// Step 5: downloads the whole coin list in one pass and keeps only the
/// `wanted` ids that have a Solana mint, as `coin id -> mint`.
pub async fn fetch_solana_addresses(
    client: &Client,
    api_key: &str,
    wanted: &HashSet<String>,
) -> Result<HashMap<String, String>, BoxError> {
    let list = fetch_coin_list_with_platforms(client, api_key).await?;

    Ok(list
        .into_iter()
        .filter(|c| wanted.contains(&c.id))
        .filter_map(|c| {
            let mint = c.solana_mint()?.to_string();
            Some((c.id, mint))
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Step 6: merged data and the shared store
// ---------------------------------------------------------------------------

/// One row of the CoinGecko xStocks feed, before any filtering.
#[derive(Debug, Clone, Serialize)]
pub struct XStock {
    pub id: String,
    pub symbol: String,
    pub name: String,
    pub price_usd: Option<f64>,
    pub market_cap: Option<f64>,
    pub market_cap_rank: Option<u32>,
    pub volume_24h: Option<f64>,
    pub change_24h_pct: Option<f64>,
    pub last_updated: Option<String>,
}

impl From<MarketCoin> for XStock {
    fn from(c: MarketCoin) -> Self {
        Self {
            id: c.id,
            symbol: c.symbol,
            name: c.name,
            price_usd: c.current_price,
            market_cap: c.market_cap,
            market_cap_rank: c.market_cap_rank,
            volume_24h: c.total_volume,
            change_24h_pct: c.price_change_percentage_24h,
            last_updated: c.last_updated,
        }
    }
}

/// An xStock that passed both filters, merging CoinGecko, the SEC ticker lists
/// and Jupiter, plus its onchain address. This is what gets stored.
///
/// On the market caps: `cg_*` figures cover every venue CoinGecko tracks for
/// the token, centralized exchanges included, while `jup_*` figures cover
/// Solana DEX trading only. Both measure the TOKEN (tokens in circulation x
/// price), so a stock crypto traders like (MSTR) can out-rank a far larger
/// company (AAPL). `company_market_cap_usd` is the company's own value and is
/// what the stocks are ranked by.
#[derive(Debug, Clone, Serialize)]
pub struct XStockRecord {
    /// CoinGecko id, e.g. "nvidia-xstock". Primary key.
    pub coingecko_id: String,
    /// Display name, e.g. "NVIDIA xStock".
    pub name: String,
    /// The underlying listed ticker, as the SEC spells it, e.g. "NVDA".
    pub ticker: String,
    /// The token's own ticker, e.g. "NVDAX".
    pub onchain_ticker: String,
    /// Solana mint address.
    pub onchain_address: String,

    pub sec_cik: u64,
    pub sec_name: Option<String>,
    pub sec_exchange: Option<String>,
    /// "co" or "fund".
    pub sec_kind: String,
    /// Advisory only; see `sec::UsStock`.
    pub name_matches: bool,

    pub cg_price_usd: Option<f64>,
    /// Token market cap across the venues CoinGecko tracks.
    pub cg_market_cap_usd: Option<f64>,
    pub cg_market_cap_rank: Option<u32>,
    /// 24h volume across the venues CoinGecko tracks (CEX and DEX).
    pub cg_volume_24h_usd: Option<f64>,
    pub cg_change_24h_pct: Option<f64>,
    pub cg_last_updated: Option<String>,

    pub jup_price_usd: Option<f64>,
    /// Onchain market cap, from onchain supply.
    pub jup_market_cap_usd: Option<f64>,
    pub jup_liquidity_usd: Option<f64>,
    /// 24h volume on Solana DEXs only (buys plus sells).
    pub jup_volume_24h_usd: Option<f64>,
    pub jup_traders_24h: Option<f64>,
    pub jup_holder_count: Option<f64>,
    pub jup_organic_score: Option<f64>,
    pub jup_is_verified: Option<bool>,
    pub jup_mint_authority_disabled: Option<bool>,
    pub jup_freeze_authority_disabled: Option<bool>,

    /// The company's real stock-market value (Finnhub profile), in USD. Not
    /// stored in `xstocks`: it is joined in from `company_profiles` when the
    /// table is read, so it is `None` in records fresh from the poller.
    pub company_market_cap_usd: Option<f64>,
    /// Finnhub industry, e.g. "Semiconductors". Joined in like the above.
    pub company_industry: Option<String>,
    /// The real stock's average daily volume in SHARES (Finnhub, refreshed
    /// daily), over 10 days and 3 months. Joined in like the above.
    pub avg_volume_10d_shares: Option<f64>,
    pub avg_volume_3m_shares: Option<f64>,
}

/// An immutable view of the latest successful run.
#[derive(Debug, Clone, Default)]
pub struct GeckoSnapshot {
    /// Everything CoinGecko returned, before filtering.
    pub stocks: Vec<XStock>,
    /// The merged, fully filtered set: SEC-registered and tradable on Jupiter.
    /// This is what is written to the `xstocks` table.
    pub records: Vec<XStockRecord>,
    /// `None` until the first successful run completes.
    pub fetched_at: Option<Timestamp>,
}

/// Shared handle to the latest snapshot. Cloning is cheap. Readers get an
/// `Arc` to an immutable snapshot, so they never block the poller for long.
#[derive(Clone, Default)]
pub struct GeckoStore {
    inner: Arc<RwLock<Arc<GeckoSnapshot>>>,
}

impl GeckoStore {
    pub fn snapshot(&self) -> Arc<GeckoSnapshot> {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn publish(&self, snapshot: GeckoSnapshot) {
        *self.inner.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(snapshot);
    }
}

// ---------------------------------------------------------------------------
// Background poller
// ---------------------------------------------------------------------------

/// Spawns the polling loop as a tokio task and returns its handle.
///
/// `sec` and `jup` are moved into the task rather than shared: the task is
/// their only user, it refreshes the SEC lists itself, and Jupiter paces its
/// own requests, so one driver keeps that pacing honest.
pub fn spawn_poller(
    client: Client,
    api_key: String,
    store: GeckoStore,
    db: Database,
    sec: SecTickers,
    sec_user_agent: String,
    jup: JupiterTokens,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(run_poller(
        client,
        api_key,
        store,
        db,
        sec,
        sec_user_agent,
        jup,
    ))
}

async fn run_poller(
    client: Client,
    api_key: String,
    store: GeckoStore,
    db: Database,
    mut sec: SecTickers,
    sec_user_agent: String,
    jup: JupiterTokens,
) {
    let mut ticker = time::interval(PRICE_POLL_INTERVAL);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

    // Solana addresses, refreshed far less often than prices.
    let mut addresses: HashMap<String, String> = HashMap::new();
    let mut addresses_for_ids: HashSet<String> = HashSet::new();
    let mut addresses_refreshed_at: Option<Instant> = None;

    // Jupiter tradability, on its own schedule too.
    let mut jup_tokens: HashMap<String, JupToken> = HashMap::new();
    let mut jup_checked_mints: HashSet<String> = HashSet::new();
    let mut jup_refreshed_at: Option<Instant> = None;

    // The SEC lists arrive already loaded from startup, so the first refresh
    // is a day out.
    let mut next_sec_refresh = Instant::now() + SEC_REFRESH_INTERVAL;

    let mut last_counts = (usize::MAX, usize::MAX);

    loop {
        // The first tick completes immediately, so the first run is at startup.
        ticker.tick().await;

        // --- The SEC reference data the filter below looks tickers up in ---
        if Instant::now() >= next_sec_refresh {
            next_sec_refresh = match SecTickers::load(&client, &sec_user_agent).await {
                Ok(fresh) => {
                    info!(
                        "Refreshed the SEC ticker lists: {} companies, {} funds",
                        fresh.companies, fresh.funds
                    );
                    sec = fresh;
                    Instant::now() + SEC_REFRESH_INTERVAL
                }
                // Keep the lists already in memory and try again sooner.
                Err(e) => {
                    warn!("SEC refresh failed, keeping the previous lists: {e}");
                    Instant::now() + SEC_RETRY_INTERVAL
                }
            };
        }

        // --- Step 1: the xStocks feed ---
        let coins = match fetch_xstocks(&client, &api_key).await {
            Ok(coins) => coins,
            Err(e) => {
                error!("CoinGecko xStocks fetch failed, keeping the previous snapshot: {e}");
                continue;
            }
        };
        let stocks: Vec<XStock> = coins.into_iter().map(XStock::from).collect();

        // --- Step 2: SEC registration ---
        let us_stocks = sec.filter_us_stocks(&stocks);

        // --- Steps 4 and 5: Solana addresses for the SEC survivors, one pass ---
        let wanted_ids: HashSet<String> = us_stocks.iter().map(|u| u.stock.id.clone()).collect();
        let new_ids = wanted_ids.iter().any(|id| !addresses_for_ids.contains(id));
        let addresses_stale =
            addresses_refreshed_at.is_none_or(|t| t.elapsed() >= ADDRESS_REFRESH_INTERVAL);

        if !wanted_ids.is_empty() && (new_ids || addresses_stale) {
            match fetch_solana_addresses(&client, &api_key, &wanted_ids).await {
                Ok(fresh) => {
                    info!(
                        "Refreshed Solana addresses: {} of {} SEC-matched stocks",
                        fresh.len(),
                        wanted_ids.len()
                    );
                    addresses = fresh;
                    addresses_for_ids = wanted_ids;
                    addresses_refreshed_at = Some(Instant::now());
                }
                Err(e) => warn!("Address refresh failed, keeping the previous addresses: {e}"),
            }
        }

        // --- Step 3: tradable on Jupiter ---
        let wanted_mints = jupiter::mints_to_check(&us_stocks, &addresses);
        let unchecked = wanted_mints.iter().any(|m| !jup_checked_mints.contains(m));
        let jup_stale = jup_refreshed_at.is_none_or(|t| t.elapsed() >= JUPITER_REFRESH_INTERVAL);

        if !wanted_mints.is_empty() && (unchecked || jup_stale) {
            match jup.tokens_by_mint(&wanted_mints).await {
                Ok(fresh) => {
                    info!(
                        "Jupiter knows {} of {} mints",
                        fresh.len(),
                        wanted_mints.len()
                    );
                    jup_tokens = fresh;
                    jup_checked_mints = wanted_mints.into_iter().collect();
                    jup_refreshed_at = Some(Instant::now());
                }
                // Keep the previous data so one failed call does not empty the list.
                Err(e) => warn!("Jupiter refresh failed, keeping the previous data: {e}"),
            }
        }

        // --- Step 6: merge ---
        let records = jupiter::filter_tradable(&us_stocks, &addresses, &jup_tokens);

        if (us_stocks.len(), records.len()) != last_counts {
            info!(
                "{} xStocks -> {} SEC-registered -> {} tradable on Jupiter",
                stocks.len(),
                us_stocks.len(),
                records.len()
            );
            last_counts = (us_stocks.len(), records.len());
        }

        let fetched_at = Timestamp::now();

        // --- Step 7: commit ---
        // A database failure must not stop the snapshot being published.
        if records.is_empty() {
            warn!("Nothing tradable this round; leaving the database unchanged");
        } else if let Err(e) = db::replace_xstocks(&db, &records, fetched_at.as_second()).await {
            error!("Failed to save xStocks to the database: {e}");
        }

        debug!("Published {} records", records.len());
        store.publish(GeckoSnapshot {
            stocks,
            records,
            fetched_at: Some(fetched_at),
        });
    }
}
