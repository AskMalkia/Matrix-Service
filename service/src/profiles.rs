//! Real company figures from Finnhub, stored in the `company_profiles` table:
//! the market cap (`/stock/profile2`) that ranks the xStocks for Kev, and the
//! average daily trading volume (`/stock/metric`) behind the TradFi
//! liquidity filter. Market caps for every stock come first, because the
//! first signal run waits for them; volumes follow, largest companies first.
//!
//! The CoinGecko market cap is the token's (tokens in circulation x price),
//! which follows crypto traders' interest rather than company size: MSTRx can
//! out-rank AAPLx. The company figure fixes the ranking.
//!
//! One call per stock, paced well under Finnhub's 60 calls a minute so the
//! signal runs' news calls still fit beside it. Profiles change slowly, so
//! each is refreshed once a day; a new stock is fetched within a pass.

use std::time::Duration;

use jiff::Timestamp;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use tokio::time;
use tracing::{debug, error, info, warn};
use turso::Database;

use crate::{db, gecko::BoxError, kev::finnhub_symbol};

const BASE_URL: &str = "https://finnhub.io/api/v1";
/// 40 calls a minute: room left for the signal runs' news calls.
const SPACING: Duration = Duration::from_millis(1500);
/// A profile older than this is fetched again.
const REFRESH_AFTER: Duration = Duration::from_secs(24 * 60 * 60);
/// Time between passes once every stock has a profile.
const PASS_EVERY: Duration = Duration::from_secs(5 * 60);
/// Time between passes while the poller has stored nothing yet.
const STARTUP_POLL: Duration = Duration::from_secs(5);
/// Pause after Finnhub says "too many requests".
const RATE_LIMIT_PAUSE: Duration = Duration::from_secs(60);

/// One row of `company_profiles`.
#[derive(Debug, Clone)]
pub struct CompanyProfile {
    /// SEC spelling, e.g. "BRK-B", to join with `xstocks.ticker`.
    pub ticker: String,
    pub name: Option<String>,
    pub industry: Option<String>,
    pub currency: Option<String>,
    /// `None` when Finnhub has no figure (funds, preferred shares) or reports
    /// it in a currency other than USD.
    pub market_cap_usd: Option<f64>,
    /// Shares outstanding (not millions).
    pub shares_outstanding: Option<f64>,
    /// Unix seconds.
    pub updated_at: i64,
}

/// Finnhub reports both figures in millions. An unknown symbol is `{}`.
#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct RawProfile {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    finnhub_industry: Option<String>,
    #[serde(default)]
    currency: Option<String>,
    #[serde(default, deserialize_with = "lenient_f64")]
    market_capitalization: Option<f64>,
    #[serde(default, deserialize_with = "lenient_f64")]
    share_outstanding: Option<f64>,
}

/// Accepts a number, a numeric string, or null, since Finnhub is inconsistent
/// about how it encodes these figures.
fn lenient_f64<'de, D>(d: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(match Option::<Value>::deserialize(d)? {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    })
}

#[derive(Deserialize, Default)]
struct RawMetricResponse {
    #[serde(default)]
    metric: Option<RawMetric>,
}

/// Finnhub reports these average volumes in millions of shares.
#[derive(Deserialize, Default)]
struct RawMetric {
    #[serde(default, rename = "10DayAverageTradingVolume", deserialize_with = "lenient_f64")]
    ten_day_avg_volume: Option<f64>,
    #[serde(default, rename = "3MonthAverageTradingVolume", deserialize_with = "lenient_f64")]
    three_month_avg_volume: Option<f64>,
}

/// Average daily volume in shares: (10-day, 3-month).
struct Volumes(Option<f64>, Option<f64>);

enum FetchError {
    /// Bad key: no point retrying.
    Unauthorized,
    RateLimited,
    Other(BoxError),
}

async fn get(
    client: &Client,
    api_key: &str,
    path: &str,
    query: &[(&str, &str)],
) -> Result<String, FetchError> {
    let resp = client
        .get(format!("{BASE_URL}{path}"))
        .header("X-Finnhub-Token", api_key)
        .query(query)
        .send()
        .await
        .map_err(|e| FetchError::Other(e.into()))?;

    let status = resp.status();
    let body = resp.text().await.map_err(|e| FetchError::Other(e.into()))?;
    match status {
        s if s.is_success() => Ok(body),
        StatusCode::UNAUTHORIZED => Err(FetchError::Unauthorized),
        StatusCode::TOO_MANY_REQUESTS => Err(FetchError::RateLimited),
        s => {
            let preview: String = body.chars().take(200).collect();
            Err(FetchError::Other(
                format!("{s} from Finnhub {path}: {preview}").into(),
            ))
        }
    }
}

async fn fetch_metric(client: &Client, api_key: &str, ticker: &str) -> Result<Volumes, FetchError> {
    let symbol = finnhub_symbol(ticker);
    let body = get(
        client,
        api_key,
        "/stock/metric",
        &[("symbol", symbol.as_str()), ("metric", "all")],
    )
    .await?;
    let raw: RawMetricResponse = serde_json::from_str(&body).map_err(|e| {
        FetchError::Other(format!("failed to parse the Finnhub metrics for {symbol}: {e}").into())
    })?;
    let m = raw.metric.unwrap_or_default();
    let shares = |v: Option<f64>| v.filter(|v| *v > 0.0).map(|v| v * 1e6);
    Ok(Volumes(shares(m.ten_day_avg_volume), shares(m.three_month_avg_volume)))
}

async fn fetch_profile(
    client: &Client,
    api_key: &str,
    ticker: &str,
) -> Result<CompanyProfile, FetchError> {
    let symbol = finnhub_symbol(ticker);
    let body = get(client, api_key, "/stock/profile2", &[("symbol", symbol.as_str())]).await?;

    let raw: RawProfile = serde_json::from_str(&body).map_err(|e| {
        FetchError::Other(format!("failed to parse the Finnhub profile for {symbol}: {e}").into())
    })?;

    let is_usd = raw
        .currency
        .as_deref()
        .is_none_or(|c| c.eq_ignore_ascii_case("USD"));
    let market_cap_usd = raw
        .market_capitalization
        .filter(|m| *m > 0.0 && is_usd)
        .map(|m| m * 1e6);

    Ok(CompanyProfile {
        ticker: ticker.to_string(),
        name: raw.name.filter(|n| !n.is_empty()),
        industry: raw.finnhub_industry.filter(|n| !n.is_empty()),
        currency: raw.currency.filter(|c| !c.is_empty()),
        market_cap_usd,
        shares_outstanding: raw.share_outstanding.filter(|s| *s > 0.0).map(|s| s * 1e6),
        updated_at: Timestamp::now().as_second(),
    })
}

/// Spawns the refresher as a tokio task and returns its handle.
pub fn spawn_profile_refresher(
    client: Client,
    api_key: String,
    db: Database,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(run(client, api_key, db))
}

/// What one batch of calls ended with.
enum Batch {
    Done { stored: usize, total: usize },
    RateLimited,
    Unauthorized,
}

async fn run(client: Client, api_key: String, db: Database) {
    loop {
        let stale_before = Timestamp::now().as_second() - REFRESH_AFTER.as_secs() as i64;

        // 1. Market caps: the ranking needs every stock's.
        let profiles = match db::tickers_needing_profile(&db, stale_before).await {
            Ok(t) => t,
            Err(e) => {
                warn!("Profiles: could not read xstocks: {e}");
                time::sleep(PASS_EVERY).await;
                continue;
            }
        };
        let outcome = if !profiles.is_empty() {
            info!("Profiles: fetching company market caps for {} stocks", profiles.len());
            profile_batch(&client, &api_key, &db, &profiles).await
        } else {
            // 2. Average trading volumes, once every market cap is in.
            let metrics = match db::tickers_needing_metric(&db, stale_before).await {
                Ok(t) => t,
                Err(e) => {
                    warn!("Profiles: could not read company_profiles: {e}");
                    time::sleep(PASS_EVERY).await;
                    continue;
                }
            };
            if metrics.is_empty() {
                // Nothing stored yet: check again soon. Otherwise everything
                // is fresh: check again later.
                let poller_ready =
                    matches!(db::get_ordered_stocks(&db, 1).await, Ok(s) if !s.is_empty());
                time::sleep(if poller_ready { PASS_EVERY } else { STARTUP_POLL }).await;
                continue;
            }
            info!("Profiles: fetching average trading volumes for {} stocks", metrics.len());
            metric_batch(&client, &api_key, &db, &metrics).await
        };

        match outcome {
            Batch::Unauthorized => {
                error!(
                    "Profiles: finnhub_api_key was rejected; ranking falls back to token market cap"
                );
                return;
            }
            // Already paused; carry on with the rest at once.
            Batch::RateLimited => {}
            Batch::Done { stored, total } => {
                info!("Profiles: stored {stored} of {total}");
                // After failures, wait before trying those stocks again.
                if stored < total {
                    time::sleep(PASS_EVERY).await;
                }
            }
        }
    }
}

async fn profile_batch(client: &Client, api_key: &str, db: &Database, tickers: &[String]) -> Batch {
    let mut stored = 0usize;
    for (i, ticker) in tickers.iter().enumerate() {
        if i > 0 {
            time::sleep(SPACING).await;
        }
        match fetch_profile(client, api_key, ticker).await {
            Ok(profile) => {
                debug!("Profiles: {ticker} market cap {:?}", profile.market_cap_usd);
                match db::upsert_profile(db, &profile).await {
                    Ok(()) => stored += 1,
                    Err(e) => warn!("Profiles: could not store {ticker}: {e}"),
                }
            }
            Err(FetchError::Unauthorized) => return Batch::Unauthorized,
            Err(FetchError::RateLimited) => {
                warn!("Profiles: Finnhub rate limit hit, pausing {RATE_LIMIT_PAUSE:?}");
                time::sleep(RATE_LIMIT_PAUSE).await;
                return Batch::RateLimited;
            }
            // Not stored, so it is tried again next pass.
            Err(FetchError::Other(e)) => warn!("Profiles: {ticker}: {e}"),
        }
    }
    Batch::Done {
        stored,
        total: tickers.len(),
    }
}

async fn metric_batch(client: &Client, api_key: &str, db: &Database, tickers: &[String]) -> Batch {
    let mut stored = 0usize;
    for (i, ticker) in tickers.iter().enumerate() {
        if i > 0 {
            time::sleep(SPACING).await;
        }
        match fetch_metric(client, api_key, ticker).await {
            Ok(Volumes(ten_day, three_month)) => {
                debug!("Profiles: {ticker} average volume {ten_day:?} / {three_month:?} shares");
                let now = Timestamp::now().as_second();
                match db::update_metric(db, ticker, ten_day, three_month, now).await {
                    Ok(()) => stored += 1,
                    Err(e) => warn!("Profiles: could not store {ticker}: {e}"),
                }
            }
            Err(FetchError::Unauthorized) => return Batch::Unauthorized,
            Err(FetchError::RateLimited) => {
                warn!("Profiles: Finnhub rate limit hit, pausing {RATE_LIMIT_PAUSE:?}");
                time::sleep(RATE_LIMIT_PAUSE).await;
                return Batch::RateLimited;
            }
            Err(FetchError::Other(e)) => warn!("Profiles: {ticker}: {e}"),
        }
    }
    Batch::Done {
        stored,
        total: tickers.len(),
    }
}
