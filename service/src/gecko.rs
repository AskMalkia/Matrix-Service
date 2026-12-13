use std::collections::HashMap;

use reqwest::Client;
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::AppConfig;

const BASE_URL: &str = "https://pro-api.coingecko.com/api/v3";

// Shared helper: GET + parse, and surface the response body on errors
/// Sends a GET request with the Demo API key header and parses the JSON body.
/// Unlike `error_for_status()`, a non-2xx response includes CoinGecko's error
/// body in the error message, so you can see which parameter was rejected.
pub async fn get_json<T: DeserializeOwned>(
    client: &Client,
    api_key: &str,
    path: &str,
    query: &[(&str, &str)],
) -> Result<T, Box<dyn std::error::Error>> {
    let resp = client
        .get(format!("{BASE_URL}{path}"))
        .header("x-cg-pro-api-key", api_key)
        .query(query)
        .send()
        .await?;

    let status = resp.status();
    let body = resp.text().await?;

    if !status.is_success() {
        return Err("{status} from {path}: {body}".into());
    }

    Ok(serde_json::from_str(&body)?)
}

// /coins/markets?category=xstocks-ecosystem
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

pub async fn fetch_xstocks(
    client: &Client,
    api_key: &str,
) -> Result<Vec<MarketCoin>, Box<dyn std::error::Error>> {
    get_json(
        client,
        api_key,
        "/coins/markets",
        &[
            ("vs_currency", "usd"),
            ("category", "xstocks-ecosystem"),
            ("order", "market_cap_desc"),
            ("per_page", "250"),
            ("page", "1"),
        ],
    )
    .await
}

/// One row from `/coins/list?include_platform=true`.
/// `platforms` maps chain name -> contract address, e.g. "solana" -> mint.
/// Addresses can be empty strings or null, so they are `Option<String>`.
#[derive(Debug, Deserialize)]
pub struct CoinListEntry {
    pub id: String,
    pub symbol: String,
    pub name: String,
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
) -> Result<Vec<CoinListEntry>, Box<dyn std::error::Error>> {
    get_json(
        client,
        api_key,
        "/coins/list",
        &[("include_platform", "true")],
    )
    .await
}

// Debug helper: list valid category IDs (used if the markets call fails)
/// One row from `/coins/categories/list`.
#[derive(Debug, Deserialize)]
pub struct CategoryListEntry {
    pub category_id: String,
    pub name: String,
}

pub async fn fetch_categories(
    client: &Client,
    api_key: &str,
) -> Result<Vec<CategoryListEntry>, Box<dyn std::error::Error>> {
    get_json(client, api_key, "/coins/categories/list", &[]).await
}

pub async fn get_stocks_and_mints(config: &AppConfig) -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new();

    // Step 1: xStocks IDs and prices
    let xstocks = match fetch_xstocks(&client, &config.coin_gecko).await {
        Ok(coins) => coins,
        Err(err) => {
            tracing::error!("xStocks fetch failed: {err:#}");
            tracing::error!("Stock-related category IDs on CoinGecko:");
            match fetch_categories(&client, &config.coin_gecko).await {
                Ok(categories) => {
                    for c in categories
                        .iter()
                        .filter(|c| c.category_id.contains("stock"))
                    {
                        tracing::error!("  {} - {}", c.category_id, c.name);
                    }
                }
                Err(e) => tracing::error!("  could not fetch categories: {e:#}"),
            }
            return Err(err);
        }
    };

    tracing::debug!("Fetched {} xStocks", xstocks.len());
    for coin in xstocks.iter().take(5) {
        tracing::debug!(
            "{:<28} {:<8} price={:?} 24h%={:?} cap={:?} rank={:?} vol={:?} updated={:?}",
            coin.id,
            coin.symbol,
            coin.current_price,
            coin.price_change_percentage_24h,
            coin.market_cap,
            coin.market_cap_rank,
            coin.total_volume,
            coin.last_updated,
        );
    }

    // Step 2: full coin list with platforms (one call), indexed by id
    let coin_list = fetch_coin_list_with_platforms(&client, &config.coin_gecko).await?;
    tracing::debug!("Fetched {} coins from coins/list", coin_list.len());
    let by_id: HashMap<&str, &CoinListEntry> =
        coin_list.iter().map(|c| (c.id.as_str(), c)).collect();

    // Join: look up each xStock's Solana mint
    for coin in &xstocks {
        let mint = by_id.get(coin.id.as_str()).and_then(|c| c.solana_mint());
        tracing::debug!("{:<28} solana mint: {}", coin.id, mint.unwrap_or("none"));
    }

    // Silence dead-code warnings for fields you may use later
    let _ = coin_list.first().map(|c| (&c.symbol, &c.name));
    let _ = xstocks.first().map(|c| (&c.name,));

    Ok(())
}
