//! Jupiter Token API client for Solana liquidity, volume, and tag signals,
//! plus the in-memory tradability filter and the merge into `XStockRecord`.

use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use reqwest::Client;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use tracing::debug;

use crate::{
    gecko::{BoxError, XStock, XStockRecord},
    sec::UsStock,
};

const BASE_URL: &str = "https://api.jup.ag/tokens/v2";
const BATCH: usize = 50;

/// Minimum Jupiter liquidity, in USD, for a token to count as tradable.
/// Applied only when Jupiter reports a liquidity figure; a token with no
/// figure is kept, because `None` means unknown, not zero.
const MIN_LIQUIDITY_USD: f64 = 1_000.0;

fn hint_for(status: u16) -> Option<&'static str> {
    match status {
        401 => {
            Some("jupiter_api_key is invalid; remove it from secrets.toml to use keyless access")
        }
        403 => Some(
            "the API key does not have access to this endpoint, or a firewall rule blocked the request",
        ),
        429 => Some("rate limited: keyless access is 0.5 requests per second, a free key is 1"),
        _ => None,
    }
}

/// Accepts a number, a numeric string, or null, since Jupiter is inconsistent
/// about how it encodes these figures.
fn lenient_f64<'de, D>(d: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    let v = Option::<Value>::deserialize(d)?;
    Ok(match v {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    })
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct RawToken {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    symbol: Option<String>,
    #[serde(default)]
    is_verified: Option<bool>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default, deserialize_with = "lenient_f64")]
    usd_price: Option<f64>,
    #[serde(default, deserialize_with = "lenient_f64")]
    mcap: Option<f64>,
    #[serde(default, deserialize_with = "lenient_f64")]
    liquidity: Option<f64>,
    #[serde(default, deserialize_with = "lenient_f64")]
    holder_count: Option<f64>,
    #[serde(default, deserialize_with = "lenient_f64")]
    organic_score: Option<f64>,
    #[serde(default)]
    audit: Option<RawAudit>,
    #[serde(default)]
    stats24h: Option<RawStats>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct RawAudit {
    #[serde(default)]
    mint_authority_disabled: Option<bool>,
    #[serde(default)]
    freeze_authority_disabled: Option<bool>,
    #[serde(default)]
    is_sus: Option<Value>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct RawStats {
    #[serde(default, deserialize_with = "lenient_f64")]
    buy_volume: Option<f64>,
    #[serde(default, deserialize_with = "lenient_f64")]
    sell_volume: Option<f64>,
    #[serde(default, deserialize_with = "lenient_f64")]
    num_traders: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct JupToken {
    pub mint: String,
    pub name: String,
    pub symbol: String,
    pub is_verified: Option<bool>,
    pub tags: Vec<String>,
    pub price_usd: Option<f64>,
    /// Onchain market cap, as Jupiter computes it from onchain supply.
    pub market_cap_usd: Option<f64>,
    pub liquidity_usd: Option<f64>,
    pub volume_24h_usd: Option<f64>,
    pub traders_24h: Option<f64>,
    pub holder_count: Option<f64>,
    pub organic_score: Option<f64>,
    pub flagged_suspicious: bool,
    pub mint_authority_disabled: Option<bool>,
    pub freeze_authority_disabled: Option<bool>,
}

impl From<RawToken> for JupToken {
    fn from(r: RawToken) -> Self {
        let volume = r
            .stats24h
            .as_ref()
            .and_then(|s| match (s.buy_volume, s.sell_volume) {
                (None, None) => None,
                (b, s) => Some(b.unwrap_or(0.0) + s.unwrap_or(0.0)),
            });
        let traders = r.stats24h.as_ref().and_then(|s| s.num_traders);
        let flagged = match r.audit.as_ref().and_then(|a| a.is_sus.as_ref()) {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => true,
        };
        let mint_auth = r.audit.as_ref().and_then(|a| a.mint_authority_disabled);
        let freeze_auth = r.audit.as_ref().and_then(|a| a.freeze_authority_disabled);

        JupToken {
            mint: r.id,
            name: r.name.unwrap_or_default(),
            symbol: r.symbol.unwrap_or_default(),
            is_verified: r.is_verified,
            tags: r.tags.unwrap_or_default(),
            price_usd: r.usd_price,
            market_cap_usd: r.mcap,
            liquidity_usd: r.liquidity,
            volume_24h_usd: volume,
            traders_24h: traders,
            holder_count: r.holder_count,
            organic_score: r.organic_score,
            flagged_suspicious: flagged,
            mint_authority_disabled: mint_auth,
            freeze_authority_disabled: freeze_auth,
        }
    }
}

impl JupToken {
    /// Why this token is not tradable, or `None` when it passes.
    pub fn reject_reason(&self) -> Option<&'static str> {
        if self.flagged_suspicious {
            return Some("flagged suspicious by Jupiter");
        }
        if self.liquidity_usd.is_some_and(|l| l < MIN_LIQUIDITY_USD) {
            return Some("liquidity below the minimum");
        }
        None
    }
}

pub struct JupiterTokens {
    client: Client,
    api_key: Option<String>,
    spacing: Duration,
}

impl JupiterTokens {
    /// `api_key` is optional; without one, Jupiter is reachable but slower.
    /// An empty or blank key counts as no key.
    pub fn new(client: Client, api_key: Option<String>) -> Self {
        Self {
            client,
            api_key: api_key
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty()),
            spacing: Duration::from_millis(1100),
        }
    }

    async fn get_json(&self, path: &str, query: &[(&str, &str)]) -> Result<Value, BoxError> {
        let mut req = self.client.get(format!("{BASE_URL}{path}")).query(query);

        // Keyless access is allowed; an empty header would be rejected with a 401.
        if let Some(key) = &self.api_key {
            req = req.header("x-api-key", key.as_str());
        }

        let resp = req.send().await?;
        let status = resp.status();
        let body = resp.text().await?;

        if !status.is_success() {
            let hint = hint_for(status.as_u16())
                .map(|h| format!(" ({h})"))
                .unwrap_or_default();
            let preview: String = body.chars().take(200).collect();
            return Err(format!("{status} from {path}{hint}: {preview}").into());
        }

        serde_json::from_str(&body)
            .map_err(|e| format!("failed to parse the Jupiter response from {path}: {e}").into())
    }

    /// Jupiter returns either a bare array or an object wrapping one.
    fn items(v: &Value) -> Option<&Vec<Value>> {
        v.as_array()
            .or_else(|| v.get("tokens").and_then(Value::as_array))
            .or_else(|| v.get("data").and_then(Value::as_array))
    }

    /// Every mint Jupiter tags as a stock. Useful as a cross-check, not used by
    /// the pipeline, which looks mints up directly.
    pub async fn stock_tagged_mints(&self) -> Result<HashSet<String>, BoxError> {
        let v = self.get_json("/tag", &[("query", "stocks")]).await?;
        let mut out = HashSet::new();
        if let Some(items) = Self::items(&v) {
            for item in items {
                for key in ["id", "address", "mint"] {
                    if let Some(s) = item.get(key).and_then(Value::as_str)
                        && !s.is_empty()
                    {
                        out.insert(s.to_string());
                        break;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Looks up mints in batches of 50, returning `mint -> token` for the ones
    /// Jupiter knows about. Mints it does not know are simply absent.
    pub async fn tokens_by_mint(
        &self,
        mints: &[String],
    ) -> Result<HashMap<String, JupToken>, BoxError> {
        let mut out: HashMap<String, JupToken> = HashMap::new();

        for (i, chunk) in mints.chunks(BATCH).enumerate() {
            if i > 0 {
                tokio::time::sleep(self.spacing).await;
            }
            let joined = chunk.join(",");
            let v = self
                .get_json("/search", &[("query", joined.as_str())])
                .await?;
            let Some(items) = Self::items(&v) else {
                return Err(format!(
                    "unexpected shape in the Jupiter search response: {}",
                    v.to_string().chars().take(200).collect::<String>()
                )
                .into());
            };

            for item in items {
                let raw: RawToken = match serde_json::from_value(item.clone()) {
                    Ok(raw) => raw,
                    Err(e) => {
                        debug!("skipping a Jupiter token that would not parse: {e}");
                        continue;
                    }
                };
                if raw.id.is_empty() {
                    continue;
                }
                let t = JupToken::from(raw);
                out.insert(t.mint.clone(), t);
            }
        }

        Ok(out)
    }

    /// One mint, pretty-printed. Handy for checking a single token by hand.
    pub async fn raw_search(&self, query: &str) -> Result<String, BoxError> {
        let v = self.get_json("/search", &[("query", query)]).await?;
        let first = Self::items(&v)
            .and_then(|a| a.first())
            .cloned()
            .unwrap_or(Value::Null);
        Ok(serde_json::to_string_pretty(&first)?)
    }
}

// ---------------------------------------------------------------------------
// Tradability filter and the final merge
// ---------------------------------------------------------------------------

/// The mints to ask Jupiter about: every SEC-matched stock whose CoinGecko id
/// has a Solana address in `mints` (`coin id -> mint`).
pub fn mints_to_check(us_stocks: &[UsStock], mints: &HashMap<String, String>) -> Vec<String> {
    us_stocks
        .iter()
        .filter_map(|u| mints.get(&u.stock.id).cloned())
        .collect()
}

/// Steps 3, 5 and 6 of the pipeline: keep the SEC-matched stocks that have a
/// Solana mint Jupiter knows about and that pass the liquidity and safety
/// checks, then merge all three sources into one record. Order is preserved.
pub fn filter_tradable(
    us_stocks: &[UsStock],
    mints: &HashMap<String, String>,
    jup_tokens: &HashMap<String, JupToken>,
) -> Vec<XStockRecord> {
    us_stocks
        .iter()
        .filter_map(|u| {
            let Some(mint) = mints.get(&u.stock.id) else {
                debug!("{} has no Solana address on CoinGecko", u.stock.id);
                return None;
            };

            let Some(token) = jup_tokens.get(mint) else {
                debug!("{} ({mint}) is not on Jupiter", u.stock.id);
                return None;
            };

            if let Some(reason) = token.reject_reason() {
                debug!("{} ({mint}) skipped: {reason}", u.stock.id);
                return None;
            }

            Some(merge(&u.stock, u, token, mint))
        })
        .collect()
}

fn merge(stock: &XStock, us: &UsStock, token: &JupToken, mint: &str) -> XStockRecord {
    XStockRecord {
        coingecko_id: stock.id.clone(),
        name: stock.name.clone(),
        ticker: us.sec.ticker.to_ascii_uppercase(),
        onchain_ticker: stock.symbol.to_ascii_uppercase(),
        onchain_address: mint.to_string(),

        sec_cik: us.sec.cik,
        sec_name: us.sec.name.clone(),
        sec_exchange: us.sec.exchange.clone(),
        sec_kind: us.sec.kind.label().to_string(),
        name_matches: us.name_matches,

        cg_price_usd: stock.price_usd,
        cg_market_cap_usd: stock.market_cap,
        cg_market_cap_rank: stock.market_cap_rank,
        cg_volume_24h_usd: stock.volume_24h,
        cg_change_24h_pct: stock.change_24h_pct,
        cg_last_updated: stock.last_updated.clone(),

        jup_price_usd: token.price_usd,
        jup_market_cap_usd: token.market_cap_usd,
        jup_liquidity_usd: token.liquidity_usd,
        jup_volume_24h_usd: token.volume_24h_usd,
        jup_traders_24h: token.traders_24h,
        jup_holder_count: token.holder_count,
        jup_organic_score: token.organic_score,
        jup_is_verified: token.is_verified,
        jup_mint_authority_disabled: token.mint_authority_disabled,
        jup_freeze_authority_disabled: token.freeze_authority_disabled,

        // Joined in from `company_profiles` when read from the database.
        company_market_cap_usd: None,
        company_industry: None,
        avg_volume_10d_shares: None,
        avg_volume_3m_shares: None,
    }
}
