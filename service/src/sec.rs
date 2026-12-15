//! SEC EDGAR ticker lists for matching tokenized stock tickers to CIKs and
//! entities, plus the in-memory registration filter applied to the xStocks feed.

use std::{collections::HashMap, time::Duration};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::debug;

use crate::gecko::{BoxError, XStock};

const COMPANIES_URL: &str = "https://www.sec.gov/files/company_tickers_exchange.json";
const FUNDS_URL: &str = "https://www.sec.gov/files/company_tickers_mf.json";

/// The SEC asks for no more than 10 requests per second. Two requests spaced
/// like this is far inside that.
const REQUEST_SPACING: Duration = Duration::from_millis(200);

/// xStocks symbols that don't map straight onto the SEC spelling of the ticker.
/// Share classes are the usual case: the SEC writes "BRK-B", the token says "brkbx".
const TICKER_OVERRIDES: &[(&str, &str)] = &[("BRKB", "BRK-B"), ("BRKA", "BRK-A")];

/// Words ignored when comparing a CoinGecko name with an SEC name.
const NOISE: &[&str] = &[
    "xstock",
    "xstocks",
    "inc",
    "corp",
    "corporation",
    "co",
    "company",
    "ltd",
    "limited",
    "plc",
    "the",
    "and",
    "class",
];

fn hint_for(status: u16) -> Option<&'static str> {
    match status {
        403 | 429 => Some(
            "the SEC blocks requests without a declared User-Agent and above 10 requests per second; set sec_user_agent in secrets.toml to \"Your Name you@example.com\" and retry in a few minutes",
        ),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecKind {
    Company,
    Fund,
}

impl SecKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Company => "co",
            Self::Fund => "fund",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecEntry {
    pub cik: u64,
    pub name: Option<String>,
    pub ticker: String,
    pub exchange: Option<String>,
    pub kind: SecKind,
}

#[derive(Deserialize)]
struct Table {
    #[serde(default)]
    fields: Vec<String>,
    #[serde(default)]
    data: Vec<Vec<Value>>,
}

fn as_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

fn norm_ticker(t: &str) -> String {
    t.trim().to_ascii_uppercase().replace('.', "-")
}

fn parse_table(body: &str, kind: SecKind) -> Result<Vec<SecEntry>, BoxError> {
    let table: Table = serde_json::from_str(body)
        .map_err(|e| -> BoxError { format!("could not parse an SEC ticker file: {e}").into() })?;
    let col = |names: &[&str]| {
        table
            .fields
            .iter()
            .position(|f| names.iter().any(|n| f.eq_ignore_ascii_case(n)))
    };
    let cik_i = col(&["cik", "cik_str"]);
    let ticker_i = col(&["ticker", "symbol"]);
    let name_i = col(&["name", "title"]);
    let exch_i = col(&["exchange"]);

    let (Some(cik_i), Some(ticker_i)) = (cik_i, ticker_i) else {
        return Err(format!(
            "unexpected layout of an SEC ticker file, fields: {:?}",
            table.fields
        )
        .into());
    };

    let mut out = Vec::with_capacity(table.data.len());
    for row in &table.data {
        let Some(ticker) = row.get(ticker_i).and_then(Value::as_str) else {
            continue;
        };
        let Some(cik) = row.get(cik_i).and_then(as_u64) else {
            continue;
        };
        out.push(SecEntry {
            cik,
            name: name_i
                .and_then(|i| row.get(i))
                .and_then(Value::as_str)
                .map(str::to_string),
            ticker: ticker.to_string(),
            exchange: exch_i
                .and_then(|i| row.get(i))
                .and_then(Value::as_str)
                .map(str::to_string),
            kind,
        });
    }
    Ok(out)
}

/// Fetches one SEC file as text, surfacing the response body on an error status.
async fn get_text(client: &Client, url: &str, user_agent: &str) -> Result<String, BoxError> {
    let resp = client
        .get(url)
        .header(reqwest::header::USER_AGENT, user_agent)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .await?;

    let status = resp.status();
    let body = resp.text().await?;

    if !status.is_success() {
        let hint = hint_for(status.as_u16())
            .map(|h| format!(" ({h})"))
            .unwrap_or_default();
        let preview: String = body.chars().take(200).collect();
        return Err(format!("{status} from {url}{hint}: {preview}").into());
    }

    Ok(body)
}

pub struct SecTickers {
    by_ticker: HashMap<String, SecEntry>,
    pub companies: usize,
    pub funds: usize,
}

impl SecTickers {
    /// Downloads both ticker files and indexes them by normalized ticker.
    /// `user_agent` must carry a contact email, which the SEC requires.
    pub async fn load(client: &Client, user_agent: &str) -> Result<Self, BoxError> {
        let ua = user_agent.trim();
        if !ua.contains('@') {
            return Err(
                "sec_user_agent should contain a contact email, for example \"Your Name you@example.com\""
                    .into(),
            );
        }

        let companies = parse_table(
            &get_text(client, COMPANIES_URL, ua).await?,
            SecKind::Company,
        )?;
        tokio::time::sleep(REQUEST_SPACING).await;
        let funds = parse_table(&get_text(client, FUNDS_URL, ua).await?, SecKind::Fund)?;

        let n_companies = companies.len();
        let n_funds = funds.len();

        let mut by_ticker: HashMap<String, SecEntry> = HashMap::new();
        for e in companies.into_iter().chain(funds) {
            let key = norm_ticker(&e.ticker);
            by_ticker.entry(key).or_insert(e);
        }

        Ok(Self {
            by_ticker,
            companies: n_companies,
            funds: n_funds,
        })
    }

    pub fn lookup(&self, ticker: &str) -> Option<&SecEntry> {
        self.by_ticker.get(&norm_ticker(ticker))
    }

    /// Step 2 of the pipeline. Returns the xStocks registered with the SEC, in
    /// the same order as `stocks`. Wrapped tokens (`wrapped-*`) are skipped:
    /// they are wrappers of the real xStock, not separate securities.
    pub fn filter_us_stocks(&self, stocks: &[XStock]) -> Vec<UsStock> {
        stocks
            .iter()
            .filter(|s| !s.id.starts_with("wrapped-"))
            .filter_map(|s| {
                let ticker = underlying_ticker(&s.symbol)?;
                match self.lookup(&ticker) {
                    Some(entry) => Some(UsStock {
                        name_matches: entry
                            .name
                            .as_deref()
                            .is_none_or(|n| names_overlap(&s.name, n)),
                        stock: s.clone(),
                        sec: entry.clone(),
                    }),
                    None => {
                        debug!("{} ({ticker}) is not in the SEC ticker lists", s.id);
                        None
                    }
                }
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// In-memory registration filter
// ---------------------------------------------------------------------------

/// An xStock that matched an SEC registrant.
#[derive(Debug, Clone, Serialize)]
pub struct UsStock {
    pub stock: XStock,
    pub sec: SecEntry,
    /// Advisory only. `false` means the CoinGecko name and the SEC name share no
    /// significant word, so the ticker match may be a collision (for example a
    /// pre-IPO token whose derived ticker equals an unrelated listed ticker).
    /// It is also `false` for legitimate renames (MicroStrategy -> Strategy) and
    /// foreign issuers (TSMC -> Taiwan Semiconductor). Fund entries have no SEC
    /// name, so they are `true`. Nothing is dropped because of this flag.
    pub name_matches: bool,
}

/// xStocks symbols are the underlying ticker plus a trailing "x": "nvdax" -> "NVDA".
fn underlying_ticker(symbol: &str) -> Option<String> {
    let upper = symbol.trim().to_ascii_uppercase();
    let base = upper.strip_suffix('X')?;
    if base.is_empty() {
        return None;
    }
    let ticker = TICKER_OVERRIDES
        .iter()
        .find(|(from, _)| *from == base)
        .map_or(base, |(_, to)| *to);
    Some(ticker.to_string())
}

fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .replace(['\'', '\u{2019}'], "")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1 && !NOISE.contains(w))
        .map(str::to_string)
        .collect()
}

fn names_overlap(coin_name: &str, sec_name: &str) -> bool {
    let sec_words = words(sec_name);
    words(coin_name).iter().any(|w| sec_words.contains(w))
}
