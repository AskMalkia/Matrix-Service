//! Finnhub client (company news and stock quotes) plus a small,
//! dependency-free sentiment scorer.
//! The scored articles feed the "news" part of the text Kev reads.
//!
//! Pipeline per stock:
//!   1. fetch raw `NewsItem`s from Finnhub `/company-news`
//!   2. drop duplicates (same URL or headline), skip press-release/market-forecast
//!      roundups, and require the headline to mention the company
//!   3. score every remaining article with a finance word list
//!      (headline counts double, simple negation handling)
//!   4. aggregate into a `Sentiment` (score in -1.0 ..= 1.0 plus a label)
//!
//! The scorer is a lexicon heuristic, not a language model: treat the score as
//! a coarse signal, not as ground truth.

use std::{collections::HashSet, sync::OnceLock};

use jiff::{Span, Timestamp, civil::Date, tz::TimeZone};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::gecko::BoxError;

const BASE_URL: &str = "https://finnhub.io/api/v1";

/// Headline words count this much more than summary words.
const HEADLINE_WEIGHT: f64 = 2.0;
const SUMMARY_WEIGHT: f64 = 1.0;
/// Dampens articles with a single sentiment word so they cannot reach +-1.
const SMOOTHING: f64 = 2.0;
/// Per-article label thresholds.
const ARTICLE_THRESHOLD: f64 = 0.15;
/// Aggregate label thresholds.
const AGGREGATE_THRESHOLD: f64 = 0.15;

fn hint_for(status: u16) -> Option<&'static str> {
    match status {
        401 => Some("finnhub_api_key is invalid"),
        403 => Some("this symbol or endpoint is not available on Finnhub's free plan"),
        429 => Some("rate limited: the free plan allows 60 calls per minute"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Finnhub client
// ---------------------------------------------------------------------------

/// A news article exactly as Finnhub returns it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NewsItem {
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub datetime: Option<i64>,
    #[serde(default)]
    pub headline: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
}

/// The SEC writes share classes with a dash ("BRK-B"); Finnhub uses a dot ("BRK.B").
pub fn finnhub_symbol(ticker: &str) -> String {
    ticker.trim().to_ascii_uppercase().replace('-', ".")
}

/// `(from, to)` covering the last `days` days up to today, in UTC.
pub fn news_window(days: u32) -> (Date, Date) {
    let today = Timestamp::now().to_zoned_datetime(TimeZone::UTC).date();
    let from = today.saturating_sub(Span::new().days(days));
    (from, today)
}

/// The real stock's latest quote (Finnhub `/quote`). Outside US trading hours
/// the price is the last close.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct StockQuote {
    pub price_usd: Option<f64>,
    pub prev_close_usd: Option<f64>,
    /// Unix seconds of the quote.
    pub time_unix: Option<i64>,
}

#[derive(Deserialize, Default)]
struct RawQuote {
    #[serde(default)]
    c: Option<f64>,
    #[serde(default)]
    pc: Option<f64>,
    #[serde(default)]
    t: Option<f64>,
}

/// Finnhub `/company-news` and `/quote`, the per-run calls. Cheap to clone
/// (the HTTP client is shared).
#[derive(Clone)]
pub struct FinnhubClient {
    client: Client,
    api_key: String,
}

impl FinnhubClient {
    pub fn new(client: Client, api_key: impl Into<String>) -> Self {
        Self {
            client,
            api_key: api_key.into(),
        }
    }

    async fn get(&self, path: &str, what: &str, query: &[(&str, &str)]) -> Result<String, BoxError> {
        let resp = self
            .client
            .get(format!("{BASE_URL}{path}"))
            .header("X-Finnhub-Token", self.api_key.as_str())
            .query(query)
            .send()
            .await?;

        let status = resp.status();
        let body = resp.text().await?;

        if !status.is_success() {
            let hint = hint_for(status.as_u16())
                .map(|h| format!(" ({h})"))
                .unwrap_or_default();
            let preview: String = body.chars().take(200).collect();
            return Err(format!("{status} from Finnhub {path} for {what}{hint}: {preview}").into());
        }
        Ok(body)
    }

    /// News about `ticker` (SEC spelling is fine) published between `from`
    /// and `to`, both inclusive. Finnhub returns the newest first.
    pub async fn fetch(&self, ticker: &str, from: Date, to: Date) -> Result<Vec<NewsItem>, BoxError> {
        let symbol = finnhub_symbol(ticker);
        let from = from.to_string();
        let to = to.to_string();
        let body = self
            .get(
                "/company-news",
                &symbol,
                &[
                    ("symbol", symbol.as_str()),
                    ("from", from.as_str()),
                    ("to", to.as_str()),
                ],
            )
            .await?;

        serde_json::from_str(&body)
            .map_err(|e| format!("failed to parse Finnhub news for {symbol}: {e}").into())
    }

    /// The real stock's quote. An unknown symbol comes back as all zeros,
    /// which ends up as `None` fields.
    pub async fn quote(&self, ticker: &str) -> Result<StockQuote, BoxError> {
        let symbol = finnhub_symbol(ticker);
        let body = self
            .get("/quote", &symbol, &[("symbol", symbol.as_str())])
            .await?;
        let raw: RawQuote = serde_json::from_str(&body)
            .map_err(|e| -> BoxError { format!("failed to parse the Finnhub quote for {symbol}: {e}").into() })?;

        Ok(StockQuote {
            price_usd: raw.c.filter(|p| *p > 0.0),
            prev_close_usd: raw.pc.filter(|p| *p > 0.0),
            time_unix: raw.t.filter(|t| *t > 0.0).map(|t| t as i64),
        })
    }
}

// ---------------------------------------------------------------------------
// typed sentiment output
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SentimentLabel {
    Positive,
    Negative,
    #[default]
    Neutral,
}

impl SentimentLabel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Positive => "positive",
            Self::Negative => "negative",
            Self::Neutral => "neutral",
        }
    }

    /// The inverse of `as_str`, for values read back from the database.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "positive" => Some(Self::Positive),
            "negative" => Some(Self::Negative),
            "neutral" => Some(Self::Neutral),
            _ => None,
        }
    }

    fn from_score(score: f64, threshold: f64) -> Self {
        if score >= threshold {
            Self::Positive
        } else if score <= -threshold {
            Self::Negative
        } else {
            Self::Neutral
        }
    }
}

/// A relevant, de-duplicated article with its own sentiment score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredNews {
    pub category: Option<String>,
    pub datetime: Option<i64>,
    pub headline: Option<String>,
    pub source: Option<String>,
    pub summary: Option<String>,
    pub url: Option<String>,
    /// -1.0 (very negative) ..= 1.0 (very positive); 0.0 when no sentiment words were found.
    pub sentiment: f64,
    pub sentiment_label: SentimentLabel,
}

/// Aggregate sentiment for one stock.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Sentiment {
    /// Mean score of all articles that contained sentiment words, -1.0 ..= 1.0.
    pub score: f64,
    pub label: SentimentLabel,
    /// Articles returned by Finnhub for the date range.
    pub articles_fetched: usize,
    /// Articles left after de-duplication and the relevance filter.
    pub articles_relevant: usize,
    /// Relevant articles that contained at least one sentiment word.
    pub articles_scored: usize,
    pub positive: usize,
    pub negative: usize,
    pub neutral: usize,
}

// ---------------------------------------------------------------------------
// lexicon
// ---------------------------------------------------------------------------

const POSITIVE: &[&str] = &[
    "surge",
    "soar",
    "rally",
    "jump",
    "climb",
    "gain",
    "rise",
    "rose",
    "beat",
    "outperform",
    "outperformer",
    "upgrade",
    "bullish",
    "bull",
    "boom",
    "record",
    "strong",
    "strength",
    "growth",
    "grow",
    "profit",
    "profitable",
    "boost",
    "win",
    "won",
    "expand",
    "raise",
    "upside",
    "buy",
    "optimistic",
    "upbeat",
    "breakthrough",
    "success",
    "accelerate",
    "recover",
    "rebound",
    "comeback",
    "resilient",
    "safe",
    "leader",
    "best",
    "impress",
    "exceed",
    "positive",
    "approve",
    "approval",
    "partnership",
    "innovative",
    "popular",
    "tailwind",
    "milestone",
    "buyback",
    "dividend",
    "outpace",
    "robust",
    "thrive",
    "bargain",
    "undervalued",
];

const NEGATIVE: &[&str] = &[
    "fall",
    "fell",
    "drop",
    "plunge",
    "plummet",
    "slump",
    "slide",
    "slid",
    "sink",
    "sank",
    "tumble",
    "decline",
    "loss",
    "lose",
    "lost",
    "miss",
    "lower",
    "downgrade",
    "bearish",
    "bear",
    "weak",
    "weakness",
    "cut",
    "layoff",
    "lawsuit",
    "sue",
    "probe",
    "investigation",
    "investigate",
    "scandal",
    "fraud",
    "risk",
    "warn",
    "warning",
    "concern",
    "fear",
    "threat",
    "crash",
    "selloff",
    "sell",
    "delay",
    "antitrust",
    "violation",
    "penalty",
    "crack",
    "shortage",
    "struggle",
    "trouble",
    "problem",
    "setback",
    "slow",
    "slowdown",
    "stall",
    "overvalued",
    "bubble",
    "resign",
    "smuggle",
    "breach",
    "hack",
    "outage",
    "recall",
    "dump",
    "negative",
    "disappoint",
    "underperform",
    "worst",
    "brutal",
    "crisis",
    "default",
    "pressure",
    "squeeze",
    "volatile",
    "volatility",
];

const NEGATORS: &[&str] = &[
    "not",
    "no",
    "never",
    "without",
    "cannot",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "isn't",
    "can't",
    "wouldn't",
    "shouldn't",
    "aren't",
    "wasn't",
];

const ROUNDUP_PHRASES: &[&str] = &[
    "market forecast to grow",
    "market size",
    "global report 2026",
    "opportunities and strategies to 203",
    "key players",
    "profiling ",
    "globe newswire",
    "pr newswire",
    "business wire",
    "accesswire",
];

struct Lexicon {
    pos: HashSet<&'static str>,
    neg: HashSet<&'static str>,
}

fn lexicon() -> &'static Lexicon {
    static LEX: OnceLock<Lexicon> = OnceLock::new();
    LEX.get_or_init(|| Lexicon {
        pos: POSITIVE.iter().copied().collect(),
        neg: NEGATIVE.iter().copied().collect(),
    })
}

/// Very light stemming: the word itself plus a few suffix-stripped forms, so
/// "surges", "surged" and "surging" all find "surge".
fn candidates(w: &str) -> Vec<String> {
    let mut out = vec![w.to_string()];
    for suf in ["ing", "ed", "es", "s", "d"] {
        if let Some(stem) = w.strip_suffix(suf) {
            if stem.len() >= 3 {
                out.push(stem.to_string());
                out.push(format!("{stem}e"));
                let b = stem.as_bytes();
                if b[b.len() - 1] == b[b.len() - 2] {
                    out.push(stem[..stem.len() - 1].to_string());
                }
            }
        }
    }
    out
}

impl Lexicon {
    /// +1.0 for a positive word, -1.0 for a negative word.
    fn polarity(&self, word: &str) -> Option<f64> {
        for c in candidates(word) {
            if self.pos.contains(c.as_str()) {
                return Some(1.0);
            }
            if self.neg.contains(c.as_str()) {
                return Some(-1.0);
            }
        }
        None
    }
}

/// Returns (positive weight, negative weight) found in `text`.
fn score_text(text: &str, weight: f64) -> (f64, f64) {
    let lex = lexicon();
    let norm = text.replace('\u{2019}', "'").to_lowercase();
    let tokens: Vec<&str> = norm
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '\''))
        .map(|t| t.trim_matches('\''))
        .filter(|t| !t.is_empty())
        .collect();

    let mut pos = 0.0;
    let mut neg = 0.0;
    for (i, tok) in tokens.iter().enumerate() {
        let Some(mut p) = lex.polarity(tok) else {
            continue;
        };
        let negated = (1..=2).any(|k| i >= k && NEGATORS.contains(&tokens[i - k]));
        if negated {
            p = -p;
        }
        if p > 0.0 {
            pos += weight;
        } else {
            neg += weight;
        }
    }
    (pos, neg)
}

/// Returns (score in -1..=1, whether any sentiment word was found).
fn score_article(headline: &str, summary: &str) -> (f64, bool) {
    let (hp, hn) = score_text(headline, HEADLINE_WEIGHT);
    let (sp, sn) = score_text(summary, SUMMARY_WEIGHT);
    let pos = hp + sp;
    let neg = hn + sn;
    let total = pos + neg;
    if total <= 0.0 {
        return (0.0, false);
    }
    ((pos - neg) / (total + SMOOTHING), true)
}

// ---------------------------------------------------------------------------
// relevance
// ---------------------------------------------------------------------------

fn contains_word(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    hay.match_indices(needle).any(|(i, m)| {
        let before = hay[..i].chars().next_back();
        let after = hay[i + m.len()..].chars().next();
        !before.is_some_and(|c| c.is_alphanumeric()) && !after.is_some_and(|c| c.is_alphanumeric())
    })
}

/// "Apple Inc." -> "Apple", "AMAZON COM INC" -> "AMAZON".
fn short_name(name: &str) -> Option<String> {
    const SUFFIXES: &[&str] = &[
        "inc",
        "corp",
        "corporation",
        "co",
        "com",
        "company",
        "ltd",
        "limited",
        "plc",
        "holdings",
        "group",
        "llc",
        "lp",
        "sa",
        "nv",
        "ag",
    ];
    let mut words: Vec<&str> = name.split_whitespace().collect();
    while words.len() > 1 {
        let last = words[words.len() - 1]
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if SUFFIXES.contains(&last.as_str()) {
            words.pop();
        } else {
            break;
        }
    }
    let joined = words.join(" ");
    let cleaned = joined.trim_matches(|c: char| !c.is_alphanumeric());
    if cleaned.chars().count() >= 3 {
        Some(cleaned.to_string())
    } else {
        None
    }
}

fn aliases(ticker: &str) -> &'static [&'static str] {
    match ticker {
        "GOOGL" | "GOOG" => &["google", "alphabet"],
        "META" => &["facebook"],
        _ => &[],
    }
}

fn is_roundup_or_press_release(headline_lower: &str, summary_lower: &str) -> bool {
    ROUNDUP_PHRASES
        .iter()
        .any(|p| headline_lower.contains(p) || summary_lower.contains(p))
}

/// Require the ticker or a known company name/alias to appear in the headline
/// so summary-only or broad round-up mentions do not leak in.
fn is_headline_relevant(
    headline: &str,
    headline_lower: &str,
    ticker: &str,
    names: &[String],
) -> bool {
    (ticker.len() >= 2 && contains_word(headline, ticker))
        || names.iter().any(|n| contains_word(headline_lower, n))
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

// ---------------------------------------------------------------------------
// public entry point
// ---------------------------------------------------------------------------

/// Filters, scores and aggregates one stock's news. The aggregate covers every
/// relevant article; the returned list keeps only the `max_articles` most recent.
pub fn analyze(
    ticker: &str,
    company_name: Option<&str>,
    items: Vec<NewsItem>,
    max_articles: usize,
) -> (Sentiment, Vec<ScoredNews>) {
    let fetched = items.len();

    let mut names: Vec<String> = company_name
        .and_then(short_name)
        .map(|n| n.to_lowercase())
        .into_iter()
        .collect();
    names.extend(aliases(ticker).iter().map(|a| a.to_string()));

    let mut seen: HashSet<String> = HashSet::new();
    let mut scored: Vec<ScoredNews> = Vec::new();
    let mut with_hits: Vec<f64> = Vec::new();

    for it in items {
        let headline = it.headline.clone().unwrap_or_default();
        if headline.trim().is_empty() {
            continue;
        }
        let key = it
            .url
            .clone()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| headline.to_lowercase());
        if !seen.insert(key) {
            continue;
        }

        let headline_lower = headline.to_lowercase();
        let summary = it.summary.clone().unwrap_or_default();
        let summary_lower = summary.to_lowercase();

        if is_roundup_or_press_release(&headline_lower, &summary_lower) {
            tracing::debug!(
                "sentiment[{ticker}]: skipped market-forecast/press-release roundup: {headline}"
            );
            continue;
        }

        if !is_headline_relevant(&headline, &headline_lower, ticker, &names) {
            tracing::debug!(
                "sentiment[{ticker}]: skipped article not matching headline: {headline}"
            );
            continue;
        }

        let (score, hit) = score_article(&headline, &summary);
        let score = round3(score);
        if hit {
            with_hits.push(score);
        }
        scored.push(ScoredNews {
            category: it.category,
            datetime: it.datetime,
            headline: it.headline,
            source: it.source,
            summary: it.summary,
            url: it.url,
            sentiment: score,
            sentiment_label: SentimentLabel::from_score(score, ARTICLE_THRESHOLD),
        });
    }

    let positive = scored
        .iter()
        .filter(|a| a.sentiment_label == SentimentLabel::Positive)
        .count();
    let negative = scored
        .iter()
        .filter(|a| a.sentiment_label == SentimentLabel::Negative)
        .count();
    let relevant = scored.len();

    let score = if with_hits.is_empty() {
        0.0
    } else {
        round3(with_hits.iter().sum::<f64>() / with_hits.len() as f64)
    };

    let sentiment = Sentiment {
        score,
        label: SentimentLabel::from_score(score, AGGREGATE_THRESHOLD),
        articles_fetched: fetched,
        articles_relevant: relevant,
        articles_scored: with_hits.len(),
        positive,
        negative,
        neutral: relevant - positive - negative,
    };

    scored.sort_by(|a, b| b.datetime.cmp(&a.datetime));
    scored.truncate(max_articles);

    (sentiment, scored)
}
