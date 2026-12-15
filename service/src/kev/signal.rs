//! Bridge between the xStocks pipeline and Kev (system 1).
//!
//! `XStockRecord` (CoinGecko + SEC + Jupiter, from the `xstocks` table)
//!   + scored Finnhub news (`sentiment::analyze`)
//!   -> `StockBrief::from_record` (pick fields, normalize, deduplicate)
//!   -> `StockBrief::render` (the "state" text Kev reads)
//!   -> `classify` (fixed question set answered by Kev)
//!   -> `TradeSignal` (buy / sell / neutral plus every probability)

use std::{collections::HashSet, fmt::Write as _, time::Instant};

use crate::MatrixResult;
use jiff::Timestamp;
use serde::{Deserialize, Serialize};

use super::{
    Answer, Kev, Question, QuestionKind, ScoredNews, Sentiment, SentimentLabel, StockQuote,
};
use crate::gecko::XStockRecord;

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------

/// Which parts of a record end up in the text Kev reads.
#[derive(Debug, Clone)]
pub struct BriefConfig {
    /// Include the Solana / Jupiter line (liquidity, DEX volume, holders).
    pub include_token: bool,
    /// Include the list of recent headlines.
    pub include_headlines: bool,
    /// Most recent headlines to include.
    pub max_headlines: usize,
    /// Headlines longer than this are cut (in characters).
    pub headline_chars: usize,
}

impl Default for BriefConfig {
    fn default() -> Self {
        Self {
            include_token: true,
            include_headlines: true,
            max_headlines: 6,
            headline_chars: 110,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SignalConfig {
    pub brief: BriefConfig,
    /// Centre of the decision: p(buy) at or above `buy_threshold + neutral_margin`
    /// is a buy, at or below `buy_threshold - neutral_margin` is a sell.
    pub buy_threshold: f64,
    /// Half-width around `buy_threshold` treated as neutral (0.10 => 0.40..0.60).
    pub neutral_margin: f64,
    /// Echo the exact text Kev read into the output (handy while tuning).
    pub include_state: bool,
    /// Ask only the buy / sell question, which is all the action needs.
    /// `false` also asks the four diagnostic questions (news tone, momentum,
    /// liquidity, risk), which costs roughly half as much time again.
    pub decision_only: bool,
}

impl Default for SignalConfig {
    fn default() -> Self {
        Self {
            brief: BriefConfig::default(),
            buy_threshold: 0.5,
            neutral_margin: 0.10,
            include_state: true,
            decision_only: true,
        }
    }
}

// ---------------------------------------------------------------------------
// the decision
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TradeAction {
    Buy,
    Sell,
    Neutral,
}

impl TradeAction {
    /// The value stored in the database and sent over the API.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Buy => "buy",
            Self::Sell => "sell",
            Self::Neutral => "neutral",
        }
    }

    /// The inverse of `as_str`, for values read back from the database.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "buy" => Some(Self::Buy),
            "sell" => Some(Self::Sell),
            "neutral" => Some(Self::Neutral),
            _ => None,
        }
    }

    pub fn from_p_buy(p_buy: f64, cfg: &SignalConfig) -> Self {
        let buy_cutoff = cfg.buy_threshold + cfg.neutral_margin;
        let sell_cutoff = (cfg.buy_threshold - cfg.neutral_margin).max(0.0);
        if p_buy >= buy_cutoff {
            Self::Buy
        } else if p_buy <= sell_cutoff {
            Self::Sell
        } else {
            Self::Neutral
        }
    }
}

// ---------------------------------------------------------------------------
// brief: the filtered view of an XStockRecord that is passed to Kev
// ---------------------------------------------------------------------------

/// Solana DEX figures from Jupiter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenBrief {
    pub price_usd: Option<f64>,
    pub market_cap_usd: Option<f64>,
    pub liquidity_usd: Option<f64>,
    pub volume_24h_usd: Option<f64>,
    pub traders_24h: Option<f64>,
    pub holders: Option<f64>,
    pub organic_score: Option<f64>,
    pub is_verified: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadlineBrief {
    pub headline: String,
    /// Per-article sentiment, -1.0 ..= 1.0.
    pub sentiment: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StockBrief {
    pub coingecko_id: String,
    /// Underlying listed ticker, e.g. "NVDA".
    pub ticker: String,
    /// The token's own ticker, e.g. "NVDAX".
    pub onchain_ticker: String,
    /// Solana mint address.
    pub onchain_address: String,
    pub company_name: String,
    pub exchange: Option<String>,
    pub industry: Option<String>,
    pub is_fund: bool,

    /// The company's own market cap (Finnhub profile).
    pub company_market_cap_usd: Option<f64>,

    /// The real stock (Finnhub quote and metrics).
    pub stock_price_usd: Option<f64>,
    pub prev_close_usd: Option<f64>,
    pub day_change_pct: Option<f64>,
    /// Average daily traded value of the real stock, in USD.
    pub avg_dollar_volume_usd: Option<f64>,
    /// 10-day average volume divided by 3-month average volume.
    pub volume_ratio_10d_vs_3m: Option<f64>,
    /// Token price versus the real stock price, in percent. Large values
    /// mean the token has drifted from the stock (thin pool, market closed).
    pub gap_vs_stock_pct: Option<f64>,

    /// CoinGecko figures for the token, across every venue it tracks.
    pub price_usd: Option<f64>,
    pub change_24h_pct: Option<f64>,
    pub market_cap_usd: Option<f64>,
    pub volume_24h_usd: Option<f64>,

    pub token: Option<TokenBrief>,
    pub sentiment: Sentiment,
    pub headlines: Vec<HeadlineBrief>,
}

fn cut(s: &str, max_chars: usize) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let mut t: String = flat.chars().take(max_chars.saturating_sub(3)).collect();
        t.push_str("...");
        t
    }
}

fn usd(v: Option<f64>) -> String {
    match v {
        None => "n/a".to_string(),
        Some(x) if x >= 1e12 => format!("${:.2}T", x / 1e12),
        Some(x) if x >= 1e9 => format!("${:.2}B", x / 1e9),
        Some(x) if x >= 1e6 => format!("${:.2}M", x / 1e6),
        Some(x) if x >= 1e3 => format!("${:.2}K", x / 1e3),
        Some(x) => format!("${x:.2}"),
    }
}

fn pct(v: Option<f64>) -> String {
    match v {
        None => "n/a".to_string(),
        Some(x) => format!("{x:+.2}%"),
    }
}

fn count(v: Option<f64>) -> String {
    v.map_or("n/a".to_string(), |v| format!("{v:.0}"))
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

fn normalize_company_name(raw: Option<&str>, ticker: &str) -> String {
    let Some(name) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return ticker.to_string();
    };
    let is_all_caps = name
        .chars()
        .filter(|c| c.is_alphabetic())
        .all(|c| c.is_uppercase());
    if !is_all_caps {
        return name.to_string();
    }
    name.split_whitespace()
        .map(|word| match word.to_ascii_uppercase().as_str() {
            "INC" | "INC." => "Inc.".to_string(),
            "CORP" | "CORP." => "Corp.".to_string(),
            "CO" | "CO." => "Co.".to_string(),
            "LTD" | "LTD." => "Ltd.".to_string(),
            "COM" => "Com".to_string(),
            "AND" => "and".to_string(),
            w => {
                let mut chars = w.chars();
                match chars.next() {
                    Some(first) => {
                        let rest: String = chars.as_str().to_ascii_lowercase();
                        format!("{}{}", first.to_ascii_uppercase(), rest)
                    }
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// "NVIDIA xStock" -> "NVIDIA".
fn strip_xstock(name: &str) -> String {
    let t = name.trim();
    let lower = t.to_ascii_lowercase();
    for suffix in [" xstocks", " xstock"] {
        if lower.ends_with(suffix) {
            // ASCII lowercasing keeps byte offsets, so this slice is safe.
            return t[..t.len() - suffix.len()].trim().to_string();
        }
    }
    t.to_string()
}

/// The company name Kev reads and the news filter matches on: the SEC
/// registrant name when there is one, otherwise the CoinGecko name without
/// its "xStock" suffix.
pub fn company_name(r: &XStockRecord) -> String {
    let raw = r
        .sec_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| strip_xstock(&r.name));
    normalize_company_name(Some(&raw), &r.ticker)
}

/// Daily traded value of a stock below this share of its market cap is
/// treated as a bad reading (wrong symbol or units), not a real illiquid
/// stock: even very quiet large caps turn over far more than 0.001% a day.
const MIN_PLAUSIBLE_TURNOVER: f64 = 1e-5;

/// The real stock's average daily traded value in USD: average shares (10-day,
/// else 3-month) x `price`. `None` when a figure is missing or implausible.
pub fn avg_dollar_volume(r: &XStockRecord, price: Option<f64>) -> Option<f64> {
    let shares = r.avg_volume_10d_shares.or(r.avg_volume_3m_shares)?;
    let value = shares * price.filter(|p| *p > 0.0)?;
    match r.company_market_cap_usd {
        Some(mcap) if value < mcap * MIN_PLAUSIBLE_TURNOVER => None,
        _ => Some(value),
    }
}

/// Canonicalizes a headline so wire variants differing only by `"Update:"`,
/// single vs. double quotes, or punctuation deduplicate cleanly.
fn headline_dedup_key(headline: &str) -> String {
    let trimmed = headline.trim();
    let without_prefix = trimmed
        .strip_prefix("Update:")
        .or_else(|| trimmed.strip_prefix("UPDATE:"))
        .unwrap_or(trimmed)
        .trim();

    without_prefix
        .chars()
        .filter_map(|c| {
            if c.is_alphanumeric() {
                Some(c.to_ascii_lowercase())
            } else if c.is_whitespace() {
                Some(' ')
            } else {
                None
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

impl StockBrief {
    /// The filter step: copies only the fields Kev should see.
    ///
    /// `news` is the article list from `sentiment::analyze`, which has already
    /// dropped off-topic articles and is sorted newest first. `quote` is the
    /// real stock's quote, when Finnhub returned one.
    pub fn from_record(
        r: &XStockRecord,
        quote: Option<&StockQuote>,
        sentiment: Sentiment,
        news: &[ScoredNews],
        cfg: &BriefConfig,
    ) -> Self {
        let stock_price = quote.and_then(|q| q.price_usd);
        let prev_close = quote.and_then(|q| q.prev_close_usd);
        let day_change_pct = match (stock_price, prev_close) {
            (Some(p), Some(pc)) if pc > 0.0 => Some((p / pc - 1.0) * 100.0),
            _ => None,
        };
        let volume_ratio = match (r.avg_volume_10d_shares, r.avg_volume_3m_shares) {
            (Some(a), Some(b)) if b > 0.0 => Some(a / b),
            _ => None,
        };
        let token_price = r.jup_price_usd.or(r.cg_price_usd);
        let gap_vs_stock_pct = match (token_price, stock_price) {
            (Some(t), Some(p)) if t > 0.0 && p > 0.0 => Some((t / p - 1.0) * 100.0),
            _ => None,
        };

        let token = cfg.include_token.then(|| TokenBrief {
            price_usd: r.jup_price_usd,
            market_cap_usd: r.jup_market_cap_usd,
            liquidity_usd: r.jup_liquidity_usd,
            volume_24h_usd: r.jup_volume_24h_usd,
            traders_24h: r.jup_traders_24h,
            holders: r.jup_holder_count,
            organic_score: r.jup_organic_score,
            is_verified: r.jup_is_verified,
        });

        let mut seen = HashSet::new();
        let headlines: Vec<HeadlineBrief> = if cfg.include_headlines {
            news.iter()
                .filter_map(|n| {
                    let raw = n.headline.as_deref()?;
                    let key = headline_dedup_key(raw);
                    if key.is_empty() || !seen.insert(key) {
                        return None;
                    }
                    Some(HeadlineBrief {
                        headline: cut(raw, cfg.headline_chars),
                        sentiment: n.sentiment,
                    })
                })
                .take(cfg.max_headlines)
                .collect()
        } else {
            Vec::new()
        };

        Self {
            coingecko_id: r.coingecko_id.clone(),
            ticker: r.ticker.clone(),
            onchain_ticker: r.onchain_ticker.clone(),
            onchain_address: r.onchain_address.clone(),
            company_name: company_name(r),
            exchange: r.sec_exchange.clone(),
            industry: r.company_industry.clone(),
            is_fund: r.sec_kind == "fund",
            company_market_cap_usd: r.company_market_cap_usd,
            stock_price_usd: stock_price,
            prev_close_usd: prev_close,
            day_change_pct,
            // Price it at the real stock when known, else the token.
            avg_dollar_volume_usd: avg_dollar_volume(r, stock_price.or(r.cg_price_usd)),
            volume_ratio_10d_vs_3m: volume_ratio,
            gap_vs_stock_pct,
            price_usd: r.cg_price_usd,
            change_24h_pct: r.cg_change_24h_pct,
            market_cap_usd: r.cg_market_cap_usd,
            volume_24h_usd: r.cg_volume_24h_usd,
            token,
            sentiment,
            headlines,
        }
    }

    /// The "state" document Kev reads before it is asked anything.
    pub fn render(&self) -> String {
        let mut s = String::new();

        let mut head = format!("Stock: {} ({})", self.company_name, self.ticker);
        if self.is_fund {
            head.push_str(", an exchange-traded fund");
        }
        if let Some(e) = &self.exchange {
            let _ = write!(head, ", exchange: {e}");
        }
        if let Some(i) = &self.industry {
            let _ = write!(head, ", sector: {i}");
        }
        let _ = writeln!(s, "{head}.");

        // The real stock first: this is what the token tracks.
        if self.company_market_cap_usd.is_some() {
            let _ = writeln!(
                s,
                "Company market cap {}.",
                usd(self.company_market_cap_usd)
            );
        }
        if self.stock_price_usd.is_some() {
            let _ = writeln!(
                s,
                "Stock price {}, previous close {} ({} vs previous close).",
                usd(self.stock_price_usd),
                usd(self.prev_close_usd),
                pct(self.day_change_pct)
            );
        }
        if self.avg_dollar_volume_usd.is_some() {
            let _ = write!(
                s,
                "Average daily trading volume {}",
                usd(self.avg_dollar_volume_usd)
            );
            match self.volume_ratio_10d_vs_3m {
                Some(r) => {
                    let _ = writeln!(s, "; recent volume is {r:.2}x the 3-month average.");
                }
                None => {
                    let _ = writeln!(s, ".");
                }
            }
        }

        // Then the token.
        let mut token_line = format!(
            "Token {}: price {} ({} over 24 hours",
            self.onchain_ticker,
            usd(self.price_usd),
            pct(self.change_24h_pct)
        );
        if let Some(g) = self.gap_vs_stock_pct {
            let _ = write!(token_line, ", {g:+.2}% versus the stock");
        }
        let _ = writeln!(
            s,
            "{token_line}), token market cap {}, 24h trading volume {} across tracked exchanges.",
            usd(self.market_cap_usd),
            usd(self.volume_24h_usd)
        );

        if let Some(t) = &self.token {
            let mut line = format!(
                "On Solana DEXs: liquidity {}, 24h volume {} from {} traders, {} holders",
                usd(t.liquidity_usd),
                usd(t.volume_24h_usd),
                count(t.traders_24h),
                count(t.holders),
            );
            if let Some(o) = t.organic_score {
                let _ = write!(line, ", organic score {o:.0}");
            }
            if t.is_verified == Some(true) {
                line.push_str(", verified token");
            }
            let _ = writeln!(s, "{line}.");
        }

        let se = &self.sentiment;
        if se.articles_relevant == 0 {
            let _ = writeln!(s, "News sentiment: no recent news about this company.");
        } else {
            let _ = writeln!(
                s,
                "News sentiment: {} (score {:+.3} on a scale from -1 to +1) from {} scored articles: {} positive, {} negative, {} neutral.",
                se.label.as_str(),
                se.score,
                se.articles_scored,
                se.positive,
                se.negative,
                se.neutral
            );
        }

        if !self.headlines.is_empty() {
            let _ = writeln!(s, "Recent headlines:");
            for h in &self.headlines {
                let _ = writeln!(s, "- [{:+.2}] {}", h.sentiment, h.headline);
            }
        }
        s.trim_end().to_string()
    }
}

// ---------------------------------------------------------------------------
// the questions Kev answers about every stock
// ---------------------------------------------------------------------------

/// Question 0 is the decision; options are ordered [buy, sell].
pub fn trade_questions() -> Vec<(&'static str, Question)> {
    vec![
        (
            "decision",
            Question::choice(
                "Based on the price, trading volume and news sentiment above, should a trader buy or sell this stock now?",
                &[
                    (
                        "buy",
                        Some("Sentiment is positive, volume is healthy and momentum is good"),
                    ),
                    (
                        "sell",
                        Some(
                            "Sentiment is negative, momentum is weak or the risks outweigh the upside",
                        ),
                    ),
                ],
            ),
        ),
        (
            "news_tone",
            Question::score(
                "Based on the aggregate news sentiment score and positive vs. negative article counts above, how bearish or bullish is the news coverage?",
                &[
                    "strongly bearish (many negative articles, score below -0.25)",
                    "moderately bearish (more negative than positive articles)",
                    "balanced (roughly equal positive and negative articles)",
                    "moderately bullish (more positive than negative articles)",
                    "strongly bullish (many positive articles, score above +0.25)",
                ],
            ),
        ),
        (
            "momentum",
            Question::score(
                "How strong is the recent price momentum of this stock and its token?",
                &["very weak", "weak", "flat", "strong", "very strong"],
            ),
        ),
        (
            "token_liquidity",
            Question::noul(
                "Is the Solana token's on-chain liquidity and 24h volume sufficient to enter or exit a position without heavy slippage?",
                Some("Deep on-chain liquidity and active 24h token volume"),
                Some("Thin on-chain liquidity or low 24h token volume"),
            ),
        ),
        (
            "risk_event",
            Question::noul(
                "Is the company facing a serious scandal, investigation or other major risk right now?",
                None,
                None,
            ),
        ),
    ]
}

// ---------------------------------------------------------------------------
// typed output
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptionProb {
    pub label: String,
    pub probability: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionProbs {
    pub id: String,
    /// "choice", "score" or "yes_no".
    pub kind: String,
    pub question: String,
    pub options: Vec<OptionProb>,
    pub best: String,
    pub confidence: f64,
    /// yes_no questions only.
    pub p_yes: Option<f64>,
    /// score questions only: 0-based expected level.
    pub expected_level: Option<f64>,
}

fn kind_str(k: QuestionKind) -> &'static str {
    match k {
        QuestionKind::Choice => "choice",
        QuestionKind::Score => "score",
        QuestionKind::Noul => "yes_no",
    }
}

impl QuestionProbs {
    fn from_answer(id: &str, q: &Question, a: &Answer) -> Self {
        Self {
            id: id.to_string(),
            kind: kind_str(a.kind).to_string(),
            question: q.instructions.clone(),
            options: a
                .probs
                .iter()
                .enumerate()
                .map(|(i, p)| OptionProb {
                    label: q.label(i),
                    probability: round4(*p),
                })
                .collect(),
            best: q.label(a.best),
            confidence: round4(a.confidence),
            p_yes: a.p_yes.map(round4),
            expected_level: a.expected_level.map(round3),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeSignal {
    pub coingecko_id: String,
    pub ticker: String,
    pub onchain_ticker: String,
    pub onchain_address: String,
    pub company_name: String,
    /// buy / sell / neutral, from p_buy and `buy_threshold +/- neutral_margin`.
    pub action: TradeAction,
    pub p_buy: f64,
    pub p_sell: f64,
    pub buy_threshold: f64,
    pub neutral_margin: f64,
    /// Temperature used for all probabilities.
    pub temperature: f64,
    /// The lexicon news score Kev was shown, -1.0 ..= 1.0.
    pub sentiment_score: f64,
    pub sentiment_label: SentimentLabel,
    pub articles_scored: usize,
    /// Every question Kev answered, with all option probabilities.
    pub probabilities: Vec<QuestionProbs>,
    pub state_tokens: usize,
    pub elapsed_ms: u64,
    /// The exact text Kev read (only when `SignalConfig::include_state`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalsOutput {
    pub generated_at_unix: i64,
    pub model: String,
    pub buy_threshold: f64,
    /// In the order the briefs were given (largest market cap first).
    pub signals: Vec<TradeSignal>,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// classification
// ---------------------------------------------------------------------------

/// Runs the whole question set for one brief. The state text is run through
/// the model once and reused for every question. Blocking and CPU bound.
pub fn classify(kev: &Kev, brief: &StockBrief, cfg: &SignalConfig) -> MatrixResult<TradeSignal> {
    let t0 = Instant::now();
    let state = brief.render();
    let prep = kev.prepare(&state)?;

    let mut qs = trade_questions();
    if cfg.decision_only {
        qs.truncate(1);
    }
    let answers: Vec<Answer> = qs
        .iter()
        .map(|(_, q)| kev.decide_prepared(&prep, q))
        .collect::<MatrixResult<Vec<Answer>>>()?;

    // Question 0 is the decision, options ordered [buy, sell].
    let decision = &answers[0];
    let p_buy = decision.probs[0];
    let p_sell = decision.probs[1];
    let action = TradeAction::from_p_buy(p_buy, cfg);

    let probabilities: Vec<QuestionProbs> = qs
        .iter()
        .zip(&answers)
        .map(|((id, q), a)| QuestionProbs::from_answer(id, q, a))
        .collect();

    Ok(TradeSignal {
        coingecko_id: brief.coingecko_id.clone(),
        ticker: brief.ticker.clone(),
        onchain_ticker: brief.onchain_ticker.clone(),
        onchain_address: brief.onchain_address.clone(),
        company_name: brief.company_name.clone(),
        action,
        p_buy: round4(p_buy),
        p_sell: round4(p_sell),
        buy_threshold: cfg.buy_threshold,
        neutral_margin: cfg.neutral_margin,
        temperature: decision.temperature,
        sentiment_score: brief.sentiment.score,
        sentiment_label: brief.sentiment.label,
        articles_scored: brief.sentiment.articles_scored,
        probabilities,
        state_tokens: prep.tokens(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        state: cfg.include_state.then_some(state),
    })
}

/// Classifies every brief. A failure on one stock becomes a warning; the
/// others are still returned. Blocking and CPU bound.
pub fn classify_all(kev: &Kev, briefs: &[StockBrief], cfg: &SignalConfig) -> SignalsOutput {
    let mut signals: Vec<TradeSignal> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    for brief in briefs {
        match classify(kev, brief, cfg) {
            Ok(sig) => {
                tracing::info!(
                    "signal {:<6} {:<7} p_buy={:.3} p_sell={:.3} (T={:.2}, {} tokens, {} ms)",
                    sig.ticker,
                    sig.action.as_str().to_ascii_uppercase(),
                    sig.p_buy,
                    sig.p_sell,
                    sig.temperature,
                    sig.state_tokens,
                    sig.elapsed_ms
                );
                signals.push(sig);
            }
            Err(e) => {
                let msg = format!("Kev failed on {}: {e:?}", brief.ticker);
                tracing::warn!("signal: {msg}");
                warnings.push(msg);
            }
        }
    }

    SignalsOutput {
        generated_at_unix: Timestamp::now().as_second(),
        model: kev.describe().to_string(),
        buy_threshold: cfg.buy_threshold,
        signals,
        warnings,
    }
}
