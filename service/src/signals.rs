//! Steps 6 to 8 of the pipeline, run by a background tokio task every
//! `interval_secs` (and on demand by `POST /signals/run`):
//!
//! 6. the top `top_n` stocks by company market cap (from the `xstocks`
//!    table), skipping any below the TradFi volume floor -> Finnhub company
//!    news and the real stock quote for each, fetched concurrently
//! 7. record + scored news -> `StockBrief` -> Kev -> buy / sell / neutral
//! 8. the results -> the `xstock_signals` table
//!
//! The ranking is by company market cap (`company_profiles`, filled from
//! Finnhub by `profiles.rs`), not by the token's market cap.
//!
//! The whole run is held to `budget_secs`. Kev runs on a blocking thread, one
//! stock at a time, and each stock is saved as soon as it is classified. A
//! stock is skipped when the time left is shorter than the slowest stock so
//! far; one that is already running cannot be cut short.

use std::{
    fmt,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use camino::Utf8PathBuf;
use jiff::Timestamp;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::{
    sync::Mutex,
    task::JoinSet,
    time::{self, MissedTickBehavior, timeout},
};
use tracing::{error, info, warn};
use turso::Database;

use crate::{
    config::KevConfig,
    db,
    gecko::XStockRecord,
    kev::{
        self, FinnhubClient, HeadlineBrief, Kev, ModelOptions, NewsItem, QuestionProbs,
        SentimentLabel, SignalConfig, StockBrief, StockQuote, TradeAction, TradeSignal,
    },
};

/// Most relevant articles kept per stock; the brief shows up to 6 headlines.
const MAX_ARTICLES: usize = 10;
/// How many ranked stocks to look at to fill `top_n` after the TradFi volume
/// filter, as a multiple of `top_n`.
const CANDIDATE_FACTOR: usize = 3;
/// Cap on one Finnhub call, so a slow response cannot eat the whole budget.
const NEWS_TIMEOUT: Duration = Duration::from_secs(15);
/// Time kept back at the end of a run for writing to the database.
const DB_RESERVE: Duration = Duration::from_secs(5);
/// Attempts to write a run, in case the poller holds the write lock.
const DB_ATTEMPTS: u32 = 5;
/// How often the background task checks for the poller's first xStocks.
const STARTUP_POLL: Duration = Duration::from_secs(5);
/// Longest the first run waits for every company market cap to be fetched;
/// after that it ranks what it has (stocks without a figure go last).
const PROFILE_WAIT: Duration = Duration::from_secs(3 * 60);

// ---------------------------------------------------------------------------
// stored and returned types
// ---------------------------------------------------------------------------

/// One row of the `xstock_signals` table (one per stock, its latest call),
/// and what the API returns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredSignal {
    /// Unix milliseconds when the run that made this call started.
    pub run_id: i64,
    /// Position in the latest run: 1 = largest company market cap.
    pub rank: i64,
    pub coingecko_id: String,
    pub ticker: String,
    pub onchain_ticker: String,
    pub onchain_address: String,
    pub company_name: String,

    pub action: TradeAction,
    pub p_buy: f64,
    pub p_sell: f64,
    pub buy_threshold: f64,
    pub neutral_margin: f64,
    pub temperature: f64,

    /// The lexicon news score Kev was shown, -1.0 ..= 1.0.
    pub sentiment_score: f64,
    pub sentiment_label: SentimentLabel,
    pub articles_scored: i64,

    /// The market data Kev was shown. `market_cap_usd` is the token's
    /// (CoinGecko); `company_market_cap_usd` is the company's (Finnhub) and
    /// is what `rank` follows.
    pub price_usd: Option<f64>,
    pub change_24h_pct: Option<f64>,
    pub market_cap_usd: Option<f64>,
    pub company_market_cap_usd: Option<f64>,
    /// The real stock (Finnhub quote), the token's gap to it in percent, and
    /// the stock's average daily traded value in USD.
    pub stock_price_usd: Option<f64>,
    pub gap_vs_stock_pct: Option<f64>,
    pub avg_dollar_volume_usd: Option<f64>,

    pub headlines: Vec<HeadlineBrief>,
    /// Every question Kev answered, with all option probabilities.
    pub probabilities: Vec<QuestionProbs>,
    /// The exact text Kev read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,

    /// The GGUF file name.
    pub model: String,
    /// Kev time for this stock.
    pub elapsed_ms: i64,
    /// Unix seconds.
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub run_id: i64,
    pub created_at: i64,
    pub model: String,
    pub elapsed_ms: u64,
    /// Stocks read from the `xstocks` table for this run.
    pub stocks_considered: usize,
    /// Largest market cap first.
    pub signals: Vec<StoredSignal>,
    pub warnings: Vec<String>,
}

#[derive(Debug)]
pub enum SignalError {
    /// Kev is still being read from disk.
    Loading,
    /// Kev failed to load; the message says why.
    Unavailable(String),
    AlreadyRunning,
    /// The poller has not stored any xStocks yet.
    NoStocks,
    Database(String),
    Internal(String),
}

impl fmt::Display for SignalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loading => write!(f, "Kev is still loading, try again shortly"),
            Self::Unavailable(e) => write!(f, "Kev is unavailable: {e}"),
            Self::AlreadyRunning => write!(f, "a signal run is already in progress"),
            Self::NoStocks => write!(f, "no xStocks stored yet; the poller has not finished its first run"),
            Self::Database(e) => write!(f, "database error: {e}"),
            Self::Internal(e) => write!(f, "internal error: {e}"),
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

impl IntoResponse for SignalError {
    fn into_response(self) -> Response {
        let status = match &self {
            Self::Loading | Self::Unavailable(_) | Self::NoStocks => StatusCode::SERVICE_UNAVAILABLE,
            Self::AlreadyRunning => StatusCode::CONFLICT,
            Self::Database(_) | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        let error = self.to_string();
        (status, Json(ErrorBody { error })).into_response()
    }
}

// ---------------------------------------------------------------------------
// service: owns the loaded model, one run at a time
// ---------------------------------------------------------------------------

/// Shared handle kept in `AppState`. Cloning is cheap.
#[derive(Clone, Default)]
pub struct SignalService {
    inner: Arc<Inner>,
}

#[derive(Default)]
struct Inner {
    engine: OnceLock<SignalEngine>,
    load_error: OnceLock<String>,
    running: Arc<Mutex<()>>,
}

impl SignalService {
    /// Returns at once. A background task loads Kev, waits for the poller's
    /// first xStocks, then runs steps 6 to 8 every `interval_secs`. Until Kev
    /// has loaded, `run` answers `SignalError::Loading`.
    pub fn start(
        cfg: KevConfig,
        model_path: Utf8PathBuf,
        http: Client,
        finnhub_api_key: String,
        db: Database,
    ) -> Self {
        let service = Self::default();
        let this = service.clone();

        tokio::spawn(async move {
            let opts = ModelOptions {
                norm_plus_one: cfg.norm_plus_one,
                ssm_a_is_log: cfg.ssm_a_is_log,
            };
            info!("Loading Kev from {model_path}");
            let t0 = Instant::now();

            let mut model = match Kev::load(model_path.clone(), opts).await {
                Ok(k) => k,
                Err(e) => {
                    let msg = format!("could not load {model_path}: {e:?}");
                    error!("{msg}; signals are off");
                    let _ = this.inner.load_error.set(msg);
                    return;
                }
            };
            model.temperature = cfg.temperature;
            info!("Kev loaded in {:.1?}: {}", t0.elapsed(), model.describe());

            let signal_cfg = SignalConfig {
                buy_threshold: cfg.buy_threshold,
                neutral_margin: cfg.neutral_margin,
                decision_only: !cfg.extra_questions,
                ..SignalConfig::default()
            };
            let engine = SignalEngine {
                kev: Arc::new(model),
                finnhub: FinnhubClient::new(http, finnhub_api_key),
                model_name: model_path
                    .file_name()
                    .unwrap_or(model_path.as_str())
                    .to_string(),
                signal_cfg,
                cfg,
            };
            let interval_secs = engine.cfg.interval_secs;
            let budget_secs = engine.cfg.budget_secs;
            let _ = this.inner.engine.set(engine);

            if interval_secs == 0 {
                info!("Signal background task is off (interval_secs = 0); use POST /signals/run");
                return;
            }
            if interval_secs < budget_secs {
                warn!(
                    "interval_secs ({interval_secs}) is shorter than budget_secs ({budget_secs}); \
                     a slow run delays the next one"
                );
            }
            this.run_forever(db, Duration::from_secs(interval_secs)).await;
        });

        service
    }

    /// "loading", "ready" or "failed: ...".
    pub fn status(&self) -> String {
        if self.inner.engine.get().is_some() {
            "ready".to_string()
        } else if let Some(e) = self.inner.load_error.get() {
            format!("failed: {e}")
        } else {
            "loading".to_string()
        }
    }

    /// Runs steps 6 to 8 once. The run is a task of its own, so it still
    /// finishes and saves if the HTTP client that asked for it disconnects.
    pub async fn run(&self, db: &Database) -> Result<RunReport, SignalError> {
        let engine = match self.inner.engine.get() {
            Some(e) => e.clone(),
            None => {
                return Err(match self.inner.load_error.get() {
                    Some(e) => SignalError::Unavailable(e.clone()),
                    None => SignalError::Loading,
                });
            }
        };
        let guard = self
            .inner
            .running
            .clone()
            .try_lock_owned()
            .map_err(|_| SignalError::AlreadyRunning)?;

        let db = db.clone();
        tokio::spawn(async move {
            let _guard = guard;
            engine.run(db).await
        })
        .await
        .map_err(|e| SignalError::Internal(format!("signal run task failed: {e}")))?
    }

    /// The background task: waits for the poller's first xStocks and their
    /// company market caps, runs at once, then every `every`. Runs forever.
    async fn run_forever(&self, db: Database, every: Duration) {
        let mut waiting_logged = false;
        loop {
            match db::get_ordered_stocks(&db, 1).await {
                Ok(s) if !s.is_empty() => break,
                Ok(_) => {
                    if !waiting_logged {
                        info!("Signal task: waiting for the poller's first stored xStocks");
                        waiting_logged = true;
                    }
                }
                Err(e) => warn!("Signal task: could not read xstocks: {e}"),
            }
            time::sleep(STARTUP_POLL).await;
        }

        // Without the company market caps the top stocks would be picked by
        // token market cap, which is the wrong ranking.
        let t0 = Instant::now();
        let mut last_logged = -1;
        loop {
            match db::count_missing_profiles(&db).await {
                Ok(0) => break,
                Ok(n) => {
                    if n != last_logged {
                        info!("Signal task: waiting for company market caps, {n} stocks left");
                        last_logged = n;
                    }
                }
                Err(e) => warn!("Signal task: could not read company_profiles: {e}"),
            }
            if t0.elapsed() >= PROFILE_WAIT {
                warn!(
                    "Signal task: some company market caps are still missing after {PROFILE_WAIT:?}; \
                     running anyway, those stocks rank last"
                );
                break;
            }
            time::sleep(STARTUP_POLL).await;
        }

        info!("Signal task: running now, then every {}s", every.as_secs());
        let mut ticker = time::interval(every);
        // A run longer than the interval pushes the next one back instead of
        // starting a burst of catch-up runs.
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

        loop {
            // The first tick completes immediately.
            ticker.tick().await;
            match self.run(&db).await {
                Ok(r) => info!(
                    "Signal task: stored {} signals in {} ms ({} warnings)",
                    r.signals.len(),
                    r.elapsed_ms,
                    r.warnings.len()
                ),
                Err(SignalError::AlreadyRunning) => {
                    info!("Signal task: a manual run is in progress, skipping this round")
                }
                Err(e) => warn!("Signal task: run failed, retrying next round: {e}"),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// engine: one run
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct SignalEngine {
    kev: Arc<Kev>,
    finnhub: FinnhubClient,
    model_name: String,
    signal_cfg: SignalConfig,
    cfg: KevConfig,
}

impl SignalEngine {
    async fn run(&self, db: Database) -> Result<RunReport, SignalError> {
        let started = Instant::now();
        let deadline = started + Duration::from_secs(self.cfg.budget_secs);
        let now = Timestamp::now();
        let run_id = now.as_millisecond();
        let created_at = now.as_second();
        let mut warnings: Vec<String> = Vec::new();

        // --- the input: largest company market cap first, minus stocks
        // below the TradFi volume floor ---
        let top_n = self.cfg.top_n.max(1);
        let candidates = db::get_ordered_stocks(&db, top_n * CANDIDATE_FACTOR)
            .await
            .map_err(|e| SignalError::Database(e.to_string()))?;
        if candidates.is_empty() {
            return Err(SignalError::NoStocks);
        }
        let min_volume = self.cfg.min_stock_dollar_volume_usd;
        let mut stocks: Vec<XStockRecord> = Vec::with_capacity(top_n);
        for r in candidates {
            if stocks.len() == top_n {
                break;
            }
            // Priced at the token, which tracks the stock; no quote yet.
            match kev::avg_dollar_volume(&r, r.cg_price_usd) {
                Some(v) if min_volume > 0.0 && v < min_volume => warnings.push(format!(
                    "{} skipped: average daily trading volume ${:.1}M is below ${:.1}M",
                    r.ticker,
                    v / 1e6,
                    min_volume / 1e6
                )),
                _ => stocks.push(r),
            }
        }
        info!(
            "Signal run {run_id}: {} stocks, budget {}s",
            stocks.len(),
            self.cfg.budget_secs
        );

        // --- Step 6: company news and stock quotes, every stock at once ---
        let fetched = self.fetch_finnhub(&stocks, &mut warnings).await;

        let briefs: Vec<StockBrief> = stocks
            .iter()
            .zip(fetched)
            .map(|(r, (items, quote))| {
                let name = kev::company_name(r);
                let (sentiment, scored) = kev::analyze(&r.ticker, Some(&name), items, MAX_ARTICLES);
                StockBrief::from_record(r, quote.as_ref(), sentiment, &scored, &self.signal_cfg.brief)
            })
            .collect();

        // --- Steps 7 and 8: Kev, one stock at a time on a blocking thread,
        // each result saved as soon as it is ready ---
        let mut signals: Vec<StoredSignal> = Vec::new();
        let mut slowest = Duration::ZERO;

        for (i, brief) in briefs.into_iter().enumerate() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining <= DB_RESERVE + slowest {
                warnings.push(format!(
                    "time budget reached: skipped {} and every stock after it",
                    brief.ticker
                ));
                break;
            }

            let model = self.kev.clone();
            let cfg = self.signal_cfg.clone();
            let ticker = brief.ticker.clone();
            let t0 = Instant::now();

            let joined = tokio::task::spawn_blocking(move || {
                let result = kev::classify(&model, &brief, &cfg);
                (brief, result)
            })
            .await;
            slowest = slowest.max(t0.elapsed());

            match joined {
                Ok((brief, Ok(sig))) => {
                    info!(
                        "signal {:<6} {:<7} p_buy={:.3} p_sell={:.3} ({} tokens, {} ms)",
                        sig.ticker,
                        sig.action.as_str().to_ascii_uppercase(),
                        sig.p_buy,
                        sig.p_sell,
                        sig.state_tokens,
                        sig.elapsed_ms
                    );
                    let stored = self.to_stored(run_id, created_at, i + 1, &stocks[i], &brief, sig);

                    // --- Step 8: store this stock now, so rows appear as the
                    // run goes and a cut-short run keeps what it finished ---
                    // A failed write keeps the result in the response, with a warning.
                    if let Err(e) = insert_with_retry(&db, std::slice::from_ref(&stored)).await {
                        error!("Failed to store the {ticker} signal of run {run_id}: {e}");
                        warnings.push(format!("{ticker} was not saved to the database: {e}"));
                    }
                    signals.push(stored);
                }
                Ok((_, Err(e))) => warnings.push(format!("Kev failed on {ticker}: {e:?}")),
                Err(e) => warnings.push(format!("Kev task for {ticker} failed: {e}")),
            }
        }

        // Keep exactly this run's top N in the table: drop stocks that left
        // it, re-rank the rest. A stock the run had no time for keeps its
        // previous call.
        let selected: Vec<(String, i64)> = stocks
            .iter()
            .enumerate()
            .map(|(i, r)| (r.coingecko_id.clone(), i as i64 + 1))
            .collect();
        if let Err(e) = db::finish_signal_run(&db, &selected).await {
            error!("Failed to tidy xstock_signals after run {run_id}: {e}");
            warnings.push(format!("old rows were not removed from the database: {e}"));
        }

        for w in &warnings {
            warn!("Signal run {run_id}: {w}");
        }

        Ok(RunReport {
            run_id,
            created_at,
            model: self.model_name.clone(),
            elapsed_ms: started.elapsed().as_millis() as u64,
            stocks_considered: stocks.len(),
            signals,
            warnings,
        })
    }

    /// News and the stock quote for every stock, in the same order as
    /// `stocks`: two Finnhub calls per stock, all at once. A failed or slow
    /// call leaves that stock without news or a quote and adds a warning.
    async fn fetch_finnhub(
        &self,
        stocks: &[XStockRecord],
        warnings: &mut Vec<String>,
    ) -> Vec<(Vec<NewsItem>, Option<StockQuote>)> {
        let (from, to) = kev::news_window(self.cfg.news_days);
        let mut set = JoinSet::new();

        for (i, r) in stocks.iter().enumerate() {
            let finnhub = self.finnhub.clone();
            let ticker = r.ticker.clone();
            set.spawn(async move {
                let (news, quote) = tokio::join!(
                    timeout(NEWS_TIMEOUT, finnhub.fetch(&ticker, from, to)),
                    timeout(NEWS_TIMEOUT, finnhub.quote(&ticker)),
                );
                (i, ticker, news, quote)
            });
        }

        let mut out: Vec<(Vec<NewsItem>, Option<StockQuote>)> = vec![(Vec::new(), None); stocks.len()];
        while let Some(joined) = set.join_next().await {
            let (i, ticker, news, quote) = match joined {
                Ok(v) => v,
                Err(e) => {
                    warnings.push(format!("a Finnhub task failed: {e}"));
                    continue;
                }
            };
            match news {
                Ok(Ok(items)) => out[i].0 = items,
                Ok(Err(e)) => warnings.push(format!(
                    "news for {ticker} failed, classified without news: {e}"
                )),
                Err(_) => warnings.push(format!(
                    "news for {ticker} timed out after {NEWS_TIMEOUT:?}, classified without news"
                )),
            }
            match quote {
                Ok(Ok(q)) => out[i].1 = Some(q),
                Ok(Err(e)) => warnings.push(format!(
                    "stock quote for {ticker} failed, classified without it: {e}"
                )),
                Err(_) => warnings.push(format!(
                    "stock quote for {ticker} timed out after {NEWS_TIMEOUT:?}"
                )),
            }
        }
        out
    }

    fn to_stored(
        &self,
        run_id: i64,
        created_at: i64,
        rank: usize,
        record: &XStockRecord,
        brief: &StockBrief,
        sig: TradeSignal,
    ) -> StoredSignal {
        StoredSignal {
            run_id,
            rank: rank as i64,
            coingecko_id: sig.coingecko_id,
            ticker: sig.ticker,
            onchain_ticker: sig.onchain_ticker,
            onchain_address: sig.onchain_address,
            company_name: sig.company_name,
            action: sig.action,
            p_buy: sig.p_buy,
            p_sell: sig.p_sell,
            buy_threshold: sig.buy_threshold,
            neutral_margin: sig.neutral_margin,
            temperature: sig.temperature,
            sentiment_score: sig.sentiment_score,
            sentiment_label: sig.sentiment_label,
            articles_scored: sig.articles_scored as i64,
            price_usd: record.cg_price_usd,
            change_24h_pct: record.cg_change_24h_pct,
            market_cap_usd: record.cg_market_cap_usd,
            company_market_cap_usd: record.company_market_cap_usd,
            stock_price_usd: brief.stock_price_usd,
            gap_vs_stock_pct: brief.gap_vs_stock_pct,
            avg_dollar_volume_usd: brief.avg_dollar_volume_usd,
            headlines: brief.headlines.clone(),
            probabilities: sig.probabilities,
            state: sig.state,
            model: self.model_name.clone(),
            elapsed_ms: sig.elapsed_ms as i64,
            created_at,
        }
    }
}

/// The poller writes the `xstocks` table every minute inside a transaction,
/// and the profile refresher writes too, so a write here can meet a busy
/// database; try a few times before giving up.
async fn insert_with_retry(db: &Database, signals: &[StoredSignal]) -> Result<(), turso::Error> {
    let mut attempt = 1;
    loop {
        match db::insert_signals(db, signals).await {
            Ok(()) => return Ok(()),
            Err(e) if attempt < DB_ATTEMPTS => {
                warn!("Saving signals failed (attempt {attempt}/{DB_ATTEMPTS}), retrying: {e}");
                tokio::time::sleep(Duration::from_millis(250 * u64::from(attempt))).await;
                attempt += 1;
            }
            Err(e) => return Err(e),
        }
    }
}
