//! Steps 6 to 8 of the pipeline:
//!
//! 6. the top `top_n` stocks by market cap (from the `xstocks` table) ->
//!    Finnhub company news for each, fetched concurrently
//! 7. record + scored news -> `StockBrief` -> Kev -> buy / sell / neutral
//! 8. the results -> the `xstock_signals` table
//!
//! The whole run is held to `budget_secs`. Kev runs on a blocking thread, one
//! stock at a time, and a stock is skipped when the time left is shorter than
//! the slowest stock so far. One stock that is already running cannot be cut
//! short.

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
use tokio::{sync::Mutex, task::JoinSet, time::timeout};
use tracing::{error, info, warn};
use turso::Database;

use crate::{
    config::KevConfig,
    db,
    gecko::XStockRecord,
    kev::{
        self, FinnhubNews, HeadlineBrief, Kev, ModelOptions, NewsItem, QuestionProbs,
        SentimentLabel, SignalConfig, StockBrief, TradeAction, TradeSignal,
    },
};

/// Most relevant articles kept per stock; the brief shows up to 6 headlines.
const MAX_ARTICLES: usize = 10;
/// Cap on one Finnhub call, so a slow response cannot eat the whole budget.
const NEWS_TIMEOUT: Duration = Duration::from_secs(15);
/// Time kept back at the end of a run for writing to the database.
const DB_RESERVE: Duration = Duration::from_secs(5);
/// Attempts to write a run, in case the poller holds the write lock.
const DB_ATTEMPTS: u32 = 5;
/// How long `run_on_startup` waits for the poller's first stored xStocks.
const STARTUP_WAIT: Duration = Duration::from_secs(10 * 60);
const STARTUP_POLL: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// stored and returned types
// ---------------------------------------------------------------------------

/// One row of the `xstock_signals` table, and what the API returns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredSignal {
    /// Unix milliseconds when the run started; shared by every row of a run.
    pub run_id: i64,
    /// Position in this run: 1 = largest market cap.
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

    /// The market data Kev was shown (CoinGecko, token figures).
    pub price_usd: Option<f64>,
    pub change_24h_pct: Option<f64>,
    pub market_cap_usd: Option<f64>,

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
    /// Returns at once; Kev loads in the background. Until it has loaded,
    /// `run` answers `SignalError::Loading`.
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
                ..SignalConfig::default()
            };
            let engine = SignalEngine {
                kev: Arc::new(model),
                news: FinnhubNews::new(http, finnhub_api_key),
                model_name: model_path
                    .file_name()
                    .unwrap_or(model_path.as_str())
                    .to_string(),
                signal_cfg,
                cfg,
            };
            let run_on_startup = engine.cfg.run_on_startup;
            let _ = this.inner.engine.set(engine);

            if run_on_startup {
                this.run_when_stocks_ready(db).await;
            }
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

    async fn run_when_stocks_ready(&self, db: Database) {
        let t0 = Instant::now();
        loop {
            match db::get_ordered_stocks(&db, 1).await {
                Ok(s) if !s.is_empty() => break,
                Ok(_) => {}
                Err(e) => warn!("Startup signal run: could not read xstocks: {e}"),
            }
            if t0.elapsed() >= STARTUP_WAIT {
                warn!("Startup signal run skipped: no xStocks stored after {STARTUP_WAIT:?}");
                return;
            }
            tokio::time::sleep(STARTUP_POLL).await;
        }

        match self.run(&db).await {
            Ok(r) => info!(
                "Startup signal run: {} signals in {} ms, {} warnings",
                r.signals.len(),
                r.elapsed_ms,
                r.warnings.len()
            ),
            Err(e) => warn!("Startup signal run failed: {e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// engine: one run
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct SignalEngine {
    kev: Arc<Kev>,
    news: FinnhubNews,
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

        // --- the input: step 5's ranking, largest market cap first ---
        let stocks = db::get_ordered_stocks(&db, self.cfg.top_n.max(1))
            .await
            .map_err(|e| SignalError::Database(e.to_string()))?;
        if stocks.is_empty() {
            return Err(SignalError::NoStocks);
        }
        info!(
            "Signal run {run_id}: {} stocks, budget {}s",
            stocks.len(),
            self.cfg.budget_secs
        );

        // --- Step 6: company news, every stock at once ---
        let news = self.fetch_news(&stocks, &mut warnings).await;

        let briefs: Vec<StockBrief> = stocks
            .iter()
            .zip(news)
            .map(|(r, items)| {
                let name = kev::company_name(r);
                let (sentiment, scored) = kev::analyze(&r.ticker, Some(&name), items, MAX_ARTICLES);
                StockBrief::from_record(r, sentiment, &scored, &self.signal_cfg.brief)
            })
            .collect();

        // --- Step 7: Kev, one stock at a time on a blocking thread ---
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
                    signals.push(self.to_stored(run_id, created_at, i + 1, &stocks[i], &brief, sig));
                }
                Ok((_, Err(e))) => warnings.push(format!("Kev failed on {ticker}: {e:?}")),
                Err(e) => warnings.push(format!("Kev task for {ticker} failed: {e}")),
            }
        }

        // --- Step 8: store ---
        // A failed write keeps the results in the response, with a warning.
        if !signals.is_empty()
            && let Err(e) = insert_with_retry(&db, &signals).await
        {
            error!("Failed to store signal run {run_id}: {e}");
            warnings.push(format!("results were not saved to the database: {e}"));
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

    /// News for every stock, in the same order as `stocks`. A failed or slow
    /// call leaves that stock with no articles and adds a warning.
    async fn fetch_news(
        &self,
        stocks: &[XStockRecord],
        warnings: &mut Vec<String>,
    ) -> Vec<Vec<NewsItem>> {
        let (from, to) = kev::news_window(self.cfg.news_days);
        let mut set = JoinSet::new();

        for (i, r) in stocks.iter().enumerate() {
            let news = self.news.clone();
            let ticker = r.ticker.clone();
            set.spawn(async move {
                let res = timeout(NEWS_TIMEOUT, news.fetch(&ticker, from, to)).await;
                (i, ticker, res)
            });
        }

        let mut out: Vec<Vec<NewsItem>> = vec![Vec::new(); stocks.len()];
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok((i, _, Ok(Ok(items)))) => out[i] = items,
                Ok((_, ticker, Ok(Err(e)))) => warnings.push(format!(
                    "news for {ticker} failed, classified without news: {e}"
                )),
                Ok((_, ticker, Err(_))) => warnings.push(format!(
                    "news for {ticker} timed out after {NEWS_TIMEOUT:?}, classified without news"
                )),
                Err(e) => warnings.push(format!("a news task failed: {e}")),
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
/// so a write here can meet a busy database; try a few times before giving up.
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
