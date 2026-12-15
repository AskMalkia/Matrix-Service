use camino::Utf8Path;
use serde::Deserialize;
use tokio::fs;

#[derive(Deserialize)]
pub struct AppConfig {
    pub bind_addr: Option<String>,
    pub database: DatabaseConfig,
    pub firebase: FirebaseConfig,
    pub coin_gecko: String,
    pub sec_user_agent: String,
    /// Optional: without a key Jupiter is reachable but more tightly rate limited.
    #[serde(default)]
    pub jupiter_api_key: Option<String>,
    pub finnhub_api_key: String,
    pub kev: KevConfig,
}

#[derive(Deserialize)]
pub struct DatabaseConfig {
    pub path: String,
}

#[derive(Deserialize)]
pub struct FirebaseConfig {
    pub project_id: String,
    pub service_account_path: String,
}

/// `[kev]` in secrets.toml. Only `model_path` is required.
#[derive(Deserialize, Clone)]
pub struct KevConfig {
    /// The Kev GGUF file. In debug builds it is resolved from the workspace
    /// root, like the Firebase service account.
    pub model_path: String,
    /// Overrides the calibrated temperature stored in the model file.
    /// Lower = sharper probabilities. Leave unset for the calibrated value.
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Model-format overrides; leave unset to auto-detect.
    #[serde(default)]
    pub norm_plus_one: Option<bool>,
    #[serde(default)]
    pub ssm_a_is_log: Option<bool>,

    /// How many stocks, by company market cap, to classify per run.
    #[serde(default = "default_top_n")]
    pub top_n: usize,
    /// TradFi liquidity filter: a stock whose real average daily trading
    /// value (shares x price) is below this, in USD, is skipped and the next
    /// largest company takes its place. 0 turns the filter off. Stocks with
    /// no volume figure yet are kept.
    #[serde(default = "default_min_stock_dollar_volume_usd")]
    pub min_stock_dollar_volume_usd: f64,
    /// How many days of Finnhub news to read.
    #[serde(default = "default_news_days")]
    pub news_days: u32,
    /// Hard time limit for one run (news + Kev + database), in seconds.
    #[serde(default = "default_budget_secs")]
    pub budget_secs: u64,
    /// p(buy) at or above `buy_threshold + neutral_margin` is a buy, at or
    /// below `buy_threshold - neutral_margin` a sell, otherwise neutral.
    #[serde(default = "default_buy_threshold")]
    pub buy_threshold: f64,
    #[serde(default = "default_neutral_margin")]
    pub neutral_margin: f64,
    /// `false` (default): Kev answers only the buy / sell question. `true`:
    /// also the four diagnostic questions, stored in `probabilities`; slower.
    #[serde(default)]
    pub extra_questions: bool,
    /// How often the background task runs, in seconds, measured from the
    /// start of one run to the start of the next. The first run starts as
    /// soon as Kev has loaded and the poller has stored its first xStocks.
    /// 0 turns the background task off (then only `POST /signals/run` runs).
    #[serde(default = "default_interval_secs")]
    pub interval_secs: u64,
}

fn default_top_n() -> usize {
    5
}

fn default_min_stock_dollar_volume_usd() -> f64 {
    10_000_000.0
}

fn default_news_days() -> u32 {
    3
}

fn default_budget_secs() -> u64 {
    150
}

fn default_interval_secs() -> u64 {
    600
}

fn default_buy_threshold() -> f64 {
    0.5
}

fn default_neutral_margin() -> f64 {
    0.10
}

impl AppConfig {
    pub async fn load(path: impl AsRef<Utf8Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let raw = fs::read_to_string(path.as_ref()).await?;
        let cfg = toml::from_str(&raw)?;

        Ok(cfg)
    }
}
