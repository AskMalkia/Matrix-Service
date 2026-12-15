use crate::{
    gecko::XStockRecord,
    kev::{SentimentLabel, TradeAction},
    profiles::CompanyProfile,
    signals::StoredSignal,
};
use turso::{Builder, Connection, Database, Row, Value, params};

pub async fn init_db(path: &str) -> Result<Database, Box<dyn std::error::Error>> {
    // #[cfg(debug_assertions)]
    let db = Builder::new_local(path)
        .experimental_multiprocess_wal(true)
        .build()
        .await?;
    // #[cfg(not(debug_assertions))]
    // let db = Builder::new_local(path).build().await?;

    let conn = db.connect()?;
    conn.execute(
        "CREATE TABLE IF NOT EXISTS fcm_tokens (
            device_id TEXT PRIMARY KEY,
            token TEXT NOT NULL UNIQUE,
            platform TEXT NOT NULL DEFAULT 'android',
            updated_at INTEGER NOT NULL DEFAULT (unixepoch())
        )",
        (),
    )
    .await?;
    conn.execute(
        "CREATE TABLE IF NOT EXISTS siws_sessions (
            token_hash TEXT PRIMARY KEY,
            address TEXT NOT NULL,
            created_at INTEGER NOT NULL DEFAULT (unixepoch()),
            expires_at INTEGER NOT NULL
        )",
        (),
    )
    .await?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_siws_sessions_expires_at
         ON siws_sessions (expires_at)",
        (),
    )
    .await?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_siws_sessions_address
         ON siws_sessions (address)",
        (),
    )
    .await?;
    // Only stocks that passed both filters (SEC-registered and tradable on
    // Jupiter) are stored here.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS xstocks (
            coingecko_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            ticker TEXT NOT NULL,
            onchain_ticker TEXT NOT NULL,
            onchain_address TEXT NOT NULL,
            sec_cik INTEGER NOT NULL,
            sec_name TEXT,
            sec_exchange TEXT,
            sec_kind TEXT NOT NULL,
            name_matches INTEGER NOT NULL,
            cg_price_usd REAL,
            cg_market_cap_usd REAL,
            cg_market_cap_rank INTEGER,
            cg_volume_24h_usd REAL,
            cg_change_24h_pct REAL,
            cg_last_updated TEXT,
            jup_price_usd REAL,
            jup_market_cap_usd REAL,
            jup_liquidity_usd REAL,
            jup_volume_24h_usd REAL,
            jup_traders_24h REAL,
            jup_holder_count REAL,
            jup_organic_score REAL,
            jup_is_verified INTEGER,
            jup_mint_authority_disabled INTEGER,
            jup_freeze_authority_disabled INTEGER,
            fetched_at INTEGER NOT NULL
        )",
        (),
    )
    .await?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_xstocks_ticker ON xstocks (ticker)",
        (),
    )
    .await?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_xstocks_address ON xstocks (onchain_address)",
        (),
    )
    .await?;
    // Kev's buy / sell / neutral calls: ONE row per stock, the latest call,
    // so `SELECT * ... ORDER BY rank` is the current list. A run overwrites
    // each stock's row as it is classified and removes stocks that left the
    // top N. No foreign key to `xstocks`, because the poller deletes stocks
    // that stop passing its filters.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS xstock_signals (
            id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL,
            rank INTEGER NOT NULL,
            coingecko_id TEXT NOT NULL,
            ticker TEXT NOT NULL,
            onchain_ticker TEXT NOT NULL,
            onchain_address TEXT NOT NULL,
            company_name TEXT NOT NULL,
            action TEXT NOT NULL,
            p_buy REAL NOT NULL,
            p_sell REAL NOT NULL,
            buy_threshold REAL NOT NULL,
            neutral_margin REAL NOT NULL,
            temperature REAL NOT NULL,
            sentiment_score REAL NOT NULL,
            sentiment_label TEXT NOT NULL,
            articles_scored INTEGER NOT NULL,
            price_usd REAL,
            change_24h_pct REAL,
            market_cap_usd REAL,
            headlines TEXT NOT NULL,
            probabilities TEXT NOT NULL,
            state TEXT,
            model TEXT NOT NULL,
            elapsed_ms INTEGER NOT NULL,
            created_at INTEGER NOT NULL
        )",
        (),
    )
    .await?;
    // Added after the first version of the table; ignore the error when the
    // column already exists.
    let _ = conn
        .execute(
            "ALTER TABLE xstock_signals ADD COLUMN company_market_cap_usd REAL",
            (),
        )
        .await;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_xstock_signals_run ON xstock_signals (run_id)",
        (),
    )
    .await?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_xstock_signals_ticker
         ON xstock_signals (ticker, run_id)",
        (),
    )
    .await?;
    // Company profiles from Finnhub, keyed by the SEC ticker ("BRK-B"). This
    // is where the real market cap used for ranking comes from. A row with a
    // NULL market cap means Finnhub had no figure (funds, preferred shares).
    conn.execute(
        "CREATE TABLE IF NOT EXISTS company_profiles (
            ticker TEXT PRIMARY KEY,
            name TEXT,
            industry TEXT,
            currency TEXT,
            market_cap_usd REAL,
            shares_outstanding REAL,
            updated_at INTEGER NOT NULL,
            avg_volume_10d_shares REAL,
            avg_volume_3m_shares REAL,
            metric_updated_at INTEGER
        )",
        (),
    )
    .await?;
    // Columns added after the first versions of these tables. Each ALTER
    // fails harmlessly when the column already exists.
    // Earlier versions kept every run's rows; keep only each stock's newest,
    // then enforce one row per stock.
    conn.execute(
        "DELETE FROM xstock_signals
         WHERE id NOT IN (SELECT MAX(id) FROM xstock_signals GROUP BY coingecko_id)",
        (),
    )
    .await?;
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_xstock_signals_stock
         ON xstock_signals (coingecko_id)",
        (),
    )
    .await?;
    for sql in [
        "ALTER TABLE company_profiles ADD COLUMN avg_volume_10d_shares REAL",
        "ALTER TABLE company_profiles ADD COLUMN avg_volume_3m_shares REAL",
        "ALTER TABLE company_profiles ADD COLUMN metric_updated_at INTEGER",
        "ALTER TABLE xstock_signals ADD COLUMN stock_price_usd REAL",
        "ALTER TABLE xstock_signals ADD COLUMN gap_vs_stock_pct REAL",
        "ALTER TABLE xstock_signals ADD COLUMN avg_dollar_volume_usd REAL",
    ] {
        let _ = conn.execute(sql, ()).await;
    }
    Ok(db)
}

pub async fn upsert_token(
    db: &Database,
    device_id: &str,
    token: &str,
    platform: &str,
) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute(
        "INSERT INTO fcm_tokens (device_id, token, platform, updated_at)
         VALUES (?1, ?2, ?3, unixepoch())
         ON CONFLICT(device_id) DO UPDATE SET
             token = excluded.token,
             platform = excluded.platform,
             updated_at = unixepoch()",
        params![device_id, token, platform],
    )
    .await?;
    Ok(())
}

pub async fn delete_token(db: &Database, token: &str) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute("DELETE FROM fcm_tokens WHERE token = ?1", params![token])
        .await?;
    Ok(())
}

pub async fn load_target_tokens(
    db: &Database,
    single_token: Option<&str>,
) -> Result<Vec<String>, turso::Error> {
    let conn = db.connect()?;
    let mut rows = if let Some(tok) = single_token {
        conn.query(
            "SELECT token FROM fcm_tokens WHERE token = ?1",
            params![tok],
        )
        .await?
    } else {
        conn.query("SELECT token FROM fcm_tokens", ()).await?
    };

    let mut tokens = Vec::new();
    while let Some(row) = rows.next().await? {
        if let Ok(tok) = row.get::<String>(0) {
            tokens.push(tok);
        }
    }
    Ok(tokens)
}

pub async fn insert_session(
    db: &Database,
    token_hash: &str,
    address: &str,
    expires_at: i64,
) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute(
        "INSERT INTO siws_sessions (token_hash, address, expires_at)
         VALUES (?1, ?2, ?3)",
        params![token_hash, address, expires_at],
    )
    .await?;
    Ok(())
}

pub async fn load_session_address(
    db: &Database,
    token_hash: &str,
    now: i64,
) -> Result<Option<String>, turso::Error> {
    let conn = db.connect()?;
    let mut rows = conn
        .query(
            "SELECT address FROM siws_sessions
             WHERE token_hash = ?1 AND expires_at > ?2",
            params![token_hash, now],
        )
        .await?;

    match rows.next().await? {
        Some(row) => Ok(row.get::<String>(0).ok()),
        None => Ok(None),
    }
}

pub async fn delete_session(db: &Database, token_hash: &str) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute(
        "DELETE FROM siws_sessions WHERE token_hash = ?1",
        params![token_hash],
    )
    .await?;
    Ok(())
}

pub async fn delete_sessions_for_address(db: &Database, address: &str) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute(
        "DELETE FROM siws_sessions WHERE address = ?1",
        params![address],
    )
    .await?;
    Ok(())
}

pub async fn purge_expired_sessions(db: &Database, now: i64) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute(
        "DELETE FROM siws_sessions WHERE expires_at <= ?1",
        params![now],
    )
    .await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// xStocks (SEC-registered and tradable on Jupiter)
// ---------------------------------------------------------------------------

const XSTOCK_COLUMNS: &str = "coingecko_id, name, ticker, onchain_ticker, onchain_address,
     sec_cik, sec_name, sec_exchange, sec_kind, name_matches,
     cg_price_usd, cg_market_cap_usd, cg_market_cap_rank, cg_volume_24h_usd,
     cg_change_24h_pct, cg_last_updated,
     jup_price_usd, jup_market_cap_usd, jup_liquidity_usd, jup_volume_24h_usd,
     jup_traders_24h, jup_holder_count, jup_organic_score, jup_is_verified,
     jup_mint_authority_disabled, jup_freeze_authority_disabled";

/// `None` -> SQL NULL, `Some(v)` -> the value.
fn opt<T: Into<Value>>(v: Option<T>) -> Value {
    v.map_or(Value::Null, Into::into)
}

/// Replaces the stored stocks with the latest filtered set, in one transaction:
/// every record is upserted by CoinGecko id, then rows left over from an older
/// run (stocks that stopped passing the filters) are deleted. `fetched_at` is
/// a unix timestamp in seconds.
pub async fn replace_xstocks(
    db: &Database,
    records: &[XStockRecord],
    fetched_at: i64,
) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute("BEGIN", ()).await?;

    match write_xstocks(&conn, records, fetched_at).await {
        Ok(()) => {
            conn.execute("COMMIT", ()).await?;
            Ok(())
        }
        Err(e) => {
            let _ = conn.execute("ROLLBACK", ()).await;
            Err(e)
        }
    }
}

async fn write_xstocks(
    conn: &Connection,
    records: &[XStockRecord],
    fetched_at: i64,
) -> Result<(), turso::Error> {
    for r in records {
        conn.execute(
            "INSERT INTO xstocks (
                 coingecko_id, name, ticker, onchain_ticker, onchain_address,
                 sec_cik, sec_name, sec_exchange, sec_kind, name_matches,
                 cg_price_usd, cg_market_cap_usd, cg_market_cap_rank,
                 cg_volume_24h_usd, cg_change_24h_pct, cg_last_updated,
                 jup_price_usd, jup_market_cap_usd, jup_liquidity_usd,
                 jup_volume_24h_usd, jup_traders_24h, jup_holder_count,
                 jup_organic_score, jup_is_verified, jup_mint_authority_disabled,
                 jup_freeze_authority_disabled, fetched_at
             )
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13,
                     ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24,
                     ?25, ?26, ?27)
             ON CONFLICT(coingecko_id) DO UPDATE SET
                 name = excluded.name,
                 ticker = excluded.ticker,
                 onchain_ticker = excluded.onchain_ticker,
                 onchain_address = excluded.onchain_address,
                 sec_cik = excluded.sec_cik,
                 sec_name = excluded.sec_name,
                 sec_exchange = excluded.sec_exchange,
                 sec_kind = excluded.sec_kind,
                 name_matches = excluded.name_matches,
                 cg_price_usd = excluded.cg_price_usd,
                 cg_market_cap_usd = excluded.cg_market_cap_usd,
                 cg_market_cap_rank = excluded.cg_market_cap_rank,
                 cg_volume_24h_usd = excluded.cg_volume_24h_usd,
                 cg_change_24h_pct = excluded.cg_change_24h_pct,
                 cg_last_updated = excluded.cg_last_updated,
                 jup_price_usd = excluded.jup_price_usd,
                 jup_market_cap_usd = excluded.jup_market_cap_usd,
                 jup_liquidity_usd = excluded.jup_liquidity_usd,
                 jup_volume_24h_usd = excluded.jup_volume_24h_usd,
                 jup_traders_24h = excluded.jup_traders_24h,
                 jup_holder_count = excluded.jup_holder_count,
                 jup_organic_score = excluded.jup_organic_score,
                 jup_is_verified = excluded.jup_is_verified,
                 jup_mint_authority_disabled = excluded.jup_mint_authority_disabled,
                 jup_freeze_authority_disabled = excluded.jup_freeze_authority_disabled,
                 fetched_at = excluded.fetched_at",
            params![
                r.coingecko_id.as_str(),
                r.name.as_str(),
                r.ticker.as_str(),
                r.onchain_ticker.as_str(),
                r.onchain_address.as_str(),
                r.sec_cik as i64,
                opt(r.sec_name.as_deref()),
                opt(r.sec_exchange.as_deref()),
                r.sec_kind.as_str(),
                i64::from(r.name_matches),
                opt(r.cg_price_usd),
                opt(r.cg_market_cap_usd),
                opt(r.cg_market_cap_rank.map(i64::from)),
                opt(r.cg_volume_24h_usd),
                opt(r.cg_change_24h_pct),
                opt(r.cg_last_updated.as_deref()),
                opt(r.jup_price_usd),
                opt(r.jup_market_cap_usd),
                opt(r.jup_liquidity_usd),
                opt(r.jup_volume_24h_usd),
                opt(r.jup_traders_24h),
                opt(r.jup_holder_count),
                opt(r.jup_organic_score),
                opt(r.jup_is_verified.map(i64::from)),
                opt(r.jup_mint_authority_disabled.map(i64::from)),
                opt(r.jup_freeze_authority_disabled.map(i64::from)),
                fetched_at
            ],
        )
        .await?;
    }

    conn.execute(
        "DELETE FROM xstocks WHERE fetched_at < ?1",
        params![fetched_at],
    )
    .await?;
    Ok(())
}

/// A NULL column, or one of an unexpected type, reads back as `None`.
fn text_at(row: &Row, i: usize) -> Option<String> {
    row.get::<String>(i).ok()
}

fn f64_at(row: &Row, i: usize) -> Option<f64> {
    row.get::<f64>(i)
        .ok()
        .or_else(|| row.get::<i64>(i).ok().map(|v| v as f64))
}

fn i64_at(row: &Row, i: usize) -> Option<i64> {
    row.get::<i64>(i).ok()
}

fn bool_at(row: &Row, i: usize) -> Option<bool> {
    i64_at(row, i).map(|v| v != 0)
}

fn row_to_record(row: &Row) -> Option<XStockRecord> {
    row_to_record_at(row, 0)
}

/// Reads an `XStockRecord` from the columns of `xstock_select()` starting at
/// column `b` of the row (0 when they come first).
fn row_to_record_at(row: &Row, b: usize) -> Option<XStockRecord> {
    Some(XStockRecord {
        coingecko_id: text_at(row, b + 0)?,
        name: text_at(row, b + 1)?,
        ticker: text_at(row, b + 2)?,
        onchain_ticker: text_at(row, b + 3)?,
        onchain_address: text_at(row, b + 4)?,
        sec_cik: i64_at(row, b + 5).unwrap_or_default() as u64,
        sec_name: text_at(row, b + 6),
        sec_exchange: text_at(row, b + 7),
        sec_kind: text_at(row, b + 8).unwrap_or_default(),
        name_matches: bool_at(row, b + 9).unwrap_or(true),
        cg_price_usd: f64_at(row, b + 10),
        cg_market_cap_usd: f64_at(row, b + 11),
        cg_market_cap_rank: i64_at(row, b + 12).map(|v| v as u32),
        cg_volume_24h_usd: f64_at(row, b + 13),
        cg_change_24h_pct: f64_at(row, b + 14),
        cg_last_updated: text_at(row, b + 15),
        jup_price_usd: f64_at(row, b + 16),
        jup_market_cap_usd: f64_at(row, b + 17),
        jup_liquidity_usd: f64_at(row, b + 18),
        jup_volume_24h_usd: f64_at(row, b + 19),
        jup_traders_24h: f64_at(row, b + 20),
        jup_holder_count: f64_at(row, b + 21),
        jup_organic_score: f64_at(row, b + 22),
        jup_is_verified: bool_at(row, b + 23),
        jup_mint_authority_disabled: bool_at(row, b + 24),
        jup_freeze_authority_disabled: bool_at(row, b + 25),
        company_market_cap_usd: f64_at(row, b + 26),
        company_industry: text_at(row, b + 27),
        avg_volume_10d_shares: f64_at(row, b + 28),
        avg_volume_3m_shares: f64_at(row, b + 29),
    })
}

/// The xstocks columns prefixed with `x.`, then from `company_profiles`:
/// market cap (26), industry (27), 10-day and 3-month average volume in
/// shares (28, 29). For queries over `XSTOCK_FROM`.
fn xstock_select() -> String {
    format!(
        "{}, p.market_cap_usd, p.industry, p.avg_volume_10d_shares, p.avg_volume_3m_shares",
        prefixed(XSTOCK_COLUMNS, "x")
    )
}

/// "a, b" with alias "x" -> "x.a, x.b".
fn prefixed(columns: &str, alias: &str) -> String {
    columns
        .split(',')
        .map(|c| format!("{alias}.{}", c.trim()))
        .collect::<Vec<_>>()
        .join(", ")
}

const XSTOCK_FROM: &str = "xstocks x LEFT JOIN company_profiles p ON p.ticker = x.ticker";

/// Largest COMPANY market cap first (Finnhub profile). Stocks with no company
/// figure (funds, preferred shares, profiles not fetched yet) follow, ranked
/// by token market cap. `IS NULL` rather than `NULLS LAST`, which not every
/// SQLite-compatible engine parses.
const ORDER_BY_MARKET_CAP: &str = "ORDER BY p.market_cap_usd IS NULL, p.market_cap_usd DESC,
     x.cg_market_cap_usd IS NULL, x.cg_market_cap_usd DESC, x.ticker ASC";

/// Every stored stock, largest company market cap first.
pub async fn load_xstocks(db: &Database) -> Result<Vec<XStockRecord>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!(
        "SELECT {} FROM {XSTOCK_FROM} {ORDER_BY_MARKET_CAP}",
        xstock_select()
    );
    let mut rows = conn.query(&sql, ()).await?;

    let mut out = Vec::new();
    while let Some(row) = rows.next().await? {
        if let Some(record) = row_to_record(&row) {
            out.push(record);
        }
    }
    Ok(out)
}

/// The `limit` stocks with the largest company market cap, largest first.
/// This is the ranking Kev's signal runs take their top stocks from.
pub async fn get_ordered_stocks(
    db: &Database,
    limit: usize,
) -> Result<Vec<XStockRecord>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!(
        "SELECT {} FROM {XSTOCK_FROM} {ORDER_BY_MARKET_CAP} LIMIT ?1",
        xstock_select()
    );
    let mut rows = conn.query(&sql, params![limit as i64]).await?;

    let mut out = Vec::with_capacity(limit);
    while let Some(row) = rows.next().await? {
        if let Some(record) = row_to_record(&row) {
            out.push(record);
        }
    }
    Ok(out)
}

/// One stored stock by its underlying listed ticker, e.g. "NVDA".
/// Matching is case-insensitive.
pub async fn load_xstock_by_ticker(
    db: &Database,
    ticker: &str,
) -> Result<Option<XStockRecord>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!(
        "SELECT {} FROM {XSTOCK_FROM}
         WHERE x.ticker = ?1 COLLATE NOCASE
         LIMIT 1",
        xstock_select()
    );
    let mut rows = conn.query(&sql, params![ticker.trim()]).await?;

    match rows.next().await? {
        Some(row) => Ok(row_to_record(&row)),
        None => Ok(None),
    }
}

/// One stored stock by its Solana mint address.
pub async fn load_xstock_by_address(
    db: &Database,
    address: &str,
) -> Result<Option<XStockRecord>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!(
        "SELECT {} FROM {XSTOCK_FROM}
         WHERE x.onchain_address = ?1
         LIMIT 1",
        xstock_select()
    );
    let mut rows = conn.query(&sql, params![address.trim()]).await?;

    match rows.next().await? {
        Some(row) => Ok(row_to_record(&row)),
        None => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Kev signals
// ---------------------------------------------------------------------------

const SIGNAL_COLUMNS: &str = "run_id, rank, coingecko_id, ticker, onchain_ticker, onchain_address,
     company_name, action, p_buy, p_sell, buy_threshold, neutral_margin, temperature,
     sentiment_score, sentiment_label, articles_scored, price_usd, change_24h_pct,
     market_cap_usd, headlines, probabilities, state, model, elapsed_ms, created_at,
     company_market_cap_usd, stock_price_usd, gap_vs_stock_pct, avg_dollar_volume_usd";

/// Stores signals in one transaction, replacing each stock's previous row.
pub async fn insert_signals(db: &Database, signals: &[StoredSignal]) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute("BEGIN", ()).await?;

    match write_signals(&conn, signals).await {
        Ok(()) => {
            conn.execute("COMMIT", ()).await?;
            Ok(())
        }
        Err(e) => {
            let _ = conn.execute("ROLLBACK", ()).await;
            Err(e)
        }
    }
}

async fn write_signals(conn: &Connection, signals: &[StoredSignal]) -> Result<(), turso::Error> {
    for s in signals {
        let headlines = serde_json::to_string(&s.headlines).unwrap_or_else(|_| "[]".to_string());
        let probabilities =
            serde_json::to_string(&s.probabilities).unwrap_or_else(|_| "[]".to_string());

        conn.execute(
            "INSERT INTO xstock_signals (
                 run_id, rank, coingecko_id, ticker, onchain_ticker, onchain_address,
                 company_name, action, p_buy, p_sell, buy_threshold, neutral_margin,
                 temperature, sentiment_score, sentiment_label, articles_scored,
                 price_usd, change_24h_pct, market_cap_usd, headlines, probabilities,
                 state, model, elapsed_ms, created_at, company_market_cap_usd,
                 stock_price_usd, gap_vs_stock_pct, avg_dollar_volume_usd
             )
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                     ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26,
                     ?27, ?28, ?29)
             ON CONFLICT(coingecko_id) DO UPDATE SET
                 run_id = excluded.run_id,
                 rank = excluded.rank,
                 ticker = excluded.ticker,
                 onchain_ticker = excluded.onchain_ticker,
                 onchain_address = excluded.onchain_address,
                 company_name = excluded.company_name,
                 action = excluded.action,
                 p_buy = excluded.p_buy,
                 p_sell = excluded.p_sell,
                 buy_threshold = excluded.buy_threshold,
                 neutral_margin = excluded.neutral_margin,
                 temperature = excluded.temperature,
                 sentiment_score = excluded.sentiment_score,
                 sentiment_label = excluded.sentiment_label,
                 articles_scored = excluded.articles_scored,
                 price_usd = excluded.price_usd,
                 change_24h_pct = excluded.change_24h_pct,
                 market_cap_usd = excluded.market_cap_usd,
                 headlines = excluded.headlines,
                 probabilities = excluded.probabilities,
                 state = excluded.state,
                 model = excluded.model,
                 elapsed_ms = excluded.elapsed_ms,
                 created_at = excluded.created_at,
                 company_market_cap_usd = excluded.company_market_cap_usd,
                 stock_price_usd = excluded.stock_price_usd,
                 gap_vs_stock_pct = excluded.gap_vs_stock_pct,
                 avg_dollar_volume_usd = excluded.avg_dollar_volume_usd",
            params![
                s.run_id,
                s.rank,
                s.coingecko_id.as_str(),
                s.ticker.as_str(),
                s.onchain_ticker.as_str(),
                s.onchain_address.as_str(),
                s.company_name.as_str(),
                s.action.as_str(),
                s.p_buy,
                s.p_sell,
                s.buy_threshold,
                s.neutral_margin,
                s.temperature,
                s.sentiment_score,
                s.sentiment_label.as_str(),
                s.articles_scored,
                opt(s.price_usd),
                opt(s.change_24h_pct),
                opt(s.market_cap_usd),
                headlines.as_str(),
                probabilities.as_str(),
                opt(s.state.as_deref()),
                s.model.as_str(),
                s.elapsed_ms,
                s.created_at,
                opt(s.company_market_cap_usd),
                opt(s.stock_price_usd),
                opt(s.gap_vs_stock_pct),
                opt(s.avg_dollar_volume_usd)
            ],
        )
        .await?;
    }
    Ok(())
}

fn row_to_signal(row: &Row) -> Option<StoredSignal> {
    Some(StoredSignal {
        run_id: i64_at(row, 0)?,
        rank: i64_at(row, 1).unwrap_or_default(),
        coingecko_id: text_at(row, 2)?,
        ticker: text_at(row, 3)?,
        onchain_ticker: text_at(row, 4).unwrap_or_default(),
        onchain_address: text_at(row, 5).unwrap_or_default(),
        company_name: text_at(row, 6).unwrap_or_default(),
        action: text_at(row, 7).as_deref().and_then(TradeAction::parse)?,
        p_buy: f64_at(row, 8).unwrap_or_default(),
        p_sell: f64_at(row, 9).unwrap_or_default(),
        buy_threshold: f64_at(row, 10).unwrap_or_default(),
        neutral_margin: f64_at(row, 11).unwrap_or_default(),
        temperature: f64_at(row, 12).unwrap_or_default(),
        sentiment_score: f64_at(row, 13).unwrap_or_default(),
        sentiment_label: text_at(row, 14)
            .as_deref()
            .and_then(SentimentLabel::parse)
            .unwrap_or_default(),
        articles_scored: i64_at(row, 15).unwrap_or_default(),
        price_usd: f64_at(row, 16),
        change_24h_pct: f64_at(row, 17),
        market_cap_usd: f64_at(row, 18),
        headlines: text_at(row, 19)
            .and_then(|j| serde_json::from_str(&j).ok())
            .unwrap_or_default(),
        probabilities: text_at(row, 20)
            .and_then(|j| serde_json::from_str(&j).ok())
            .unwrap_or_default(),
        state: text_at(row, 21),
        model: text_at(row, 22).unwrap_or_default(),
        elapsed_ms: i64_at(row, 23).unwrap_or_default(),
        created_at: i64_at(row, 24).unwrap_or_default(),
        company_market_cap_usd: f64_at(row, 25),
        stock_price_usd: f64_at(row, 26),
        gap_vs_stock_pct: f64_at(row, 27),
        avg_dollar_volume_usd: f64_at(row, 28),
    })
}

async fn collect_signals(mut rows: turso::Rows) -> Result<Vec<StoredSignal>, turso::Error> {
    let mut out = Vec::new();
    while let Some(row) = rows.next().await? {
        if let Some(s) = row_to_signal(&row) {
            out.push(s);
        }
    }
    Ok(out)
}

/// The current signals, one per stock, largest company first. Empty until
/// the first stock has been classified.
pub async fn load_latest_signals(db: &Database) -> Result<Vec<StoredSignal>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!("SELECT {SIGNAL_COLUMNS} FROM xstock_signals ORDER BY rank ASC");
    collect_signals(conn.query(&sql, ()).await?).await
}

/// The current signal for one underlying ticker, if it has one.
/// Matching is case-insensitive.
pub async fn load_signal_for_ticker(
    db: &Database,
    ticker: &str,
) -> Result<Option<StoredSignal>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!(
        "SELECT {SIGNAL_COLUMNS} FROM xstock_signals
         WHERE ticker = ?1 COLLATE NOCASE
         LIMIT 1"
    );
    Ok(
        collect_signals(conn.query(&sql, params![ticker.trim()]).await?)
            .await?
            .into_iter()
            .next(),
    )
}

/// The current signals, one per stock, largest company first, each with its
/// stock's data from `xstocks` (and `company_profiles`). The stock is `None`
/// when the poller has since dropped it from `xstocks`.
pub async fn load_signals_with_stocks(
    db: &Database,
) -> Result<Vec<(StoredSignal, Option<XStockRecord>)>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!(
        "SELECT {}, {}
         FROM xstock_signals s
         LEFT JOIN xstocks x ON x.coingecko_id = s.coingecko_id
         LEFT JOIN company_profiles p ON p.ticker = x.ticker
         ORDER BY s.rank ASC",
        prefixed(SIGNAL_COLUMNS, "s"),
        xstock_select()
    );
    // The stock's columns start right after the signal's.
    let stock_at = SIGNAL_COLUMNS.split(',').count();
    let mut rows = conn.query(&sql, ()).await?;

    let mut out = Vec::new();
    while let Some(row) = rows.next().await? {
        if let Some(signal) = row_to_signal(&row) {
            out.push((signal, row_to_record_at(&row, stock_at)));
        }
    }
    Ok(out)
}

/// Ends a run: `selected` is this run's top N as `(coingecko_id, rank)`.
/// Rows of stocks outside it are deleted, and every kept row gets its rank
/// from this run, including stocks the run had no time for, which keep
/// their previous call. One transaction.
pub async fn finish_signal_run(
    db: &Database,
    selected: &[(String, i64)],
) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute("BEGIN", ()).await?;

    let result = async {
        if selected.is_empty() {
            conn.execute("DELETE FROM xstock_signals", ()).await?;
            return Ok(());
        }
        let placeholders: Vec<String> = (1..=selected.len()).map(|i| format!("?{i}")).collect();
        let sql = format!(
            "DELETE FROM xstock_signals WHERE coingecko_id NOT IN ({})",
            placeholders.join(", ")
        );
        let ids: Vec<Value> = selected
            .iter()
            .map(|(id, _)| Value::from(id.as_str()))
            .collect();
        conn.execute(&sql, ids).await?;

        for (id, rank) in selected {
            conn.execute(
                "UPDATE xstock_signals SET rank = ?2 WHERE coingecko_id = ?1",
                params![id.as_str(), *rank],
            )
            .await?;
        }
        Ok::<(), turso::Error>(())
    }
    .await;

    match result {
        Ok(()) => {
            conn.execute("COMMIT", ()).await?;
            Ok(())
        }
        Err(e) => {
            let _ = conn.execute("ROLLBACK", ()).await;
            Err(e)
        }
    }
}

// ---------------------------------------------------------------------------
// Company profiles (Finnhub), the source of the real market cap
// ---------------------------------------------------------------------------

pub async fn upsert_profile(db: &Database, p: &CompanyProfile) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute(
        "INSERT INTO company_profiles
             (ticker, name, industry, currency, market_cap_usd, shares_outstanding, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
         ON CONFLICT(ticker) DO UPDATE SET
             name = excluded.name,
             industry = excluded.industry,
             currency = excluded.currency,
             market_cap_usd = excluded.market_cap_usd,
             shares_outstanding = excluded.shares_outstanding,
             updated_at = excluded.updated_at",
        params![
            p.ticker.as_str(),
            opt(p.name.as_deref()),
            opt(p.industry.as_deref()),
            opt(p.currency.as_deref()),
            opt(p.market_cap_usd),
            opt(p.shares_outstanding),
            p.updated_at
        ],
    )
    .await?;
    Ok(())
}

/// Tickers in `xstocks` with no profile yet, or one older than `stale_before`
/// (unix seconds). Missing ones come first, so a new stock is ranked soon.
pub async fn tickers_needing_profile(
    db: &Database,
    stale_before: i64,
) -> Result<Vec<String>, turso::Error> {
    let conn = db.connect()?;
    let mut rows = conn
        .query(
            "SELECT x.ticker FROM xstocks x
             LEFT JOIN company_profiles p ON p.ticker = x.ticker
             WHERE p.ticker IS NULL OR p.updated_at < ?1
             ORDER BY p.ticker IS NOT NULL, x.ticker ASC",
            params![stale_before],
        )
        .await?;

    let mut out: Vec<String> = Vec::new();
    while let Some(row) = rows.next().await? {
        if let Some(t) = text_at(&row, 0)
            && !out.contains(&t)
        {
            out.push(t);
        }
    }
    Ok(out)
}

/// How many stocks in `xstocks` have never had their profile checked. While
/// this is above zero the market-cap ranking is incomplete.
pub async fn count_missing_profiles(db: &Database) -> Result<i64, turso::Error> {
    let conn = db.connect()?;
    let mut rows = conn
        .query(
            "SELECT COUNT(*) FROM xstocks x
             LEFT JOIN company_profiles p ON p.ticker = x.ticker
             WHERE p.ticker IS NULL",
            (),
        )
        .await?;
    match rows.next().await? {
        Some(row) => Ok(i64_at(&row, 0).unwrap_or_default()),
        None => Ok(0),
    }
}

/// Tickers whose average-volume figures are missing or older than
/// `stale_before` (unix seconds). Only companies with a market cap: funds and
/// preferred shares rank last anyway, so their volume is not worth a call.
pub async fn tickers_needing_metric(
    db: &Database,
    stale_before: i64,
) -> Result<Vec<String>, turso::Error> {
    let conn = db.connect()?;
    let mut rows = conn
        .query(
            "SELECT p.ticker FROM company_profiles p
             JOIN xstocks x ON x.ticker = p.ticker
             WHERE p.market_cap_usd IS NOT NULL
               AND (p.metric_updated_at IS NULL OR p.metric_updated_at < ?1)
             ORDER BY p.market_cap_usd DESC",
            params![stale_before],
        )
        .await?;

    let mut out: Vec<String> = Vec::new();
    while let Some(row) = rows.next().await? {
        if let Some(t) = text_at(&row, 0)
            && !out.contains(&t)
        {
            out.push(t);
        }
    }
    Ok(out)
}

/// Stores a stock's average daily volume, in shares.
pub async fn update_metric(
    db: &Database,
    ticker: &str,
    avg_volume_10d_shares: Option<f64>,
    avg_volume_3m_shares: Option<f64>,
    updated_at: i64,
) -> Result<(), turso::Error> {
    let conn = db.connect()?;
    conn.execute(
        "UPDATE company_profiles
         SET avg_volume_10d_shares = ?2, avg_volume_3m_shares = ?3, metric_updated_at = ?4
         WHERE ticker = ?1",
        params![
            ticker,
            opt(avg_volume_10d_shares),
            opt(avg_volume_3m_shares),
            updated_at
        ],
    )
    .await?;
    Ok(())
}
