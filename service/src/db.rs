use crate::{
    gecko::XStockRecord,
    kev::{SentimentLabel, TradeAction},
    signals::StoredSignal,
};
use turso::{Builder, Connection, Database, Row, Value, params};

pub async fn init_db(path: &str) -> Result<Database, Box<dyn std::error::Error>> {
    #[cfg(debug_assertions)]
    let db = Builder::new_local(path)
        .experimental_multiprocess_wal(true)
        .build()
        .await?;
    #[cfg(not(debug_assertions))]
    let db = Builder::new_local(path).build().await?;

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
    // Kev's buy / sell / neutral calls. History is kept: every run adds rows
    // under its own run_id. No foreign key to `xstocks`, because the poller
    // deletes stocks that stop passing its filters.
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
    Some(XStockRecord {
        coingecko_id: text_at(row, 0)?,
        name: text_at(row, 1)?,
        ticker: text_at(row, 2)?,
        onchain_ticker: text_at(row, 3)?,
        onchain_address: text_at(row, 4)?,
        sec_cik: i64_at(row, 5).unwrap_or_default() as u64,
        sec_name: text_at(row, 6),
        sec_exchange: text_at(row, 7),
        sec_kind: text_at(row, 8).unwrap_or_default(),
        name_matches: bool_at(row, 9).unwrap_or(true),
        cg_price_usd: f64_at(row, 10),
        cg_market_cap_usd: f64_at(row, 11),
        cg_market_cap_rank: i64_at(row, 12).map(|v| v as u32),
        cg_volume_24h_usd: f64_at(row, 13),
        cg_change_24h_pct: f64_at(row, 14),
        cg_last_updated: text_at(row, 15),
        jup_price_usd: f64_at(row, 16),
        jup_market_cap_usd: f64_at(row, 17),
        jup_liquidity_usd: f64_at(row, 18),
        jup_volume_24h_usd: f64_at(row, 19),
        jup_traders_24h: f64_at(row, 20),
        jup_holder_count: f64_at(row, 21),
        jup_organic_score: f64_at(row, 22),
        jup_is_verified: bool_at(row, 23),
        jup_mint_authority_disabled: bool_at(row, 24),
        jup_freeze_authority_disabled: bool_at(row, 25),
    })
}

/// Largest market cap first, rows with no market cap last. `IS NULL` rather
/// than `NULLS LAST`, which not every SQLite-compatible engine parses.
const ORDER_BY_MARKET_CAP: &str =
    "ORDER BY cg_market_cap_usd IS NULL, cg_market_cap_usd DESC, ticker ASC";

/// Every stored stock, largest CoinGecko market cap first.
pub async fn load_xstocks(db: &Database) -> Result<Vec<XStockRecord>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!("SELECT {XSTOCK_COLUMNS} FROM xstocks {ORDER_BY_MARKET_CAP}");
    let mut rows = conn.query(&sql, ()).await?;

    let mut out = Vec::new();
    while let Some(row) = rows.next().await? {
        if let Some(record) = row_to_record(&row) {
            out.push(record);
        }
    }
    Ok(out)
}

/// The `limit` stocks with the largest market cap, largest first.
///
/// Ranked on `cg_market_cap_usd`, the token's market cap across the venues
/// CoinGecko tracks. To rank on onchain size instead, swap the column in
/// `ORDER_BY_MARKET_CAP` for `jup_market_cap_usd`.
pub async fn get_ordered_stocks(
    db: &Database,
    limit: usize,
) -> Result<Vec<XStockRecord>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!("SELECT {XSTOCK_COLUMNS} FROM xstocks {ORDER_BY_MARKET_CAP} LIMIT ?1");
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
        "SELECT {XSTOCK_COLUMNS} FROM xstocks
         WHERE ticker = ?1 COLLATE NOCASE
         LIMIT 1"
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
        "SELECT {XSTOCK_COLUMNS} FROM xstocks
         WHERE onchain_address = ?1
         LIMIT 1"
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
     market_cap_usd, headlines, probabilities, state, model, elapsed_ms, created_at";

/// Stores one run's signals in one transaction.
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
                 state, model, elapsed_ms, created_at
             )
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                     ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25)",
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
                s.created_at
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

/// Every signal of the most recent run, largest market cap first. Empty when
/// no run has been stored yet.
pub async fn load_latest_signals(db: &Database) -> Result<Vec<StoredSignal>, turso::Error> {
    let conn = db.connect()?;
    let latest = {
        let mut rows = conn
            .query("SELECT MAX(run_id) FROM xstock_signals", ())
            .await?;
        match rows.next().await? {
            Some(row) => i64_at(&row, 0),
            None => None,
        }
    };
    let Some(run_id) = latest else {
        return Ok(Vec::new());
    };

    let sql = format!(
        "SELECT {SIGNAL_COLUMNS} FROM xstock_signals
         WHERE run_id = ?1
         ORDER BY rank ASC"
    );
    collect_signals(conn.query(&sql, params![run_id]).await?).await
}

/// The latest `limit` signals for one underlying ticker, newest first.
/// Matching is case-insensitive.
pub async fn load_signals_for_ticker(
    db: &Database,
    ticker: &str,
    limit: usize,
) -> Result<Vec<StoredSignal>, turso::Error> {
    let conn = db.connect()?;
    let sql = format!(
        "SELECT {SIGNAL_COLUMNS} FROM xstock_signals
         WHERE ticker = ?1 COLLATE NOCASE
         ORDER BY run_id DESC
         LIMIT ?2"
    );
    collect_signals(
        conn.query(&sql, params![ticker.trim(), limit as i64])
            .await?,
    )
    .await
}
