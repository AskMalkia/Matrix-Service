use turso::{Builder, Database, params};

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
