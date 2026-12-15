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
    pub jupiter_api_key: String,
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

impl AppConfig {
    pub async fn load(path: impl AsRef<Utf8Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let raw = fs::read_to_string(path.as_ref()).await?;
        let cfg = toml::from_str(&raw)?;

        Ok(cfg)
    }
}
