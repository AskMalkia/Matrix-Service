use gcp_auth::CustomServiceAccount;
use jiff::SignedDuration;
use reqwest::Client;
use std::{
    net::{IpAddr, UdpSocket},
    sync::Arc,
};
use tokio::task::spawn_blocking;
use tower_http::trace::TraceLayer;
use tracing::{error, info};
use turso::Database;

mod config;
mod db;
mod fcm;
mod gecko;
mod jupiter;
mod routes;
mod sec;
mod siws;
mod utils;

pub use config::*;
pub use db::*;
pub use fcm::*;
pub use gecko::*;
pub use jupiter::*;
pub use routes::*;
pub use sec::*;
pub use siws::*;
pub use utils::*;

#[derive(Clone)]
pub struct AppState {
    pub db: Database,
    pub http: Client,
    pub auth: Arc<CustomServiceAccount>,
    pub project_id: String,
    pub siws: siws::Siws,
    /// The latest xStocks snapshot, written by the background poller.
    pub gecko: gecko::GeckoStore,
}

fn local_ip() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("9.9.9.9:80").ok()?;
    Some(socket.local_addr().ok()?.ip())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,tower_http=debug".into()),
        )
        .init();

    let target_path = "secrets.toml";
    #[cfg(debug_assertions)]
    let target_path = Utils::path_from_workspace(target_path);

    let cfg = AppConfig::load(target_path).await.unwrap();
    let bind_addr = cfg.bind_addr.unwrap_or_else(|| "0.0.0.0:3000".to_string());
    let port = bind_addr.rsplit(':').next().unwrap_or("3000").to_string();

    let db = db::init_db(&cfg.database.path).await.unwrap();
    let service_acc_path = &cfg.firebase.service_account_path;
    #[cfg(debug_assertions)]
    let service_acc_path = Utils::path_from_workspace(service_acc_path);

    let service_acc_path_display = service_acc_path.to_string();
    let auth = spawn_blocking(move || CustomServiceAccount::from_file(service_acc_path))
        .await
        .unwrap()
        .unwrap();

    let state = AppState {
        db,
        http: Client::new(),
        auth: Arc::new(auth),
        project_id: cfg.firebase.project_id,
        siws: siws::Siws::new(siws::SiwsConfig {
            domain: matrix_common::Utils::get_domain(cfg!(debug_assertions)).to_string(),
            uri: matrix_common::Utils::get_uri(cfg!(debug_assertions)).to_string(),
            statement: "Sign in to AskMalkia".into(),
            chain_id: "mainnet".into(),
            challenge_ttl: SignedDuration::from_secs(300),
            session_ttl: SignedDuration::from_hours(24),
        }),
        gecko: gecko::GeckoStore::default(),
    };

    // The SEC ticker lists, downloaded once at startup. They change rarely, so
    // a restart is how they get refreshed.
    // Loaded into a binding first: a borrow taken in a match scrutinee lives
    // for the whole match, and the arm below moves the string it borrows.
    let sec_tickers = sec::SecTickers::load(&state.http, &cfg.sec_user_agent).await;

    match sec_tickers {
        Ok(sec) => {
            println!(
                "   >> SEC tickers: {} companies, {} funds",
                sec.companies, sec.funds
            );

            let jup = jupiter::JupiterTokens::new(state.http.clone(), cfg.jupiter_api_key);

            // Background task: CoinGecko -> SEC -> Solana addresses -> Jupiter
            // -> merge -> the `xstocks` table, every minute. It owns the SEC
            // lists from here and re-downloads them once a day.
            let _gecko_task = gecko::spawn_poller(
                state.http.clone(),
                cfg.coin_gecko,
                state.gecko.clone(),
                state.db.clone(),
                sec,
                cfg.sec_user_agent,
                jup,
            );
        }
        // Without the SEC lists nothing can be filtered, so the pipeline stays
        // off rather than storing unverified stocks. The API still serves.
        Err(e) => error!("Could not load the SEC ticker lists, xStocks polling is off: {e}"),
    }

    println!("Configuration:");
    println!("   >> bind address: {bind_addr}");
    if let Some(ip) = local_ip() {
        println!("   >> container address: http://{ip}:{port}");
    }
    println!("   >> database: {}", cfg.database.path);
    println!("   >> firebase project: {}", state.project_id);
    println!("   >> service account: {service_acc_path_display}");

    let route_table = routes::router();
    route_table.print();

    let app = route_table
        .into_router()
        .with_state(state)
        .layer(TraceLayer::new_for_http());

    info!("Listening on {}", bind_addr);
    let listener = tokio::net::TcpListener::bind(&bind_addr).await.unwrap();
    axum::serve(listener, app).await.unwrap()
}
