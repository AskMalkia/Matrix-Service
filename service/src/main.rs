use gcp_auth::CustomServiceAccount;
use reqwest::Client;
use std::{
    net::{IpAddr, UdpSocket},
    sync::Arc,
};
use tokio::task::spawn_blocking;
use tower_http::trace::TraceLayer;
use tracing::info;
use turso::Database;

mod config;
mod db;
mod fcm;
mod routes;
mod utils;

pub use config::*;
pub use db::*;
pub use fcm::*;
pub use routes::*;
pub use utils::*;

#[derive(Clone)]
pub struct AppState {
    pub db: Database,
    pub http: Client,
    pub auth: Arc<CustomServiceAccount>,
    pub project_id: String,
}

fn local_ip() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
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
    };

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
