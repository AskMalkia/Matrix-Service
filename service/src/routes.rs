use crate::{AppState, db, fcm, siws};
use axum::{
    Json, Router,
    extract::{Path as UrlPath, Query, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{MethodRouter, get, get_service, post},
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tower_http::services::{ServeDir, ServeFile};
use tracing::error;

use crate::{
    gecko::XStockRecord,
    signals::{RunReport, SignalError, StoredSignal},
};

const FAVICON_PATH: &str = "static/favicon.ico";
const STATIC_DIR: &str = "static";

/// How many stocks `/stocks/top` returns when no limit is given.
const DEFAULT_TOP_STOCKS: usize = 10;
/// Upper bound on `?limit=`, so one request cannot ask for the whole table.
const MAX_TOP_STOCKS: usize = 250;

/// How many past signals `/signals/{ticker}` returns when no limit is given.
const DEFAULT_SIGNAL_HISTORY: usize = 20;
const MAX_SIGNAL_HISTORY: usize = 500;

pub struct Routes<S = ()> {
    router: Router<S>,
    table: Vec<(&'static str, &'static str)>,
}

impl<S: Clone + Send + Sync + 'static> Routes<S> {
    pub fn new() -> Self {
        Self {
            router: Router::new(),
            table: Vec::new(),
        }
    }

    pub fn route(
        mut self,
        methods: &'static str,
        path: &'static str,
        handler: MethodRouter<S>,
    ) -> Self {
        self.table.push((methods, path));
        self.router = self.router.route(path, handler);
        self
    }

    pub fn static_file(self, path: &'static str, file_path: impl AsRef<Path>) -> Self {
        self.route("GET", path, get_service(ServeFile::new(file_path)))
    }

    pub fn static_dir_fallback(mut self, dir_path: impl AsRef<Path>) -> Self {
        self.router = self.router.fallback_service(ServeDir::new(dir_path));
        self
    }

    pub fn print(&self) {
        println!("Routes:");
        for (methods, path) in &self.table {
            println!("   >> {methods:<14} {path}");
        }
    }

    pub fn into_router(self) -> Router<S> {
        self.router
    }
}

#[derive(Deserialize)]
pub struct RegisterTokenRequest {
    pub device_id: String,
    pub token: String,
    pub platform: Option<String>,
}

#[derive(Deserialize)]
pub struct DeleteTokenRequest {
    pub token: String,
}

#[derive(Deserialize)]
pub struct SendNotificationRequest {
    pub title: String,
    pub body: String,
    pub token: Option<String>,
}

#[derive(Serialize)]
pub struct SendNotificationResponse {
    pub sent: usize,
    pub failed: usize,
}

/// `?limit=` on `/stocks/top`. Absent or out of range falls back to the
/// default, clamped to `MAX_TOP_STOCKS`.
#[derive(Deserialize)]
pub struct TopStocksQuery {
    pub limit: Option<usize>,
}

#[derive(Serialize)]
pub struct TopStocksResponse {
    pub count: usize,
    /// Largest market cap first.
    pub stocks: Vec<XStockRecord>,
}

/// `?limit=` on `/signals/{ticker}`.
#[derive(Deserialize)]
pub struct SignalHistoryQuery {
    pub limit: Option<usize>,
}

#[derive(Serialize)]
pub struct SignalsResponse {
    /// "loading", "ready" or "failed: ...".
    pub kev_status: String,
    /// `None` until a run has been stored.
    pub run_id: Option<i64>,
    pub created_at: Option<i64>,
    pub count: usize,
    /// Largest market cap first (latest run) or newest first (one ticker).
    pub signals: Vec<StoredSignal>,
}

impl SignalsResponse {
    fn new(kev_status: String, signals: Vec<StoredSignal>) -> Self {
        Self {
            kev_status,
            run_id: signals.first().map(|s| s.run_id),
            created_at: signals.first().map(|s| s.created_at),
            count: signals.len(),
            signals,
        }
    }
}

pub fn router() -> Routes<AppState> {
    Routes::new()
        .static_file("/favicon.ico", FAVICON_PATH)
        .route("GET", "/health", get(health))
        .route("GET", "/stocks/top", get(top_stocks))
        .route("GET", "/signals", get(latest_signals))
        .route("POST", "/signals/run", post(run_signals))
        .route("GET", "/signals/{ticker}", get(ticker_signals))
        .route("POST", "/auth/challenge", post(siws::challenge))
        .route("POST", "/auth/verify", post(siws::verify))
        .route(
            "POST, DELETE",
            "/tokens",
            post(register_token).delete(delete_token),
        )
        .route("POST", "/notifications/send", post(send_notification))
        .static_dir_fallback(STATIC_DIR)
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "OK",
        version: env!("CARGO_PKG_VERSION"),
    })
}

/// The stocks with the largest market cap, read from the `xstocks` table the
/// poller writes. Defaults to the top 10.
async fn top_stocks(
    State(state): State<AppState>,
    Query(query): Query<TopStocksQuery>,
) -> impl IntoResponse {
    let limit = query
        .limit
        .unwrap_or(DEFAULT_TOP_STOCKS)
        .clamp(1, MAX_TOP_STOCKS);

    match db::get_ordered_stocks(&state.db, limit).await {
        Ok(stocks) => (
            StatusCode::OK,
            Json(TopStocksResponse {
                count: stocks.len(),
                stocks,
            }),
        )
            .into_response(),
        Err(e) => {
            error!("Failed to query the top stocks from the database: {}", e);
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// Steps 6 to 8: news for the top stocks, Kev, then the `xstock_signals`
/// table. Answers when the run is done, within the configured budget
/// (150 s by default). One run at a time; a second call gets 409.
async fn run_signals(State(state): State<AppState>) -> Result<Json<RunReport>, SignalError> {
    state.signals.run(&state.db).await.map(Json)
}

/// Every signal of the most recent stored run.
async fn latest_signals(State(state): State<AppState>) -> impl IntoResponse {
    match db::load_latest_signals(&state.db).await {
        Ok(signals) => (
            StatusCode::OK,
            Json(SignalsResponse::new(state.signals.status(), signals)),
        )
            .into_response(),
        Err(e) => {
            error!("Failed to query the latest signals: {}", e);
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// Signal history for one underlying ticker, e.g. `/signals/NVDA`.
async fn ticker_signals(
    State(state): State<AppState>,
    UrlPath(ticker): UrlPath<String>,
    Query(query): Query<SignalHistoryQuery>,
) -> impl IntoResponse {
    let limit = query
        .limit
        .unwrap_or(DEFAULT_SIGNAL_HISTORY)
        .clamp(1, MAX_SIGNAL_HISTORY);

    match db::load_signals_for_ticker(&state.db, &ticker, limit).await {
        Ok(signals) => (
            StatusCode::OK,
            Json(SignalsResponse::new(state.signals.status(), signals)),
        )
            .into_response(),
        Err(e) => {
            error!("Failed to query signals for {}: {}", ticker, e);
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

async fn register_token(
    State(state): State<AppState>,
    Json(payload): Json<RegisterTokenRequest>,
) -> impl IntoResponse {
    let platform = payload.platform.unwrap_or_else(|| "android".to_string());

    match db::upsert_token(&state.db, &payload.device_id, &payload.token, &platform).await {
        Ok(_) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => {
            error!("Failed to upsert FCM token: {}", e);
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

async fn delete_token(
    State(state): State<AppState>,
    Json(payload): Json<DeleteTokenRequest>,
) -> impl IntoResponse {
    match db::delete_token(&state.db, &payload.token).await {
        Ok(_) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => {
            error!("Failed to delete FCM token: {}", e);
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

async fn send_notification(
    State(state): State<AppState>,
    Json(payload): Json<SendNotificationRequest>,
) -> impl IntoResponse {
    let tokens = match db::load_target_tokens(&state.db, payload.token.as_deref()).await {
        Ok(t) => t,
        Err(e) => {
            error!("Failed to query tokens from database: {}", e);
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
    };

    match fcm::send_to_tokens(
        &state.http,
        &state.auth,
        &state.project_id,
        &tokens,
        &payload.title,
        &payload.body,
    )
    .await
    {
        Ok(report) => (
            StatusCode::OK,
            Json(SendNotificationResponse {
                sent: report.sent,
                failed: report.failed,
            }),
        )
            .into_response(),
        Err(e) => {
            error!("Failed to send notifications: {}", e);
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}
