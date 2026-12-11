use crate::{AppState, db, fcm};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{MethodRouter, get, post},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::error;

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

pub fn router() -> Routes<AppState> {
    Routes::new()
        .route("GET", "/health", get(health))
        .route(
            "POST, DELETE",
            "/tokens",
            post(register_token).delete(delete_token),
        )
        .route("POST", "/notifications/send", post(send_notification))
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
