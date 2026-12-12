use axum::{
    Json,
    extract::{FromRequestParts, State},
    http::{StatusCode, header, request::Parts},
    response::{IntoResponse, Response},
};
use ed25519_dalek::{Signature, VerifyingKey};
use jiff::{SignedDuration, Timestamp};
use matrix_common::siws::{
    ApiErrorBody, ChallengeRequest, ChallengeResponse, SiwsMessageFields, VerifyRequest,
    VerifyResponse,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
use tracing::error;
use turso::Database;

use crate::{AppState, db};

const MAX_PENDING_CHALLENGES: usize = 10_000;

#[derive(Clone)]
pub struct SiwsConfig {
    pub domain: String,
    pub uri: String,
    pub statement: String,
    pub chain_id: String,
    pub challenge_ttl: SignedDuration,
    pub session_ttl: SignedDuration,
}

pub struct Challenge {
    pub address: String,
    pub message: String,
    pub expires: Timestamp,
}

#[derive(Clone)]
pub struct Siws {
    pub config: Arc<SiwsConfig>,
    pub challenges: Arc<Mutex<HashMap<String, Challenge>>>,
}

pub enum AuthError {
    Unauthorized(&'static str),
    BadRequest(&'static str),
    Busy,
    Internal,
}

impl IntoResponse for AuthError {
    fn into_response(self) -> Response {
        match self {
            AuthError::Unauthorized(msg) => (
                StatusCode::UNAUTHORIZED,
                [(header::WWW_AUTHENTICATE, "Bearer")],
                Json(ApiErrorBody::unauthorized(msg)),
            )
                .into_response(),
            AuthError::BadRequest(msg) => {
                (StatusCode::BAD_REQUEST, Json(ApiErrorBody::new(msg))).into_response()
            }
            AuthError::Busy => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ApiErrorBody::new("too many pending challenges")),
            )
                .into_response(),
            AuthError::Internal => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiErrorBody::new("internal error")),
            )
                .into_response(),
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash_token(token: &str) -> String {
    blake3::hash(token.as_bytes()).to_hex().to_string()
}

fn now() -> Timestamp {
    let ts = Timestamp::now();
    Timestamp::from_second(ts.as_second()).unwrap_or(ts)
}

fn after(ts: Timestamp, ttl: SignedDuration) -> Timestamp {
    ts.checked_add(ttl).unwrap_or(Timestamp::MAX)
}

fn decode_fixed<const N: usize>(s: &str) -> Option<[u8; N]> {
    bs58::decode(s).into_vec().ok()?.try_into().ok()
}

impl Siws {
    pub fn new(config: SiwsConfig) -> Self {
        Self {
            config: Arc::new(config),
            challenges: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn issue_challenge(&self, address: &str) -> Result<ChallengeResponse, AuthError> {
        decode_fixed::<32>(address).ok_or(AuthError::BadRequest("invalid address"))?;

        let nonce = hex(&rand::random::<[u8; 16]>());
        let issued = now();
        let expires = after(issued, self.config.challenge_ttl);
        let expires_at = expires.to_string();

        let message = SiwsMessageFields {
            domain: &self.config.domain,
            address,
            statement: &self.config.statement,
            uri: &self.config.uri,
            chain_id: &self.config.chain_id,
            nonce: &nonce,
            issued_at: &issued.to_string(),
            expiration_time: &expires_at,
        }
        .render();

        let mut challenges = self.challenges.lock().unwrap();
        if challenges.len() >= MAX_PENDING_CHALLENGES {
            challenges.retain(|_, c| c.expires > issued);
            if challenges.len() >= MAX_PENDING_CHALLENGES {
                return Err(AuthError::Busy);
            }
        }
        challenges.insert(
            nonce.clone(),
            Challenge {
                address: address.to_string(),
                message: message.clone(),
                expires,
            },
        );

        Ok(ChallengeResponse {
            nonce,
            message,
            expires_at,
        })
    }

    async fn verify(
        &self,
        db: &Database,
        req: &VerifyRequest,
    ) -> Result<VerifyResponse, AuthError> {
        let challenge = self
            .challenges
            .lock()
            .unwrap()
            .remove(&req.nonce)
            .ok_or(AuthError::Unauthorized("unknown or already used nonce"))?;

        if challenge.expires <= Timestamp::now() {
            return Err(AuthError::Unauthorized("challenge expired"));
        }
        if challenge.address != req.address {
            return Err(AuthError::Unauthorized("address mismatch"));
        }

        let key_bytes =
            decode_fixed::<32>(&req.address).ok_or(AuthError::BadRequest("invalid address"))?;
        let sig_bytes = decode_fixed::<64>(&req.signature)
            .ok_or(AuthError::BadRequest("invalid signature encoding"))?;
        let key = VerifyingKey::from_bytes(&key_bytes)
            .map_err(|_| AuthError::BadRequest("invalid public key"))?;

        key.verify_strict(
            challenge.message.as_bytes(),
            &Signature::from_bytes(&sig_bytes),
        )
        .map_err(|_| AuthError::Unauthorized("signature verification failed"))?;

        let token = hex(&rand::random::<[u8; 32]>());
        let issued = now();
        let expires = after(issued, self.config.session_ttl);

        if let Err(e) = db::purge_expired_sessions(db, issued.as_second()).await {
            error!("Failed to purge expired SIWS sessions: {}", e);
        }

        db::insert_session(db, &hash_token(&token), &req.address, expires.as_second())
            .await
            .map_err(|e| {
                error!("Failed to store SIWS session: {}", e);
                AuthError::Internal
            })?;

        Ok(VerifyResponse {
            token,
            address: req.address.clone(),
            expires_at: expires.to_string(),
        })
    }

    async fn session_address(
        &self,
        db: &Database,
        token: &str,
    ) -> Result<Option<String>, AuthError> {
        db::load_session_address(db, &hash_token(token), Timestamp::now().as_second())
            .await
            .map_err(|e| {
                error!("Failed to load SIWS session: {}", e);
                AuthError::Internal
            })
    }
}

pub async fn challenge(
    State(state): State<AppState>,
    Json(req): Json<ChallengeRequest>,
) -> Result<Json<ChallengeResponse>, AuthError> {
    state.siws.issue_challenge(&req.address).map(Json)
}

pub async fn verify(
    State(state): State<AppState>,
    Json(req): Json<VerifyRequest>,
) -> Result<Json<VerifyResponse>, AuthError> {
    state.siws.verify(&state.db, &req).await.map(Json)
}

pub struct AuthedWallet(pub String);

impl FromRequestParts<AppState> for AuthedWallet {
    type Rejection = AuthError;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        let token = parts
            .headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .ok_or(AuthError::Unauthorized("missing bearer token"))?;

        state
            .siws
            .session_address(&state.db, token)
            .await?
            .map(AuthedWallet)
            .ok_or(AuthError::Unauthorized("invalid or expired session"))
    }
}
