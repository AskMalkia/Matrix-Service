use serde::{Deserialize, Serialize};

pub const CHALLENGE_PATH: &str = "/auth/challenge";
pub const VERIFY_PATH: &str = "/auth/verify";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct ChallengeRequest {
    pub address: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct ChallengeResponse {
    pub nonce: String,
    pub message: String,
    pub expires_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct VerifyRequest {
    pub address: String,
    pub nonce: String,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct VerifyResponse {
    pub token: String,
    pub address: String,
    pub expires_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct ApiErrorBody {
    pub error: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub challenge_endpoint: Option<String>,
}

impl ApiErrorBody {
    pub fn new(error: impl Into<String>) -> Self {
        Self {
            error: error.into(),
            challenge_endpoint: None,
        }
    }

    pub fn unauthorized(error: impl Into<String>) -> Self {
        Self {
            error: error.into(),
            challenge_endpoint: Some(CHALLENGE_PATH.to_string()),
        }
    }
}

pub struct SiwsMessageFields<'a> {
    pub domain: &'a str,
    pub address: &'a str,
    pub statement: &'a str,
    pub uri: &'a str,
    pub chain_id: &'a str,
    pub nonce: &'a str,
    pub issued_at: &'a str,
    pub expiration_time: &'a str,
}

impl SiwsMessageFields<'_> {
    pub fn render(&self) -> String {
        format!(
            "{domain} wants you to sign in with your Solana account:\n\
             {address}\n\n\
             {statement}\n\n\
             URI: {uri}\n\
             Version: 1\n\
             Chain ID: {chain_id}\n\
             Nonce: {nonce}\n\
             Issued At: {issued_at}\n\
             Expiration Time: {expiration_time}",
            domain = self.domain,
            address = self.address,
            statement = self.statement,
            uri = self.uri,
            chain_id = self.chain_id,
            nonce = self.nonce,
            issued_at = self.issued_at,
            expiration_time = self.expiration_time,
        )
    }
}
