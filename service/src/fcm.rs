use gcp_auth::{CustomServiceAccount, TokenProvider};
use reqwest::Client;
use serde::Serialize;
use std::sync::Arc;

#[derive(Serialize)]
struct FcmRequest<'a> {
    message: FcmMessage<'a>,
}

#[derive(Serialize)]
struct FcmMessage<'a> {
    token: &'a str,
    notification: FcmNotification<'a>,
}

#[derive(Serialize)]
struct FcmNotification<'a> {
    title: &'a str,
    body: &'a str,
}

pub struct SendReport {
    pub sent: usize,
    pub failed: usize,
}

pub async fn send_to_tokens(
    http: &Client,
    auth: &Arc<CustomServiceAccount>,
    project_id: &str,
    tokens: &[String],
    title: &str,
    body: &str,
) -> Result<SendReport, gcp_auth::Error> {
    let oauth_token = auth
        .token(&["https://www.googleapis.com/auth/firebase.messaging"])
        .await?;

    let url = format!(
        "https://fcm.googleapis.com/v1/projects/{}/messages:send",
        project_id
    );

    let mut sent = 0usize;
    let mut failed = 0usize;

    for device_token in tokens {
        let payload = FcmRequest {
            message: FcmMessage {
                token: device_token,
                notification: FcmNotification { title, body },
            },
        };

        let resp = http
            .post(&url)
            .bearer_auth(oauth_token.as_str())
            .json(&payload)
            .send()
            .await;

        match resp {
            Ok(r) if r.status().is_success() => sent += 1,
            Ok(r) => {
                failed += 1;
                let status = r.status();
                let err_text = r.text().await.unwrap_or_default();
                tracing::error!("FCM error ({}): {}", status, err_text);
            }
            Err(e) => {
                failed += 1;
                tracing::error!("HTTP error sending to FCM: {}", e);
            }
        }
    }

    Ok(SendReport { sent, failed })
}
