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
