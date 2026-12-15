//! Kev (system 1): a small decision model that reads a plain-text "state"
//! about one stock and answers a fixed set of multiple-choice questions.
//!
//! Model runtime (CPU, candle):
//! - `load_gguf`: tokenizer from the GGUF metadata
//! - `tokenizer`: BPE tokenizer builder
//! - `model`: the Qwen3.5-style backbone (DeltaNet + attention layers)
//! - `head`: the pointer head that scores each option
//! - `row`: the token layout of one question
//! - `engine`: `Kev`, `Question`, `Answer`
//!
//! Stock side:
//! - `sentiment`: Finnhub news and quotes plus a lexicon sentiment scorer
//! - `signal`: `XStockRecord` + news -> state text -> buy / sell / neutral

// Kev is a small library: the server uses only part of its API (no single
// `decide`, no raw logits), so the rest is allowed to sit unused.
#![allow(dead_code, unused_imports)]

mod engine;
mod head;
mod load_gguf;
mod model;
mod row;
mod sentiment;
mod signal;
mod tokenizer;

pub use engine::{Answer, Kev, OptionSpec, Prepared, Question};
pub use model::ModelOptions;
pub use row::QuestionKind;
pub use sentiment::{
    FinnhubClient, NewsItem, ScoredNews, Sentiment, SentimentLabel, StockQuote, analyze,
    finnhub_symbol, news_window,
};
pub use signal::{
    BriefConfig, HeadlineBrief, OptionProb, QuestionProbs, SignalConfig, SignalsOutput, StockBrief,
    TokenBrief, TradeAction, TradeSignal, avg_dollar_volume, classify, classify_all, company_name,
    trade_questions,
};
