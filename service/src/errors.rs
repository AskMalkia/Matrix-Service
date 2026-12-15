pub type MatrixResult<T, E = MatrixError> = Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum MatrixError {
    #[error("GGUF error: {0}")]
    Gguf(String),
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    #[error("Chat error: {0}")]
    Chat(String),
    #[error("Chat error: {0}")]
    Tool(String),
}
