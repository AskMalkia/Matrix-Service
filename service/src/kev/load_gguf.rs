//! Reads what Kev needs from a GGUF file's metadata: the tokenizer.
//!
//! Uses candle's own GGUF reader (the same one `Backbone::load` uses), so the
//! module needs no separate GGUF crate. Only the header is parsed here; the
//! weights are loaded by `Backbone::load`.

use std::{fs::File, io::Cursor};

use crate::{MatrixError, MatrixResult};
use camino::Utf8Path;
use candle_core::quantized::gguf_file::{self, Value};
use memmap2::Mmap;
use tokenizers::Tokenizer;

use super::tokenizer::build_tokenizer_from_metadata;

fn gguf_err(e: impl ToString) -> MatrixError {
    MatrixError::Gguf(e.to_string())
}

/// The parsed GGUF header: metadata and tensor descriptions, no weights.
pub struct GgufMeta {
    content: gguf_file::Content,
}

impl GgufMeta {
    pub fn open(path: &Utf8Path) -> MatrixResult<Self> {
        let file = File::open(path).map_err(|e| gguf_err(format!("open {path}: {e}")))?;
        // SAFETY: the file is only read, and the mapping is dropped at the
        // end of this function, once the header has been copied out.
        let mmap =
            unsafe { Mmap::map(&file) }.map_err(|e| gguf_err(format!("mmap {path}: {e}")))?;
        let content = gguf_file::Content::read(&mut Cursor::new(&mmap[..])).map_err(gguf_err)?;
        Ok(Self { content })
    }

    pub fn str_value(&self, key: &str) -> Option<&str> {
        match self.content.metadata.get(key) {
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn array(&self, key: &str) -> MatrixResult<&Vec<Value>> {
        match self.content.metadata.get(key) {
            Some(Value::Array(a)) => Ok(a),
            _ => Err(gguf_err(format!("missing metadata array `{key}`"))),
        }
    }

    fn strings(&self, key: &str) -> MatrixResult<Vec<String>> {
        self.array(key)?
            .iter()
            .map(|v| match v {
                Value::String(s) => Ok(s.clone()),
                other => Err(gguf_err(format!("`{key}` holds a non-string: {other:?}"))),
            })
            .collect()
    }

    fn u32s(&self, key: &str) -> MatrixResult<Vec<u32>> {
        self.array(key)?
            .iter()
            .map(|v| {
                let n: Option<u32> = match v {
                    Value::U8(x) => Some(*x as u32),
                    Value::I8(x) => u32::try_from(*x).ok(),
                    Value::U16(x) => Some(*x as u32),
                    Value::I16(x) => u32::try_from(*x).ok(),
                    Value::U32(x) => Some(*x),
                    Value::I32(x) => u32::try_from(*x).ok(),
                    Value::U64(x) => u32::try_from(*x).ok(),
                    Value::I64(x) => u32::try_from(*x).ok(),
                    _ => None,
                };
                n.ok_or_else(|| gguf_err(format!("`{key}` holds a non-integer: {v:?}")))
            })
            .collect()
    }

    /// Builds the tokenizer from GGUF metadata. With `add_specials = false`
    /// control tokens are NOT registered as special added tokens, so user text
    /// can never be parsed into them.
    pub fn build_tokenizer(&self, add_specials: bool) -> MatrixResult<Tokenizer> {
        let tokens = self.strings("tokenizer.ggml.tokens")?;
        let merges = self.strings("tokenizer.ggml.merges")?;
        let token_types = self.u32s("tokenizer.ggml.token_type")?;
        let pre = self.str_value("tokenizer.ggml.pre").unwrap_or("");

        build_tokenizer_from_metadata(&tokens, &merges, &token_types, pre, add_specials)
    }
}
