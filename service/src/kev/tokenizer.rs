use crate::{MatrixError, MatrixResult};
use ahash::AHashMap;
use tokenizers::{
    AddedToken, Tokenizer,
    decoders::byte_level::ByteLevel,
    models::bpe::BPE,
    normalizers::NFC,
    pre_tokenizers::{
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
    tokenizer::normalizer::SplitDelimiterBehavior,
};

/// Pre-tokenizer regex for GGUF `tokenizer.ggml.pre = "qwen35"`.
const QWEN35_REGEX: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn tok_err(error: impl ToString) -> MatrixError {
    MatrixError::Tokenizer(error.to_string())
}

/// Builds a BPE tokenizer from GGUF metadata.
///
/// * `pre` is the value of `tokenizer.ggml.pre` (selects the pre-tokenizer).
/// * `add_specials` registers control / user-defined tokens as special added
///   tokens. Pass `false` to get a plain tokenizer that never turns text such
///   as `<|fim_prefix|>` into a special token (needed for Kev rows).
pub fn build_tokenizer_from_metadata(
    tokens: &[String],
    merges: &[String],
    token_types: &[u32],
    pre: &str,
    add_specials: bool,
) -> MatrixResult<Tokenizer> {
    let vocab: AHashMap<String, u32> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), i as u32))
        .collect();

    let merges: Vec<(String, String)> = merges
        .iter()
        .filter_map(|m| {
            m.split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
        })
        .collect();

    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(false)
        .build()
        .map_err(tok_err)?;

    let mut tokenizer = Tokenizer::new(bpe);

    if pre == "qwen35" {
        tokenizer
            .with_normalizer(Some(NFC))
            .map_err(|error| MatrixError::Tokenizer(error.to_string()))?;
        let split = Split::new(
            SplitPattern::Regex(QWEN35_REGEX.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(tok_err)?;
        let pre_tokenizer = Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, true, false).into(),
        ]);
        tokenizer.with_pre_tokenizer(Some(pre_tokenizer));
    } else {
        // MiniCPM5 and other models that used this tokenizer before.
        let digits_regex = r"\p{N}{1,3}";
        let main_regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

        let pre_tokenizer = Sequence::new(vec![
            Split::new(
                SplitPattern::Regex(digits_regex.into()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(tok_err)?
            .into(),
            Split::new(
                SplitPattern::Regex(main_regex.into()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(tok_err)?
            .into(),
            ByteLevel::new(false, true, false).into(),
        ]);
        tokenizer.with_pre_tokenizer(Some(pre_tokenizer));
    }

    tokenizer.with_decoder(Some(ByteLevel::default()));

    if add_specials {
        // token_type 3 = Control, 4 = User Defined
        let mut special_tokens = Vec::<AddedToken>::new();
        for (i, &t_type) in token_types.iter().enumerate() {
            if t_type == 3 || t_type == 4 {
                special_tokens.push(AddedToken::from(tokens[i].clone(), true).normalized(false));
            }
        }
        tokenizer
            .add_special_tokens(special_tokens)
            .map_err(tok_err)?;
    }

    Ok(tokenizer)
}
