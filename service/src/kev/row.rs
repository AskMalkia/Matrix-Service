pub const FIM_PREFIX: u32 = 248060;
pub const FIM_MIDDLE: u32 = 248061;
pub const BOX_START: u32 = 248049;
pub const BOX_END: u32 = 248050;
pub const FIM_SUFFIX: u32 = 248062;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionKind {
    Choice,
    Score,
    Noul,
}

/// One token row for one question:
/// `<|fim_prefix|> state <|fim_middle|> instructions (<|box_start|> option <|box_end|>)* <|fim_suffix|>`
///
/// The first `prefix_len` tokens (`<|fim_prefix|> state <|fim_middle|>`) are
/// identical for every question about the same state, so their model state can
/// be computed once and reused.
#[derive(Debug, Clone)]
pub struct Row {
    pub ids: Vec<u32>,
    /// Index of each option's `<|box_end|>` token (in the full row).
    pub box_end: Vec<usize>,
    /// Index of the final `<|fim_suffix|>` token (in the full row).
    pub decide: usize,
    /// Number of tokens shared by all questions about the same state.
    pub prefix_len: usize,
}

/// `<|fim_prefix|> state <|fim_middle|>`
pub fn build_prefix<E>(
    enc: &dyn Fn(&str) -> Result<Vec<u32>, E>,
    state: &str,
) -> Result<Vec<u32>, E> {
    let mut ids = vec![FIM_PREFIX];
    ids.extend(enc(state)?);
    ids.push(FIM_MIDDLE);
    Ok(ids)
}

/// Appends one question to an already built prefix.
pub fn build_row_after<E>(
    enc: &dyn Fn(&str) -> Result<Vec<u32>, E>,
    prefix: &[u32],
    instructions: &str,
    options: &[String],
) -> Result<Row, E> {
    let mut ids = prefix.to_vec();
    ids.extend(enc(instructions)?);
    let mut box_end = Vec::with_capacity(options.len());
    for o in options {
        ids.push(BOX_START);
        ids.extend(enc(o)?);
        box_end.push(ids.len());
        ids.push(BOX_END);
    }
    let decide = ids.len();
    ids.push(FIM_SUFFIX);
    Ok(Row {
        ids,
        box_end,
        decide,
        prefix_len: prefix.len(),
    })
}

pub fn build_row<E>(
    enc: &dyn Fn(&str) -> Result<Vec<u32>, E>,
    state: &str,
    instructions: &str,
    options: &[String],
) -> Result<Row, E> {
    let prefix = build_prefix(enc, state)?;
    build_row_after(enc, &prefix, instructions, options)
}
