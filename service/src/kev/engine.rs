use std::time::{Duration, Instant};

use crate::{MatrixError, MatrixResult};
use camino::{Utf8Path, Utf8PathBuf};
use tokenizers::Tokenizer;

use super::{
    head::{Head, HeadOrder},
    load_gguf::GgufMeta,
    model::{Backbone, ModelOptions, State},
    row::{
        BOX_END, BOX_START, FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX, QuestionKind, build_prefix,
        build_row, build_row_after,
    },
};

#[derive(Debug, Clone)]
pub struct OptionSpec {
    pub key: String,
    pub description: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Question {
    pub kind: QuestionKind,
    pub instructions: String,
    pub options: Vec<OptionSpec>,
}

impl Question {
    /// Pick one of several named options (description optional).
    pub fn choice(instructions: &str, options: &[(&str, Option<&str>)]) -> Self {
        Self {
            kind: QuestionKind::Choice,
            instructions: instructions.to_string(),
            options: options
                .iter()
                .map(|(k, d)| OptionSpec {
                    key: k.to_string(),
                    description: d.map(str::to_string),
                })
                .collect(),
        }
    }

    /// Ordered levels; each level is described by its text (may be empty).
    pub fn score(instructions: &str, levels: &[&str]) -> Self {
        Self {
            kind: QuestionKind::Score,
            instructions: instructions.to_string(),
            options: levels
                .iter()
                .enumerate()
                .map(|(i, d)| OptionSpec {
                    key: i.to_string(),
                    description: if d.is_empty() {
                        None
                    } else {
                        Some(d.to_string())
                    },
                })
                .collect(),
        }
    }

    /// Yes / no question; options are ordered [yes, no].
    pub fn noul(instructions: &str, yes: Option<&str>, no: Option<&str>) -> Self {
        Self {
            kind: QuestionKind::Noul,
            instructions: instructions.to_string(),
            options: vec![
                OptionSpec {
                    key: "true".to_string(),
                    description: yes.map(str::to_string),
                },
                OptionSpec {
                    key: "false".to_string(),
                    description: no.map(str::to_string),
                },
            ],
        }
    }

    /// Human readable label of option `i` (for printing).
    pub fn label(&self, i: usize) -> String {
        let o = &self.options[i];
        match self.kind {
            QuestionKind::Choice => o.key.clone(),
            QuestionKind::Noul => if o.key == "true" { "yes" } else { "no" }.to_string(),
            QuestionKind::Score => match o.description.as_deref() {
                Some(d) if !d.is_empty() => format!("{i}: {d}"),
                _ => i.to_string(),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct Answer {
    pub kind: QuestionKind,
    /// Probabilities at `temperature`.
    pub probs: Vec<f64>,
    /// Raw option scores before any temperature is applied.
    pub logits: Vec<f64>,
    /// Temperature that produced `probs`.
    pub temperature: f64,
    pub best: usize,
    pub confidence: f64,
    /// Score questions: sum_i i * p_i (0-based level index).
    pub expected_level: Option<f64>,
    /// Noul questions: probability of "yes".
    pub p_yes: Option<f64>,
    /// Length of the full row in tokens.
    pub tokens: usize,
    /// How many of those tokens were served from the cached state prefix.
    pub cached_tokens: usize,
    pub elapsed: Duration,
}

impl Answer {
    /// The same answer re-softmaxed at another temperature, without running
    /// the model again.
    pub fn probs_at(&self, temp: f64) -> Vec<f64> {
        Head::softmax(&self.logits, temp)
    }
}

/// A state document that has already been run through the model. Reuse it for
/// as many questions as you like with `Kev::decide_prepared`.
pub struct Prepared {
    prefix: Vec<u32>,
    st: State,
    pub elapsed: Duration,
}

impl Prepared {
    /// Tokens in the cached prefix (`<|fim_prefix|> state <|fim_middle|>`).
    pub fn tokens(&self) -> usize {
        self.prefix.len()
    }
}

fn option_text(kind: QuestionKind, o: &OptionSpec) -> String {
    let desc = o.description.as_deref().filter(|d| !d.is_empty());
    match kind {
        QuestionKind::Score => desc.unwrap_or("").to_string(),
        QuestionKind::Choice => match desc {
            Some(d) => format!("{}: {}", o.key, d),
            None => o.key.clone(),
        },
        QuestionKind::Noul => {
            let word = if o.key == "true" { "yes" } else { "no" };
            match desc {
                Some(d) => format!("{word}: {d}"),
                None => word.to_string(),
            }
        }
    }
}

fn chat_err(e: impl ToString) -> MatrixError {
    MatrixError::Chat(e.to_string())
}

fn finish(
    kind: QuestionKind,
    logits: Vec<f64>,
    temperature: f64,
    tokens: usize,
    cached_tokens: usize,
    elapsed: Duration,
) -> Answer {
    let probs = Head::softmax(&logits, temperature);
    let (best, confidence) =
        probs
            .iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |acc, (i, &p)| {
                if p > acc.1 { (i, p) } else { acc }
            });
    let expected_level = (kind == QuestionKind::Score)
        .then(|| probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum());
    let p_yes = (kind == QuestionKind::Noul).then(|| probs[0]);
    Answer {
        kind,
        probs,
        logits,
        temperature,
        best,
        confidence,
        expected_level,
        p_yes,
        tokens,
        cached_tokens,
        elapsed,
    }
}

/// The loaded model. Inference is synchronous and CPU bound (it spreads one
/// forward pass over threads itself), so from async code share it as
/// `Arc<Kev>` and call it inside `tokio::task::spawn_blocking`.
pub struct Kev {
    backbone: Backbone,
    head: Head,
    tok: Tokenizer,
    /// Which half of the head projection is the query (verified: QueryFirst).
    pub order: HeadOrder,
    /// `None` uses the calibrated temperature stored in the model file
    /// (about 2.35). `Some(t)` overrides it: lower values give sharper, more
    /// extreme probabilities (less honest about uncertainty), `Some(1.0)` is
    /// the raw model output.
    pub temperature: Option<f64>,
}

impl Kev {
    /// Loads Kev on a blocking thread, so the tokio runtime keeps serving
    /// requests while the weights are read.
    pub async fn load(path: impl Into<Utf8PathBuf>, opts: ModelOptions) -> MatrixResult<Self> {
        let path = path.into();
        tokio::task::spawn_blocking(move || Self::load_blocking(&path, &opts))
            .await
            .map_err(|e| MatrixError::Gguf(format!("Kev load task failed: {e}")))?
    }

    /// Loads Kev on the current thread. CPU and disk heavy: from async code
    /// call `Kev::load` instead.
    pub fn load_blocking(path: &Utf8Path, opts: &ModelOptions) -> MatrixResult<Self> {
        let meta = GgufMeta::open(path)?;
        // Plain tokenizer: user text can never become a delimiter token.
        let tok = meta.build_tokenizer(false)?;

        for (name, id) in [
            ("<|fim_prefix|>", FIM_PREFIX),
            ("<|fim_middle|>", FIM_MIDDLE),
            ("<|box_start|>", BOX_START),
            ("<|box_end|>", BOX_END),
            ("<|fim_suffix|>", FIM_SUFFIX),
        ] {
            match tok.token_to_id(name) {
                Some(x) if x == id => {}
                other => {
                    return Err(MatrixError::Tokenizer(format!(
                        "delimiter {name}: expected id {id}, vocabulary has {other:?}"
                    )));
                }
            }
        }

        let (backbone, head) = Backbone::load(path.as_std_path(), opts)
            .map_err(|e| MatrixError::Gguf(e.to_string()))?;

        Ok(Self {
            backbone,
            head,
            tok,
            order: HeadOrder::QueryFirst,
            temperature: None,
        })
    }

    pub fn describe(&self) -> &str {
        self.backbone.info()
    }

    /// The calibrated temperature stored in the model file for this kind.
    pub fn calibrated_temperature(&self, kind: QuestionKind) -> f64 {
        self.head.temperature(kind)
    }

    fn temp_for(&self, kind: QuestionKind) -> f64 {
        self.temperature
            .unwrap_or_else(|| self.head.temperature(kind))
    }

    fn encode(&self, s: &str) -> Result<Vec<u32>, String> {
        self.tok
            .encode(s, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| e.to_string())
    }

    fn texts(q: &Question) -> MatrixResult<Vec<String>> {
        if q.options.is_empty() {
            return Err(chat_err("question has no options"));
        }
        Ok(q.options.iter().map(|o| option_text(q.kind, o)).collect())
    }

    /// Runs the state document through the model once and keeps the resulting
    /// model state, so every question about it only pays for its own tokens.
    pub fn prepare(&self, state: &str) -> MatrixResult<Prepared> {
        let t0 = Instant::now();
        let enc = |s: &str| self.encode(s);
        let prefix = build_prefix(&enc, state).map_err(MatrixError::Tokenizer)?;
        let mut st = self.backbone.new_state();
        self.backbone
            .forward_with(&prefix, &mut st)
            .map_err(chat_err)?;
        Ok(Prepared {
            prefix,
            st,
            elapsed: t0.elapsed(),
        })
    }

    /// Answers one question on top of a prepared state.
    pub fn decide_prepared(&self, prep: &Prepared, q: &Question) -> MatrixResult<Answer> {
        let t0 = Instant::now();
        let texts = Self::texts(q)?;
        let enc = |s: &str| self.encode(s);
        let row = build_row_after(&enc, &prep.prefix, &q.instructions, &texts)
            .map_err(MatrixError::Tokenizer)?;

        // Each question continues from its OWN copy of the prefix state, so
        // questions can never influence one another.
        let mut st = prep.st.clone();
        let hidden = self
            .backbone
            .forward_with(&row.ids[row.prefix_len..], &mut st)
            .map_err(chat_err)?;
        let logits = self
            .head
            .logits(&hidden, &row, row.prefix_len, self.order)
            .map_err(chat_err)?;

        Ok(finish(
            q.kind,
            logits,
            self.temp_for(q.kind),
            row.ids.len(),
            row.prefix_len,
            t0.elapsed(),
        ))
    }

    /// Answers one question from scratch (no caching).
    pub fn decide(&self, state: &str, q: &Question) -> MatrixResult<Answer> {
        let t0 = Instant::now();
        let texts = Self::texts(q)?;
        let enc = |s: &str| self.encode(s);
        let row =
            build_row(&enc, state, &q.instructions, &texts).map_err(MatrixError::Tokenizer)?;

        let hidden = self.backbone.forward(&row.ids).map_err(chat_err)?;
        let logits = self
            .head
            .logits(&hidden, &row, 0, self.order)
            .map_err(chat_err)?;

        Ok(finish(
            q.kind,
            logits,
            self.temp_for(q.kind),
            row.ids.len(),
            0,
            t0.elapsed(),
        ))
    }

    /// Answers several questions about one state; the state is computed once.
    pub fn decide_all(&self, state: &str, qs: &[Question]) -> MatrixResult<Vec<Answer>> {
        let prep = self.prepare(state)?;
        qs.iter().map(|q| self.decide_prepared(&prep, q)).collect()
    }
}
