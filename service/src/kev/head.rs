use std::io::{Read, Seek};

use candle_core::{Device, Error, Result, Tensor, quantized::gguf_file};

use super::{
    model::md_f64,
    row::{QuestionKind, Row},
};

/// `cls.output` projects to 2 x `half` values. Verified against the model's
/// behaviour: the FIRST half is the query (`<|fim_suffix|>`) projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadOrder {
    QueryFirst,
    KeyFirst,
}

pub struct Head {
    /// [in = n_embd, out = 2 * half], contiguous.
    w_t: Tensor,
    /// [2 * half]
    b: Tensor,
    half: usize,
    temp_choice: f64,
    temp_score: f64,
    temp_noul: f64,
}

impl Head {
    pub fn from_gguf<R: Read + Seek>(
        content: &gguf_file::Content,
        rd: &mut R,
        dev: &Device,
    ) -> Result<Self> {
        let w = content
            .tensor(rd, "cls.output.weight", dev)?
            .dequantize(dev)?;
        let b = content
            .tensor(rd, "cls.output.bias", dev)?
            .dequantize(dev)?;
        let (out, _inp) = w.dims2()?;
        if out % 2 != 0 {
            return Err(Error::Msg(format!("cls.output width {out} is not even")));
        }
        Ok(Self {
            w_t: w.t()?.contiguous()?,
            b,
            half: out / 2,
            temp_choice: md_f64(content, "qwen35.decision.temperature.choice")?,
            temp_score: md_f64(content, "qwen35.decision.temperature.score")?,
            temp_noul: md_f64(content, "qwen35.decision.temperature.noul")?,
        })
    }

    /// The calibrated temperature stored in the model file.
    pub fn temperature(&self, kind: QuestionKind) -> f64 {
        match kind {
            QuestionKind::Choice => self.temp_choice,
            QuestionKind::Score => self.temp_score,
            QuestionKind::Noul => self.temp_noul,
        }
    }

    /// Raw option scores z_k = (W_k h_boxend_k + b_k) . (W_q h_suffix + b_q) / sqrt(half),
    /// BEFORE any temperature is applied.
    ///
    /// `hidden`: [n, n_embd] after the final norm. Row `i` of `hidden` is the
    /// hidden state of token `base + i` of the full row, so pass `base = 0`
    /// when `hidden` covers the whole row and `base = row.prefix_len` when it
    /// covers only the tokens after the cached prefix.
    pub fn logits(
        &self,
        hidden: &Tensor,
        row: &Row,
        base: usize,
        order: HeadOrder,
    ) -> Result<Vec<f64>> {
        if row.box_end.is_empty() {
            return Err(Error::Msg("question has no options".to_string()));
        }
        if row.decide < base || row.box_end.iter().any(|&p| p < base) {
            return Err(Error::Msg(
                "hidden states do not cover the option / decide positions".to_string(),
            ));
        }
        let n = hidden.dim(0)?;
        if row.decide - base >= n {
            return Err(Error::Msg(
                "decide position is outside the hidden states".to_string(),
            ));
        }

        let mut pos: Vec<u32> = Vec::with_capacity(row.box_end.len() + 1);
        pos.push((row.decide - base) as u32);
        pos.extend(row.box_end.iter().map(|&p| (p - base) as u32));
        let idx = Tensor::new(pos.as_slice(), hidden.device())?;

        let sel = hidden.index_select(&idx, 0)?; // [options + 1, n_embd]
        let proj = sel.matmul(&self.w_t)?.broadcast_add(&self.b)?; // [options + 1, 2 * half]
        let p = proj.to_vec2::<f32>()?;

        let (q_start, k_start) = match order {
            HeadOrder::QueryFirst => (0, self.half),
            HeadOrder::KeyFirst => (self.half, 0),
        };
        let q = &p[0][q_start..q_start + self.half];
        let scale = (self.half as f64).sqrt();

        Ok(p[1..]
            .iter()
            .map(|row_k| {
                let k = &row_k[k_start..k_start + self.half];
                let dot: f64 = k.iter().zip(q).map(|(a, b)| *a as f64 * *b as f64).sum();
                dot / scale
            })
            .collect())
    }

    /// softmax(z / temp). Lower temp = sharper, higher temp = softer. The
    /// ranking of the options never changes.
    pub fn softmax(z: &[f64], temp: f64) -> Vec<f64> {
        let t = if temp > 1e-6 { temp } else { 1e-6 };
        let scaled: Vec<f64> = z.iter().map(|v| v / t).collect();
        let m = scaled.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = scaled.iter().map(|v| (v - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|v| v / s).collect()
    }
}
