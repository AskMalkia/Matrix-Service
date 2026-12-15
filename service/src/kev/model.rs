use std::{fs::File, io::Cursor, path::Path};

use candle_core::{
    D, Device, Error, Module, Result, Tensor,
    quantized::{GgmlDType, QMatMul, gguf_file},
};
use memmap2::Mmap;

use super::head::Head;

#[derive(Debug, Clone, Default)]
pub struct ModelOptions {
    /// `Some(true)`: add 1 to every RMSNorm weight (zero-centered storage).
    /// `None`: auto-detect from the weights.
    pub norm_plus_one: Option<bool>,
    /// `Some(true)`: `ssm_a` holds A_log (A = -exp(A_log)). `Some(false)`: it
    /// already holds A. `None`: auto-detect (all values negative => already A).
    pub ssm_a_is_log: Option<bool>,
}

// ---------------------------------------------------------------------------
// small math helpers
// ---------------------------------------------------------------------------

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn l2norm(x: &mut [f32]) {
    let n: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (n + 1e-6).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn head_rms_norm(x: &mut [f32], hd: usize, w: &[f32], eps: f32) {
    for chunk in x.chunks_mut(hd) {
        let ms = chunk.iter().map(|v| v * v).sum::<f32>() / hd as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for (v, wd) in chunk.iter_mut().zip(w) {
            *v = *v * inv * *wd;
        }
    }
}

fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = ms.affine(1.0, eps)?.sqrt()?.recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(w)
}

fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    let s = e.sum_keepdim(D::Minus1)?;
    e.broadcast_div(&s)
}

fn repeat_kv(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (nkv, seq, hd) = x.dims3()?;
    x.unsqueeze(1)?
        .expand((nkv, rep, seq, hd))?
        .contiguous()?
        .reshape((nkv * rep, seq, hd))
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e: i32 = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp + 127 - 15) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Reads a numeric GGUF metadata value.
pub(crate) fn md_f64(c: &gguf_file::Content, key: &str) -> Result<f64> {
    use gguf_file::Value as V;
    let v = c
        .metadata
        .get(key)
        .ok_or_else(|| Error::Msg(format!("missing metadata `{key}`")))?;
    Ok(match v {
        V::U8(x) => *x as f64,
        V::I8(x) => *x as f64,
        V::U16(x) => *x as f64,
        V::I16(x) => *x as f64,
        V::U32(x) => *x as f64,
        V::I32(x) => *x as f64,
        V::U64(x) => *x as f64,
        V::I64(x) => *x as f64,
        V::F32(x) => *x as f64,
        V::F64(x) => *x,
        other => {
            return Err(Error::Msg(format!(
                "metadata `{key}` is not numeric: {other:?}"
            )));
        }
    })
}

fn md_usize(c: &gguf_file::Content, key: &str) -> Result<usize> {
    Ok(md_f64(c, key)? as usize)
}

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Cfg {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rot_dim: usize,
    rope_theta: f64,
    eps: f32,
    conv_kernel: usize,
    /// key head dim (ssm.state_size)
    dk: usize,
    /// key head count (ssm.group_count)
    hk: usize,
    /// value head count (ssm.time_step_rank)
    hv: usize,
    /// value head dim (ssm.inner_size / hv)
    dv: usize,
}

impl Cfg {
    fn from_gguf(c: &gguf_file::Content) -> Result<Self> {
        match c.metadata.get("general.architecture") {
            Some(gguf_file::Value::String(s)) if s == "qwen35" => {}
            other => {
                return Err(Error::Msg(format!(
                    "unsupported architecture {other:?}, expected \"qwen35\""
                )));
            }
        }
        let hv = md_usize(c, "qwen35.ssm.time_step_rank")?;
        let hk = md_usize(c, "qwen35.ssm.group_count")?;
        let inner = md_usize(c, "qwen35.ssm.inner_size")?;
        if hk == 0 || hv == 0 || hv % hk != 0 || inner % hv != 0 {
            return Err(Error::Msg(format!(
                "inconsistent ssm dims: hk={hk} hv={hv} inner={inner}"
            )));
        }
        Ok(Self {
            n_layer: md_usize(c, "qwen35.block_count")?,
            n_embd: md_usize(c, "qwen35.embedding_length")?,
            n_head: md_usize(c, "qwen35.attention.head_count")?,
            n_head_kv: md_usize(c, "qwen35.attention.head_count_kv")?,
            head_dim: md_usize(c, "qwen35.attention.key_length")?,
            rot_dim: md_usize(c, "qwen35.rope.dimension_count")?,
            rope_theta: md_f64(c, "qwen35.rope.freq_base")?,
            eps: md_f64(c, "qwen35.attention.layer_norm_rms_epsilon")? as f32,
            conv_kernel: md_usize(c, "qwen35.ssm.conv_kernel")?,
            dk: md_usize(c, "qwen35.ssm.state_size")?,
            hk,
            hv,
            dv: inner / hv,
        })
    }

    /// Width of the DeltaNet q|k|v projection (and of its causal conv).
    fn conv_channels(&self) -> usize {
        2 * self.hk * self.dk + self.hv * self.dv
    }
}

// ---------------------------------------------------------------------------
// recurrent / cached state (snapshot after a shared prefix, clone per question)
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum LayerState {
    /// DeltaNet: the last (kernel - 1) pre-conv qkv rows, plus the recurrent
    /// matrix S for every value head ([hv][dk][dv]).
    Delta { conv: Vec<f32>, s: Vec<f32> },
    /// Full attention: post-norm, post-RoPE keys and values, [t][kv_head][head_dim].
    Attn { k: Vec<f32>, v: Vec<f32> },
}

/// Everything the model remembers about the tokens it has already processed.
#[derive(Clone)]
pub struct State {
    len: usize,
    layers: Vec<LayerState>,
}

impl State {
    /// Number of tokens already processed.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

// ---------------------------------------------------------------------------
// token embedding read straight from the mmap (never dequantized as a whole)
// ---------------------------------------------------------------------------

struct Embedding {
    mmap: Mmap,
    base: usize,
    dtype: GgmlDType,
    n_vocab: usize,
    n_embd: usize,
    row_bytes: usize,
}

impl Embedding {
    fn new(c: &gguf_file::Content, mmap: Mmap) -> Result<Self> {
        let info = c
            .tensor_infos
            .get("token_embd.weight")
            .ok_or_else(|| Error::Msg("missing token_embd.weight".to_string()))?;
        let dims = info.shape.dims();
        if dims.len() != 2 {
            return Err(Error::Msg("token_embd.weight is not 2-D".to_string()));
        }
        let (n_vocab, n_embd) = (dims[0], dims[1]);
        let dtype = info.ggml_dtype;
        let row_bytes = match dtype {
            GgmlDType::Q8_0 => {
                if n_embd % 32 != 0 {
                    return Err(Error::Msg("n_embd is not a multiple of 32".to_string()));
                }
                n_embd / 32 * 34
            }
            GgmlDType::F16 => n_embd * 2,
            GgmlDType::F32 => n_embd * 4,
            other => {
                return Err(Error::Msg(format!(
                    "token_embd.weight dtype {other:?} not supported (use Q8_0, F16 or F32)"
                )));
            }
        };
        let base = (c.tensor_data_offset + info.offset) as usize;
        if base + n_vocab * row_bytes > mmap.len() {
            return Err(Error::Msg(
                "token_embd.weight extends past end of file".to_string(),
            ));
        }
        Ok(Self {
            mmap,
            base,
            dtype,
            n_vocab,
            n_embd,
            row_bytes,
        })
    }

    fn fill(&self, id: usize, out: &mut [f32]) -> Result<()> {
        if id >= self.n_vocab {
            return Err(Error::Msg(format!("token id {id} out of range")));
        }
        let start = self.base + id * self.row_bytes;
        let data = &self.mmap[start..start + self.row_bytes];
        match self.dtype {
            GgmlDType::Q8_0 => {
                for b in 0..self.n_embd / 32 {
                    let blk = &data[b * 34..(b + 1) * 34];
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for i in 0..32 {
                        out[b * 32 + i] = d * (blk[2 + i] as i8) as f32;
                    }
                }
            }
            GgmlDType::F16 => {
                for i in 0..self.n_embd {
                    out[i] = f16_to_f32(u16::from_le_bytes([data[2 * i], data[2 * i + 1]]));
                }
            }
            GgmlDType::F32 => {
                for i in 0..self.n_embd {
                    out[i] = f32::from_le_bytes([
                        data[4 * i],
                        data[4 * i + 1],
                        data[4 * i + 2],
                        data[4 * i + 3],
                    ]);
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// layers
// ---------------------------------------------------------------------------

struct Ffn {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
}

impl Ffn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(x)?.silu()?;
        let u = self.up.forward(x)?;
        self.down.forward(&(&g * &u)?)
    }
}

struct DeltaLayer {
    attn_norm: Tensor,
    post_norm: Tensor,
    qkv: QMatMul,
    gate: QMatMul,
    alpha: QMatMul,
    beta: QMatMul,
    /// conv taps transposed to [kernel][channels]
    conv_t: Vec<f32>,
    /// A (negative), one per value head
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
    out: QMatMul,
    ffn: Ffn,
}

struct AttnLayer {
    attn_norm: Tensor,
    post_norm: Tensor,
    q: QMatMul,
    k: QMatMul,
    v: QMatMul,
    o: QMatMul,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn: Ffn,
}

enum Layer {
    Delta(DeltaLayer),
    Attn(AttnLayer),
}

struct Scan<'a> {
    /// tokens in this chunk
    seq: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    ch: usize,
    key_dim: usize,
    mixed: &'a [f32],
    z: &'a [f32],
    alpha: &'a [f32],
    beta: &'a [f32],
    a: &'a [f32],
    dt: &'a [f32],
    norm_w: &'a [f32],
    eps: f32,
}

impl Scan<'_> {
    /// Gated delta rule for one value head over this chunk, starting from the
    /// recurrent matrix `s_init`. Returns (outputs [seq * dv] after the gated
    /// RMSNorm, final recurrent matrix).
    fn run_head(&self, h: usize, s_init: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (dk, dv, hv) = (self.dk, self.dv, self.hv);
        let kh = h / (hv / self.hk);
        let q_scale = 1.0 / (dk as f32).sqrt();

        let mut s = s_init.to_vec(); // S[i * dv + j]
        let mut q = vec![0f32; dk];
        let mut k = vec![0f32; dk];
        let mut kvm = vec![0f32; dv];
        let mut delta = vec![0f32; dv];
        let mut o = vec![0f32; dv];
        let mut out = vec![0f32; self.seq * dv];

        for t in 0..self.seq {
            let row = &self.mixed[t * self.ch..(t + 1) * self.ch];
            q.copy_from_slice(&row[kh * dk..(kh + 1) * dk]);
            k.copy_from_slice(&row[self.key_dim + kh * dk..self.key_dim + (kh + 1) * dk]);
            let v = &row[2 * self.key_dim + h * dv..2 * self.key_dim + (h + 1) * dv];

            l2norm(&mut q);
            l2norm(&mut k);
            for x in q.iter_mut() {
                *x *= q_scale;
            }

            let g = self.a[h] * softplus(self.alpha[t * hv + h] + self.dt[h]);
            let decay = g.exp();
            let b = sigmoid(self.beta[t * hv + h]);

            for x in s.iter_mut() {
                *x *= decay;
            }

            kvm.fill(0.0);
            for i in 0..dk {
                let ki = k[i];
                let r = &s[i * dv..(i + 1) * dv];
                for j in 0..dv {
                    kvm[j] += r[j] * ki;
                }
            }
            for j in 0..dv {
                delta[j] = (v[j] - kvm[j]) * b;
            }

            o.fill(0.0);
            for i in 0..dk {
                let ki = k[i];
                let qi = q[i];
                let r = &mut s[i * dv..(i + 1) * dv];
                for j in 0..dv {
                    r[j] += ki * delta[j];
                    o[j] += r[j] * qi;
                }
            }

            let ms = o.iter().map(|x| x * x).sum::<f32>() / dv as f32;
            let inv = 1.0 / (ms + self.eps).sqrt();
            let zrow = &self.z[t * hv * dv + h * dv..t * hv * dv + (h + 1) * dv];
            for j in 0..dv {
                out[t * dv + j] = o[j] * inv * self.norm_w[j] * silu(zrow[j]);
            }
        }
        (out, s)
    }
}

impl DeltaLayer {
    /// Processes the `n` new tokens in `h`, continuing from (and updating) the
    /// conv history `conv` and the recurrent matrices `s`.
    fn mix(&self, h: &Tensor, cfg: &Cfg, conv: &mut Vec<f32>, s: &mut Vec<f32>) -> Result<Tensor> {
        let dev = h.device().clone();
        let n = h.dim(0)?;
        let (hk, hv, dk, dv) = (cfg.hk, cfg.hv, cfg.dk, cfg.dv);
        let key_dim = hk * dk;
        let ch = 2 * key_dim + hv * dv;
        let kk = cfg.conv_kernel;
        let km1 = kk - 1;
        let dkdv = dk * dv;

        if conv.len() != km1 * ch || s.len() != hv * dkdv {
            return Err(Error::Msg("DeltaNet state has the wrong size".to_string()));
        }

        let qkv = self.qkv.forward(h)?.flatten_all()?.to_vec1::<f32>()?;
        let z = self.gate.forward(h)?.flatten_all()?.to_vec1::<f32>()?;
        let alpha = self.alpha.forward(h)?.flatten_all()?.to_vec1::<f32>()?;
        let beta = self.beta.forward(h)?.flatten_all()?.to_vec1::<f32>()?;
        if qkv.len() != n * ch || z.len() != n * hv * dv || alpha.len() != n * hv {
            return Err(Error::Msg(
                "unexpected DeltaNet projection widths".to_string(),
            ));
        }

        // Causal depthwise conv over [history rows; new rows] + SiLU.
        // Output row t uses extended rows t .. t + kk - 1 (oldest -> newest).
        let mut ext = Vec::with_capacity((km1 + n) * ch);
        ext.extend_from_slice(conv);
        ext.extend_from_slice(&qkv);

        let mut mixed = vec![0f32; n * ch];
        for t in 0..n {
            let row = &mut mixed[t * ch..(t + 1) * ch];
            for j in 0..kk {
                let x = &ext[(t + j) * ch..(t + j + 1) * ch];
                let w = &self.conv_t[j * ch..(j + 1) * ch];
                for c in 0..ch {
                    row[c] += w[c] * x[c];
                }
            }
            for v in row.iter_mut() {
                *v = silu(*v);
            }
        }
        // New history = the last (kk - 1) extended rows.
        *conv = ext[n * ch..].to_vec();

        let scan = Scan {
            seq: n,
            hk,
            hv,
            dk,
            dv,
            ch,
            key_dim,
            mixed: &mixed,
            z: &z,
            alpha: &alpha,
            beta: &beta,
            a: &self.a,
            dt: &self.dt_bias,
            norm_w: &self.norm_w,
            eps: cfg.eps,
        };

        let s_in: &[f32] = &s[..];
        let results: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..hv)
                .map(|h| {
                    let sref = &scan;
                    let s0 = &s_in[h * dkdv..(h + 1) * dkdv];
                    sc.spawn(move || sref.run_head(h, s0))
                })
                .collect();
            handles
                .into_iter()
                .map(|j| j.join().expect("DeltaNet scan thread panicked"))
                .collect()
        });

        let mut merged = vec![0f32; n * hv * dv];
        for (h, (o, s_final)) in results.iter().enumerate() {
            s[h * dkdv..(h + 1) * dkdv].copy_from_slice(s_final);
            for t in 0..n {
                let dst = t * hv * dv + h * dv;
                merged[dst..dst + dv].copy_from_slice(&o[t * dv..(t + 1) * dv]);
            }
        }
        let merged = Tensor::from_vec(merged, (n, hv * dv), &dev)?;
        self.out.forward(&merged)
    }
}

struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl Rope {
    /// Tables for absolute positions 0 .. positions.
    fn new(positions: usize, rot: usize, theta: f64) -> Self {
        let half = rot / 2;
        let mut cos = vec![0f32; positions * half];
        let mut sin = vec![0f32; positions * half];
        for t in 0..positions {
            for j in 0..half {
                let freq = theta.powf(-(2.0 * j as f64) / rot as f64);
                let ang = t as f64 * freq;
                cos[t * half + j] = ang.cos() as f32;
                sin[t * half + j] = ang.sin() as f32;
            }
        }
        Self { cos, sin, half }
    }

    /// Rotates the first `2 * half` dims of every head (pairs j and j + half).
    /// Token `t` of `x` sits at absolute position `pos0 + t`.
    fn apply(&self, x: &mut [f32], n: usize, heads: usize, hd: usize, pos0: usize) {
        for t in 0..n {
            for h in 0..heads {
                let base = (t * heads + h) * hd;
                for j in 0..self.half {
                    let c = self.cos[(pos0 + t) * self.half + j];
                    let s = self.sin[(pos0 + t) * self.half + j];
                    let x0 = x[base + j];
                    let x1 = x[base + j + self.half];
                    x[base + j] = x0 * c - x1 * s;
                    x[base + j + self.half] = x1 * c + x0 * s;
                }
            }
        }
    }
}

impl AttnLayer {
    /// Processes the `n` new tokens in `h` at absolute positions `pos0 ..`,
    /// attending to the cached keys/values plus the new ones.
    fn mix(
        &self,
        h: &Tensor,
        cfg: &Cfg,
        rope: &Rope,
        mask: &Tensor,
        kc: &mut Vec<f32>,
        vc: &mut Vec<f32>,
        pos0: usize,
    ) -> Result<Tensor> {
        let dev = h.device().clone();
        let n = h.dim(0)?;
        let (nh, nkv, hd) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);

        if kc.len() != pos0 * nkv * hd || vc.len() != kc.len() {
            return Err(Error::Msg("attention cache has the wrong size".to_string()));
        }

        let qg = self.q.forward(h)?.flatten_all()?.to_vec1::<f32>()?;
        let kf = self.k.forward(h)?.flatten_all()?.to_vec1::<f32>()?;
        let vf = self.v.forward(h)?.flatten_all()?.to_vec1::<f32>()?;
        if qg.len() != n * nh * 2 * hd || kf.len() != n * nkv * hd || vf.len() != kf.len() {
            return Err(Error::Msg(
                "unexpected attention projection widths".to_string(),
            ));
        }

        // q projection is [head][q(hd) | gate(hd)] per token
        let mut q = vec![0f32; n * nh * hd];
        let mut gate = vec![0f32; n * nh * hd];
        for t in 0..n {
            for hh in 0..nh {
                let src = (t * nh + hh) * 2 * hd;
                let dst = (t * nh + hh) * hd;
                q[dst..dst + hd].copy_from_slice(&qg[src..src + hd]);
                gate[dst..dst + hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
            }
        }
        let mut k = kf;

        head_rms_norm(&mut q, hd, &self.q_norm, cfg.eps);
        head_rms_norm(&mut k, hd, &self.k_norm, cfg.eps);
        rope.apply(&mut q, n, nh, hd, pos0);
        rope.apply(&mut k, n, nkv, hd, pos0);

        kc.extend_from_slice(&k);
        vc.extend_from_slice(&vf);
        let total = pos0 + n;

        let q = Tensor::from_vec(q, (n, nh, hd), &dev)?
            .transpose(0, 1)?
            .contiguous()?; // [nh, n, hd]
        let kt = Tensor::from_slice(&kc[..], (total, nkv, hd), &dev)?
            .transpose(0, 1)?
            .contiguous()?; // [nkv, total, hd]
        let vt = Tensor::from_slice(&vc[..], (total, nkv, hd), &dev)?
            .transpose(0, 1)?
            .contiguous()?;
        let rep = nh / nkv;
        let kt = repeat_kv(&kt, rep)?; // [nh, total, hd]
        let vt = repeat_kv(&vt, rep)?;

        let scale = 1.0 / (hd as f64).sqrt();
        let scores = q
            .matmul(&kt.transpose(1, 2)?.contiguous()?)? // [nh, n, total]
            .affine(scale, 0.0)?
            .broadcast_add(mask)?; // mask: [n, total]
        let probs = softmax_last(&scores)?;
        let ctx = probs.matmul(&vt)?; // [nh, n, hd]
        let mut ctx = ctx
            .transpose(0, 1)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?; // [n, nh * hd]
        for (o, g) in ctx.iter_mut().zip(gate.iter()) {
            *o *= sigmoid(*g);
        }
        let ctx = Tensor::from_vec(ctx, (n, nh * hd), &dev)?;
        self.o.forward(&ctx)
    }
}

// ---------------------------------------------------------------------------
// loader
// ---------------------------------------------------------------------------

struct Loader<'a> {
    c: &'a gguf_file::Content,
    rd: Cursor<&'a [u8]>,
    dev: Device,
}

impl Loader<'_> {
    fn has(&self, name: &str) -> bool {
        self.c.tensor_infos.contains_key(name)
    }

    fn qmm(&mut self, name: &str) -> Result<QMatMul> {
        let qt = self.c.tensor(&mut self.rd, name, &self.dev)?;
        QMatMul::from_qtensor(qt)
    }

    fn tensor(&mut self, name: &str) -> Result<Tensor> {
        self.c
            .tensor(&mut self.rd, name, &self.dev)?
            .dequantize(&self.dev)
    }

    fn vec(&mut self, name: &str) -> Result<Vec<f32>> {
        self.tensor(name)?.flatten_all()?.to_vec1::<f32>()
    }

    fn norm_vec(&mut self, name: &str, plus1: bool) -> Result<Vec<f32>> {
        let mut v = self.vec(name)?;
        if plus1 {
            for x in v.iter_mut() {
                *x += 1.0;
            }
        }
        Ok(v)
    }

    fn norm_tensor(&mut self, name: &str, plus1: bool) -> Result<Tensor> {
        let v = self.norm_vec(name, plus1)?;
        let n = v.len();
        Tensor::from_vec(v, n, &self.dev)
    }

    fn ffn(&mut self, p: &str) -> Result<Ffn> {
        Ok(Ffn {
            gate: self.qmm(&format!("{p}ffn_gate.weight"))?,
            up: self.qmm(&format!("{p}ffn_up.weight"))?,
            down: self.qmm(&format!("{p}ffn_down.weight"))?,
        })
    }
}

// ---------------------------------------------------------------------------
// backbone
// ---------------------------------------------------------------------------

pub struct Backbone {
    cfg: Cfg,
    emb: Embedding,
    layers: Vec<Layer>,
    out_norm: Tensor,
    dev: Device,
    info: String,
}

impl Backbone {
    pub fn info(&self) -> &str {
        &self.info
    }

    /// Loads the backbone and the pointer head from one GGUF file (CPU).
    pub fn load(path: &Path, opts: &ModelOptions) -> Result<(Self, Head)> {
        let dev = Device::Cpu;
        let file =
            File::open(path).map_err(|e| Error::Msg(format!("open {}: {e}", path.display())))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| Error::Msg(format!("mmap {}: {e}", path.display())))?;

        let content = gguf_file::Content::read(&mut Cursor::new(&mmap[..]))?;
        let cfg = Cfg::from_gguf(&content)?;

        let (layers, out_norm, head, plus1, norm_mean, a_is_log, n_delta) = {
            let mut ld = Loader {
                c: &content,
                rd: Cursor::new(&mmap[..]),
                dev: dev.clone(),
            };

            // RMSNorm weight convention
            let mut norm_mean = f32::NAN;
            let plus1 = match opts.norm_plus_one {
                Some(v) => v,
                None => {
                    let a = ld.vec("blk.0.attn_norm.weight")?;
                    let b = ld.vec("output_norm.weight")?;
                    let sum: f32 = a.iter().chain(b.iter()).sum();
                    norm_mean = sum / (a.len() + b.len()) as f32;
                    norm_mean < 0.5
                }
            };

            let mut a_log: Option<bool> = opts.ssm_a_is_log;
            let mut layers = Vec::with_capacity(cfg.n_layer);
            let mut n_delta = 0usize;

            for i in 0..cfg.n_layer {
                let p = format!("blk.{i}.");
                let attn_norm = ld.norm_tensor(&format!("{p}attn_norm.weight"), plus1)?;
                let post_norm = ld.norm_tensor(&format!("{p}post_attention_norm.weight"), plus1)?;
                let ffn = ld.ffn(&p)?;

                if ld.has(&format!("{p}ssm_a")) {
                    n_delta += 1;
                    let raw = ld.vec(&format!("{p}ssm_a"))?;
                    let is_log = *a_log.get_or_insert_with(|| !raw.iter().all(|v| *v < 0.0));
                    let a: Vec<f32> = if is_log {
                        raw.iter().map(|v| -v.exp()).collect()
                    } else {
                        raw
                    };

                    let conv = ld.vec(&format!("{p}ssm_conv1d.weight"))?; // [channels][kernel]
                    let kk = cfg.conv_kernel;
                    let ch = conv.len() / kk;
                    let mut conv_t = vec![0f32; kk * ch];
                    for c in 0..ch {
                        for j in 0..kk {
                            conv_t[j * ch + c] = conv[c * kk + j];
                        }
                    }

                    layers.push(Layer::Delta(DeltaLayer {
                        attn_norm,
                        post_norm,
                        qkv: ld.qmm(&format!("{p}attn_qkv.weight"))?,
                        gate: ld.qmm(&format!("{p}attn_gate.weight"))?,
                        alpha: ld.qmm(&format!("{p}ssm_alpha.weight"))?,
                        beta: ld.qmm(&format!("{p}ssm_beta.weight"))?,
                        conv_t,
                        a,
                        dt_bias: ld.vec(&format!("{p}ssm_dt.bias"))?,
                        norm_w: ld.vec(&format!("{p}ssm_norm.weight"))?,
                        out: ld.qmm(&format!("{p}ssm_out.weight"))?,
                        ffn,
                    }));
                } else {
                    layers.push(Layer::Attn(AttnLayer {
                        attn_norm,
                        post_norm,
                        q: ld.qmm(&format!("{p}attn_q.weight"))?,
                        k: ld.qmm(&format!("{p}attn_k.weight"))?,
                        v: ld.qmm(&format!("{p}attn_v.weight"))?,
                        o: ld.qmm(&format!("{p}attn_output.weight"))?,
                        q_norm: ld.norm_vec(&format!("{p}attn_q_norm.weight"), plus1)?,
                        k_norm: ld.norm_vec(&format!("{p}attn_k_norm.weight"), plus1)?,
                        ffn,
                    }));
                }
            }

            let out_norm = ld.norm_tensor("output_norm.weight", plus1)?;
            let head = Head::from_gguf(&content, &mut ld.rd, &dev)?;
            (
                layers,
                out_norm,
                head,
                plus1,
                norm_mean,
                a_log.unwrap_or(false),
                n_delta,
            )
        };

        let emb = Embedding::new(&content, mmap)?;
        if emb.n_embd != cfg.n_embd {
            return Err(Error::Msg(
                "token_embd width differs from embedding_length".to_string(),
            ));
        }

        let info = format!(
            "layers={} (deltanet={}, attention={}) n_embd={} | norm_plus_one={} (auto mean {:.3}) | ssm_a_is_log={}",
            cfg.n_layer,
            n_delta,
            cfg.n_layer - n_delta,
            cfg.n_embd,
            plus1,
            norm_mean,
            a_is_log
        );

        Ok((
            Self {
                cfg,
                emb,
                layers,
                out_norm,
                dev,
                info,
            },
            head,
        ))
    }

    /// A fresh, empty state (no tokens processed yet).
    pub fn new_state(&self) -> State {
        let ch = self.cfg.conv_channels();
        let km1 = self.cfg.conv_kernel - 1;
        let s_len = self.cfg.hv * self.cfg.dk * self.cfg.dv;
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                Layer::Delta(_) => LayerState::Delta {
                    conv: vec![0f32; km1 * ch],
                    s: vec![0f32; s_len],
                },
                Layer::Attn(_) => LayerState::Attn {
                    k: Vec::new(),
                    v: Vec::new(),
                },
            })
            .collect();
        State { len: 0, layers }
    }

    /// Hidden states after the final norm for a whole sequence from scratch.
    pub fn forward(&self, ids: &[u32]) -> Result<Tensor> {
        let mut st = self.new_state();
        self.forward_with(ids, &mut st)
    }

    /// Processes `ids` as the continuation of the tokens already in `st`
    /// (which is updated in place) and returns the hidden states of just these
    /// tokens after the final norm: [ids.len(), n_embd].
    pub fn forward_with(&self, ids: &[u32], st: &mut State) -> Result<Tensor> {
        let n = ids.len();
        if n == 0 {
            return Err(Error::Msg("empty token sequence".to_string()));
        }
        if st.layers.len() != self.layers.len() {
            return Err(Error::Msg(
                "state does not belong to this model".to_string(),
            ));
        }
        let d = self.cfg.n_embd;
        let eps = self.cfg.eps as f64;
        let pos0 = st.len;
        let total = pos0 + n;

        let mut buf = vec![0f32; n * d];
        for (t, &id) in ids.iter().enumerate() {
            self.emb.fill(id as usize, &mut buf[t * d..(t + 1) * d])?;
        }
        let mut x = Tensor::from_vec(buf, (n, d), &self.dev)?;

        let rope = Rope::new(total, self.cfg.rot_dim, self.cfg.rope_theta);
        // Query i sits at absolute position pos0 + i and may see keys 0 ..= pos0 + i.
        let mut mask_v = vec![0f32; n * total];
        for i in 0..n {
            for j in (pos0 + i + 1)..total {
                mask_v[i * total + j] = -1e30;
            }
        }
        let mask = Tensor::from_vec(mask_v, (n, total), &self.dev)?;

        for (layer, ls) in self.layers.iter().zip(st.layers.iter_mut()) {
            match (layer, ls) {
                (Layer::Delta(l), LayerState::Delta { conv, s }) => {
                    let h = rms_norm(&x, &l.attn_norm, eps)?;
                    x = (&x + &l.mix(&h, &self.cfg, conv, s)?)?;
                    let h2 = rms_norm(&x, &l.post_norm, eps)?;
                    x = (&x + &l.ffn.forward(&h2)?)?;
                }
                (Layer::Attn(l), LayerState::Attn { k, v }) => {
                    let h = rms_norm(&x, &l.attn_norm, eps)?;
                    x = (&x + &l.mix(&h, &self.cfg, &rope, &mask, k, v, pos0)?)?;
                    let h2 = rms_norm(&x, &l.post_norm, eps)?;
                    x = (&x + &l.ffn.forward(&h2)?)?;
                }
                _ => {
                    return Err(Error::Msg(
                        "state layer kinds do not match the model".to_string(),
                    ));
                }
            }
        }
        st.len = total;

        rms_norm(&x, &self.out_norm, eps)
    }
}
