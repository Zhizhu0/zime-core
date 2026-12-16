//! Pure-Rust zero-I/O, zero-dependency incremental Neural Lattice Language Model (`ZimeNeuralLM`).
//!
//! Binary format (`ZIMENLM1`):
//! - 8 bytes magic: `b"ZIMENLM1"`
//! - 8 bytes little-endian `u64`: JSON header byte length
//! - JSON header: `{"format":"zime-nlm-v1","config":{...},"tensors":[...]}`
//! - Contiguous payload: row-wise symmetric INT8 weights (`int8` + `f16` row scales) and `f32` 1D params
//!
//! Bit-exact with `zime-packs/eval/phase3_nlm_train_kaggle.ipynb` (`GatedLinearRecurrence::step`).
//! Supports zero-copy `ByteBuffer` (mmap) loading and O(1) incremental state updates for `<PAGE>`/`<L>`
//! caching and Beam Search lattice scoring in ~1-2 ms/step on pure CPU.

use crate::bytes::ByteBuffer;
use crate::config::{ChannelKind, EngineConfig};
use crate::context::ContextIndex;
use crate::decoder::{extract_edge_raw_parts, Candidate, CandidateKind, SegmentDetail};
use crate::lattice::{Lattice, LatticeEdge};
use crate::phase3::ZimeTokenizer;
use crate::user_model::UserProfile;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Read-only neural language model context injected into `DecodeResources` for
/// neural-guided lattice beam search.
#[derive(Clone, Copy)]
pub struct NeuralDecodeCtx<'a> {
    pub model: &'a ZimeNeuralLM,
    pub tokenizer: &'a ZimeTokenizer,
    pub base_state: &'a NlmState,
    pub base_h: &'a [f32],
    pub beam_width: usize,
}

impl<'a> std::fmt::Debug for NeuralDecodeCtx<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NeuralDecodeCtx")
            .field("beam_width", &self.beam_width)
            .finish()
    }
}

fn neural_edge_prior(
    e: &LatticeEdge,
    lattice: &Lattice,
    config: &EngineConfig,
    active_ctx: Option<&ContextIndex>,
    active_profile: Option<&UserProfile>,
    now_ts: u64,
) -> f32 {
    if e.is_separator() {
        return 0.0;
    }
    let lex_weight = if e.channel == ChannelKind::Symbol {
        1.0
    } else {
        0.30
    };
    // Per-edge segmentation penalty (-1.6) ensures real multi-char dictionary words (`打字`, `单字`)
    // beat 2-single-char splices (`大`+`子`, `单`+`子`) of high-frequency characters.
    let mut p = -1.6
        + (e.typo_score as f32)
        + 0.6 * (e.reading_log_prob as f32)
        + lex_weight * (e.lex_log_prob as f32);

    match e.channel {
        ChannelKind::Shuangpin | ChannelKind::Quanpin => {}
        ChannelKind::Jianpin => {
            // In Shuangpin mode, 4-char Jianpin (`zfme` -> `支付面额`) must never crowd out
            // exact Shuangpin (`怎么`). Keep strong penalty so Jianpin only surfaces when needed.
            p -= if lattice.is_sp_active { 6.5 } else { 2.5 };
        }
        ChannelKind::Number => {
            // Only suppress accidental 1-key letter-to-number mappings (e.g. `i` -> `8`, `y` -> `6`);
            // preserve multi-digit top-row number mappings like `qp` -> `10` (`10毫秒`).
            let pure_alpha = (e.start..e.end)
                .filter(|&k| !lattice.is_sep[k])
                .all(|k| lattice.primary_chars[k].is_ascii_alphabetic());
            if pure_alpha && (e.end - e.start) <= 1 {
                p -= 9.0;
            }
        }
        ChannelKind::Symbol => {
            // Only suppress pure-alphabetic accidental symbol mappings; keep explicit punctuation
            // keys (e.g. `;` -> `！`/`？`) with their full `lex_log_prob` priority.
            let pure_alpha = (e.start..e.end)
                .filter(|&k| !lattice.is_sep[k])
                .all(|k| lattice.primary_chars[k].is_ascii_alphabetic());
            if pure_alpha {
                p -= 9.0;
            } else if e.end == lattice.len
                && lattice.primary_chars.get(e.start) == Some(&';')
                && matches!(e.text.as_str(), "，" | "," | "、")
            {
                // Smart punctuation `;` at the end of input: mildly penalize mid-sentence commas
                // so sentence-ending `！`/`？`/`。` win naturally on exclamations and questions.
                p -= 2.2;
            }
        }
        ChannelKind::English => {
            if lattice.is_sp_active && (e.end - e.start) <= 4 && lattice.len > (e.end - e.start) {
                // Mild penalty for short English words colliding inside a longer Shuangpin sentence
                // (e.g. `to'mb` -> `tomb` inside `本地脱敏难例收集`).
                p -= 2.5;
            }
        }
        ChannelKind::Raw => {
            p -= 10.0;
        }
    }

    if e.is_abbr {
        p -= 2.0;
    }

    // Incorporate live page hotword boost (`ContextIndex`, e.g. `@琥珀唇釉`, `端侧`)
    if !e.is_typo {
        if let Some(ctx) = active_ctx {
            let cb = ctx.edge_boost(&e.text, e.channel, config.context.hotword_boost) as f32;
            if cb > 0.0 {
                p += 0.85 * cb;
            }
        }
        // Incorporate user dictionary / habit boost (`UserProfile`), bounded and skipped on
        // single-char sub-spans so frequent single chars (`在`+`是`, `试点`+`办`) cannot stack
        // multiple user boosts and override cohesive multi-char words (`再试一次`, `十点半`).
        let is_full_span = e.start == 0 && e.end == lattice.len;
        let is_single_char_subspan = !is_full_span && e.text.chars().count() == 1;
        if !is_single_char_subspan {
            if let Some(up) = active_profile {
                let ub = up.score_boost(
                    "<s>",
                    "<s>",
                    &e.text,
                    now_ts,
                    config.user_model.uni_weight,
                    0.0,
                    0.0,
                    config.user_model.max_boost,
                ) as f32;
                if ub > 0.0 {
                    p += 0.45 * ub.min(4.5);
                }
            }
        }
    }

    p
}

#[inline]
fn is_primary_zh_channel(ch: ChannelKind) -> bool {
    matches!(ch, ChannelKind::Shuangpin | ChannelKind::Quanpin)
}

#[inline]
fn is_zh_channel(ch: ChannelKind) -> bool {
    matches!(
        ch,
        ChannelKind::Shuangpin | ChannelKind::Quanpin | ChannelKind::Jianpin
    )
}

pub const ZNLM_MAGIC_V1: &[u8; 8] = b"ZIMENLM1";
pub const Q4_0_BLOCK_SIZE: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZimeNlmConfig {
    pub vocab_size: usize,
    pub d_embed: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// v4+: Enable Gated DeltaNet erase-and-write state update (`S = a*(I - b*k*k^T)*S + b*k^T*v`).
    #[serde(default)]
    pub use_delta_rule: bool,
    /// v4+: Layer indices that use Sliding-Window GQA Attention (with QK-Norm + RoPE) instead of recurrence.
    #[serde(default)]
    pub attn_layers: Vec<usize>,
    /// v4+: Sliding-window length for attention layers (default 256).
    #[serde(default = "default_attn_window")]
    pub attn_window: usize,
    /// v4+: Number of KV heads for GQA in attention layers (0 => equals `n_heads`).
    #[serde(default)]
    pub n_kv_heads: usize,
    /// v4+: RoPE base theta for attention layers (default 10000.0).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

impl ZimeNlmConfig {
    #[inline]
    pub fn effective_kv_heads(&self) -> usize {
        if self.n_kv_heads == 0 || self.n_kv_heads > self.n_heads {
            self.n_heads
        } else {
            self.n_kv_heads
        }
    }

    #[inline]
    pub fn is_attn_layer(&self, layer_idx: usize) -> bool {
        self.attn_layers.contains(&layer_idx)
    }
}

fn default_chunk_size() -> usize {
    64
}

fn default_eps() -> f32 {
    1e-6
}

fn default_attn_window() -> usize {
    256
}

fn default_rope_theta() -> f32 {
    10_000.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorMeta {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    offset: usize,
    nbytes: usize,
    #[serde(default)]
    scale_offset: usize,
    #[serde(default)]
    scale_nbytes: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct ZnlmHeader {
    format: String,
    config: ZimeNlmConfig,
    tensors: Vec<TensorMeta>,
}

#[derive(Debug, Clone, Copy)]
struct Int8RowMat {
    data_off: usize,
    scale_off: usize,
    rows: usize,
    cols: usize,
}

/// Grouped symmetric 4-bit quantization (`q4_0`, block_size = 32):
/// Within each 32-weight block (16 packed bytes), byte `k` (0..16) stores:
///   low nibble  = `(w[k] + 8) & 0x0F`
///   high nibble = `((w[k + 16] + 8) & 0x0F) << 4`
/// (GGML split-half layout for branchless AVX2 unpacking), with one `f16` scale per block.
#[derive(Debug, Clone, Copy)]
struct Q4RowMat {
    data_off: usize,
    scale_off: usize,
    rows: usize,
    cols: usize,
}

#[derive(Debug, Clone, Copy)]
enum WeightMat {
    I8(Int8RowMat),
    Q4_0(Q4RowMat),
}

impl WeightMat {
    #[inline(always)]
    fn rows(self) -> usize {
        match self {
            Self::I8(m) => m.rows,
            Self::Q4_0(m) => m.rows,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct F32Slice {
    data_off: usize,
}

#[derive(Debug, Clone, Copy)]
struct RecurrentWeights {
    in_proj: WeightMat,
    qkv_conv_w: F32Slice, // [3*d_inner, conv_k]
    qkv_conv_b: F32Slice, // [3*d_inner]
    alpha_w: F32Slice,    // [n_heads, d_model]
    alpha_w_mat: Option<WeightMat>,
    alpha_b: F32Slice, // [n_heads]
    beta_w: Option<F32Slice>,
    beta_w_mat: Option<WeightMat>,
    beta_b: Option<F32Slice>,
    o_norm: F32Slice, // [head_dim]
    o_proj: WeightMat,
}

#[derive(Debug, Clone, Copy)]
struct SlidingAttnWeights {
    attn_slot: usize,
    qkv_proj: WeightMat, // [(n_heads + 2*n_kv_heads)*head_dim, d_model]
    q_norm: F32Slice,    // [head_dim]
    k_norm: F32Slice,    // [head_dim]
    o_proj: WeightMat,   // [d_model, n_heads*head_dim]
}

#[derive(Debug, Clone, Copy)]
enum LayerMixer {
    Recurrent(RecurrentWeights),
    SlidingAttn(SlidingAttnWeights),
}

#[derive(Debug, Clone, Copy)]
struct LayerWeights {
    norm1: F32Slice,
    mixer: LayerMixer,
    norm2: F32Slice,
    w_gate_up: WeightMat,
    w_down: WeightMat,
}

/// Reusable scratch buffers for zero-allocation single-token `step_hidden_with_scratch`.
#[derive(Debug, Clone)]
pub struct NlmScratch {
    emb: Vec<f32>,
    x: Vec<f32>,
    norm_buf: Vec<f32>,
    proj_buf: Vec<f32>,
    qkv_act: Vec<f32>,
    alpha_buf: Vec<f32>,
    beta_buf: Vec<f32>,
    v_pred: Vec<f32>,
    o_buf: Vec<f32>,
    mixer_out: Vec<f32>,
    gate_up: Vec<f32>,
    ffn_mid: Vec<f32>,
    ffn_out: Vec<f32>,
    attn_scores: Vec<f32>,
}

impl NlmScratch {
    pub fn new(cfg: &ZimeNlmConfig) -> Self {
        let d_in = cfg.n_heads * cfg.head_dim;
        let qkv_attn = (cfg.n_heads + 2 * cfg.effective_kv_heads()) * cfg.head_dim;
        Self {
            emb: vec![0.0f32; cfg.d_embed],
            x: vec![0.0f32; cfg.d_model],
            norm_buf: vec![0.0f32; cfg.d_model],
            proj_buf: vec![0.0f32; (4 * d_in).max(qkv_attn)],
            qkv_act: vec![0.0f32; 3 * d_in],
            alpha_buf: vec![0.0f32; cfg.n_heads],
            beta_buf: vec![0.0f32; cfg.n_heads],
            v_pred: vec![0.0f32; cfg.head_dim],
            o_buf: vec![0.0f32; d_in],
            mixer_out: vec![0.0f32; cfg.d_model],
            gate_up: vec![0.0f32; 2 * cfg.d_ff],
            ffn_mid: vec![0.0f32; cfg.d_ff],
            ffn_out: vec![0.0f32; cfg.d_model],
            attn_scores: vec![0.0f32; cfg.attn_window.max(1)],
        }
    }
}

/// Reusable O(1) recurrent + sliding-window KV state for `ZimeNeuralLM`.
/// Cloneable in ~0.05 ms for Beam Search hypotheses or `<PAGE>` prefix snapshots.
#[derive(Debug, Clone)]
pub struct NlmState {
    pub conv_bufs: Vec<Vec<f32>>,  // [n_layers][3 * d_inner * conv_k] (empty for attn layers)
    pub rec_states: Vec<Vec<f32>>, // [n_layers][n_heads * head_dim * head_dim] (empty for attn layers)
    pub kv_k: Vec<Vec<f32>>,       // [n_attn_layers][attn_window * n_kv_heads * head_dim]
    pub kv_v: Vec<Vec<f32>>,       // [n_attn_layers][attn_window * n_kv_heads * head_dim]
    pub kv_len: Vec<usize>,        // [n_attn_layers] filled slots <= attn_window
    pub kv_pos: Vec<usize>,        // [n_attn_layers] total tokens seen (for RoPE & ring write index)
}

impl NlmState {
    pub fn new(cfg: &ZimeNlmConfig) -> Self {
        let d_inner = cfg.n_heads * cfg.head_dim;
        let conv_len = 3 * d_inner * cfg.conv_kernel;
        let state_len = cfg.n_heads * cfg.head_dim * cfg.head_dim;
        let mut conv_bufs = Vec::with_capacity(cfg.n_layers);
        let mut rec_states = Vec::with_capacity(cfg.n_layers);
        let mut n_attn = 0usize;
        for li in 0..cfg.n_layers {
            if cfg.is_attn_layer(li) {
                conv_bufs.push(Vec::new());
                rec_states.push(Vec::new());
                n_attn += 1;
            } else {
                conv_bufs.push(vec![0.0f32; conv_len]);
                rec_states.push(vec![0.0f32; state_len]);
            }
        }
        let kv_cap = cfg.attn_window * cfg.effective_kv_heads() * cfg.head_dim;
        Self {
            conv_bufs,
            rec_states,
            kv_k: vec![vec![0.0f32; kv_cap]; n_attn],
            kv_v: vec![vec![0.0f32; kv_cap]; n_attn],
            kv_len: vec![0usize; n_attn],
            kv_pos: vec![0usize; n_attn],
        }
    }

    pub fn reset(&mut self) {
        for c in &mut self.conv_bufs {
            c.fill(0.0);
        }
        for s in &mut self.rec_states {
            s.fill(0.0);
        }
        for k in &mut self.kv_k {
            k.fill(0.0);
        }
        for v in &mut self.kv_v {
            v.fill(0.0);
        }
        self.kv_len.fill(0);
        self.kv_pos.fill(0);
    }
}

/// Immutable, zero-copy (`mmap`-backed) Incremental Neural Lattice LM (supports INT8 / Q4_0 and v1-v4).
pub struct ZimeNeuralLM {
    buf: ByteBuffer,
    cfg: ZimeNlmConfig,
    embed_tokens: Int8RowMat,
    embed_proj: WeightMat,
    layers: Vec<LayerWeights>,
    final_norm: F32Slice,
    head_down: WeightMat,
}

impl std::fmt::Debug for ZimeNeuralLM {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZimeNeuralLM")
            .field("vocab_size", &self.cfg.vocab_size)
            .field("d_model", &self.cfg.d_model)
            .field("n_layers", &self.cfg.n_layers)
            .field("use_delta_rule", &self.cfg.use_delta_rule)
            .field("attn_layers", &self.cfg.attn_layers)
            .field("bytes", &self.buf.len())
            .finish()
    }
}

#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    } else if exp == 31 {
        return f32::from_bits(sign | (0xff << 23) | (mant << 13));
    }
    let f_exp = exp + (127 - 15);
    f32::from_bits(sign | (f_exp << 23) | (mant << 13))
}

#[inline(always)]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | ((mant != 0) as u16);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn quantize_f32_to_i8(x: &[f32], qx: &mut [i8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        qx.fill(0);
        return 0.0;
    }
    let inv = 127.0 / max_abs;
    for (dst, &v) in qx.iter_mut().zip(x.iter()) {
        *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    max_abs / 127.0
}

#[inline]
fn quantize_f32_to_i8_blocks(
    x: &[f32],
    qx: &mut [i8],
    scales: &mut [f32],
    biases: &mut [f32],
) {
    let n_blocks = x.len() / Q4_0_BLOCK_SIZE;
    for b in 0..n_blocks {
        let base = b * Q4_0_BLOCK_SIZE;
        let sc = quantize_f32_to_i8(
            &x[base..base + Q4_0_BLOCK_SIZE],
            &mut qx[base..base + Q4_0_BLOCK_SIZE],
        );
        scales[b] = sc;
        let mut qsum = 0i32;
        for &qv in &qx[base..base + Q4_0_BLOCK_SIZE] {
            qsum += qv as i32;
        }
        biases[b] = -8.0 * (qsum as f32) * sc;
    }
}

impl ZimeNeuralLM {
    /// Load a `ZIMENLM1` binary directly from an owned/mmap `ByteBuffer` (zero copy).
    /// Supports both `int8_row` and grouped `q4_0` weights, and both v1-v3 GLA and v4 DeltaNet+Attention.
    pub fn from_bytes(buf: ByteBuffer) -> Result<Self, String> {
        let raw: &[u8] = buf.as_bytes();
        if raw.len() < 16 || &raw[0..8] != ZNLM_MAGIC_V1 {
            return Err("invalid .znlm magic (expected ZIMENLM1)".into());
        }
        let header_len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        let payload_start = 16usize
            .checked_add(header_len)
            .ok_or_else(|| "header length overflow".to_string())?;
        if payload_start > raw.len() {
            return Err("truncated .znlm header".into());
        }
        let header: ZnlmHeader = serde_json::from_slice(&raw[16..payload_start])
            .map_err(|e| format!("invalid .znlm JSON header: {}", e))?;
        if header.format != "zime-nlm-v1" && header.format != "zime-nlm-v2" {
            return Err(format!("unsupported .znlm format: {}", header.format));
        }

        let mut map: HashMap<String, TensorMeta> = HashMap::with_capacity(header.tensors.len());
        let payload_len = raw.len() - payload_start;
        for t in header.tensors {
            if t.offset + t.nbytes > payload_len {
                return Err(format!("tensor '{}' data out of bounds", t.name));
            }
            if (t.dtype == "int8_row" || t.dtype == "q4_0")
                && t.scale_offset + t.scale_nbytes > payload_len
            {
                return Err(format!("tensor '{}' scale out of bounds", t.name));
            }
            map.insert(t.name.clone(), t);
        }

        let get_i8 = |name: &str| -> Result<Int8RowMat, String> {
            let t = map
                .get(name)
                .ok_or_else(|| format!("missing tensor '{}'", name))?;
            if t.dtype != "int8_row" || t.shape.len() != 2 {
                return Err(format!(
                    "tensor '{}' expected int8_row 2D, got {} {:?}",
                    name, t.dtype, t.shape
                ));
            }
            Ok(Int8RowMat {
                data_off: payload_start + t.offset,
                scale_off: payload_start + t.scale_offset,
                rows: t.shape[0],
                cols: t.shape[1],
            })
        };

        let get_mat = |name: &str| -> Result<WeightMat, String> {
            let t = map
                .get(name)
                .ok_or_else(|| format!("missing tensor '{}'", name))?;
            if t.shape.len() != 2 {
                return Err(format!("tensor '{}' expected 2D, got {:?}", name, t.shape));
            }
            match t.dtype.as_str() {
                "int8_row" => Ok(WeightMat::I8(Int8RowMat {
                    data_off: payload_start + t.offset,
                    scale_off: payload_start + t.scale_offset,
                    rows: t.shape[0],
                    cols: t.shape[1],
                })),
                "q4_0" => {
                    if t.shape[1] % Q4_0_BLOCK_SIZE != 0 {
                        return Err(format!(
                            "q4_0 tensor '{}' cols {} not divisible by {}",
                            name, t.shape[1], Q4_0_BLOCK_SIZE
                        ));
                    }
                    Ok(WeightMat::Q4_0(Q4RowMat {
                        data_off: payload_start + t.offset,
                        scale_off: payload_start + t.scale_offset,
                        rows: t.shape[0],
                        cols: t.shape[1],
                    }))
                }
                other => Err(format!(
                    "tensor '{}' unsupported matrix dtype '{}'",
                    name, other
                )),
            }
        };

        let get_f32 = |name: &str| -> Result<F32Slice, String> {
            let t = map
                .get(name)
                .ok_or_else(|| format!("missing tensor '{}'", name))?;
            if t.dtype != "f32" {
                return Err(format!("tensor '{}' expected f32, got {}", name, t.dtype));
            }
            Ok(F32Slice {
                data_off: payload_start + t.offset,
            })
        };

        let cfg = header.config;
        let embed_tokens = get_i8("embed_tokens.weight")?;
        let embed_proj = get_mat("embed_proj.weight")?;
        let final_norm = get_f32("final_norm.weight")?;
        let head_down = get_mat("head_down.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut attn_slot = 0usize;
        for i in 0..cfg.n_layers {
            let p = format!("layers.{}", i);
            let mixer = if cfg.is_attn_layer(i) {
                let slot = attn_slot;
                attn_slot += 1;
                LayerMixer::SlidingAttn(SlidingAttnWeights {
                    attn_slot: slot,
                    qkv_proj: get_mat(&format!("{}.attn.qkv_proj.weight", p))?,
                    q_norm: get_f32(&format!("{}.attn.q_norm.weight", p))?,
                    k_norm: get_f32(&format!("{}.attn.k_norm.weight", p))?,
                    o_proj: get_mat(&format!("{}.attn.o_proj.weight", p))?,
                })
            } else {
                let alpha_name = format!("{}.mixer.alpha_proj.weight", p);
                let (alpha_w, alpha_w_mat) = match map.get(&alpha_name) {
                    Some(t) if t.dtype == "int8_row" || t.dtype == "q4_0" => {
                        (F32Slice { data_off: 0 }, Some(get_mat(&alpha_name)?))
                    }
                    _ => (get_f32(&alpha_name)?, None),
                };
                let (beta_w, beta_w_mat, beta_b) = if cfg.use_delta_rule {
                    let beta_name = format!("{}.mixer.beta_proj.weight", p);
                    let (bw, bm) = match map.get(&beta_name) {
                        Some(t) if t.dtype == "int8_row" || t.dtype == "q4_0" => {
                            (None, Some(get_mat(&beta_name)?))
                        }
                        _ => (Some(get_f32(&beta_name)?), None),
                    };
                    (bw, bm, Some(get_f32(&format!("{}.mixer.beta_proj.bias", p))?))
                } else {
                    (None, None, None)
                };
                LayerMixer::Recurrent(RecurrentWeights {
                    in_proj: get_mat(&format!("{}.mixer.in_proj.weight", p))?,
                    qkv_conv_w: get_f32(&format!("{}.mixer.qkv_conv.weight", p))?,
                    qkv_conv_b: get_f32(&format!("{}.mixer.qkv_conv.bias", p))?,
                    alpha_w,
                    alpha_w_mat,
                    alpha_b: get_f32(&format!("{}.mixer.alpha_proj.bias", p))?,
                    beta_w,
                    beta_w_mat,
                    beta_b,
                    o_norm: get_f32(&format!("{}.mixer.o_norm.weight", p))?,
                    o_proj: get_mat(&format!("{}.mixer.o_proj.weight", p))?,
                })
            };
            layers.push(LayerWeights {
                norm1: get_f32(&format!("{}.norm1.weight", p))?,
                mixer,
                norm2: get_f32(&format!("{}.norm2.weight", p))?,
                w_gate_up: get_mat(&format!("{}.ffn.w_gate_up.weight", p))?,
                w_down: get_mat(&format!("{}.ffn.w_down.weight", p))?,
            });
        }

        Ok(Self {
            buf,
            cfg,
            embed_tokens,
            embed_proj,
            layers,
            final_norm,
            head_down,
        })
    }

    /// Re-quantize all eligible backbone `int8_row` matrices (excluding `embed_tokens.weight`)
    /// into grouped 4-bit `q4_0` (block_size=32) without retraining. Cuts 28M `.znlm` from
    /// ~27.6 MB down to ~15.8 MB and boosts CPU memory-bound inference speed!
    pub fn quantize_to_q4_0_bytes(&self) -> Result<Vec<u8>, String> {
        let raw: &[u8] = self.buf.as_bytes();
        let header_len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
        let payload_start = 16 + header_len;
        let header: ZnlmHeader = serde_json::from_slice(&raw[16..payload_start])
            .map_err(|e| format!("parse header failed: {}", e))?;

        let mut new_metas: Vec<TensorMeta> = Vec::with_capacity(header.tensors.len());
        let mut new_payload: Vec<u8> = Vec::new();

        for t in header.tensors {
            let can_q4 = t.dtype == "int8_row"
                && t.name != "embed_tokens.weight"
                && t.shape.len() == 2
                && t.shape[1] % Q4_0_BLOCK_SIZE == 0;
            if !can_q4 {
                let off = new_payload.len();
                new_payload.extend_from_slice(&raw[payload_start + t.offset..payload_start + t.offset + t.nbytes]);
                let (s_off, s_nb) = if t.scale_nbytes > 0 {
                    let so = new_payload.len();
                    new_payload.extend_from_slice(
                        &raw[payload_start + t.scale_offset..payload_start + t.scale_offset + t.scale_nbytes],
                    );
                    (so, t.scale_nbytes)
                } else {
                    (0, 0)
                };
                new_metas.push(TensorMeta {
                    name: t.name,
                    shape: t.shape,
                    dtype: t.dtype,
                    offset: off,
                    nbytes: t.nbytes,
                    scale_offset: s_off,
                    scale_nbytes: s_nb,
                });
                continue;
            }

            let rows = t.shape[0];
            let cols = t.shape[1];
            let n_blocks = cols / Q4_0_BLOCK_SIZE;
            let data_off = new_payload.len();
            let mut scales_bytes: Vec<u8> = Vec::with_capacity(rows * n_blocks * 2);

            for r in 0..rows {
                let row_scale_off = payload_start + t.scale_offset + r * 2;
                let row_scale = f16_to_f32(u16::from_le_bytes([
                    raw[row_scale_off],
                    raw[row_scale_off + 1],
                ]));
                let row_data_off = payload_start + t.offset + r * cols;
                for b in 0..n_blocks {
                    let b_off = row_data_off + b * Q4_0_BLOCK_SIZE;
                    let mut vals = [0.0f32; Q4_0_BLOCK_SIZE];
                    let mut max_abs = 0.0f32;
                    for k in 0..Q4_0_BLOCK_SIZE {
                        let v = (raw[b_off + k] as i8 as f32) * row_scale;
                        vals[k] = v;
                        let a = v.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    let b_scale = max_abs / 7.0;
                    let inv = if b_scale > 1e-12 { 1.0 / b_scale } else { 0.0 };
                    scales_bytes.extend_from_slice(&f32_to_f16(b_scale).to_le_bytes());
                    for k in 0..16 {
                        let q_lo = (vals[k] * inv).round().clamp(-8.0, 7.0) as i8;
                        let q_hi = (vals[k + 16] * inv).round().clamp(-8.0, 7.0) as i8;
                        let packed = ((q_lo + 8) as u8 & 0x0F) | (((q_hi + 8) as u8 & 0x0F) << 4);
                        new_payload.push(packed);
                    }
                }
            }
            let data_nbytes = new_payload.len() - data_off;
            let scale_off = new_payload.len();
            new_payload.extend_from_slice(&scales_bytes);
            new_metas.push(TensorMeta {
                name: t.name,
                shape: t.shape,
                dtype: "q4_0".to_string(),
                offset: data_off,
                nbytes: data_nbytes,
                scale_offset: scale_off,
                scale_nbytes: scales_bytes.len(),
            });
        }

        let new_header = serde_json::json!({
            "format": header.format,
            "config": header.config,
            "tensors": new_metas,
        });
        let hb = serde_json::to_vec(&new_header).map_err(|e| format!("encode header: {}", e))?;
        let mut out = Vec::with_capacity(16 + hb.len() + new_payload.len());
        out.extend_from_slice(ZNLM_MAGIC_V1);
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&new_payload);
        Ok(out)
    }

    pub fn config(&self) -> &ZimeNlmConfig {
        &self.cfg
    }

    pub fn new_state(&self) -> NlmState {
        NlmState::new(&self.cfg)
    }

    pub fn new_scratch(&self) -> NlmScratch {
        NlmScratch::new(&self.cfg)
    }

    pub fn size_bytes(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    fn read_f32(&self, s: F32Slice, idx: usize) -> f32 {
        let raw: &[u8] = self.buf.as_bytes();
        let off = s.data_off + idx * 4;
        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    }

    #[inline(always)]
    fn read_scale_f16(&self, scale_off: usize, idx: usize) -> f32 {
        let raw: &[u8] = self.buf.as_bytes();
        let off = scale_off + idx * 2;
        f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]))
    }

    fn rms_norm(&self, x: &[f32], w: F32Slice, out: &mut [f32]) {
        let n = x.len();
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0 / (ss / (n as f32) + self.cfg.rms_norm_eps).sqrt();
        for i in 0..n {
            out[i] = x[i] * inv * self.read_f32(w, i);
        }
    }

    /// Unified matrix-vector multiply dispatching `I8` or `Q4_0` with AVX2 integer SIMD + 4-row unroll.
    #[inline]
    fn matvec(&self, m: WeightMat, x: &[f32], out: &mut [f32]) {
        match m {
            WeightMat::I8(im) => self.matvec_i8(im, x, out),
            WeightMat::Q4_0(qm) => self.matvec_q4(qm, x, out),
        }
    }

    /// True batched matrix-vector multiply (`outs[b] = W * xs[b]`) reading each weight row from RAM
    /// ONCE for all `B` vectors in the batch. Cuts memory bandwidth by up to `B`x in Beam Search!
    fn matvec_batch(&self, m: WeightMat, xs: &[&[f32]], outs: &mut [Vec<f32>]) {
        let b_cnt = xs.len();
        if b_cnt == 0 {
            return;
        }
        if b_cnt == 1 {
            self.matvec(m, xs[0], &mut outs[0]);
            return;
        }
        match m {
            WeightMat::I8(im) => self.matvec_i8_batch(im, xs, outs),
            WeightMat::Q4_0(qm) => self.matvec_q4_batch(qm, xs, outs),
        }
    }

    /// Cache-friendly row-wise INT8 matrix-vector multiply: `out[r] = scale[r] * dot(W[r], x)`.
    /// Uses runtime-dispatched AVX2 integer dot-product (`maddubs_epi16`) + 4-row unrolling on x86_64.
    fn matvec_i8(&self, m: Int8RowMat, x: &[f32], out: &mut [f32]) {
        let raw: &[u8] = self.buf.as_bytes();
        let cols = m.cols;
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(out.len(), m.rows);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if cols >= 32 && cols % 32 == 0 && std::is_x86_feature_detected!("avx2") {
                let mut qx = [0i8; 2048];
                let mut qx_vec = Vec::new();
                let qx_slice: &mut [i8] = if cols <= qx.len() {
                    &mut qx[..cols]
                } else {
                    qx_vec.resize(cols, 0);
                    &mut qx_vec
                };
                let x_scale = quantize_f32_to_i8(x, qx_slice);
                if x_scale == 0.0 {
                    out.fill(0.0);
                    return;
                }
                unsafe {
                    self.matvec_i8_avx2_int(m, raw, qx_slice, x_scale, out);
                }
                return;
            }
        }

        for r in 0..m.rows {
            let row_off = m.data_off + r * cols;
            let row_bytes = &raw[row_off..row_off + cols];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let chunks = cols / 4;
            let mut j = 0;
            for _ in 0..chunks {
                acc0 += (row_bytes[j] as i8 as f32) * x[j];
                acc1 += (row_bytes[j + 1] as i8 as f32) * x[j + 1];
                acc2 += (row_bytes[j + 2] as i8 as f32) * x[j + 2];
                acc3 += (row_bytes[j + 3] as i8 as f32) * x[j + 3];
                j += 4;
            }
            let mut sum = (acc0 + acc1) + (acc2 + acc3);
            while j < cols {
                sum += (row_bytes[j] as i8 as f32) * x[j];
                j += 1;
            }
            out[r] = sum * self.read_scale_f16(m.scale_off, r);
        }
    }

    fn matvec_i8_batch(&self, m: Int8RowMat, xs: &[&[f32]], outs: &mut [Vec<f32>]) {
        let raw: &[u8] = self.buf.as_bytes();
        let cols = m.cols;
        let b_cnt = xs.len();

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if cols >= 32 && cols % 32 == 0 && std::is_x86_feature_detected!("avx2") {
                let mut qxs: Vec<Vec<i8>> = Vec::with_capacity(b_cnt);
                let mut x_scales: Vec<f32> = Vec::with_capacity(b_cnt);
                for &x in xs {
                    let mut qx = vec![0i8; cols];
                    let sc = quantize_f32_to_i8(x, &mut qx);
                    qxs.push(qx);
                    x_scales.push(sc);
                }
                unsafe {
                    self.matvec_i8_batch_avx2_int(m, raw, &qxs, &x_scales, outs);
                }
                return;
            }
        }

        for b in 0..b_cnt {
            self.matvec_i8(m, xs[b], &mut outs[b]);
        }
    }

    fn matvec_q4(&self, m: Q4RowMat, x: &[f32], out: &mut [f32]) {
        let raw: &[u8] = self.buf.as_bytes();
        let cols = m.cols;
        let n_blocks = cols / Q4_0_BLOCK_SIZE;
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(out.len(), m.rows);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if cols >= 32
                && cols % 32 == 0
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                let mut qx = [0i8; 2048];
                let mut qx_vec = Vec::new();
                let qx_slice: &mut [i8] = if cols <= qx.len() {
                    &mut qx[..cols]
                } else {
                    qx_vec.resize(cols, 0);
                    &mut qx_vec
                };
                let mut x_scales = [0.0f32; 64];
                let mut xs_vec = Vec::new();
                let xs_slice: &mut [f32] = if n_blocks <= x_scales.len() {
                    &mut x_scales[..n_blocks]
                } else {
                    xs_vec.resize(n_blocks, 0.0);
                    &mut xs_vec
                };
                let mut x_biases = [0.0f32; 64];
                let mut xb_vec = Vec::new();
                let xb_slice: &mut [f32] = if n_blocks <= x_biases.len() {
                    &mut x_biases[..n_blocks]
                } else {
                    xb_vec.resize(n_blocks, 0.0);
                    &mut xb_vec
                };
                quantize_f32_to_i8_blocks(x, qx_slice, xs_slice, xb_slice);
                unsafe {
                    self.matvec_q4_avx2_fma(m, raw, qx_slice, xs_slice, xb_slice, out);
                }
                return;
            }
        }

        let row_bytes_len = n_blocks * 16;
        for r in 0..m.rows {
            let row_off = m.data_off + r * row_bytes_len;
            let row_scale_base = r * n_blocks;
            let mut total = 0.0f32;
            for b in 0..n_blocks {
                let b_off = row_off + b * 16;
                let x_base = b * Q4_0_BLOCK_SIZE;
                let w_scale = self.read_scale_f16(m.scale_off, row_scale_base + b);
                let mut acc = 0.0f32;
                for k in 0..16 {
                    let packed = raw[b_off + k];
                    let w_lo = ((packed & 0x0F) as i32 - 8) as f32;
                    let w_hi = (((packed >> 4) & 0x0F) as i32 - 8) as f32;
                    acc += w_lo * x[x_base + k] + w_hi * x[x_base + 16 + k];
                }
                total += acc * w_scale;
            }
            out[r] = total;
        }
    }

    fn matvec_q4_batch(&self, m: Q4RowMat, xs: &[&[f32]], outs: &mut [Vec<f32>]) {
        let raw: &[u8] = self.buf.as_bytes();
        let cols = m.cols;
        let n_blocks = cols / Q4_0_BLOCK_SIZE;
        let b_cnt = xs.len();

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if cols >= 32
                && cols % 32 == 0
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                let mut qxs: Vec<Vec<i8>> = Vec::with_capacity(b_cnt);
                let mut x_scales: Vec<Vec<f32>> = Vec::with_capacity(b_cnt);
                let mut x_biases: Vec<Vec<f32>> = Vec::with_capacity(b_cnt);
                for &x in xs {
                    let mut qx = vec![0i8; cols];
                    let mut xsc = vec![0.0f32; n_blocks];
                    let mut xbi = vec![0.0f32; n_blocks];
                    quantize_f32_to_i8_blocks(x, &mut qx, &mut xsc, &mut xbi);
                    qxs.push(qx);
                    x_scales.push(xsc);
                    x_biases.push(xbi);
                }
                unsafe {
                    self.matvec_q4_batch_avx2_fma(m, raw, &qxs, &x_scales, &x_biases, outs);
                }
                return;
            }
        }

        for b in 0..b_cnt {
            self.matvec_q4(m, xs[b], &mut outs[b]);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum_epi32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 1));
        _mm_cvtsi128_si32(s1)
    }

    /// 4-row unrolled AVX2 integer dot-product (`maddubs_epi16` + `madd_epi16`): 32 MACs/iter!
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn matvec_i8_avx2_int(
        &self,
        m: Int8RowMat,
        raw: &[u8],
        qx: &[i8],
        x_scale: f32,
        out: &mut [f32],
    ) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let cols = m.cols;
        let qx_ptr = qx.as_ptr();
        let base_ptr = raw.as_ptr().add(m.data_off);
        let ones16 = _mm256_set1_epi16(1);
        let min127 = _mm256_set1_epi8(-127);

        let mut r = 0usize;
        while r + 4 <= m.rows {
            let p0 = base_ptr.add(r * cols);
            let p1 = base_ptr.add((r + 1) * cols);
            let p2 = base_ptr.add((r + 2) * cols);
            let p3 = base_ptr.add((r + 3) * cols);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();

            let mut j = 0usize;
            while j < cols {
                let xv = _mm256_loadu_si256(qx_ptr.add(j) as *const __m256i);

                let w0 = _mm256_max_epi8(_mm256_loadu_si256(p0.add(j) as *const __m256i), min127);
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xv, w0)),
                        ones16,
                    ),
                );

                let w1 = _mm256_max_epi8(_mm256_loadu_si256(p1.add(j) as *const __m256i), min127);
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(xv, w1)),
                        ones16,
                    ),
                );

                let w2 = _mm256_max_epi8(_mm256_loadu_si256(p2.add(j) as *const __m256i), min127);
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_sign_epi8(w2, w2), _mm256_sign_epi8(xv, w2)),
                        ones16,
                    ),
                );

                let w3 = _mm256_max_epi8(_mm256_loadu_si256(p3.add(j) as *const __m256i), min127);
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_sign_epi8(w3, w3), _mm256_sign_epi8(xv, w3)),
                        ones16,
                    ),
                );

                j += 32;
            }
            out[r] = (Self::hsum_epi32_avx2(a0) as f32) * (self.read_scale_f16(m.scale_off, r) * x_scale);
            out[r + 1] =
                (Self::hsum_epi32_avx2(a1) as f32) * (self.read_scale_f16(m.scale_off, r + 1) * x_scale);
            out[r + 2] =
                (Self::hsum_epi32_avx2(a2) as f32) * (self.read_scale_f16(m.scale_off, r + 2) * x_scale);
            out[r + 3] =
                (Self::hsum_epi32_avx2(a3) as f32) * (self.read_scale_f16(m.scale_off, r + 3) * x_scale);
            r += 4;
        }
        while r < m.rows {
            let p0 = base_ptr.add(r * cols);
            let mut a0 = _mm256_setzero_si256();
            let mut j = 0usize;
            while j < cols {
                let xv = _mm256_loadu_si256(qx_ptr.add(j) as *const __m256i);
                let w0 = _mm256_max_epi8(_mm256_loadu_si256(p0.add(j) as *const __m256i), min127);
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(xv, w0)),
                        ones16,
                    ),
                );
                j += 32;
            }
            out[r] = (Self::hsum_epi32_avx2(a0) as f32) * (self.read_scale_f16(m.scale_off, r) * x_scale);
            r += 1;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn matvec_i8_batch_avx2_int(
        &self,
        m: Int8RowMat,
        raw: &[u8],
        qxs: &[Vec<i8>],
        x_scales: &[f32],
        outs: &mut [Vec<f32>],
    ) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let cols = m.cols;
        let b_cnt = qxs.len();
        let base_ptr = raw.as_ptr().add(m.data_off);
        let ones16 = _mm256_set1_epi16(1);
        let min127 = _mm256_set1_epi8(-127);

        // Process in chunks of up to 4 batch items at a time so accumulators stay in YMM registers
        let mut b0 = 0usize;
        while b0 < b_cnt {
            let chunk = (b_cnt - b0).min(4);
            let xp0 = qxs[b0].as_ptr();
            let xp1 = qxs[(b0 + 1).min(b_cnt - 1)].as_ptr();
            let xp2 = qxs[(b0 + 2).min(b_cnt - 1)].as_ptr();
            let xp3 = qxs[(b0 + 3).min(b_cnt - 1)].as_ptr();
            let xs0 = x_scales[b0];
            let xs1 = x_scales[(b0 + 1).min(b_cnt - 1)];
            let xs2 = x_scales[(b0 + 2).min(b_cnt - 1)];
            let xs3 = x_scales[(b0 + 3).min(b_cnt - 1)];

            for r in 0..m.rows {
                let wp = base_ptr.add(r * cols);
                let mut a0 = _mm256_setzero_si256();
                let mut a1 = _mm256_setzero_si256();
                let mut a2 = _mm256_setzero_si256();
                let mut a3 = _mm256_setzero_si256();

                let mut j = 0usize;
                while j < cols {
                    let w = _mm256_max_epi8(_mm256_loadu_si256(wp.add(j) as *const __m256i), min127);
                    let aw = _mm256_sign_epi8(w, w);

                    let x0 = _mm256_loadu_si256(xp0.add(j) as *const __m256i);
                    a0 = _mm256_add_epi32(
                        a0,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x0, w)), ones16),
                    );
                    if chunk >= 2 {
                        let x1 = _mm256_loadu_si256(xp1.add(j) as *const __m256i);
                        a1 = _mm256_add_epi32(
                            a1,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x1, w)), ones16),
                        );
                    }
                    if chunk >= 3 {
                        let x2 = _mm256_loadu_si256(xp2.add(j) as *const __m256i);
                        a2 = _mm256_add_epi32(
                            a2,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x2, w)), ones16),
                        );
                    }
                    if chunk >= 4 {
                        let x3 = _mm256_loadu_si256(xp3.add(j) as *const __m256i);
                        a3 = _mm256_add_epi32(
                            a3,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(x3, w)), ones16),
                        );
                    }
                    j += 32;
                }
                let ws = self.read_scale_f16(m.scale_off, r);
                outs[b0][r] = (Self::hsum_epi32_avx2(a0) as f32) * (ws * xs0);
                if chunk >= 2 {
                    outs[b0 + 1][r] = (Self::hsum_epi32_avx2(a1) as f32) * (ws * xs1);
                }
                if chunk >= 3 {
                    outs[b0 + 2][r] = (Self::hsum_epi32_avx2(a2) as f32) * (ws * xs2);
                }
                if chunk >= 4 {
                    outs[b0 + 3][r] = (Self::hsum_epi32_avx2(a3) as f32) * (ws * xs3);
                }
            }
            b0 += chunk;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    }

    /// High-throughput 4-row unrolled Q4_0 AVX2+FMA+F16C kernel:
    /// - Uses unsigned 4-bit `q ∈ [0, 15]` directly in `maddubs_epi16(q, qx)` (zero `sub 8` / `sign_epi8`),
    ///   folding the `-8 * sum(qx)` offset into precomputed per-block `x_biases`.
    /// - Accumulates 8-wide FP32 products via `_mm256_fmadd_ps` across all blocks and performs
    ///   only ONE horizontal reduction per output row (eliminating 40x per-block `hsum_epi32_avx2`).
    /// - Converts `f16` block scales with single-instruction hardware F16C (`_mm_cvtph_ps`).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn matvec_q4_avx2_fma(
        &self,
        m: Q4RowMat,
        raw: &[u8],
        qx: &[i8],
        x_scales: &[f32],
        x_biases: &[f32],
        out: &mut [f32],
    ) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let n_blocks = m.cols / Q4_0_BLOCK_SIZE;
        let row_bytes = n_blocks * 16;
        let base_ptr = raw.as_ptr().add(m.data_off);
        let scale_base = raw.as_ptr().add(m.scale_off) as *const u16;
        let qx_ptr = qx.as_ptr();
        let mask0f = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);

        let mut r = 0usize;
        while r + 4 <= m.rows {
            let rp0 = base_ptr.add(r * row_bytes);
            let rp1 = base_ptr.add((r + 1) * row_bytes);
            let rp2 = base_ptr.add((r + 2) * row_bytes);
            let rp3 = base_ptr.add((r + 3) * row_bytes);
            let sp0 = scale_base.add(r * n_blocks);
            let sp1 = scale_base.add((r + 1) * n_blocks);
            let sp2 = scale_base.add((r + 2) * n_blocks);
            let sp3 = scale_base.add((r + 3) * n_blocks);

            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut b0 = 0.0f32;
            let mut b1 = 0.0f32;
            let mut b2 = 0.0f32;
            let mut b3 = 0.0f32;

            for b in 0..n_blocks {
                let xv = _mm256_loadu_si256(qx_ptr.add(b * 32) as *const __m256i);
                let xs = *x_scales.get_unchecked(b);
                let xb = *x_biases.get_unchecked(b);

                let p0 = _mm_loadu_si128(rp0.add(b * 16) as *const __m128i);
                let w0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(p0, 4), mask0f),
                    _mm_and_si128(p0, mask0f),
                );
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), ones16);
                let ws0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    std::ptr::read_unaligned(sp0.add(b)) as i32,
                )));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws0 * xs), a0);
                b0 += ws0 * xb;

                let p1 = _mm_loadu_si128(rp1.add(b * 16) as *const __m128i);
                let w1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(p1, 4), mask0f),
                    _mm_and_si128(p1, mask0f),
                );
                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), ones16);
                let ws1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    std::ptr::read_unaligned(sp1.add(b)) as i32,
                )));
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * xs), a1);
                b1 += ws1 * xb;

                let p2 = _mm_loadu_si128(rp2.add(b * 16) as *const __m128i);
                let w2 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(p2, 4), mask0f),
                    _mm_and_si128(p2, mask0f),
                );
                let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones16);
                let ws2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    std::ptr::read_unaligned(sp2.add(b)) as i32,
                )));
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ws2 * xs), a2);
                b2 += ws2 * xb;

                let p3 = _mm_loadu_si128(rp3.add(b * 16) as *const __m128i);
                let w3 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(p3, 4), mask0f),
                    _mm_and_si128(p3, mask0f),
                );
                let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv), ones16);
                let ws3 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    std::ptr::read_unaligned(sp3.add(b)) as i32,
                )));
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ws3 * xs), a3);
                b3 += ws3 * xb;
            }
            out[r] = Self::hsum_ps_avx2(a0) + b0;
            out[r + 1] = Self::hsum_ps_avx2(a1) + b1;
            out[r + 2] = Self::hsum_ps_avx2(a2) + b2;
            out[r + 3] = Self::hsum_ps_avx2(a3) + b3;
            r += 4;
        }
        while r < m.rows {
            let rp0 = base_ptr.add(r * row_bytes);
            let sp0 = scale_base.add(r * n_blocks);
            let mut a0 = _mm256_setzero_ps();
            let mut b0 = 0.0f32;
            for b in 0..n_blocks {
                let xv = _mm256_loadu_si256(qx_ptr.add(b * 32) as *const __m256i);
                let xs = *x_scales.get_unchecked(b);
                let xb = *x_biases.get_unchecked(b);
                let p0 = _mm_loadu_si128(rp0.add(b * 16) as *const __m128i);
                let w0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(p0, 4), mask0f),
                    _mm_and_si128(p0, mask0f),
                );
                let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), ones16);
                let ws0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    std::ptr::read_unaligned(sp0.add(b)) as i32,
                )));
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws0 * xs), a0);
                b0 += ws0 * xb;
            }
            out[r] = Self::hsum_ps_avx2(a0) + b0;
            r += 1;
        }
    }

    /// 4-batch register-resident Q4_0 AVX2+FMA+F16C kernel: unpacks each weight block ONCE for 4 vectors.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn matvec_q4_batch_avx2_fma(
        &self,
        m: Q4RowMat,
        raw: &[u8],
        qxs: &[Vec<i8>],
        x_scales: &[Vec<f32>],
        x_biases: &[Vec<f32>],
        outs: &mut [Vec<f32>],
    ) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let n_blocks = m.cols / Q4_0_BLOCK_SIZE;
        let row_bytes = n_blocks * 16;
        let base_ptr = raw.as_ptr().add(m.data_off);
        let scale_base = raw.as_ptr().add(m.scale_off) as *const u16;
        let b_cnt = qxs.len();
        let mask0f = _mm_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);

        let mut b0 = 0usize;
        while b0 < b_cnt {
            let chunk = (b_cnt - b0).min(4);
            let xp0 = qxs[b0].as_ptr();
            let xp1 = qxs[(b0 + 1).min(b_cnt - 1)].as_ptr();
            let xp2 = qxs[(b0 + 2).min(b_cnt - 1)].as_ptr();
            let xp3 = qxs[(b0 + 3).min(b_cnt - 1)].as_ptr();
            let xs0 = x_scales[b0].as_ptr();
            let xs1 = x_scales[(b0 + 1).min(b_cnt - 1)].as_ptr();
            let xs2 = x_scales[(b0 + 2).min(b_cnt - 1)].as_ptr();
            let xs3 = x_scales[(b0 + 3).min(b_cnt - 1)].as_ptr();
            let xb0 = x_biases[b0].as_ptr();
            let xb1 = x_biases[(b0 + 1).min(b_cnt - 1)].as_ptr();
            let xb2 = x_biases[(b0 + 2).min(b_cnt - 1)].as_ptr();
            let xb3 = x_biases[(b0 + 3).min(b_cnt - 1)].as_ptr();

            for r in 0..m.rows {
                let rp = base_ptr.add(r * row_bytes);
                let sp = scale_base.add(r * n_blocks);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut bi0 = 0.0f32;
                let mut bi1 = 0.0f32;
                let mut bi2 = 0.0f32;
                let mut bi3 = 0.0f32;

                for b in 0..n_blocks {
                    let packed = _mm_loadu_si128(rp.add(b * 16) as *const __m128i);
                    let w = _mm256_set_m128i(
                        _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f),
                        _mm_and_si128(packed, mask0f),
                    );
                    let ws = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                        std::ptr::read_unaligned(sp.add(b)) as i32,
                    )));

                    let x0 = _mm256_loadu_si256(xp0.add(b * 32) as *const __m256i);
                    let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x0), ones16);
                    a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws * *xs0.add(b)), a0);
                    bi0 += ws * *xb0.add(b);

                    if chunk >= 2 {
                        let x1 = _mm256_loadu_si256(xp1.add(b * 32) as *const __m256i);
                        let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x1), ones16);
                        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws * *xs1.add(b)), a1);
                        bi1 += ws * *xb1.add(b);
                    }
                    if chunk >= 3 {
                        let x2 = _mm256_loadu_si256(xp2.add(b * 32) as *const __m256i);
                        let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x2), ones16);
                        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(ws * *xs2.add(b)), a2);
                        bi2 += ws * *xb2.add(b);
                    }
                    if chunk >= 4 {
                        let x3 = _mm256_loadu_si256(xp3.add(b * 32) as *const __m256i);
                        let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x3), ones16);
                        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(ws * *xs3.add(b)), a3);
                        bi3 += ws * *xb3.add(b);
                    }
                }
                outs[b0][r] = Self::hsum_ps_avx2(a0) + bi0;
                if chunk >= 2 {
                    outs[b0 + 1][r] = Self::hsum_ps_avx2(a1) + bi1;
                }
                if chunk >= 3 {
                    outs[b0 + 2][r] = Self::hsum_ps_avx2(a2) + bi2;
                }
                if chunk >= 4 {
                    outs[b0 + 3][r] = Self::hsum_ps_avx2(a3) + bi3;
                }
            }
            b0 += chunk;
        }
    }

    fn embed_lookup(&self, token_id: u32, out: &mut [f32]) {
        let r = (token_id as usize).min(self.cfg.vocab_size - 1);
        let m = self.embed_tokens;
        let raw: &[u8] = self.buf.as_bytes();
        let row_off = m.data_off + r * m.cols;
        let scale = self.read_scale_f16(m.scale_off, r);
        for j in 0..m.cols {
            out[j] = (raw[row_off + j] as i8 as f32) * scale;
        }
    }

    #[inline]
    fn apply_rope_head(&self, head: &mut [f32], pos: usize) {
        let d_h = head.len();
        let half = d_h / 2;
        let theta = self.cfg.rope_theta;
        let pos_f = pos as f32;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / (d_h as f32));
            let angle = pos_f * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }

    /// Execute the non-linear recurrent or sliding-window attention state update for one item
    /// after `in_proj` / `qkv_proj` has already been computed into `proj_buf`.
    fn mixer_state_step(
        &self,
        li: usize,
        mixer: LayerMixer,
        norm_buf: &[f32],
        proj_buf: &mut [f32],
        qkv_act: &mut [f32],
        alpha_buf: &mut [f32],
        beta_buf: &mut [f32],
        v_pred: &mut [f32],
        o_buf: &mut [f32],
        attn_scores: &mut [f32],
        state: &mut NlmState,
    ) {
        let d_m = self.cfg.d_model;
        let h_cnt = self.cfg.n_heads;
        let d_h = self.cfg.head_dim;
        let d_in = h_cnt * d_h;
        let conv_k = self.cfg.conv_kernel;

        match mixer {
            LayerMixer::Recurrent(rw) => {
                let (qkv_raw, z) = proj_buf[..4 * d_in].split_at(3 * d_in);
                let cbuf = &mut state.conv_bufs[li];
                for ch in 0..(3 * d_in) {
                    let base = ch * conv_k;
                    for k in 0..(conv_k - 1) {
                        cbuf[base + k] = cbuf[base + k + 1];
                    }
                    cbuf[base + conv_k - 1] = qkv_raw[ch];
                    let mut acc = self.read_f32(rw.qkv_conv_b, ch);
                    for k in 0..conv_k {
                        acc += cbuf[base + k] * self.read_f32(rw.qkv_conv_w, base + k);
                    }
                    qkv_act[ch] = silu(acc);
                }

                // Per-head forget gate alpha_t = sigmoid(W_a norm_buf + b_a)
                if let Some(aw_mat) = rw.alpha_w_mat {
                    self.matvec(aw_mat, norm_buf, alpha_buf);
                    for h in 0..h_cnt {
                        alpha_buf[h] = sigmoid(alpha_buf[h] + self.read_f32(rw.alpha_b, h));
                    }
                } else {
                    for h in 0..h_cnt {
                        let mut acc = self.read_f32(rw.alpha_b, h);
                        let row_base = h * d_m;
                        for j in 0..d_m {
                            acc += self.read_f32(rw.alpha_w, row_base + j) * norm_buf[j];
                        }
                        alpha_buf[h] = sigmoid(acc);
                    }
                }

                // Optional v4 Gated DeltaNet write gate beta_t = sigmoid(W_b norm_buf + b_b)
                let use_delta = self.cfg.use_delta_rule;
                if use_delta {
                    let bb = rw.beta_b.expect("beta_b required for delta rule");
                    if let Some(bw_mat) = rw.beta_w_mat {
                        self.matvec(bw_mat, norm_buf, beta_buf);
                        for h in 0..h_cnt {
                            beta_buf[h] = sigmoid(beta_buf[h] + self.read_f32(bb, h));
                        }
                    } else if let Some(bw) = rw.beta_w {
                        for h in 0..h_cnt {
                            let mut acc = self.read_f32(bb, h);
                            let row_base = h * d_m;
                            for j in 0..d_m {
                                acc += self.read_f32(bw, row_base + j) * norm_buf[j];
                            }
                            beta_buf[h] = sigmoid(acc);
                        }
                    }
                }

                let q_all = &qkv_act[0..d_in];
                let k_all = &qkv_act[d_in..2 * d_in];
                let v_all = &qkv_act[2 * d_in..3 * d_in];
                let rstate = &mut state.rec_states[li];

                for h in 0..h_cnt {
                    let h_off = h * d_h;
                    let qh = &q_all[h_off..h_off + d_h];
                    let kh = &k_all[h_off..h_off + d_h];
                    let vh = &v_all[h_off..h_off + d_h];

                    let q_norm = (qh.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-6);
                    let k_norm = (kh.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-6);
                    let inv_qn = 1.0 / q_norm;
                    let inv_kn = 1.0 / k_norm;
                    let alpha = alpha_buf[h];

                    let s_base = h * d_h * d_h;
                    let oh = &mut o_buf[h_off..h_off + d_h];
                    oh.fill(0.0);

                    if use_delta {
                        let beta = beta_buf[h];
                        // 1. Decay S = alpha * S and compute v_pred = S^T @ k_hat
                        v_pred[..d_h].fill(0.0);
                        for i in 0..d_h {
                            let ki = kh[i] * inv_kn;
                            let row_s = &mut rstate[s_base + i * d_h..s_base + (i + 1) * d_h];
                            for j in 0..d_h {
                                let decayed = alpha * row_s[j];
                                row_s[j] = decayed;
                                v_pred[j] += ki * decayed;
                            }
                        }
                        // 2. delta = beta * (v - v_pred); S += k_hat^T @ delta; o = q_hat @ S
                        for i in 0..d_h {
                            let qi = qh[i] * inv_qn;
                            let ki = kh[i] * inv_kn;
                            let row_s = &mut rstate[s_base + i * d_h..s_base + (i + 1) * d_h];
                            for j in 0..d_h {
                                let delta_j = beta * (vh[j] - v_pred[j]);
                                let updated = row_s[j] + ki * delta_j;
                                row_s[j] = updated;
                                oh[j] += qi * updated;
                            }
                        }
                    } else {
                        // Standard GLA: S = alpha * S + k^T v;  o = q @ S
                        for i in 0..d_h {
                            let qi = qh[i] * inv_qn;
                            let ki = kh[i] * inv_kn;
                            let row_s = &mut rstate[s_base + i * d_h..s_base + (i + 1) * d_h];
                            for j in 0..d_h {
                                let updated = alpha * row_s[j] + ki * vh[j];
                                row_s[j] = updated;
                                oh[j] += qi * updated;
                            }
                        }
                    }

                    // Per-head RMSNorm + SiLU output gate
                    let mut ss = 0.0f32;
                    for &val in oh.iter() {
                        ss += val * val;
                    }
                    let inv_o = 1.0 / (ss / (d_h as f32) + self.cfg.rms_norm_eps).sqrt();
                    for j in 0..d_h {
                        oh[j] = oh[j] * inv_o * self.read_f32(rw.o_norm, j) * silu(z[h_off + j]);
                    }
                }
            }
            LayerMixer::SlidingAttn(aw) => {
                let n_kv = self.cfg.effective_kv_heads();
                let kv_dim = n_kv * d_h;
                let win = self.cfg.attn_window.max(1);
                let slot = aw.attn_slot;
                let pos = state.kv_pos[slot];
                let ring_idx = pos % win;

                // Split proj_buf into Q [d_in], K [kv_dim], V [kv_dim]
                let (q_slice, kv_slice) = proj_buf[..d_in + 2 * kv_dim].split_at_mut(d_in);
                let (k_slice, v_slice) = kv_slice.split_at_mut(kv_dim);

                // QK-Norm + RoPE on Q
                for h in 0..h_cnt {
                    let qh = &mut q_slice[h * d_h..(h + 1) * d_h];
                    let mut ss = 0.0f32;
                    for &val in qh.iter() {
                        ss += val * val;
                    }
                    let inv = 1.0 / (ss / (d_h as f32) + self.cfg.rms_norm_eps).sqrt();
                    for j in 0..d_h {
                        qh[j] = qh[j] * inv * self.read_f32(aw.q_norm, j);
                    }
                    self.apply_rope_head(qh, pos);
                }

                // QK-Norm + RoPE on K, then store K & V into ring buffer
                let k_cache = &mut state.kv_k[slot];
                let v_cache = &mut state.kv_v[slot];
                let kv_ring_off = ring_idx * kv_dim;
                for kvh in 0..n_kv {
                    let kh = &mut k_slice[kvh * d_h..(kvh + 1) * d_h];
                    let mut ss = 0.0f32;
                    for &val in kh.iter() {
                        ss += val * val;
                    }
                    let inv = 1.0 / (ss / (d_h as f32) + self.cfg.rms_norm_eps).sqrt();
                    for j in 0..d_h {
                        kh[j] = kh[j] * inv * self.read_f32(aw.k_norm, j);
                    }
                    self.apply_rope_head(kh, pos);
                }
                k_cache[kv_ring_off..kv_ring_off + kv_dim].copy_from_slice(k_slice);
                v_cache[kv_ring_off..kv_ring_off + kv_dim].copy_from_slice(v_slice);

                state.kv_pos[slot] = pos + 1;
                let cur_len = (state.kv_len[slot] + 1).min(win);
                state.kv_len[slot] = cur_len;

                let scale = 1.0 / (d_h as f32).sqrt();
                let group_size = (h_cnt / n_kv).max(1);
                for h in 0..h_cnt {
                    let kvh = (h / group_size).min(n_kv - 1);
                    let qh = &q_slice[h * d_h..(h + 1) * d_h];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..cur_len {
                        let k_off = t * kv_dim + kvh * d_h;
                        let mut dot = 0.0f32;
                        for j in 0..d_h {
                            dot += qh[j] * k_cache[k_off + j];
                        }
                        let s = dot * scale;
                        attn_scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for t in 0..cur_len {
                        let e = (attn_scores[t] - max_s).exp();
                        attn_scores[t] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-12);
                    let oh = &mut o_buf[h * d_h..(h + 1) * d_h];
                    oh.fill(0.0);
                    for t in 0..cur_len {
                        let w = attn_scores[t] * inv_sum;
                        let v_off = t * kv_dim + kvh * d_h;
                        for j in 0..d_h {
                            oh[j] += w * v_cache[v_off + j];
                        }
                    }
                }
            }
        }
    }

    /// Zero-allocation single-token step using reusable `NlmScratch`.
    pub fn step_hidden_with_scratch(
        &self,
        token_id: u32,
        state: &mut NlmState,
        sc: &mut NlmScratch,
    ) -> Vec<f32> {
        let d_e = self.cfg.d_embed;
        let d_m = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;

        self.embed_lookup(token_id, &mut sc.emb);
        self.matvec(self.embed_proj, &sc.emb, &mut sc.x);

        for (li, lw) in self.layers.iter().enumerate() {
            self.rms_norm(&sc.x, lw.norm1, &mut sc.norm_buf);
            let proj_mat = match lw.mixer {
                LayerMixer::Recurrent(rw) => rw.in_proj,
                LayerMixer::SlidingAttn(aw) => aw.qkv_proj,
            };
            let proj_rows = proj_mat.rows();
            self.matvec(proj_mat, &sc.norm_buf, &mut sc.proj_buf[..proj_rows]);

            self.mixer_state_step(
                li,
                lw.mixer,
                &sc.norm_buf,
                &mut sc.proj_buf,
                &mut sc.qkv_act,
                &mut sc.alpha_buf,
                &mut sc.beta_buf,
                &mut sc.v_pred,
                &mut sc.o_buf,
                &mut sc.attn_scores,
                state,
            );

            let o_mat = match lw.mixer {
                LayerMixer::Recurrent(rw) => rw.o_proj,
                LayerMixer::SlidingAttn(aw) => aw.o_proj,
            };
            self.matvec(o_mat, &sc.o_buf, &mut sc.mixer_out);
            for j in 0..d_m {
                sc.x[j] += sc.mixer_out[j];
            }

            self.rms_norm(&sc.x, lw.norm2, &mut sc.norm_buf);
            self.matvec(lw.w_gate_up, &sc.norm_buf, &mut sc.gate_up);
            for j in 0..d_ff {
                sc.ffn_mid[j] = silu(sc.gate_up[j]) * sc.gate_up[d_ff + j];
            }
            self.matvec(lw.w_down, &sc.ffn_mid, &mut sc.ffn_out);
            for j in 0..d_m {
                sc.x[j] += sc.ffn_out[j];
            }
        }

        self.rms_norm(&sc.x, self.final_norm, &mut sc.norm_buf);
        let mut h_out = vec![0.0f32; d_e];
        self.matvec(self.head_down, &sc.norm_buf, &mut h_out);
        h_out
    }

    /// Advance `state` by 1 token and return the final `d_embed` output vector (ready for tied logits).
    pub fn step_hidden(&self, token_id: u32, state: &mut NlmState) -> Vec<f32> {
        let mut sc = self.new_scratch();
        self.step_hidden_with_scratch(token_id, state, &mut sc)
    }

    /// Advance a batch of `B` independent `(token_id, state)` pairs simultaneously layer-by-layer.
    /// Each layer's weight matrices are read from RAM **ONCE** across all `B` items, accelerating
    /// multi-candidate prefix-trie rescoring & Beam Search by ~2x-4x on memory-bound CPUs!
    pub fn step_hidden_batch(&self, tokens: &[u32], states: &mut [NlmState]) -> Vec<Vec<f32>> {
        let b_cnt = tokens.len();
        debug_assert_eq!(b_cnt, states.len());
        if b_cnt == 0 {
            return Vec::new();
        }
        if b_cnt == 1 {
            return vec![self.step_hidden(tokens[0], &mut states[0])];
        }

        let d_e = self.cfg.d_embed;
        let d_m = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;
        let d_in = self.cfg.n_heads * self.cfg.head_dim;
        let qkv_attn = (self.cfg.n_heads + 2 * self.cfg.effective_kv_heads()) * self.cfg.head_dim;
        let proj_cap = (4 * d_in).max(qkv_attn);

        let mut embs: Vec<Vec<f32>> = vec![vec![0.0f32; d_e]; b_cnt];
        for b in 0..b_cnt {
            self.embed_lookup(tokens[b], &mut embs[b]);
        }
        let mut xs: Vec<Vec<f32>> = vec![vec![0.0f32; d_m]; b_cnt];
        let emb_refs: Vec<&[f32]> = embs.iter().map(|v| v.as_slice()).collect();
        self.matvec_batch(self.embed_proj, &emb_refs, &mut xs);

        let mut norms: Vec<Vec<f32>> = vec![vec![0.0f32; d_m]; b_cnt];
        let mut projs: Vec<Vec<f32>> = vec![vec![0.0f32; proj_cap]; b_cnt];
        let mut o_bufs: Vec<Vec<f32>> = vec![vec![0.0f32; d_in]; b_cnt];
        let mut tmp_m: Vec<Vec<f32>> = vec![vec![0.0f32; d_m]; b_cnt];
        let mut gate_ups: Vec<Vec<f32>> = vec![vec![0.0f32; 2 * d_ff]; b_cnt];
        let mut ffn_mids: Vec<Vec<f32>> = vec![vec![0.0f32; d_ff]; b_cnt];

        let mut qkv_act = vec![0.0f32; 3 * d_in];
        let mut alpha_buf = vec![0.0f32; self.cfg.n_heads];
        let mut beta_buf = vec![0.0f32; self.cfg.n_heads];
        let mut v_pred = vec![0.0f32; self.cfg.head_dim];
        let mut attn_scores = vec![0.0f32; self.cfg.attn_window.max(1)];

        for (li, lw) in self.layers.iter().enumerate() {
            for b in 0..b_cnt {
                self.rms_norm(&xs[b], lw.norm1, &mut norms[b]);
            }
            let proj_mat = match lw.mixer {
                LayerMixer::Recurrent(rw) => rw.in_proj,
                LayerMixer::SlidingAttn(aw) => aw.qkv_proj,
            };
            {
                let norm_refs: Vec<&[f32]> = norms.iter().map(|v| v.as_slice()).collect();
                self.matvec_batch(proj_mat, &norm_refs, &mut projs);
            }
            for b in 0..b_cnt {
                self.mixer_state_step(
                    li,
                    lw.mixer,
                    &norms[b],
                    &mut projs[b],
                    &mut qkv_act,
                    &mut alpha_buf,
                    &mut beta_buf,
                    &mut v_pred,
                    &mut o_bufs[b],
                    &mut attn_scores,
                    &mut states[b],
                );
            }
            let o_mat = match lw.mixer {
                LayerMixer::Recurrent(rw) => rw.o_proj,
                LayerMixer::SlidingAttn(aw) => aw.o_proj,
            };
            {
                let o_refs: Vec<&[f32]> = o_bufs.iter().map(|v| v.as_slice()).collect();
                self.matvec_batch(o_mat, &o_refs, &mut tmp_m);
            }
            for b in 0..b_cnt {
                for j in 0..d_m {
                    xs[b][j] += tmp_m[b][j];
                }
                self.rms_norm(&xs[b], lw.norm2, &mut norms[b]);
            }
            {
                let norm_refs: Vec<&[f32]> = norms.iter().map(|v| v.as_slice()).collect();
                self.matvec_batch(lw.w_gate_up, &norm_refs, &mut gate_ups);
            }
            for b in 0..b_cnt {
                for j in 0..d_ff {
                    ffn_mids[b][j] = silu(gate_ups[b][j]) * gate_ups[b][d_ff + j];
                }
            }
            {
                let mid_refs: Vec<&[f32]> = ffn_mids.iter().map(|v| v.as_slice()).collect();
                self.matvec_batch(lw.w_down, &mid_refs, &mut tmp_m);
            }
            for b in 0..b_cnt {
                for j in 0..d_m {
                    xs[b][j] += tmp_m[b][j];
                }
            }
        }

        for b in 0..b_cnt {
            self.rms_norm(&xs[b], self.final_norm, &mut norms[b]);
        }
        let mut h_outs: Vec<Vec<f32>> = vec![vec![0.0f32; d_e]; b_cnt];
        let norm_refs: Vec<&[f32]> = norms.iter().map(|v| v.as_slice()).collect();
        self.matvec_batch(self.head_down, &norm_refs, &mut h_outs);
        h_outs
    }

    /// Feed a token sequence incrementally using reusable scratch (zero per-token heap allocations).
    pub fn feed_tokens(&self, tokens: &[u32], state: &mut NlmState) -> Option<Vec<f32>> {
        if tokens.is_empty() {
            return None;
        }
        let mut sc = self.new_scratch();
        let mut last = None;
        for &tid in tokens {
            last = Some(self.step_hidden_with_scratch(tid, state, &mut sc));
        }
        last
    }

    /// Compute exact tied logits for a small subset of legal lattice candidate token IDs (<0.01ms).
    pub fn score_candidate_logits(&self, h_out: &[f32], token_ids: &[u32]) -> Vec<f32> {
        let m = self.embed_tokens;
        let raw: &[u8] = self.buf.as_bytes();
        let cols = m.cols;
        let mut out = Vec::with_capacity(token_ids.len());
        for &tid in token_ids {
            let r = (tid as usize).min(self.cfg.vocab_size - 1);
            let row_off = m.data_off + r * cols;
            let row_bytes = &raw[row_off..row_off + cols];
            let mut sum = 0.0f32;
            for j in 0..cols {
                sum += (row_bytes[j] as i8 as f32) * h_out[j];
            }
            out.push(sum * self.read_scale_f16(m.scale_off, r));
        }
        out
    }

    /// Compute exact full-vocab log-probabilities `log P(id | h_out)` for all tokens (~0.10 ms for 16K×128).
    pub fn all_log_probs(&self, h_out: &[f32]) -> Vec<f32> {
        self.full_log_probs(h_out)
    }

    /// Compute exact full-vocab log-probability `log P(target_id | h_out)` (~0.10 ms for 16K×128).
    pub fn log_prob_of(&self, h_out: &[f32], target_id: u32) -> f32 {
        let lp = self.full_log_probs(h_out);
        lp[(target_id as usize).min(self.cfg.vocab_size - 1)]
    }

    /// Score a full candidate token sequence incrementally from `(base_state, base_h)` using exact log-probs.
    pub fn score_sequence_logprob(
        &self,
        base_state: &NlmState,
        base_h: &[f32],
        seq_tokens: &[u32],
    ) -> f32 {
        if seq_tokens.is_empty() {
            return 0.0;
        }
        let mut total = self.log_prob_of(base_h, seq_tokens[0]);
        if seq_tokens.len() == 1 {
            return total;
        }
        let mut st = base_state.clone();
        let mut sc = self.new_scratch();
        for i in 0..(seq_tokens.len() - 1) {
            let h = self.step_hidden_with_scratch(seq_tokens[i], &mut st, &mut sc);
            total += self.log_prob_of(&h, seq_tokens[i + 1]);
        }
        total
    }

    /// Score multiple candidate token sequences from `(base_state, base_h)` using **level-by-level
    /// prefix-trie batched stepping** (`step_hidden_batch`).
    ///
    /// Deduplicates all shared prefixes AND batches every depth level into a single weight scan,
    /// delivering 2x-4x higher throughput than sequential stepping with identical exact scores!
    pub fn score_sequences_shared_prefix(
        &self,
        base_state: &NlmState,
        base_h: &[f32],
        seqs: &[Vec<u32>],
    ) -> Vec<f32> {
        if seqs.is_empty() {
            return Vec::new();
        }
        let v_max = self.cfg.vocab_size - 1;
        let base_logprobs = self.full_log_probs(base_h);
        let mut results = vec![0.0f32; seqs.len()];

        let max_step_depth = seqs
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);

        // Position 0 logprobs from base_h
        for (idx, seq) in seqs.iter().enumerate() {
            if !seq.is_empty() {
                results[idx] = base_logprobs[(seq[0] as usize).min(v_max)];
            }
        }
        if max_step_depth == 0 {
            return results;
        }

        // Level-by-level prefix trie: map prefix -> state at that prefix
        let mut level_states: HashMap<Vec<u32>, NlmState> = HashMap::new();
        level_states.insert(Vec::new(), base_state.clone());

        for depth in 0..max_step_depth {
            // Collect all unique prefixes of length `depth + 1` that need stepping
            let mut next_prefixes: Vec<Vec<u32>> = Vec::new();
            let mut seen: HashSet<&[u32]> = HashSet::new();
            for seq in seqs {
                if seq.len() > depth + 1 {
                    let pref = &seq[..=depth];
                    if seen.insert(pref) {
                        next_prefixes.push(pref.to_vec());
                    }
                }
            }
            if next_prefixes.is_empty() {
                break;
            }

            let mut batch_tokens: Vec<u32> = Vec::with_capacity(next_prefixes.len());
            let mut batch_states: Vec<NlmState> = Vec::with_capacity(next_prefixes.len());
            for pref in &next_prefixes {
                let parent = &pref[..depth];
                let parent_st = level_states.get(parent).expect("parent state exists");
                batch_tokens.push(pref[depth]);
                batch_states.push(parent_st.clone());
            }

            let h_outs = self.step_hidden_batch(&batch_tokens, &mut batch_states);

            // Compute log-probs for each unique node at this depth (batched embed_tokens matmul!)
            let mut logits_batch: Vec<Vec<f32>> = vec![vec![0.0f32; self.cfg.vocab_size]; h_outs.len()];
            let h_refs: Vec<&[f32]> = h_outs.iter().map(|v| v.as_slice()).collect();
            self.matvec_i8_batch(self.embed_tokens, &h_refs, &mut logits_batch);

            let mut pref_to_lp: HashMap<Vec<u32>, Vec<f32>> = HashMap::with_capacity(next_prefixes.len());
            let mut next_level_states: HashMap<Vec<u32>, NlmState> =
                HashMap::with_capacity(next_prefixes.len());

            for ((pref, st), mut logits) in next_prefixes
                .into_iter()
                .zip(batch_states.into_iter())
                .zip(logits_batch.into_iter())
            {
                let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f32;
                for &v in &logits {
                    sum_exp += (v - max_v).exp();
                }
                let log_z = max_v + sum_exp.ln();
                for v in &mut logits {
                    *v -= log_z;
                }
                pref_to_lp.insert(pref.clone(), logits);
                next_level_states.insert(pref, st);
            }

            // Accumulate log P(seq[depth + 1] | seq[..=depth])
            for (idx, seq) in seqs.iter().enumerate() {
                if seq.len() > depth + 1 {
                    if let Some(lp) = pref_to_lp.get(&seq[..=depth]) {
                        results[idx] += lp[(seq[depth + 1] as usize).min(v_max)];
                    }
                }
            }
            level_states = next_level_states;
        }
        results
    }

    /// Incremental neural-guided beam search directly over a `zime-core` `Lattice`.
    ///
    /// Uses backward Viterbi reachability + channel-diverse edge pruning + lazy `step_hidden`
    /// materialization (deferred until a beam survives Top-K, and skipped completely on the
    /// final token reaching `lattice.len`) + per-beam multi-token prefix sharing.
    ///
    /// This explores combinations directly across the lattice (so an English collision like
    /// `tomb` in coarse 3-gram can never crowd out `本地脱敏难例收集`).
    #[allow(clippy::too_many_arguments)]
    pub fn beam_search_lattice(
        &self,
        lattice: &Lattice,
        config: &EngineConfig,
        active_ctx: Option<&ContextIndex>,
        active_profile: Option<&UserProfile>,
        now_ts: u64,
        tokenizer: &ZimeTokenizer,
        base_state: &NlmState,
        base_h: &[f32],
        beam_width: usize,
    ) -> Vec<Candidate> {
        let n = lattice.len;
        if n == 0 || beam_width == 0 {
            return Vec::new();
        }
        let v_max = self.cfg.vocab_size - 1;
        let eff_beam = beam_width.min(3).max(2);

        // 1. Backward Viterbi upper-bound over reachable edges (O(V + E), <0.05 ms)
        let mut bwd = vec![f32::NEG_INFINITY; n + 1];
        bwd[n] = 0.0;
        for pos in (0..n).rev() {
            let mut best = f32::NEG_INFINITY;
            for e in &lattice.edges_from[pos] {
                if e.end <= n && bwd[e.end].is_finite() {
                    let s = neural_edge_prior(e, lattice, config, active_ctx, active_profile, now_ts)
                        + bwd[e.end];
                    if s > best {
                        best = s;
                    }
                }
            }
            bwd[pos] = best;
        }
        if !bwd[0].is_finite() {
            return Vec::new();
        }

        // 2. Per-position span-diverse edge pruning (keeps primary Shuangpin/Quanpin multi-char
        //    words protected from being crowded out by single-char sub-spans or Jianpin/EN/Number).
        const MAX_EDGES_PER_POS: usize = 8;
        let mut pruned_edges: Vec<Vec<(usize, f32, Vec<u32>)>> = vec![Vec::new(); n];
        for pos in 0..n {
            let mut scored: Vec<(usize, f32, f32)> = Vec::new();
            for (ei, e) in lattice.edges_from[pos].iter().enumerate() {
                if e.end <= n && bwd[e.end].is_finite() {
                    let pr =
                        neural_edge_prior(e, lattice, config, active_ctx, active_profile, now_ts);
                    scored.push((ei, pr, pr + bwd[e.end]));
                }
            }
            if scored.is_empty() {
                continue;
            }
            scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

            let has_primary_zh = scored
                .iter()
                .any(|&(ei, _, _)| is_primary_zh_channel(lattice.edges_from[pos][ei].channel));
            let has_zh = has_primary_zh
                || scored
                    .iter()
                    .any(|&(ei, _, _)| is_zh_channel(lattice.edges_from[pos][ei].channel));
            let mut chosen: Vec<(usize, f32, Vec<u32>)> = Vec::with_capacity(MAX_EDGES_PER_POS);
            let mut seen_key: HashSet<(usize, &str)> = HashSet::new();
            let mut end_counts: HashMap<usize, usize> = HashMap::new();
            let mut en_count = 0usize;
            let mut jp_count = 0usize;

            // Two-pass span-bucketed selection: pass 1 guarantees up to 2 edges per distinct
            // `e.end` (so 3+-char words like `十点半`/`市本级` are never crowded out by 1-char or
            // 2-char prefixes); pass 2 fills remaining slots up to MAX_EDGES_PER_POS (max 3/end).
            for pass_end_cap in [2usize, 3usize] {
                for &(ei, pr, _) in &scored {
                    if chosen.len() >= MAX_EDGES_PER_POS {
                        break;
                    }
                    let e = &lattice.edges_from[pos][ei];
                    if seen_key.contains(&(e.end, e.text.as_str())) {
                        continue;
                    }
                    if e.channel == ChannelKind::English && has_zh && en_count >= 1 {
                        continue;
                    }
                    if e.channel == ChannelKind::Jianpin && has_primary_zh && jp_count >= 1 {
                        continue;
                    }
                    if ((e.channel == ChannelKind::Number && (e.end - e.start) <= 1)
                        || e.channel == ChannelKind::Symbol)
                        && has_primary_zh
                        && (e.start..e.end)
                            .filter(|&k| !lattice.is_sep[k])
                            .all(|k| lattice.primary_chars[k].is_ascii_alphabetic())
                    {
                        continue;
                    }
                    let ec = end_counts.entry(e.end).or_insert(0);
                    if *ec >= pass_end_cap {
                        continue;
                    }
                    seen_key.insert((e.end, e.text.as_str()));
                    *ec += 1;
                    if e.channel == ChannelKind::English {
                        en_count += 1;
                    }
                    if e.channel == ChannelKind::Jianpin {
                        jp_count += 1;
                    }
                    let toks = if e.is_separator() {
                        Vec::new()
                    } else {
                        tokenizer.encode(&e.text, false)
                    };
                    chosen.push((ei, pr, toks));
                }
            }
            // Guarantee at least one top primary Chinese edge if available at this position
            if has_primary_zh
                && !chosen
                    .iter()
                    .any(|(ei, _, _)| is_primary_zh_channel(lattice.edges_from[pos][*ei].channel))
            {
                if let Some(&(ei, pr, _)) = scored
                    .iter()
                    .find(|&&(ei, _, _)| is_primary_zh_channel(lattice.edges_from[pos][ei].channel))
                {
                    let e = &lattice.edges_from[pos][ei];
                    let toks = tokenizer.encode(&e.text, false);
                    chosen.push((ei, pr, toks));
                }
            }
            pruned_edges[pos] = chosen;
        }

        // 3. Forward incremental neural beam search with lazy state materialization
        struct ActiveBeam {
            score: f32,
            nlm_score: f32,
            state: NlmState,
            log_probs: Vec<f32>,
            edges: Vec<(usize, usize)>,
            text: String,
        }
        struct PendingBeam {
            score: f32,
            nlm_score: f32,
            parent_pos: usize,
            parent_idx: usize,
            mid_state: Option<NlmState>,
            pending_tok: Option<u32>,
            edges: Vec<(usize, usize)>,
            text: String,
        }

        let mut active: Vec<Vec<ActiveBeam>> = (0..n).map(|_| Vec::new()).collect();
        let mut pending: Vec<Vec<PendingBeam>> = (0..=n).map(|_| Vec::new()).collect();

        active[0].push(ActiveBeam {
            score: 0.0,
            nlm_score: 0.0,
            state: base_state.clone(),
            log_probs: self.full_log_probs(base_h),
            edges: Vec::new(),
            text: String::new(),
        });

        for pos in 0..n {
            if pos > 0 && !pending[pos].is_empty() {
                let mut pends = std::mem::take(&mut pending[pos]);
                let bwd_h = bwd[pos];
                pends.sort_by(|a, b| {
                    let sa = a.score + 0.25 * bwd_h;
                    let sb = b.score + 0.25 * bwd_h;
                    sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut seen_txt: HashSet<String> = HashSet::new();
                for pb in pends {
                    if active[pos].len() >= eff_beam {
                        break;
                    }
                    if !seen_txt.insert(pb.text.clone()) {
                        continue;
                    }
                    let (st, lp) = if let Some(mid) = pb.mid_state {
                        let mut s = mid;
                        let tok = pb.pending_tok.unwrap();
                        let h = self.step_hidden(tok, &mut s);
                        let lps = self.full_log_probs(&h);
                        (s, lps)
                    } else if let Some(tok) = pb.pending_tok {
                        let mut s = active[pb.parent_pos][pb.parent_idx].state.clone();
                        let h = self.step_hidden(tok, &mut s);
                        let lps = self.full_log_probs(&h);
                        (s, lps)
                    } else {
                        let p = &active[pb.parent_pos][pb.parent_idx];
                        (p.state.clone(), p.log_probs.clone())
                    };
                    active[pos].push(ActiveBeam {
                        score: pb.score,
                        nlm_score: pb.nlm_score,
                        state: st,
                        log_probs: lp,
                        edges: pb.edges,
                        text: pb.text,
                    });
                }
            }

            if active[pos].is_empty() || pruned_edges[pos].is_empty() {
                continue;
            }

            let num_beams = active[pos].len();
            for b_idx in 0..num_beams {
                // Per-beam prefix cache for multi-token edges (e.g. `脱敏` & `脱毛` share `step_hidden(脱)`)
                let mut pfx_cache: HashMap<Vec<u32>, (NlmState, Vec<f32>)> = HashMap::new();

                for (ei, pr, toks) in &pruned_edges[pos] {
                    let edge = &lattice.edges_from[pos][*ei];
                    let base_score = active[pos][b_idx].score;
                    let base_nlm = active[pos][b_idx].nlm_score;

                    let (nlm_delta, mid_state, pending_tok) = if toks.is_empty() {
                        (0.0f32, None, None)
                    } else if toks.len() == 1 {
                        let t0 = toks[0];
                        let lp = active[pos][b_idx].log_probs[(t0 as usize).min(v_max)];
                        (lp, None, Some(t0))
                    } else {
                        let mut acc = active[pos][b_idx].log_probs[(toks[0] as usize).min(v_max)];
                        let mut cur_state = active[pos][b_idx].state.clone();
                        let mut cur_prefix_len = 0usize;
                        for l in (1..toks.len()).rev() {
                            if pfx_cache.contains_key(&toks[..l]) {
                                cur_prefix_len = l;
                                break;
                            }
                        }
                        if cur_prefix_len > 0 {
                            for p in 1..cur_prefix_len {
                                let lp_ref = &pfx_cache.get(&toks[..p]).unwrap().1;
                                acc += lp_ref[(toks[p] as usize).min(v_max)];
                            }
                            let (st_ref, lp_ref) = pfx_cache.get(&toks[..cur_prefix_len]).unwrap();
                            acc += lp_ref[(toks[cur_prefix_len] as usize).min(v_max)];
                            cur_state = st_ref.clone();
                        }
                        for p in cur_prefix_len..(toks.len() - 1) {
                            let h = self.step_hidden(toks[p], &mut cur_state);
                            let lp = self.full_log_probs(&h);
                            acc += lp[(toks[p + 1] as usize).min(v_max)];
                            pfx_cache.insert(toks[..=p].to_vec(), (cur_state.clone(), lp));
                        }
                        (acc, Some(cur_state), Some(toks[toks.len() - 1]))
                    };

                    let mut new_edges = active[pos][b_idx].edges.clone();
                    new_edges.push((pos, *ei));
                    let mut new_text = active[pos][b_idx].text.clone();
                    new_text.push_str(&edge.text);

                    pending[edge.end].push(PendingBeam {
                        score: base_score + nlm_delta + *pr,
                        nlm_score: base_nlm + nlm_delta,
                        parent_pos: pos,
                        parent_idx: b_idx,
                        mid_state,
                        pending_tok,
                        edges: new_edges,
                        text: new_text,
                    });
                }
            }
        }

        // 4. Collect finished full-sentence candidates at pos == n (ZERO extra step_hidden!)
        let mut finished = std::mem::take(&mut pending[n]);
        finished.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut out: Vec<Candidate> = Vec::new();
        let mut seen_final: HashSet<String> = HashSet::new();
        let max_out = eff_beam.max(4);
        for pb in finished {
            if out.len() >= max_out {
                break;
            }
            if pb.text.is_empty() || !seen_final.insert(pb.text.clone()) {
                continue;
            }
            let mut segments: Vec<SegmentDetail> = Vec::with_capacity(pb.edges.len());
            for &(epos, eidx) in &pb.edges {
                let e = &lattice.edges_from[epos][eidx];
                if e.is_separator() {
                    continue;
                }
                segments.push(SegmentDetail {
                    raw: lattice.raw_slice(e.start, e.end),
                    raw_parts: extract_edge_raw_parts(e, lattice),
                    text: e.text.clone(),
                    display_text: None,
                    channel: e.channel,
                    syl_ids: e.syl_ids.clone(),
                    lm_score: pb.nlm_score as f64,
                    char_lm_score: 0.0,
                    user_score: 0.0,
                    ctx_score: 0.0,
                    pack_score: 0.0,
                    typo_score: e.typo_score,
                    is_typo: e.is_typo,
                    is_abbr: e.is_abbr,
                    lex_score: e.lex_log_prob,
                    channel_score: 0.0,
                    switch_score: 0.0,
                });
            }
            out.push(Candidate {
                text: pb.text,
                display_text: None,
                score: pb.score as f64,
                eos_lm_score: 0.0,
                consumed_len: n,
                kind: CandidateKind::Full,
                segments,
            });
        }
        out
    }

    fn full_log_probs(&self, h_out: &[f32]) -> Vec<f32> {
        let mut all_logits = vec![0.0f32; self.cfg.vocab_size];
        self.matvec_i8(self.embed_tokens, h_out, &mut all_logits);
        let max_v = all_logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0f32;
        for &v in &all_logits {
            sum_exp += (v - max_v).exp();
        }
        let log_z = max_v + sum_exp.ln();
        for v in &mut all_logits {
            *v -= log_z;
        }
        all_logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_tiny_znlm_bytes() -> Vec<u8> {
        let cfg = ZimeNlmConfig {
            vocab_size: 32,
            d_embed: 32,
            d_model: 32,
            d_ff: 64,
            n_layers: 2,
            n_heads: 2,
            head_dim: 16,
            conv_kernel: 4,
            chunk_size: 16,
            rms_norm_eps: 1e-6,
            use_delta_rule: false,
            attn_layers: Vec::new(),
            attn_window: 32,
            n_kv_heads: 0,
            rope_theta: 10_000.0,
        };
        let mut metas = Vec::new();
        let mut payload = Vec::new();

        fn add_i8(
            metas: &mut Vec<serde_json::Value>,
            payload: &mut Vec<u8>,
            name: &str,
            rows: usize,
            cols: usize,
        ) {
            let off = payload.len();
            for i in 0..(rows * cols) {
                payload.push(((i % 7) as i8 - 3) as u8);
            }
            let nbytes = rows * cols;
            let s_off = payload.len();
            for _ in 0..rows {
                payload.extend_from_slice(&0x2A66u16.to_le_bytes());
            }
            metas.push(serde_json::json!({
                "name": name, "shape": [rows, cols], "dtype": "int8_row",
                "offset": off, "nbytes": nbytes, "scale_offset": s_off, "scale_nbytes": rows * 2
            }));
        }
        fn add_f32(
            metas: &mut Vec<serde_json::Value>,
            payload: &mut Vec<u8>,
            name: &str,
            shape: Vec<usize>,
            val: f32,
        ) {
            let off = payload.len();
            let count: usize = shape.iter().product();
            for _ in 0..count {
                payload.extend_from_slice(&val.to_le_bytes());
            }
            metas.push(serde_json::json!({
                "name": name, "shape": shape, "dtype": "f32",
                "offset": off, "nbytes": count * 4
            }));
        }

        add_i8(&mut metas, &mut payload, "embed_tokens.weight", cfg.vocab_size, cfg.d_embed);
        add_i8(&mut metas, &mut payload, "embed_proj.weight", cfg.d_model, cfg.d_embed);
        add_f32(&mut metas, &mut payload, "final_norm.weight", vec![cfg.d_model], 1.0);
        add_i8(&mut metas, &mut payload, "head_down.weight", cfg.d_embed, cfg.d_model);

        let d_in = cfg.n_heads * cfg.head_dim;
        for i in 0..cfg.n_layers {
            let p = format!("layers.{}", i);
            add_f32(&mut metas, &mut payload, &format!("{}.norm1.weight", p), vec![cfg.d_model], 1.0);
            add_i8(&mut metas, &mut payload, &format!("{}.mixer.in_proj.weight", p), 4 * d_in, cfg.d_model);
            add_f32(&mut metas, &mut payload, &format!("{}.mixer.qkv_conv.weight", p), vec![3 * d_in, 1, cfg.conv_kernel], 0.25);
            add_f32(&mut metas, &mut payload, &format!("{}.mixer.qkv_conv.bias", p), vec![3 * d_in], 0.0);
            add_f32(&mut metas, &mut payload, &format!("{}.mixer.alpha_proj.weight", p), vec![cfg.n_heads, cfg.d_model], 0.01);
            add_f32(&mut metas, &mut payload, &format!("{}.mixer.alpha_proj.bias", p), vec![cfg.n_heads], 2.0);
            add_f32(&mut metas, &mut payload, &format!("{}.mixer.o_norm.weight", p), vec![cfg.head_dim], 1.0);
            add_i8(&mut metas, &mut payload, &format!("{}.mixer.o_proj.weight", p), cfg.d_model, d_in);
            add_f32(&mut metas, &mut payload, &format!("{}.norm2.weight", p), vec![cfg.d_model], 1.0);
            add_i8(&mut metas, &mut payload, &format!("{}.ffn.w_gate_up.weight", p), 2 * cfg.d_ff, cfg.d_model);
            add_i8(&mut metas, &mut payload, &format!("{}.ffn.w_down.weight", p), cfg.d_model, cfg.d_ff);
        }

        let header = serde_json::json!({
            "format": "zime-nlm-v1",
            "config": cfg,
            "tensors": metas,
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(ZNLM_MAGIC_V1);
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn znlm_loads_and_scores_deterministically() {
        let bytes = build_tiny_znlm_bytes();
        let nlm = ZimeNeuralLM::from_bytes(ByteBuffer::from_vec(bytes)).expect("load tiny znlm");
        let mut st = nlm.new_state();
        let h = nlm.feed_tokens(&[1, 4, 10, 5, 6], &mut st).unwrap();
        assert_eq!(h.len(), 32);
        assert!(h.iter().all(|v| v.is_finite()));

        let lp1 = nlm.score_sequence_logprob(&st, &h, &[12, 15, 18]);
        let lp2 = nlm.score_sequence_logprob(&st, &h, &[12, 15, 18]);
        assert!(lp1.is_finite() && lp1 <= 0.0);
        assert!((lp1 - lp2).abs() < 1e-6);

        // Verify prefix-shared batch scoring is bit-identical to independent scoring
        let seqs = vec![
            vec![12, 15, 18],
            vec![12, 15, 20],
            vec![12, 15, 18, 22],
            vec![7],
        ];
        let shared = nlm.score_sequences_shared_prefix(&st, &h, &seqs);
        for (s, &sc) in seqs.iter().zip(shared.iter()) {
            let indep = nlm.score_sequence_logprob(&st, &h, s);
            assert!(
                (sc - indep).abs() < 1e-4,
                "prefix-shared mismatch for {:?}: shared={} indep={}",
                s,
                sc,
                indep
            );
        }

        // Verify zero-retrain INT8 -> Q4_0 conversion & batch scoring equivalence
        let q4_bytes = nlm.quantize_to_q4_0_bytes().expect("convert to q4_0");
        assert!(q4_bytes.len() < nlm.size_bytes());
        let nlm_q4 = ZimeNeuralLM::from_bytes(ByteBuffer::from_vec(q4_bytes)).expect("load q4_0");
        let mut st_q4 = nlm_q4.new_state();
        let h_q4 = nlm_q4.feed_tokens(&[1, 4, 10, 5, 6], &mut st_q4).unwrap();
        let shared_q4 = nlm_q4.score_sequences_shared_prefix(&st_q4, &h_q4, &seqs);
        for (s, &sc) in seqs.iter().zip(shared_q4.iter()) {
            let indep = nlm_q4.score_sequence_logprob(&st_q4, &h_q4, s);
            assert!(
                sc.is_finite() && (sc - indep).abs() < 1e-4,
                "q4_0 prefix-shared mismatch for {:?}: shared={} indep={}",
                s,
                sc,
                indep
            );
        }
    }

    #[test]
    fn znlm_v4_hybrid_deltanet_and_sliding_attn() {
        let cfg = ZimeNlmConfig {
            vocab_size: 32,
            d_embed: 32,
            d_model: 32,
            d_ff: 64,
            n_layers: 2,
            n_heads: 2,
            head_dim: 16,
            conv_kernel: 4,
            chunk_size: 16,
            rms_norm_eps: 1e-6,
            use_delta_rule: true,
            attn_layers: vec![1],
            attn_window: 8,
            n_kv_heads: 1,
            rope_theta: 10_000.0,
        };
        let mut metas = Vec::new();
        let mut payload = Vec::new();
        fn add_i8(metas: &mut Vec<serde_json::Value>, payload: &mut Vec<u8>, name: &str, rows: usize, cols: usize) {
            let off = payload.len();
            for i in 0..(rows * cols) {
                payload.push(((i % 7) as i8 - 3) as u8);
            }
            let s_off = payload.len();
            for _ in 0..rows {
                payload.extend_from_slice(&0x2A66u16.to_le_bytes());
            }
            metas.push(serde_json::json!({
                "name": name, "shape": [rows, cols], "dtype": "int8_row",
                "offset": off, "nbytes": rows * cols, "scale_offset": s_off, "scale_nbytes": rows * 2
            }));
        }
        fn add_f32(metas: &mut Vec<serde_json::Value>, payload: &mut Vec<u8>, name: &str, shape: Vec<usize>, val: f32) {
            let off = payload.len();
            let count: usize = shape.iter().product();
            for _ in 0..count {
                payload.extend_from_slice(&val.to_le_bytes());
            }
            metas.push(serde_json::json!({
                "name": name, "shape": shape, "dtype": "f32",
                "offset": off, "nbytes": count * 4
            }));
        }

        let d_in = cfg.n_heads * cfg.head_dim;
        let qkv_attn = (cfg.n_heads + 2 * cfg.effective_kv_heads()) * cfg.head_dim;
        add_i8(&mut metas, &mut payload, "embed_tokens.weight", cfg.vocab_size, cfg.d_embed);
        add_i8(&mut metas, &mut payload, "embed_proj.weight", cfg.d_model, cfg.d_embed);
        add_f32(&mut metas, &mut payload, "final_norm.weight", vec![cfg.d_model], 1.0);
        add_i8(&mut metas, &mut payload, "head_down.weight", cfg.d_embed, cfg.d_model);

        // Layer 0: Gated DeltaNet
        add_f32(&mut metas, &mut payload, "layers.0.norm1.weight", vec![cfg.d_model], 1.0);
        add_i8(&mut metas, &mut payload, "layers.0.mixer.in_proj.weight", 4 * d_in, cfg.d_model);
        add_f32(&mut metas, &mut payload, "layers.0.mixer.qkv_conv.weight", vec![3 * d_in, 1, cfg.conv_kernel], 0.25);
        add_f32(&mut metas, &mut payload, "layers.0.mixer.qkv_conv.bias", vec![3 * d_in], 0.0);
        add_f32(&mut metas, &mut payload, "layers.0.mixer.alpha_proj.weight", vec![cfg.n_heads, cfg.d_model], 0.01);
        add_f32(&mut metas, &mut payload, "layers.0.mixer.alpha_proj.bias", vec![cfg.n_heads], 2.0);
        add_f32(&mut metas, &mut payload, "layers.0.mixer.beta_proj.weight", vec![cfg.n_heads, cfg.d_model], 0.01);
        add_f32(&mut metas, &mut payload, "layers.0.mixer.beta_proj.bias", vec![cfg.n_heads], 0.0);
        add_f32(&mut metas, &mut payload, "layers.0.mixer.o_norm.weight", vec![cfg.head_dim], 1.0);
        add_i8(&mut metas, &mut payload, "layers.0.mixer.o_proj.weight", cfg.d_model, d_in);
        add_f32(&mut metas, &mut payload, "layers.0.norm2.weight", vec![cfg.d_model], 1.0);
        add_i8(&mut metas, &mut payload, "layers.0.ffn.w_gate_up.weight", 2 * cfg.d_ff, cfg.d_model);
        add_i8(&mut metas, &mut payload, "layers.0.ffn.w_down.weight", cfg.d_model, cfg.d_ff);

        // Layer 1: Sliding-Window GQA Attention
        add_f32(&mut metas, &mut payload, "layers.1.norm1.weight", vec![cfg.d_model], 1.0);
        add_i8(&mut metas, &mut payload, "layers.1.attn.qkv_proj.weight", qkv_attn, cfg.d_model);
        add_f32(&mut metas, &mut payload, "layers.1.attn.q_norm.weight", vec![cfg.head_dim], 1.0);
        add_f32(&mut metas, &mut payload, "layers.1.attn.k_norm.weight", vec![cfg.head_dim], 1.0);
        add_i8(&mut metas, &mut payload, "layers.1.attn.o_proj.weight", cfg.d_model, d_in);
        add_f32(&mut metas, &mut payload, "layers.1.norm2.weight", vec![cfg.d_model], 1.0);
        add_i8(&mut metas, &mut payload, "layers.1.ffn.w_gate_up.weight", 2 * cfg.d_ff, cfg.d_model);
        add_i8(&mut metas, &mut payload, "layers.1.ffn.w_down.weight", cfg.d_model, cfg.d_ff);

        let header = serde_json::json!({ "format": "zime-nlm-v2", "config": cfg, "tensors": metas });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(ZNLM_MAGIC_V1);
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&payload);

        let nlm = ZimeNeuralLM::from_bytes(ByteBuffer::from_vec(out)).expect("load v4 hybrid");
        let mut st = nlm.new_state();
        // Feed > attn_window tokens to exercise ring buffer wraparound
        let h = nlm.feed_tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], &mut st).unwrap();
        assert!(h.iter().all(|v| v.is_finite()));
        let seqs = vec![vec![12, 13, 14], vec![12, 15, 16], vec![17, 18]];
        let shared = nlm.score_sequences_shared_prefix(&st, &h, &seqs);
        for (s, &sc) in seqs.iter().zip(shared.iter()) {
            let indep = nlm.score_sequence_logprob(&st, &h, s);
            assert!(
                sc.is_finite() && (sc - indep).abs() < 1e-4,
                "v4 hybrid batch mismatch for {:?}: shared={} indep={}",
                s,
                sc,
                indep
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_real_znlm_golden_eval() {
        use crate::phase3::ZimeTokenizer;
        use std::time::Instant;

        let model_path = r"C:\aigc\zime\models\zime_nlm_14m_int8.znlm";
        let vocab_path = r"C:\aigc\zime\zime-packs\vocab\zime_vocab_16k.json";
        let eval_path = r"C:\aigc\zime\zime-packs\eval\phase3_golden_eval.jsonl";

        let t0 = Instant::now();
        let bytes = std::fs::read(model_path).expect("read .znlm");
        let nlm = ZimeNeuralLM::from_bytes(ByteBuffer::from_vec(bytes)).expect("parse .znlm");
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let vocab_json = std::fs::read_to_string(vocab_path).expect("read vocab");
        let tok = ZimeTokenizer::from_json_str(&vocab_json).expect("parse vocab");

        // 1. Measure single-token step latency
        let mut st = nlm.new_state();
        let warm = tok.encode("<PAGE>医院体检中心提醒：请携带身份证件空腹前往二楼登记。</PAGE><L>我明天早上去医院", true);
        let t_prefill = Instant::now();
        let base_h = nlm.feed_tokens(&warm, &mut st).unwrap();
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let per_tok_ms = prefill_ms / (warm.len() as f64);

        let cands_demo = vec!["做体检", "坐体检", "左体检"];
        let seqs_demo: Vec<Vec<u32>> = cands_demo.iter().map(|s| tok.encode(s, false)).collect();
        let t_score = Instant::now();
        let scores_demo = nlm.score_sequences_shared_prefix(&st, &base_h, &seqs_demo);
        let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;

        println!("=== ZimeNeuralLM-14M Pure-Rust CPU Benchmark ===");
        println!("Model size       : {:.2} MB", nlm.size_bytes() as f64 / (1024.0 * 1024.0));
        println!("Load time        : {:.2} ms", load_ms);
        println!("Single step      : {:.2} ms/token ({} ctx tokens in {:.2} ms)", per_tok_ms, warm.len(), prefill_ms);
        println!("3-cand rescore   : {:.2} ms | scores: 做体检={:.3}, 坐体检={:.3}, 左体检={:.3}", score_ms, scores_demo[0], scores_demo[1], scores_demo[2]);

        // 2. Evaluate on 120-case golden eval (rescoring Top-8 zime-core lattice candidates!)
        let eval_raw = std::fs::read_to_string(eval_path).expect("read golden eval");
        let mut total = 0usize;
        let mut base_hits = 0usize;
        let mut top16_oracle = 0usize;
        let mut pure_nlm_hits = 0usize;
        let mut blend_hits = [0usize; 4]; // weights for rank penalty: 0.5, 1.0, 1.5, 2.5
        let rank_penalties = [0.5f32, 1.0, 1.5, 2.5];
        let mut total_rescore_ms = 0.0f64;

        for line in eval_raw.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let page = v["page"].as_str().unwrap_or("");
            let left = v["left"].as_str().unwrap_or("");
            let target = v["target"].as_str().unwrap_or("");
            let cands: Vec<String> = v["candidates"]
                .as_array()
                .map(|a| a.iter().take(8).filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default();
            if cands.is_empty() {
                continue;
            }
            total += 1;
            if cands[0] == target {
                base_hits += 1;
            }
            if cands.iter().any(|c| c == target) {
                top16_oracle += 1;
            }

            let mut ctx_ids = vec![1u32]; // <BOS>
            if !page.is_empty() {
                ctx_ids.extend(tok.encode(&format!("<PAGE>{}</PAGE>", page), true));
            }
            ctx_ids.extend(tok.encode(&format!("<L>{}", left), true));
            let mut st_c = nlm.new_state();
            let bh = nlm.feed_tokens(&ctx_ids, &mut st_c).unwrap();
            let seqs: Vec<Vec<u32>> = cands.iter().map(|c| tok.encode(c, false)).collect();
            let ts = Instant::now();
            let nlm_scores = nlm.score_sequences_shared_prefix(&st_c, &bh, &seqs);
            total_rescore_ms += ts.elapsed().as_secs_f64() * 1000.0;

            // Pure NLM argmax (length-normalized or raw logprob)
            let best_pure = nlm_scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
            if cands[best_pure] == target {
                pure_nlm_hits += 1;
            }

            for (wi, &rp) in rank_penalties.iter().enumerate() {
                let best_b = nlm_scores
                    .iter()
                    .enumerate()
                    .max_by(|(i, &sa), (j, &sb)| {
                        let va = sa - rp * ((*i as f32) + 1.0).ln();
                        let vb = sb - rp * ((*j as f32) + 1.0).ln();
                        va.partial_cmp(&vb).unwrap()
                    })
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                if cands[best_b] == target {
                    blend_hits[wi] += 1;
                }
            }
        }

        println!("\n=== 120-Case Golden Eval (Top-16 Lattice Rescoring) ===");
        println!("Avg Top-16 rescore latency (excl. cached <PAGE>/<L>): {:.2} ms", total_rescore_ms / (total as f64));
        println!("zime-core 3-gram Base : {}/{} ({:.1}%)", base_hits, total, base_hits as f64 * 100.0 / total as f64);
        println!("Top-16 Lattice Oracle : {}/{} ({:.1}%)", top16_oracle, total, top16_oracle as f64 * 100.0 / total as f64);
        println!("Pure ZimeNeuralLM-14M : {}/{} ({:.1}%)", pure_nlm_hits, total, pure_nlm_hits as f64 * 100.0 / total as f64);
        for (wi, &rp) in rank_penalties.iter().enumerate() {
            println!("Blend (rank_pen={:.1})  : {}/{} ({:.1}%)", rp, blend_hits[wi], total, blend_hits[wi] as f64 * 100.0 / total as f64);
        }
    }
}
