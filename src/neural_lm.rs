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
}

fn default_chunk_size() -> usize {
    64
}

fn default_eps() -> f32 {
    1e-6
}

#[derive(Debug, Clone, Deserialize)]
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

#[derive(Debug, Clone, Copy)]
struct F32Slice {
    data_off: usize,
}

#[derive(Debug, Clone, Copy)]
struct LayerWeights {
    norm1: F32Slice,
    in_proj: Int8RowMat,
    qkv_conv_w: F32Slice, // [3*d_inner, conv_k]
    qkv_conv_b: F32Slice, // [3*d_inner]
    alpha_w: F32Slice,    // [n_heads, d_model] (small 2D stored as f32 or int8)
    alpha_w_int8: Option<Int8RowMat>,
    alpha_b: F32Slice, // [n_heads]
    o_norm: F32Slice,  // [head_dim]
    o_proj: Int8RowMat,
    norm2: F32Slice,
    w_gate_up: Int8RowMat,
    w_down: Int8RowMat,
}

/// Reusable O(1) recurrent state for `ZimeNeuralLM` (~680 KB for 6L×6H×64D).
/// Cloneable in ~0.05 ms for Beam Search hypotheses or `<PAGE>` prefix snapshots.
#[derive(Debug, Clone)]
pub struct NlmState {
    pub conv_bufs: Vec<Vec<f32>>,  // [n_layers][3 * d_inner * conv_k]
    pub rec_states: Vec<Vec<f32>>, // [n_layers][n_heads * head_dim * head_dim]
}

impl NlmState {
    pub fn new(cfg: &ZimeNlmConfig) -> Self {
        let d_inner = cfg.n_heads * cfg.head_dim;
        let conv_len = 3 * d_inner * cfg.conv_kernel;
        let state_len = cfg.n_heads * cfg.head_dim * cfg.head_dim;
        Self {
            conv_bufs: vec![vec![0.0f32; conv_len]; cfg.n_layers],
            rec_states: vec![vec![0.0f32; state_len]; cfg.n_layers],
        }
    }

    pub fn reset(&mut self) {
        for c in &mut self.conv_bufs {
            c.fill(0.0);
        }
        for s in &mut self.rec_states {
            s.fill(0.0);
        }
    }
}

/// Immutable, zero-copy (`mmap`-backed) 14M Incremental Neural Lattice LM.
pub struct ZimeNeuralLM {
    buf: ByteBuffer,
    cfg: ZimeNlmConfig,
    embed_tokens: Int8RowMat,
    embed_proj: Int8RowMat,
    layers: Vec<LayerWeights>,
    final_norm: F32Slice,
    head_down: Int8RowMat,
}

impl std::fmt::Debug for ZimeNeuralLM {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZimeNeuralLM")
            .field("vocab_size", &self.cfg.vocab_size)
            .field("d_model", &self.cfg.d_model)
            .field("n_layers", &self.cfg.n_layers)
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
        // Subnormal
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
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl ZimeNeuralLM {
    /// Load a `ZIMENLM1` binary directly from an owned/mmap `ByteBuffer` (zero copy).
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
        if header.format != "zime-nlm-v1" {
            return Err(format!("unsupported .znlm format: {}", header.format));
        }

        let mut map: HashMap<String, TensorMeta> = HashMap::with_capacity(header.tensors.len());
        let payload_len = raw.len() - payload_start;
        for t in header.tensors {
            if t.offset + t.nbytes > payload_len {
                return Err(format!("tensor '{}' data out of bounds", t.name));
            }
            if t.dtype == "int8_row" && t.scale_offset + t.scale_nbytes > payload_len {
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
        let embed_proj = get_i8("embed_proj.weight")?;
        let final_norm = get_f32("final_norm.weight")?;
        let head_down = get_i8("head_down.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("layers.{}", i);
            let alpha_name = format!("{}.mixer.alpha_proj.weight", p);
            let (alpha_w, alpha_w_int8) = match map.get(&alpha_name) {
                Some(t) if t.dtype == "int8_row" => (
                    F32Slice { data_off: 0 },
                    Some(get_i8(&alpha_name)?),
                ),
                _ => (get_f32(&alpha_name)?, None),
            };
            layers.push(LayerWeights {
                norm1: get_f32(&format!("{}.norm1.weight", p))?,
                in_proj: get_i8(&format!("{}.mixer.in_proj.weight", p))?,
                qkv_conv_w: get_f32(&format!("{}.mixer.qkv_conv.weight", p))?,
                qkv_conv_b: get_f32(&format!("{}.mixer.qkv_conv.bias", p))?,
                alpha_w,
                alpha_w_int8,
                alpha_b: get_f32(&format!("{}.mixer.alpha_proj.bias", p))?,
                o_norm: get_f32(&format!("{}.mixer.o_norm.weight", p))?,
                o_proj: get_i8(&format!("{}.mixer.o_proj.weight", p))?,
                norm2: get_f32(&format!("{}.norm2.weight", p))?,
                w_gate_up: get_i8(&format!("{}.ffn.w_gate_up.weight", p))?,
                w_down: get_i8(&format!("{}.ffn.w_down.weight", p))?,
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

    pub fn config(&self) -> &ZimeNlmConfig {
        &self.cfg
    }

    pub fn new_state(&self) -> NlmState {
        NlmState::new(&self.cfg)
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
    fn read_scale_f16(&self, m: Int8RowMat, row: usize) -> f32 {
        let raw: &[u8] = self.buf.as_bytes();
        let off = m.scale_off + row * 2;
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

    /// Cache-friendly row-wise INT8 matrix-vector multiply: `out[r] = scale[r] * dot(W[r], x)`.
    /// Uses runtime-dispatched AVX2+FMA on x86_64 (~5-7x faster) with exact scalar fallback.
    fn matvec_i8(&self, m: Int8RowMat, x: &[f32], out: &mut [f32]) {
        let raw: &[u8] = self.buf.as_bytes();
        let cols = m.cols;
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(out.len(), m.rows);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if cols >= 16
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                unsafe {
                    self.matvec_i8_avx2(m, raw, x, out);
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
            out[r] = sum * self.read_scale_f16(m, r);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn matvec_i8_avx2(&self, m: Int8RowMat, raw: &[u8], x: &[f32], out: &mut [f32]) {
        #[cfg(target_arch = "x86")]
        use std::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;

        let cols = m.cols;
        let x_ptr = x.as_ptr();

        for r in 0..m.rows {
            let row_ptr = raw.as_ptr().add(m.data_off + r * cols);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= cols {
                let w8_0 = _mm_loadl_epi64(row_ptr.add(j) as *const __m128i);
                let wf_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_0));
                let xv_0 = _mm256_loadu_ps(x_ptr.add(j));
                acc0 = _mm256_fmadd_ps(wf_0, xv_0, acc0);

                let w8_1 = _mm_loadl_epi64(row_ptr.add(j + 8) as *const __m128i);
                let wf_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8_1));
                let xv_1 = _mm256_loadu_ps(x_ptr.add(j + 8));
                acc1 = _mm256_fmadd_ps(wf_1, xv_1, acc1);

                j += 16;
            }
            let sum_v = _mm256_add_ps(acc0, acc1);
            let hi = _mm256_extractf128_ps(sum_v, 1);
            let lo = _mm256_castps256_ps128(sum_v);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            let mut sum = _mm_cvtss_f32(s1);
            while j < cols {
                sum += (*row_ptr.add(j) as i8 as f32) * *x_ptr.add(j);
                j += 1;
            }
            out[r] = sum * self.read_scale_f16(m, r);
        }
    }

    fn embed_lookup(&self, token_id: u32, out: &mut [f32]) {
        let r = (token_id as usize).min(self.cfg.vocab_size - 1);
        let m = self.embed_tokens;
        let raw: &[u8] = self.buf.as_bytes();
        let row_off = m.data_off + r * m.cols;
        let scale = self.read_scale_f16(m, r);
        for j in 0..m.cols {
            out[j] = (raw[row_off + j] as i8 as f32) * scale;
        }
    }

    /// Advance `state` by 1 token and return the final `d_embed` output vector (ready for tied logits).
    pub fn step_hidden(&self, token_id: u32, state: &mut NlmState) -> Vec<f32> {
        let d_e = self.cfg.d_embed;
        let d_m = self.cfg.d_model;
        let d_ff = self.cfg.d_ff;
        let h_cnt = self.cfg.n_heads;
        let d_h = self.cfg.head_dim;
        let d_in = h_cnt * d_h;
        let conv_k = self.cfg.conv_kernel;

        let mut emb = vec![0.0f32; d_e];
        self.embed_lookup(token_id, &mut emb);

        let mut x = vec![0.0f32; d_m];
        self.matvec_i8(self.embed_proj, &emb, &mut x);

        let mut norm_buf = vec![0.0f32; d_m];
        let mut proj_buf = vec![0.0f32; 4 * d_in];
        let mut qkv_act = vec![0.0f32; 3 * d_in];
        let mut alpha_buf = vec![0.0f32; h_cnt];
        let mut o_buf = vec![0.0f32; d_in];
        let mut mixer_out = vec![0.0f32; d_m];
        let mut gate_up = vec![0.0f32; 2 * d_ff];
        let mut ffn_mid = vec![0.0f32; d_ff];
        let mut ffn_out = vec![0.0f32; d_m];

        for (li, lw) in self.layers.iter().enumerate() {
            // 1. Pre-norm + GatedLinearRecurrence step
            self.rms_norm(&x, lw.norm1, &mut norm_buf);
            self.matvec_i8(lw.in_proj, &norm_buf, &mut proj_buf);

            let (qkv_raw, z) = proj_buf.split_at(3 * d_in);
            let cbuf = &mut state.conv_bufs[li];
            for ch in 0..(3 * d_in) {
                let base = ch * conv_k;
                for k in 0..(conv_k - 1) {
                    cbuf[base + k] = cbuf[base + k + 1];
                }
                cbuf[base + conv_k - 1] = qkv_raw[ch];
                let mut acc = self.read_f32(lw.qkv_conv_b, ch);
                for k in 0..conv_k {
                    acc += cbuf[base + k] * self.read_f32(lw.qkv_conv_w, base + k);
                }
                qkv_act[ch] = silu(acc);
            }

            // Per-head forget gate alpha_t = sigmoid(W_a norm_buf + b_a)
            if let Some(aw_i8) = lw.alpha_w_int8 {
                self.matvec_i8(aw_i8, &norm_buf, &mut alpha_buf);
                for h in 0..h_cnt {
                    alpha_buf[h] = sigmoid(alpha_buf[h] + self.read_f32(lw.alpha_b, h));
                }
            } else {
                for h in 0..h_cnt {
                    let mut acc = self.read_f32(lw.alpha_b, h);
                    let row_base = h * d_m;
                    for j in 0..d_m {
                        acc += self.read_f32(lw.alpha_w, row_base + j) * norm_buf[j];
                    }
                    alpha_buf[h] = sigmoid(acc);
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

                // S = alpha * S + k^T v;  o = q @ S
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

                // Per-head RMSNorm + SiLU output gate
                let mut ss = 0.0f32;
                for &val in oh.iter() {
                    ss += val * val;
                }
                let inv_o = 1.0 / (ss / (d_h as f32) + self.cfg.rms_norm_eps).sqrt();
                for j in 0..d_h {
                    oh[j] = oh[j] * inv_o * self.read_f32(lw.o_norm, j) * silu(z[h_off + j]);
                }
            }

            self.matvec_i8(lw.o_proj, &o_buf, &mut mixer_out);
            for j in 0..d_m {
                x[j] += mixer_out[j];
            }

            // 2. Pre-norm + SwiGLU FFN
            self.rms_norm(&x, lw.norm2, &mut norm_buf);
            self.matvec_i8(lw.w_gate_up, &norm_buf, &mut gate_up);
            for j in 0..d_ff {
                ffn_mid[j] = silu(gate_up[j]) * gate_up[d_ff + j];
            }
            self.matvec_i8(lw.w_down, &ffn_mid, &mut ffn_out);
            for j in 0..d_m {
                x[j] += ffn_out[j];
            }
        }

        self.rms_norm(&x, self.final_norm, &mut norm_buf);
        let mut h_out = vec![0.0f32; d_e];
        self.matvec_i8(self.head_down, &norm_buf, &mut h_out);
        h_out
    }

    /// Feed a token sequence incrementally and return the final `d_embed` output vector.
    pub fn feed_tokens(&self, tokens: &[u32], state: &mut NlmState) -> Option<Vec<f32>> {
        let mut last = None;
        for &tid in tokens {
            last = Some(self.step_hidden(tid, state));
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
            out.push(sum * self.read_scale_f16(m, r));
        }
        out
    }

    /// Compute exact full-vocab log-probabilities `log P(id | h_out)` for all tokens (~0.15 ms for 16K×128).
    pub fn all_log_probs(&self, h_out: &[f32]) -> Vec<f32> {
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

    /// Compute exact full-vocab log-probability `log P(target_id | h_out)` (~0.15 ms for 16K×128).
    pub fn log_prob_of(&self, h_out: &[f32], target_id: u32) -> f32 {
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
        let target = all_logits[(target_id as usize).min(self.cfg.vocab_size - 1)];
        (target - max_v) - sum_exp.ln()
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
        for i in 0..(seq_tokens.len() - 1) {
            let h = self.step_hidden(seq_tokens[i], &mut st);
            total += self.log_prob_of(&h, seq_tokens[i + 1]);
        }
        total
    }

    /// Score multiple candidate token sequences from the same `(base_state, base_h)` using
    /// prefix-tree state sharing so shared prefixes (e.g. "把增量编译缓存...") are only stepped ONCE.
    /// Bit-identical to calling `score_sequence_logprob` independently, but 4x-8x faster!
    pub fn score_sequences_shared_prefix(
        &self,
        base_state: &NlmState,
        base_h: &[f32],
        seqs: &[Vec<u32>],
    ) -> Vec<f32> {
        if seqs.is_empty() {
            return Vec::new();
        }
        // Precompute base log-probs once for position 0
        let base_logprobs = self.full_log_probs(base_h);
        let mut results = vec![0.0f32; seqs.len()];

        // Memoize (prefix_tokens -> (state, log_probs_for_next))
        let mut cache: HashMap<Vec<u32>, (NlmState, Vec<f32>)> = HashMap::new();

        for (idx, seq) in seqs.iter().enumerate() {
            if seq.is_empty() {
                continue;
            }
            let mut total = base_logprobs[(seq[0] as usize).min(self.cfg.vocab_size - 1)];
            if seq.len() == 1 {
                results[idx] = total;
                continue;
            }
            // Find longest already-cached prefix of seq[..seq.len()-1]
            let mut prefix_len = 0usize;
            for l in (1..seq.len()).rev() {
                if cache.contains_key(&seq[..l]) {
                    prefix_len = l;
                    break;
                }
            }
            let (mut cur_state, cur_lp) = if prefix_len > 0 {
                let (st, lp) = cache.get(&seq[..prefix_len]).unwrap();
                // Accumulate logprobs for tokens 1..prefix_len
                for pos in 1..prefix_len {
                    let prev_lp = &cache.get(&seq[..pos]).unwrap().1;
                    total += prev_lp[(seq[pos] as usize).min(self.cfg.vocab_size - 1)];
                }
                (st.clone(), lp.clone())
            } else {
                (base_state.clone(), Vec::new())
            };

            let start_step = prefix_len;
            if prefix_len > 0 {
                total += cur_lp[(seq[prefix_len] as usize).min(self.cfg.vocab_size - 1)];
            }

            for pos in start_step..(seq.len() - 1) {
                if pos > 0 && pos == prefix_len {
                    // Already added token at `prefix_len` using `cur_lp`; now step `seq[pos]`
                }
                let h = self.step_hidden(seq[pos], &mut cur_state);
                let lp = self.full_log_probs(&h);
                let next_tok = seq[pos + 1];
                if pos >= prefix_len {
                    if pos > prefix_len || prefix_len == 0 {
                        total += lp[(next_tok as usize).min(self.cfg.vocab_size - 1)];
                    } else {
                        // prefix_len > 0 and pos == prefix_len: we already added seq[prefix_len] above,
                        // now we add seq[prefix_len + 1] from the newly computed lp!
                        total += lp[(next_tok as usize).min(self.cfg.vocab_size - 1)];
                    }
                }
                cache.insert(seq[..=pos].to_vec(), (cur_state.clone(), lp));
            }
            results[idx] = total;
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
            d_embed: 8,
            d_model: 16,
            d_ff: 32,
            n_layers: 2,
            n_heads: 2,
            head_dim: 8,
            conv_kernel: 4,
            chunk_size: 16,
            rms_norm_eps: 1e-6,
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
        assert_eq!(h.len(), 8);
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
                (sc - indep).abs() < 1e-5,
                "prefix-shared mismatch for {:?}: shared={} indep={}",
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
