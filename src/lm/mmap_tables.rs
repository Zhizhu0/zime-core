use crate::lm::{FxHashMap, TrigramLM, BOS, CLASS_ENG, CLASS_NUM, CLASS_SYM, EOS, NO_ID, UNK};
use crate::mmap::{stable_hash_bytes, MmapFile};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::Arc;

const BIN_MAGIC_V1: &[u8; 8] = b"ZIME3G01";
const BIN_MAGIC_V2: &[u8; 8] = b"ZIME3G02";
const BIN_MAGIC_V3: &[u8; 8] = b"ZIME3G03";
const FLAG_COMPACT_U16_IDS: u32 = 1 << 0;

/// Zero-copy CSR (Compressed Sparse Row) + optional zero-heap vocab hash view
/// over a `ZIME3G03` (or backward-compatible `ZIME3G02`) memory-mapped file.
#[derive(Debug, Clone)]
pub(super) struct MmapTables {
    mmap: Arc<MmapFile>,
    vocab_len: usize,
    pub(super) has_mmap_vocab: bool,
    compact_u16: bool,
    active_unigram_cached: Option<usize>,
    // V3 zero-heap vocab lookup
    vocab_blob_off: usize,
    vocab_blob_len: usize,
    vocab_offsets_off: usize,
    vocab_hash_off: usize,
    vocab_hash_cap: usize,
    // Shared CSR tables
    unigram_off: usize,
    bi_denom_off: usize,
    bi_offsets_off: usize,
    pub(super) bigram_len: usize,
    tri_denom_offsets_off: usize,
    tri_denom_len: usize,
    tri_offsets_off: usize,
    pub(super) trigram_len: usize,
    // u32-ID table offsets (when !compact_u16)
    bigrams_off: usize,
    tri_denoms_off: usize,
    trigrams_off: usize,
    // u16-ID compact table offsets (when compact_u16, e.g. char LM)
    bi_w2_off: usize,
    bi_cnt_off: usize,
    td_w1_off: usize,
    td_cnt_off: usize,
    tri_w12_off: usize,
    tri_cnt_off: usize,
}

impl MmapTables {
    #[inline]
    pub(super) fn lookup_token_id(&self, tok: &str) -> u32 {
        if !self.has_mmap_vocab {
            return NO_ID;
        }
        let target = tok.as_bytes();
        let mask = self.vocab_hash_cap - 1;
        let table = self
            .mmap
            .u32_slice(self.vocab_hash_off, self.vocab_hash_cap)
            .unwrap();
        let offsets = self
            .mmap
            .u32_slice(self.vocab_offsets_off, self.vocab_len + 1)
            .unwrap();
        let blob =
            &self.mmap.as_bytes()[self.vocab_blob_off..self.vocab_blob_off + self.vocab_blob_len];

        let mut slot = (stable_hash_bytes(target) as usize) & mask;
        loop {
            let id = table[slot];
            if id == NO_ID {
                return NO_ID;
            }
            let s = offsets[id as usize] as usize;
            let e = offsets[id as usize + 1] as usize;
            if &blob[s..e] == target {
                return id;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub(super) fn unigram_count(&self, id: u32) -> f64 {
        let idx = id as usize;
        if idx >= self.vocab_len {
            return 0.0;
        }
        let slice = self.mmap.u32_slice(self.unigram_off, self.vocab_len).unwrap();
        slice[idx] as f64
    }

    #[inline]
    pub(super) fn active_unigram_count(&self) -> usize {
        if let Some(c) = self.active_unigram_cached {
            return c;
        }
        let slice = self.mmap.u32_slice(self.unigram_off, self.vocab_len).unwrap();
        slice.iter().filter(|&&c| c > 0).count()
    }

    #[inline]
    pub(super) fn bigram_denom(&self, w1: u32) -> Option<f64> {
        let idx = w1 as usize;
        if idx >= self.vocab_len {
            return None;
        }
        let slice = self
            .mmap
            .u32_slice(self.bi_denom_off, self.vocab_len)
            .unwrap();
        let d = slice[idx];
        if d > 0 {
            Some(d as f64)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn bigram_count(&self, w1: u32, w2: u32) -> Option<u32> {
        let idx = w1 as usize;
        if idx >= self.vocab_len || self.bigram_len == 0 {
            return None;
        }
        let offsets = self
            .mmap
            .u32_slice(self.bi_offsets_off, self.vocab_len + 1)
            .unwrap();
        let lo = offsets[idx] as usize;
        let hi = offsets[idx + 1] as usize;
        if lo >= hi {
            return None;
        }
        if self.compact_u16 {
            if w2 > u16::MAX as u32 {
                return None;
            }
            let keys = self
                .mmap
                .u16_slice(self.bi_w2_off, self.bigram_len)
                .unwrap();
            let pos = keys[lo..hi].binary_search(&(w2 as u16)).ok()?;
            let cnts = self
                .mmap
                .u32_slice(self.bi_cnt_off, self.bigram_len)
                .unwrap();
            return Some(cnts[lo + pos]);
        }

        let raw = self
            .mmap
            .u32_slice(self.bigrams_off, self.bigram_len * 2)
            .unwrap();
        let mut l = lo;
        let mut r = hi;
        while l < r {
            let mid = l + ((r - l) >> 1);
            let k = raw[mid * 2];
            if k < w2 {
                l = mid + 1;
            } else if k > w2 {
                r = mid;
            } else {
                return Some(raw[mid * 2 + 1]);
            }
        }
        None
    }

    #[inline]
    pub(super) fn trigram_denom(&self, w0: u32, w1: u32) -> Option<f64> {
        let idx = w0 as usize;
        if idx >= self.vocab_len || self.tri_denom_len == 0 {
            return None;
        }
        let offsets = self
            .mmap
            .u32_slice(self.tri_denom_offsets_off, self.vocab_len + 1)
            .unwrap();
        let lo = offsets[idx] as usize;
        let hi = offsets[idx + 1] as usize;
        if lo >= hi {
            return None;
        }
        if self.compact_u16 {
            if w1 > u16::MAX as u32 {
                return None;
            }
            let keys = self
                .mmap
                .u16_slice(self.td_w1_off, self.tri_denom_len)
                .unwrap();
            let pos = keys[lo..hi].binary_search(&(w1 as u16)).ok()?;
            let cnts = self
                .mmap
                .u32_slice(self.td_cnt_off, self.tri_denom_len)
                .unwrap();
            return Some(cnts[lo + pos] as f64);
        }

        let raw = self
            .mmap
            .u32_slice(self.tri_denoms_off, self.tri_denom_len * 2)
            .unwrap();
        let mut l = lo;
        let mut r = hi;
        while l < r {
            let mid = l + ((r - l) >> 1);
            let k = raw[mid * 2];
            if k < w1 {
                l = mid + 1;
            } else if k > w1 {
                r = mid;
            } else {
                return Some(raw[mid * 2 + 1] as f64);
            }
        }
        None
    }

    #[inline]
    pub(super) fn trigram_count(&self, w0: u32, w1: u32, w2: u32) -> Option<u32> {
        let idx = w0 as usize;
        if idx >= self.vocab_len || self.trigram_len == 0 {
            return None;
        }
        let offsets = self
            .mmap
            .u32_slice(self.tri_offsets_off, self.vocab_len + 1)
            .unwrap();
        let lo = offsets[idx] as usize;
        let hi = offsets[idx + 1] as usize;
        if lo >= hi {
            return None;
        }
        if self.compact_u16 {
            if w1 > u16::MAX as u32 || w2 > u16::MAX as u32 {
                return None;
            }
            let target = (w1 << 16) | w2;
            let keys = self
                .mmap
                .u32_slice(self.tri_w12_off, self.trigram_len)
                .unwrap();
            let pos = keys[lo..hi].binary_search(&target).ok()?;
            let cnts = self
                .mmap
                .u32_slice(self.tri_cnt_off, self.trigram_len)
                .unwrap();
            return Some(cnts[lo + pos]);
        }

        let raw = self
            .mmap
            .u32_slice(self.trigrams_off, self.trigram_len * 3)
            .unwrap();
        let target = ((w1 as u64) << 32) | (w2 as u64);
        let mut l = lo;
        let mut r = hi;
        while l < r {
            let mid = l + ((r - l) >> 1);
            let base = mid * 3;
            let k = ((raw[base] as u64) << 32) | (raw[base + 1] as u64);
            if k < target {
                l = mid + 1;
            } else if k > target {
                r = mid;
            } else {
                return Some(raw[base + 2]);
            }
        }
        None
    }
}

impl TrigramLM {
    pub fn load_binary(path: &Path) -> Result<Self, String> {
        let mut head = [0u8; 8];
        {
            let mut f = File::open(path)
                .map_err(|e| format!("无法打开二进制 3-gram 模型 {}: {}", path.display(), e))?;
            f.read_exact(&mut head).map_err(|e| e.to_string())?;
        }

        if &head == BIN_MAGIC_V3 {
            Self::load_binary_v3_mmap(path)
        } else if &head == BIN_MAGIC_V2 {
            Self::load_binary_v2_mmap(path)
        } else if &head == BIN_MAGIC_V1 {
            Self::load_binary_v1(path)
        } else {
            Err(format!("模型文件头不匹配: {}", path.display()))
        }
    }

    fn load_binary_v3_mmap(path: &Path) -> Result<Self, String> {
        let mmap = Arc::new(MmapFile::open_readonly(path)?);
        let bytes = mmap.as_bytes();
        if bytes.len() < 64 {
            return Err(format!("ZIME3G03 模型文件损坏 (过短): {}", path.display()));
        }

        let total_tokens = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as f64;
        let vocab_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let bigram_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let trigram_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let tri_denom_len = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let vocab_hash_cap = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
        let vocab_blob_len = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
        let tables_offset = u64::from_le_bytes(bytes[48..56].try_into().unwrap()) as usize;
        let active_uni = u32::from_le_bytes(bytes[56..60].try_into().unwrap()) as usize;

        if !vocab_hash_cap.is_power_of_two() {
            return Err("ZIME3G03 词表哈希容量必须是 2 的幂".to_string());
        }
        let compact_u16 = (flags & FLAG_COMPACT_U16_IDS) != 0;

        let vocab_blob_off = 64usize;
        if vocab_blob_off + vocab_blob_len > tables_offset || tables_offset > bytes.len() {
            return Err("ZIME3G03 词表偏移非法".to_string());
        }

        let mut off = tables_offset;
        let vocab_offsets_off = off;
        off += (vocab_len + 1) * 4;
        let vocab_hash_off = off;
        off += vocab_hash_cap * 4;
        let unigram_off = off;
        off += vocab_len * 4;
        let bi_denom_off = off;
        off += vocab_len * 4;
        let bi_offsets_off = off;
        off += (vocab_len + 1) * 4;
        let tri_denom_offsets_off = off;
        off += (vocab_len + 1) * 4;
        let tri_offsets_off = off;
        off += (vocab_len + 1) * 4;

        let (
            bigrams_off,
            tri_denoms_off,
            trigrams_off,
            bi_w2_off,
            bi_cnt_off,
            td_w1_off,
            td_cnt_off,
            tri_w12_off,
            tri_cnt_off,
        ) = if compact_u16 {
            let bi_cnt_off = off;
            off += bigram_len * 4;
            let td_cnt_off = off;
            off += tri_denom_len * 4;
            let tri_w12_off = off;
            off += trigram_len * 4;
            let tri_cnt_off = off;
            off += trigram_len * 4;
            let bi_w2_off = off;
            off += bigram_len * 2;
            let td_w1_off = off;
            off += tri_denom_len * 2;
            (
                0,
                0,
                0,
                bi_w2_off,
                bi_cnt_off,
                td_w1_off,
                td_cnt_off,
                tri_w12_off,
                tri_cnt_off,
            )
        } else {
            let bigrams_off = off;
            off += bigram_len * 2 * 4;
            let tri_denoms_off = off;
            off += tri_denom_len * 2 * 4;
            let trigrams_off = off;
            off += trigram_len * 3 * 4;
            (bigrams_off, tri_denoms_off, trigrams_off, 0, 0, 0, 0, 0, 0)
        };

        if off > bytes.len() {
            return Err(format!(
                "ZIME3G03 偏移越界: expected={} actual={}",
                off,
                bytes.len()
            ));
        }

        // Validate slice alignment & bounds once on load (zero page faults!)
        let _ = mmap.u32_slice(vocab_offsets_off, vocab_len + 1)?;
        let _ = mmap.u32_slice(vocab_hash_off, vocab_hash_cap)?;
        let _ = mmap.u32_slice(unigram_off, vocab_len)?;
        let _ = mmap.u32_slice(bi_denom_off, vocab_len)?;
        let _ = mmap.u32_slice(bi_offsets_off, vocab_len + 1)?;
        let _ = mmap.u32_slice(tri_denom_offsets_off, vocab_len + 1)?;
        let _ = mmap.u32_slice(tri_offsets_off, vocab_len + 1)?;
        if compact_u16 {
            let _ = mmap.u32_slice(bi_cnt_off, bigram_len)?;
            let _ = mmap.u32_slice(td_cnt_off, tri_denom_len)?;
            let _ = mmap.u32_slice(tri_w12_off, trigram_len)?;
            let _ = mmap.u32_slice(tri_cnt_off, trigram_len)?;
            let _ = mmap.u16_slice(bi_w2_off, bigram_len)?;
            let _ = mmap.u16_slice(td_w1_off, tri_denom_len)?;
        } else {
            let _ = mmap.u32_slice(bigrams_off, bigram_len * 2)?;
            let _ = mmap.u32_slice(tri_denoms_off, tri_denom_len * 2)?;
            let _ = mmap.u32_slice(trigrams_off, trigram_len * 3)?;
        }

        let mmap_tables = MmapTables {
            mmap,
            vocab_len,
            has_mmap_vocab: true,
            compact_u16,
            active_unigram_cached: Some(active_uni),
            vocab_blob_off,
            vocab_blob_len,
            vocab_offsets_off,
            vocab_hash_off,
            vocab_hash_cap,
            unigram_off,
            bi_denom_off,
            bi_offsets_off,
            bigram_len,
            tri_denom_offsets_off,
            tri_denom_len,
            tri_offsets_off,
            trigram_len,
            bigrams_off,
            tri_denoms_off,
            trigrams_off,
            bi_w2_off,
            bi_cnt_off,
            td_w1_off,
            td_cnt_off,
            tri_w12_off,
            tri_cnt_off,
        };

        Ok(Self::from_parts(
            HashMap::new(),
            Vec::new(),
            vocab_len,
            Some(mmap_tables),
            Vec::new(),
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
            total_tokens,
        ))
    }

    fn load_binary_v2_mmap(path: &Path) -> Result<Self, String> {
        let mmap = Arc::new(MmapFile::open_readonly(path)?);
        let bytes = mmap.as_bytes();
        if bytes.len() < 64 {
            return Err(format!("ZIME3G02 模型文件损坏 (过短): {}", path.display()));
        }

        let total_tokens = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as f64;
        let vocab_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let bigram_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let trigram_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let tri_denom_len = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let tables_offset = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;

        let mut token_to_id = HashMap::with_capacity(vocab_len);
        let mut id_to_token = Vec::with_capacity(vocab_len);
        let mut cursor = 64usize;
        for i in 0..vocab_len {
            if cursor + 2 > bytes.len() {
                return Err("ZIME3G02 词表截断".to_string());
            }
            let slen = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]) as usize;
            cursor += 2;
            if cursor + slen > bytes.len() {
                return Err("ZIME3G02 词条越界".to_string());
            }
            let tok = std::str::from_utf8(&bytes[cursor..cursor + slen])
                .map_err(|e| format!("UTF-8 解码失败: {}", e))?
                .to_string();
            cursor += slen;
            token_to_id.insert(tok.clone(), i as u32);
            id_to_token.push(tok);
        }

        let mut off = tables_offset;
        let unigram_off = off;
        off += vocab_len * 4;
        let bi_denom_off = off;
        off += vocab_len * 4;
        let bi_offsets_off = off;
        off += (vocab_len + 1) * 4;
        let bigrams_off = off;
        off += bigram_len * 2 * 4;
        let tri_denom_offsets_off = off;
        off += (vocab_len + 1) * 4;
        let tri_denoms_off = off;
        off += tri_denom_len * 2 * 4;
        let tri_offsets_off = off;
        off += (vocab_len + 1) * 4;
        let trigrams_off = off;
        off += trigram_len * 3 * 4;

        if off > bytes.len() {
            return Err(format!(
                "ZIME3G02 偏移越界: expected={} actual={}",
                off,
                bytes.len()
            ));
        }

        let _ = mmap.u32_slice(unigram_off, vocab_len)?;
        let _ = mmap.u32_slice(bi_denom_off, vocab_len)?;
        let _ = mmap.u32_slice(bi_offsets_off, vocab_len + 1)?;
        let _ = mmap.u32_slice(bigrams_off, bigram_len * 2)?;
        let _ = mmap.u32_slice(tri_denom_offsets_off, vocab_len + 1)?;
        let _ = mmap.u32_slice(tri_denoms_off, tri_denom_len * 2)?;
        let _ = mmap.u32_slice(tri_offsets_off, vocab_len + 1)?;
        let _ = mmap.u32_slice(trigrams_off, trigram_len * 3)?;

        let mmap_tables = MmapTables {
            mmap,
            vocab_len,
            has_mmap_vocab: false,
            compact_u16: false,
            active_unigram_cached: None,
            vocab_blob_off: 0,
            vocab_blob_len: 0,
            vocab_offsets_off: 0,
            vocab_hash_off: 0,
            vocab_hash_cap: 0,
            unigram_off,
            bi_denom_off,
            bi_offsets_off,
            bigram_len,
            tri_denom_offsets_off,
            tri_denom_len,
            tri_offsets_off,
            trigram_len,
            bigrams_off,
            tri_denoms_off,
            trigrams_off,
            bi_w2_off: 0,
            bi_cnt_off: 0,
            td_w1_off: 0,
            td_cnt_off: 0,
            tri_w12_off: 0,
            tri_cnt_off: 0,
        };

        Ok(Self::from_parts(
            token_to_id,
            id_to_token,
            0,
            Some(mmap_tables),
            Vec::new(),
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
            FxHashMap::default(),
            total_tokens,
        ))
    }

    fn load_binary_v1(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("无法打开二进制 3-gram 模型 {}: {}", path.display(), e))?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != BIN_MAGIC_V1 {
            return Err(format!("模型文件头不匹配: {}", path.display()));
        }

        let total_tokens = read_u64(&mut r)? as f64;
        let vocab_len = read_u32(&mut r)? as usize;
        let bigram_len = read_u32(&mut r)? as usize;
        let trigram_len = read_u32(&mut r)? as usize;
        let bi_denom_len = read_u32(&mut r)? as usize;
        let tri_denom_len = read_u32(&mut r)? as usize;

        let mut token_to_id = HashMap::with_capacity(vocab_len);
        let mut id_to_token = Vec::with_capacity(vocab_len);
        let mut unigram = Vec::with_capacity(vocab_len);

        let mut str_buf = Vec::with_capacity(64);
        for i in 0..vocab_len {
            let slen = read_u16(&mut r)? as usize;
            str_buf.resize(slen, 0);
            r.read_exact(&mut str_buf).map_err(|e| e.to_string())?;
            let tok = String::from_utf8(str_buf.clone())
                .map_err(|e| format!("UTF-8 解码失败: {}", e))?;
            let c = read_u32(&mut r)? as f64;
            token_to_id.insert(tok.clone(), i as u32);
            id_to_token.push(tok);
            unigram.push(c);
        }

        let mut bigram_denom = FxHashMap::with_capacity_and_hasher(bi_denom_len, Default::default());
        for _ in 0..bi_denom_len {
            let w1 = read_u32(&mut r)?;
            let d = read_u32(&mut r)? as f64;
            bigram_denom.insert(w1, d);
        }

        let mut trigram_denom =
            FxHashMap::with_capacity_and_hasher(tri_denom_len, Default::default());
        for _ in 0..tri_denom_len {
            let w0 = read_u32(&mut r)?;
            let w1 = read_u32(&mut r)?;
            let d = read_u32(&mut r)? as f64;
            trigram_denom.insert((w0, w1), d);
        }

        let mut bigram = FxHashMap::with_capacity_and_hasher(bigram_len, Default::default());
        for _ in 0..bigram_len {
            let w1 = read_u32(&mut r)?;
            let w2 = read_u32(&mut r)?;
            let c = read_u32(&mut r)?;
            bigram.insert((w1, w2), c);
        }

        let mut trigram = FxHashMap::with_capacity_and_hasher(trigram_len, Default::default());
        for _ in 0..trigram_len {
            let w0 = read_u32(&mut r)?;
            let w1 = read_u32(&mut r)?;
            let w2 = read_u32(&mut r)?;
            let c = read_u32(&mut r)?;
            trigram.insert((w0, w1, w2), c);
        }

        Ok(Self::from_parts(
            token_to_id,
            id_to_token,
            0,
            None,
            unigram,
            bigram,
            bigram_denom,
            trigram,
            trigram_denom,
            total_tokens,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        token_to_id: HashMap<String, u32>,
        id_to_token: Vec<String>,
        mmap_vocab_len: usize,
        mmap_tables: Option<MmapTables>,
        unigram: Vec<f64>,
        bigram: FxHashMap<(u32, u32), u32>,
        bigram_denom: FxHashMap<u32, f64>,
        trigram: FxHashMap<(u32, u32, u32), u32>,
        trigram_denom: FxHashMap<(u32, u32), f64>,
        total_tokens: f64,
    ) -> Self {
        let mut lm = Self {
            token_to_id,
            id_to_token,
            mmap_vocab_len,
            mmap_tables,
            unigram,
            dyn_unigram: FxHashMap::default(),
            bigram,
            bigram_denom,
            trigram,
            trigram_denom,
            mmap_lex_prior: None,
            lex_unigram_prob: HashMap::new(),
            has_large_lexicon_prior: false,
            has_large_corpus: total_tokens >= 100_000.0,
            total_tokens,
            bos_id: 0,
            eos_id: 0,
            class_num_id: 0,
            class_eng_id: 0,
            class_sym_id: 0,
            unk_id: 0,
            backoff_alpha: 0.4,
            dirichlet_mu2: 2.0,
            dirichlet_mu3: 1.5,
        };
        lm.bos_id = lm.intern(BOS);
        lm.eos_id = lm.intern(EOS);
        lm.class_num_id = lm.intern(CLASS_NUM);
        lm.class_eng_id = lm.intern(CLASS_ENG);
        lm.class_sym_id = lm.intern(CLASS_SYM);
        lm.unk_id = lm.intern(UNK);
        lm
    }
}

#[inline]
fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
