use crate::mmap::{align_up, stable_hash_bytes, MmapFile};
use crate::pinyin::{id_to_syllable, syllable_count, syllable_initial_char, syllable_to_id};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

const LEX_MAGIC_V1: &[u8; 8] = b"ZIMELX01";
const LEX_HEADER_LEN: usize = 128;
const LEX_FLAG_LARGE_CORPUS: u32 = 1 << 0;
const EMPTY_SLOT: u32 = u32::MAX;
const EMPTY_SYL: u16 = u16::MAX;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct WordEntry {
    pub word: String,
    pub freq: u64,
    pub log_prob: f64,
}

/// Zero-allocation borrowed view of a lexicon entry (works identically for mmap and dynamic tries).
#[derive(Debug, Clone, Copy)]
pub struct WordRef<'a> {
    pub word: &'a str,
    pub freq: u64,
    pub log_prob: f64,
}

#[derive(Debug, Default, Clone)]
pub struct ArenaTrieNode {
    /// Sorted by syllable_id for compact memory + fast lookup
    pub children: Vec<(u16, u32)>,
    pub words: Vec<WordEntry>,
}

impl ArenaTrieNode {
    #[inline]
    pub fn find_child(&self, syl_id: u16) -> Option<u32> {
        if self.children.len() <= 8 {
            for &(id, idx) in &self.children {
                if id == syl_id {
                    return Some(idx);
                }
            }
            None
        } else {
            self.children
                .binary_search_by_key(&syl_id, |&(id, _)| id)
                .ok()
                .map(|pos| self.children[pos].1)
        }
    }
}

/// Compact arena-backed Syllable Trie supporting dynamic insertions (user words & context hotwords).
#[derive(Debug, Clone)]
pub struct SyllableTrie {
    pub nodes: Vec<ArenaTrieNode>,
    /// Direct O(1) lookup for depth-1 syllable IDs (0 means no child)
    pub root_children: Vec<u32>,
}

impl Default for SyllableTrie {
    fn default() -> Self {
        Self {
            nodes: vec![ArenaTrieNode::default()],
            root_children: vec![0; syllable_count().max(512)],
        }
    }
}

impl SyllableTrie {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.len() <= 1
    }

    #[inline]
    pub fn child_of(&self, node_idx: u32, syl_id: u16) -> Option<u32> {
        if node_idx == 0 {
            let idx = *self.root_children.get(syl_id as usize)?;
            if idx != 0 {
                Some(idx)
            } else {
                None
            }
        } else {
            self.nodes[node_idx as usize].find_child(syl_id)
        }
    }

    pub fn insert(&mut self, syl_ids: &[u16], word: &str, freq: u64) {
        if syl_ids.is_empty() {
            return;
        }
        let mut cur: u32 = 0;

        for (depth, &syl_id) in syl_ids.iter().enumerate() {
            if depth == 0 {
                let slot = syl_id as usize;
                if slot >= self.root_children.len() {
                    self.root_children.resize(slot + 1, 0);
                }
                let next = self.root_children[slot];
                if next != 0 {
                    cur = next;
                } else {
                    let new_idx = self.nodes.len() as u32;
                    self.nodes.push(ArenaTrieNode::default());
                    self.root_children[slot] = new_idx;
                    cur = new_idx;
                }
            } else {
                let next_opt = self.nodes[cur as usize].find_child(syl_id);
                if let Some(next) = next_opt {
                    cur = next;
                } else {
                    let new_idx = self.nodes.len() as u32;
                    self.nodes.push(ArenaTrieNode::default());
                    let children = &mut self.nodes[cur as usize].children;
                    match children.binary_search_by_key(&syl_id, |&(id, _)| id) {
                        Ok(pos) => children[pos].1 = new_idx,
                        Err(pos) => children.insert(pos, (syl_id, new_idx)),
                    }
                    cur = new_idx;
                }
            }
        }

        upsert_word(&mut self.nodes[cur as usize].words, word, freq);
    }

    pub fn finalize(&mut self, max_per_node: usize, max_single_char_per_node: usize) {
        let mut is_depth1 = vec![false; self.nodes.len()];
        for &idx in &self.root_children {
            if idx != 0 && (idx as usize) < is_depth1.len() {
                is_depth1[idx as usize] = true;
            }
        }
        for (i, node) in self.nodes.iter_mut().enumerate() {
            if !node.words.is_empty() {
                let cap = if is_depth1[i] {
                    max_single_char_per_node
                } else {
                    max_per_node
                };
                sort_cap_normalize(&mut node.words, cap);
            }
        }
    }
}

/// Unified zero-allocation view over either a zero-copy `MmapLexicon` Trie or an in-memory `SyllableTrie`.
#[derive(Debug, Clone, Copy)]
pub enum TrieView<'a> {
    Mmap(&'a MmapLexicon),
    Memory(&'a SyllableTrie),
}

impl<'a> TrieView<'a> {
    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            TrieView::Mmap(m) => m.trie_node_count <= 1,
            TrieView::Memory(t) => t.is_empty(),
        }
    }

    #[inline]
    pub fn child_of(&self, node_idx: u32, syl_id: u16) -> Option<u32> {
        match self {
            TrieView::Mmap(m) => m.trie_child_of(node_idx, syl_id),
            TrieView::Memory(t) => t.child_of(node_idx, syl_id),
        }
    }

    #[inline]
    pub fn word_count(&self, node_idx: u32) -> usize {
        match self {
            TrieView::Mmap(m) => m.trie_word_count(node_idx),
            TrieView::Memory(t) => t.nodes[node_idx as usize].words.len(),
        }
    }

    #[inline]
    pub fn word_at(&self, node_idx: u32, idx: usize) -> WordRef<'a> {
        match self {
            TrieView::Mmap(m) => m.trie_word_at(node_idx, idx),
            TrieView::Memory(t) => {
                let e = &t.nodes[node_idx as usize].words[idx];
                WordRef {
                    word: e.word.as_str(),
                    freq: e.freq,
                    log_prob: e.log_prob,
                }
            }
        }
    }
}

/// Zero-copy memory-mapped Chinese Lexicon (`ZIMELX01`).
/// Houses the deduplicated string pool, word-frequency hash table (also shared by `TrigramLM`
/// as lexicon prior without copying!), CSR `SyllableTrie`, CSR `JianpinMap`, and reverse
/// `char -> syllables` table with ~0 bytes of heap memory.
#[derive(Debug)]
pub struct MmapLexicon {
    mmap: Arc<MmapFile>,
    source_fingerprint: u64,
    jianpin_min_freq: u64,
    zh_word_count: usize,
    zh_hash_cap: usize,
    trie_node_count: usize,
    trie_edge_count: usize,
    trie_word_count: usize,
    root_children_len: usize,
    jp_key_count: usize,
    jp_hash_cap: usize,
    jp_word_count: usize,
    char_syl_count: usize,
    max_jianpin_len: usize,
    is_large_corpus_freq: bool,
    prior_power: f64,
    prior_denom: f64,
    // Validated byte offsets into `mmap`
    str_blob_off: usize,
    str_blob_len: usize,
    jp_blob_off: usize,
    jp_blob_len: usize,
    str_offsets_off: usize,
    zh_word_freqs_off: usize,
    zh_hash_off: usize,
    root_children_off: usize,
    node_child_off_off: usize,
    child_nodes_off: usize,
    node_word_off_off: usize,
    trie_word_ids_off: usize,
    trie_word_freqs_off: usize,
    trie_word_logps_off: usize,
    jp_key_offsets_off: usize,
    jp_hash_off: usize,
    jp_word_off_off: usize,
    jp_word_ids_off: usize,
    jp_word_logps_off: usize,
    char_keys_off: usize,
    child_syls_off: usize,
    char_syls_off: usize,
}

impl MmapLexicon {
    pub fn open(path: &Path, expected_fingerprint: Option<u64>) -> Result<Self, String> {
        let mmap = Arc::new(MmapFile::open_readonly(path)?);
        let bytes = mmap.as_bytes();
        if bytes.len() < LEX_HEADER_LEN {
            return Err(format!("ZIMELX01 文件过短: {}", path.display()));
        }
        if &bytes[0..8] != LEX_MAGIC_V1 {
            return Err(format!("ZIMELX01 文件头不匹配: {}", path.display()));
        }

        let source_fingerprint = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        if let Some(exp) = expected_fingerprint {
            if source_fingerprint != exp {
                return Err("ZIMELX01 源词库指纹已变更".to_string());
            }
        }
        let jianpin_min_freq = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let prior_denom = f64::from_le_bytes(bytes[24..32].try_into().unwrap()).max(1.0);
        let zh_word_count = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
        let zh_hash_cap = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
        let trie_node_count = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
        let trie_edge_count = u32::from_le_bytes(bytes[44..48].try_into().unwrap()) as usize;
        let trie_word_count = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
        let root_children_len = u32::from_le_bytes(bytes[52..56].try_into().unwrap()) as usize;
        let jp_key_count = u32::from_le_bytes(bytes[56..60].try_into().unwrap()) as usize;
        let jp_hash_cap = u32::from_le_bytes(bytes[60..64].try_into().unwrap()) as usize;
        let jp_word_count = u32::from_le_bytes(bytes[64..68].try_into().unwrap()) as usize;
        let char_syl_count = u32::from_le_bytes(bytes[68..72].try_into().unwrap()) as usize;
        let max_jianpin_len = u32::from_le_bytes(bytes[72..76].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(bytes[76..80].try_into().unwrap());
        let str_blob_len = u64::from_le_bytes(bytes[80..88].try_into().unwrap()) as usize;
        let jp_blob_len = u64::from_le_bytes(bytes[88..96].try_into().unwrap()) as usize;

        if !zh_hash_cap.is_power_of_two() || !jp_hash_cap.is_power_of_two() {
            return Err("ZIMELX01 哈希表容量必须是 2 的幂".to_string());
        }

        let is_large_corpus_freq = (flags & LEX_FLAG_LARGE_CORPUS) != 0;
        let prior_power = if is_large_corpus_freq { 0.85 } else { 1.0 };

        let mut off = LEX_HEADER_LEN;
        let str_blob_off = off;
        off = align_up(off + str_blob_len, 4);
        let jp_blob_off = off;
        off = align_up(off + jp_blob_len, 4);

        let str_offsets_off = off;
        off += (zh_word_count + 1) * 4;
        let zh_word_freqs_off = off;
        off += zh_word_count * 4;
        let zh_hash_off = off;
        off += zh_hash_cap * 4;
        let root_children_off = off;
        off += root_children_len * 4;
        let node_child_off_off = off;
        off += (trie_node_count + 1) * 4;
        let child_nodes_off = off;
        off += trie_edge_count * 4;
        let node_word_off_off = off;
        off += (trie_node_count + 1) * 4;
        let trie_word_ids_off = off;
        off += trie_word_count * 4;
        let trie_word_freqs_off = off;
        off += trie_word_count * 4;
        let trie_word_logps_off = off;
        off += trie_word_count * 4;
        let jp_key_offsets_off = off;
        off += (jp_key_count + 1) * 4;
        let jp_hash_off = off;
        off += jp_hash_cap * 4;
        let jp_word_off_off = off;
        off += (jp_key_count + 1) * 4;
        let jp_word_ids_off = off;
        off += jp_word_count * 4;
        let jp_word_logps_off = off;
        off += jp_word_count * 4;
        let char_keys_off = off;
        off += char_syl_count * 4;
        let child_syls_off = off;
        off += trie_edge_count * 2;
        let char_syls_off = off;
        off += char_syl_count * 3 * 2;

        if off > bytes.len() {
            return Err(format!(
                "ZIMELX01 文件截断: expected={} actual={}",
                off,
                bytes.len()
            ));
        }

        // Validate slice bounds & alignment once on load
        let _ = mmap.u32_slice(str_offsets_off, zh_word_count + 1)?;
        let _ = mmap.u32_slice(zh_word_freqs_off, zh_word_count)?;
        let _ = mmap.u32_slice(zh_hash_off, zh_hash_cap)?;
        let _ = mmap.u32_slice(root_children_off, root_children_len)?;
        let _ = mmap.u32_slice(node_child_off_off, trie_node_count + 1)?;
        let _ = mmap.u32_slice(child_nodes_off, trie_edge_count)?;
        let _ = mmap.u32_slice(node_word_off_off, trie_node_count + 1)?;
        let _ = mmap.u32_slice(trie_word_ids_off, trie_word_count)?;
        let _ = mmap.u32_slice(trie_word_freqs_off, trie_word_count)?;
        let _ = mmap.f32_slice(trie_word_logps_off, trie_word_count)?;
        let _ = mmap.u32_slice(jp_key_offsets_off, jp_key_count + 1)?;
        let _ = mmap.u32_slice(jp_hash_off, jp_hash_cap)?;
        let _ = mmap.u32_slice(jp_word_off_off, jp_key_count + 1)?;
        let _ = mmap.u32_slice(jp_word_ids_off, jp_word_count)?;
        let _ = mmap.f32_slice(jp_word_logps_off, jp_word_count)?;
        let _ = mmap.u32_slice(char_keys_off, char_syl_count)?;
        let _ = mmap.u16_slice(child_syls_off, trie_edge_count)?;
        let _ = mmap.u16_slice(char_syls_off, char_syl_count * 3)?;

        Ok(Self {
            mmap,
            source_fingerprint,
            jianpin_min_freq,
            zh_word_count,
            zh_hash_cap,
            trie_node_count,
            trie_edge_count,
            trie_word_count,
            root_children_len,
            jp_key_count,
            jp_hash_cap,
            jp_word_count,
            char_syl_count,
            max_jianpin_len,
            is_large_corpus_freq,
            prior_power,
            prior_denom,
            str_blob_off,
            str_blob_len,
            jp_blob_off,
            jp_blob_len,
            str_offsets_off,
            zh_word_freqs_off,
            zh_hash_off,
            root_children_off,
            node_child_off_off,
            child_nodes_off,
            node_word_off_off,
            trie_word_ids_off,
            trie_word_freqs_off,
            trie_word_logps_off,
            jp_key_offsets_off,
            jp_hash_off,
            jp_word_off_off,
            jp_word_ids_off,
            jp_word_logps_off,
            char_keys_off,
            child_syls_off,
            char_syls_off,
        })
    }

    /// Compile an in-memory finalized `Lexicon` into a compact zero-copy `ZIMELX01` binary file.
    pub fn save_from_lexicon(lex: &Lexicon, fingerprint: u64, dst: &Path) -> Result<(), String> {
        // 1. Build deduplicated string pool & word ID table from `zh_word_freq`
        let mut word_to_id: HashMap<&str, u32> = HashMap::with_capacity(lex.zh_word_freq.len() + 16);
        let mut words_vec: Vec<(&str, u32)> = Vec::with_capacity(lex.zh_word_freq.len() + 16);

        fn register_word<'a>(
            word_to_id: &mut HashMap<&'a str, u32>,
            words_vec: &mut Vec<(&'a str, u32)>,
            w: &'a str,
            f: u64,
        ) -> u32 {
            let f32_u = f.min(u32::MAX as u64) as u32;
            if let Some(&id) = word_to_id.get(w) {
                if f32_u > words_vec[id as usize].1 {
                    words_vec[id as usize].1 = f32_u;
                }
                id
            } else {
                let id = words_vec.len() as u32;
                words_vec.push((w, f32_u));
                word_to_id.insert(w, id);
                id
            }
        }

        for (w, &f) in &lex.zh_word_freq {
            register_word(&mut word_to_id, &mut words_vec, w.as_str(), f);
        }
        // Ensure every trie/jianpin word exists in the string pool
        for node in &lex.syllable_trie.nodes {
            for e in &node.words {
                register_word(&mut word_to_id, &mut words_vec, e.word.as_str(), e.freq);
            }
        }
        for list in lex.jianpin_map.values() {
            for e in list {
                register_word(&mut word_to_id, &mut words_vec, e.word.as_str(), e.freq);
            }
        }

        let zh_word_count = words_vec.len();
        let is_large = zh_word_count > 20_000;
        let prior_power = if is_large { 0.85 } else { 1.0 };
        let mut prior_sum = 0.0_f64;
        for &(_, f) in &words_vec {
            prior_sum += ((f as u64).max(1) as f64).powf(prior_power);
        }
        let prior_denom = prior_sum.max(1.0);

        let mut str_blob: Vec<u8> = Vec::with_capacity(zh_word_count * 9);
        let mut str_offsets: Vec<u32> = Vec::with_capacity(zh_word_count + 1);
        let mut zh_word_freqs: Vec<u32> = Vec::with_capacity(zh_word_count);
        for &(w, f) in &words_vec {
            str_offsets.push(str_blob.len() as u32);
            str_blob.extend_from_slice(w.as_bytes());
            zh_word_freqs.push(f);
        }
        str_offsets.push(str_blob.len() as u32);

        // Open-addressing hash table for zh_word lookup (load factor <= 0.5)
        let zh_hash_cap = (zh_word_count * 2).max(16).next_power_of_two();
        let zh_mask = zh_hash_cap - 1;
        let mut zh_hash_table = vec![EMPTY_SLOT; zh_hash_cap];
        for (id, &(w, _)) in words_vec.iter().enumerate() {
            let mut slot = (stable_hash_bytes(w.as_bytes()) as usize) & zh_mask;
            while zh_hash_table[slot] != EMPTY_SLOT {
                slot = (slot + 1) & zh_mask;
            }
            zh_hash_table[slot] = id as u32;
        }

        // 2. Flatten SyllableTrie into CSR arrays
        let trie_node_count = lex.syllable_trie.nodes.len();
        let root_children = &lex.syllable_trie.root_children;
        let mut node_child_off: Vec<u32> = Vec::with_capacity(trie_node_count + 1);
        let mut child_syls: Vec<u16> = Vec::new();
        let mut child_nodes: Vec<u32> = Vec::new();
        let mut node_word_off: Vec<u32> = Vec::with_capacity(trie_node_count + 1);
        let mut trie_word_ids: Vec<u32> = Vec::new();
        let mut trie_word_freqs: Vec<u32> = Vec::new();
        let mut trie_word_logps: Vec<f32> = Vec::new();

        for node in &lex.syllable_trie.nodes {
            node_child_off.push(child_syls.len() as u32);
            for &(sid, nidx) in &node.children {
                child_syls.push(sid);
                child_nodes.push(nidx);
            }
            node_word_off.push(trie_word_ids.len() as u32);
            for e in &node.words {
                let wid = word_to_id[e.word.as_str()];
                trie_word_ids.push(wid);
                trie_word_freqs.push(e.freq.min(u32::MAX as u64) as u32);
                trie_word_logps.push(e.log_prob as f32);
            }
        }
        node_child_off.push(child_syls.len() as u32);
        node_word_off.push(trie_word_ids.len() as u32);

        // 3. Flatten JianpinMap into CSR arrays + open-addressing hash table
        let jp_key_count = lex.jianpin_map.len();
        let mut jp_blob: Vec<u8> = Vec::with_capacity(jp_key_count * 4);
        let mut jp_key_offsets: Vec<u32> = Vec::with_capacity(jp_key_count + 1);
        let mut jp_word_off: Vec<u32> = Vec::with_capacity(jp_key_count + 1);
        let mut jp_word_ids: Vec<u32> = Vec::new();
        let mut jp_word_logps: Vec<f32> = Vec::new();

        let jp_hash_cap = (jp_key_count * 2).max(16).next_power_of_two();
        let jp_mask = jp_hash_cap - 1;
        let mut jp_hash_table = vec![EMPTY_SLOT; jp_hash_cap];

        for (kid, (key, list)) in lex.jianpin_map.iter().enumerate() {
            jp_key_offsets.push(jp_blob.len() as u32);
            jp_blob.extend_from_slice(key.as_bytes());
            jp_word_off.push(jp_word_ids.len() as u32);
            for e in list {
                let wid = word_to_id[e.word.as_str()];
                jp_word_ids.push(wid);
                jp_word_logps.push(e.log_prob as f32);
            }
            let mut slot = (stable_hash_bytes(key.as_bytes()) as usize) & jp_mask;
            while jp_hash_table[slot] != EMPTY_SLOT {
                slot = (slot + 1) & jp_mask;
            }
            jp_hash_table[slot] = kid as u32;
        }
        jp_key_offsets.push(jp_blob.len() as u32);
        jp_word_off.push(jp_word_ids.len() as u32);

        // 4. Flatten char_to_syllables sorted by Unicode scalar
        let mut char_entries: Vec<(u32, [u16; 3])> = lex
            .char_to_syllables
            .iter()
            .map(|(&ch, syls)| {
                let mut arr = [EMPTY_SYL; 3];
                for (i, &sid) in syls.iter().take(3).enumerate() {
                    arr[i] = sid;
                }
                (ch as u32, arr)
            })
            .collect();
        char_entries.sort_unstable_by_key(|&(c, _)| c);

        // 5. Write file cleanly with 4-byte aligned sections
        if let Some(parent) = dst.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let file = File::create(dst)
            .map_err(|e| format!("无法创建词库缓存 {}: {}", dst.display(), e))?;
        let mut w = BufWriter::with_capacity(1 << 20, file);

        let flags: u32 = if is_large { LEX_FLAG_LARGE_CORPUS } else { 0 };
        w.write_all(LEX_MAGIC_V1).map_err(|e| e.to_string())?;
        w.write_all(&fingerprint.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&lex.jianpin_min_freq.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&prior_denom.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(zh_word_count as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(zh_hash_cap as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(trie_node_count as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(child_syls.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(trie_word_ids.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(root_children.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(jp_key_count as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(jp_hash_cap as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(jp_word_ids.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(char_entries.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(lex.max_jianpin_len as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&flags.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(str_blob.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(jp_blob.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&[0u8; 32]).map_err(|e| e.to_string())?; // pad header to 128 bytes

        // Blobs (each padded to 4-byte boundary)
        w.write_all(&str_blob).map_err(|e| e.to_string())?;
        let str_pad = align_up(str_blob.len(), 4) - str_blob.len();
        if str_pad > 0 {
            w.write_all(&[0u8; 4][..str_pad]).map_err(|e| e.to_string())?;
        }
        w.write_all(&jp_blob).map_err(|e| e.to_string())?;
        let jp_pad = align_up(jp_blob.len(), 4) - jp_blob.len();
        if jp_pad > 0 {
            w.write_all(&[0u8; 4][..jp_pad]).map_err(|e| e.to_string())?;
        }

        // All 4-byte aligned u32/f32 arrays
        write_u32_slice(&mut w, &str_offsets)?;
        write_u32_slice(&mut w, &zh_word_freqs)?;
        write_u32_slice(&mut w, &zh_hash_table)?;
        write_u32_slice(&mut w, root_children)?;
        write_u32_slice(&mut w, &node_child_off)?;
        write_u32_slice(&mut w, &child_nodes)?;
        write_u32_slice(&mut w, &node_word_off)?;
        write_u32_slice(&mut w, &trie_word_ids)?;
        write_u32_slice(&mut w, &trie_word_freqs)?;
        write_f32_slice(&mut w, &trie_word_logps)?;
        write_u32_slice(&mut w, &jp_key_offsets)?;
        write_u32_slice(&mut w, &jp_hash_table)?;
        write_u32_slice(&mut w, &jp_word_off)?;
        write_u32_slice(&mut w, &jp_word_ids)?;
        write_f32_slice(&mut w, &jp_word_logps)?;
        for &(ch_u32, _) in &char_entries {
            w.write_all(&ch_u32.to_le_bytes()).map_err(|e| e.to_string())?;
        }

        // All 2-byte aligned u16 arrays
        write_u16_slice(&mut w, &child_syls)?;
        for &(_, arr) in &char_entries {
            write_u16_slice(&mut w, &arr)?;
        }

        w.flush().map_err(|e| e.to_string())?;
        Ok(())
    }

    #[inline]
    pub fn source_fingerprint(&self) -> u64 {
        self.source_fingerprint
    }

    #[inline]
    pub fn jianpin_min_freq(&self) -> u64 {
        self.jianpin_min_freq
    }

    #[inline]
    pub fn zh_word_count(&self) -> usize {
        self.zh_word_count
    }

    #[inline]
    pub fn jianpin_count(&self) -> usize {
        self.jp_key_count
    }

    #[inline]
    pub fn max_jianpin_len(&self) -> usize {
        self.max_jianpin_len
    }

    #[inline]
    pub fn is_large_corpus_freq(&self) -> bool {
        self.is_large_corpus_freq
    }

    #[inline]
    fn word_str(&self, wid: u32) -> &str {
        let offsets = self
            .mmap
            .u32_slice(self.str_offsets_off, self.zh_word_count + 1)
            .unwrap();
        let s = offsets[wid as usize] as usize;
        let e = offsets[wid as usize + 1] as usize;
        let blob = &self.mmap.as_bytes()[self.str_blob_off..self.str_blob_off + self.str_blob_len];
        // Safe because `save_from_lexicon` only writes valid UTF-8 `&str` bytes
        unsafe { std::str::from_utf8_unchecked(&blob[s..e]) }
    }

    #[inline]
    fn lookup_zh_word_id(&self, word: &str) -> Option<u32> {
        let target = word.as_bytes();
        let mask = self.zh_hash_cap - 1;
        let table = self
            .mmap
            .u32_slice(self.zh_hash_off, self.zh_hash_cap)
            .unwrap();
        let offsets = self
            .mmap
            .u32_slice(self.str_offsets_off, self.zh_word_count + 1)
            .unwrap();
        let blob = &self.mmap.as_bytes()[self.str_blob_off..self.str_blob_off + self.str_blob_len];

        let mut slot = (stable_hash_bytes(target) as usize) & mask;
        loop {
            let id = table[slot];
            if id == EMPTY_SLOT {
                return None;
            }
            let s = offsets[id as usize] as usize;
            let e = offsets[id as usize + 1] as usize;
            if &blob[s..e] == target {
                return Some(id);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn contains_zh_word(&self, word: &str) -> bool {
        self.lookup_zh_word_id(word).is_some()
    }

    #[inline]
    pub fn zh_word_freq(&self, word: &str) -> Option<u64> {
        let id = self.lookup_zh_word_id(word)?;
        let freqs = self
            .mmap
            .u32_slice(self.zh_word_freqs_off, self.zh_word_count)
            .unwrap();
        Some(freqs[id as usize] as u64)
    }

    /// Zero-heap lexicon prior probability used directly by `TrigramLM::unigram_prob_id`.
    #[inline]
    pub fn zh_word_prior_prob(&self, word: &str) -> Option<f64> {
        let freq = self.zh_word_freq(word)?;
        let p = ((freq.max(1) as f64).powf(self.prior_power) / self.prior_denom).clamp(1e-8, 0.05);
        Some(p)
    }

    #[inline]
    pub fn trie_child_of(&self, node_idx: u32, syl_id: u16) -> Option<u32> {
        if node_idx == 0 {
            let roots = self
                .mmap
                .u32_slice(self.root_children_off, self.root_children_len)
                .unwrap();
            let idx = *roots.get(syl_id as usize)?;
            if idx != 0 {
                Some(idx)
            } else {
                None
            }
        } else {
            let nidx = node_idx as usize;
            if nidx >= self.trie_node_count {
                return None;
            }
            let offs = self
                .mmap
                .u32_slice(self.node_child_off_off, self.trie_node_count + 1)
                .unwrap();
            let lo = offs[nidx] as usize;
            let hi = offs[nidx + 1] as usize;
            if lo >= hi {
                return None;
            }
            let syls = self
                .mmap
                .u16_slice(self.child_syls_off, self.trie_edge_count)
                .unwrap();
            let nodes = self
                .mmap
                .u32_slice(self.child_nodes_off, self.trie_edge_count)
                .unwrap();
            let slice = &syls[lo..hi];
            if slice.len() <= 8 {
                for (i, &id) in slice.iter().enumerate() {
                    if id == syl_id {
                        return Some(nodes[lo + i]);
                    }
                }
                None
            } else {
                slice.binary_search(&syl_id).ok().map(|pos| nodes[lo + pos])
            }
        }
    }

    #[inline]
    pub fn trie_word_count(&self, node_idx: u32) -> usize {
        let nidx = node_idx as usize;
        if nidx >= self.trie_node_count {
            return 0;
        }
        let offs = self
            .mmap
            .u32_slice(self.node_word_off_off, self.trie_node_count + 1)
            .unwrap();
        (offs[nidx + 1] - offs[nidx]) as usize
    }

    #[inline]
    pub fn trie_word_at(&self, node_idx: u32, idx: usize) -> WordRef<'_> {
        let offs = self
            .mmap
            .u32_slice(self.node_word_off_off, self.trie_node_count + 1)
            .unwrap();
        let pos = offs[node_idx as usize] as usize + idx;
        let wids = self
            .mmap
            .u32_slice(self.trie_word_ids_off, self.trie_word_count)
            .unwrap();
        let freqs = self
            .mmap
            .u32_slice(self.trie_word_freqs_off, self.trie_word_count)
            .unwrap();
        let logps = self
            .mmap
            .f32_slice(self.trie_word_logps_off, self.trie_word_count)
            .unwrap();
        WordRef {
            word: self.word_str(wids[pos]),
            freq: freqs[pos] as u64,
            log_prob: logps[pos] as f64,
        }
    }

    #[inline]
    fn lookup_jianpin_id(&self, key: &str) -> Option<u32> {
        if self.jp_key_count == 0 {
            return None;
        }
        let target = key.as_bytes();
        let mask = self.jp_hash_cap - 1;
        let table = self
            .mmap
            .u32_slice(self.jp_hash_off, self.jp_hash_cap)
            .unwrap();
        let offsets = self
            .mmap
            .u32_slice(self.jp_key_offsets_off, self.jp_key_count + 1)
            .unwrap();
        let blob = &self.mmap.as_bytes()[self.jp_blob_off..self.jp_blob_off + self.jp_blob_len];

        let mut slot = (stable_hash_bytes(target) as usize) & mask;
        loop {
            let id = table[slot];
            if id == EMPTY_SLOT {
                return None;
            }
            let s = offsets[id as usize] as usize;
            let e = offsets[id as usize + 1] as usize;
            if &blob[s..e] == target {
                return Some(id);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn has_jianpin(&self, key: &str) -> bool {
        self.lookup_jianpin_id(key).is_some()
    }

    #[inline]
    pub fn for_each_jianpin<F: FnMut(WordRef<'_>)>(&self, key: &str, max_cap: usize, mut f: F) {
        let kid = match self.lookup_jianpin_id(key) {
            Some(id) => id as usize,
            None => return,
        };
        let offs = self
            .mmap
            .u32_slice(self.jp_word_off_off, self.jp_key_count + 1)
            .unwrap();
        let lo = offs[kid] as usize;
        let hi = (offs[kid + 1] as usize).min(lo + max_cap);
        let wids = self
            .mmap
            .u32_slice(self.jp_word_ids_off, self.jp_word_count)
            .unwrap();
        let logps = self
            .mmap
            .f32_slice(self.jp_word_logps_off, self.jp_word_count)
            .unwrap();
        let freqs = self
            .mmap
            .u32_slice(self.zh_word_freqs_off, self.zh_word_count)
            .unwrap();
        for pos in lo..hi {
            let wid = wids[pos];
            f(WordRef {
                word: self.word_str(wid),
                freq: freqs[wid as usize] as u64,
                log_prob: logps[pos] as f64,
            });
        }
    }

    #[inline]
    pub fn char_syllables(&self, ch: char, out: &mut [u16; 3]) -> usize {
        if self.char_syl_count == 0 {
            return 0;
        }
        let keys = self
            .mmap
            .u32_slice(self.char_keys_off, self.char_syl_count)
            .unwrap();
        let pos = match keys.binary_search(&(ch as u32)) {
            Ok(p) => p,
            Err(_) => return 0,
        };
        let syls = self
            .mmap
            .u16_slice(self.char_syls_off, self.char_syl_count * 3)
            .unwrap();
        let base = pos * 3;
        let mut count = 0usize;
        for i in 0..3 {
            let sid = syls[base + i];
            if sid == EMPTY_SYL {
                break;
            }
            out[count] = sid;
            count += 1;
        }
        count
    }
}

#[derive(Debug)]
pub struct Lexicon {
    /// Zero-copy static mmap lexicon (when loaded via `ZIMELX01` cache; ~0 heap memory)
    pub static_mmap: Option<Arc<MmapLexicon>>,
    /// Base in-memory SyllableTrie (used when not in mmap mode)
    pub syllable_trie: SyllableTrie,
    /// Base in-memory Jianpin index (used when not in mmap mode)
    pub jianpin_map: HashMap<String, Vec<WordEntry>>,
    pub en_words: HashMap<String, WordEntry>,
    /// Base in-memory Chinese word frequencies (used when not in mmap mode)
    pub zh_word_freq: HashMap<String, u64>,
    /// Isolated user-profile overlay SyllableTrie (cleared & re-synced on profile switch)
    pub user_syllable_trie: SyllableTrie,
    /// Isolated user-profile overlay Jianpin index
    pub user_jianpin_map: HashMap<String, Vec<WordEntry>>,
    /// Isolated user-profile overlay Chinese word frequencies
    pub user_zh_word_freq: HashMap<String, u64>,
    /// Pristine snapshot of static base English words for clean profile switching
    base_en_words: HashMap<String, WordEntry>,
    base_max_jianpin_len: usize,
    base_max_en_len: usize,
    /// O(1) English typo candidate index: `(len, first_byte, last_byte)` -> indices into `en_typo_keys`.
    pub en_typo_keys: Vec<String>,
    pub en_typo_buckets: HashMap<(u8, u8, u8), Vec<u32>>,
    /// Reverse char -> top pinyin syllable IDs (empty in mmap mode; served from `static_mmap`)
    pub char_to_syllables: HashMap<char, Vec<u16>>,
    /// Data-driven top high-frequency single CJK characters derived from loaded dictionary frequencies
    /// (used for IDF/stop-character filtering in context indexing without hardcoding character lists).
    high_freq_chars: HashSet<char>,
    pub max_jianpin_len: usize,
    pub max_en_len: usize,
    pub jianpin_min_freq: u64,
    pub is_large_corpus_freq: bool,
}

impl Default for Lexicon {
    fn default() -> Self {
        Self {
            static_mmap: None,
            syllable_trie: SyllableTrie::default(),
            jianpin_map: HashMap::new(),
            en_words: HashMap::new(),
            zh_word_freq: HashMap::new(),
            user_syllable_trie: SyllableTrie {
                nodes: vec![ArenaTrieNode::default()],
                root_children: Vec::new(),
            },
            user_jianpin_map: HashMap::new(),
            user_zh_word_freq: HashMap::new(),
            base_en_words: HashMap::new(),
            base_max_jianpin_len: 0,
            base_max_en_len: 0,
            en_typo_keys: Vec::new(),
            en_typo_buckets: HashMap::new(),
            char_to_syllables: HashMap::new(),
            high_freq_chars: HashSet::new(),
            max_jianpin_len: 0,
            max_en_len: 0,
            jianpin_min_freq: 3000,
            is_large_corpus_freq: false,
        }
    }
}

impl Lexicon {
    pub fn load_from_files(zh_path: &Path, en_path: &Path) -> Result<Self, String> {
        Self::load_from_dict_lists(&[zh_path], &[en_path], 3000)
    }

    /// Supports loading multiple Chinese & English dicts (both `.tsv` and Rime `.dict.yaml` formats)
    pub fn load_from_dict_lists(
        zh_paths: &[&Path],
        en_paths: &[&Path],
        jianpin_min_freq: u64,
    ) -> Result<Self, String> {
        let mut lex = Self {
            jianpin_min_freq,
            ..Default::default()
        };

        for path in zh_paths {
            let content = fs::read_to_string(path)
                .map_err(|e| format!("无法读取中文词库 {}: {}", path.display(), e))?;
            let is_rime_yaml = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.ends_with(".yaml") || n.ends_with(".yml"))
                .unwrap_or(false);
            lex.parse_zh_dict(&content, is_rime_yaml);
        }

        for path in en_paths {
            let content = fs::read_to_string(path)
                .map_err(|e| format!("无法读取英文词库 {}: {}", path.display(), e))?;
            let is_rime_yaml = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.ends_with(".yaml") || n.ends_with(".yml"))
                .unwrap_or(false);
            lex.parse_en_dict(&content, is_rime_yaml);
        }

        lex.finalize();
        Ok(lex)
    }

    /// Load Chinese dictionaries from a zero-copy `ZIMELX01` mmap cache if up-to-date,
    /// otherwise compile the cache once, drop the temporary build heap, and re-open via `mmap`.
    /// English dictionaries (tiny) are always loaded directly into memory.
    pub fn load_or_build_mmap_cache(
        zh_paths: &[&Path],
        en_paths: &[&Path],
        jianpin_min_freq: u64,
        cache_path: &Path,
    ) -> Result<Self, String> {
        let fingerprint = compute_dict_fingerprint(zh_paths, jianpin_min_freq)?;

        let mmap_lex = match MmapLexicon::open(cache_path, Some(fingerprint)) {
            Ok(m) => Arc::new(m),
            Err(_) => {
                // Build temporary lexicon in a tight scope so all ~120 MB build heap is freed before mmap
                let tmp_path = unique_tmp_path(cache_path);
                {
                    let mut tmp_lex = Self {
                        jianpin_min_freq,
                        ..Default::default()
                    };
                    for path in zh_paths {
                        let content = fs::read_to_string(path)
                            .map_err(|e| format!("无法读取中文词库 {}: {}", path.display(), e))?;
                        let is_rime_yaml = path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| n.ends_with(".yaml") || n.ends_with(".yml"))
                            .unwrap_or(false);
                        tmp_lex.parse_zh_dict(&content, is_rime_yaml);
                    }
                    tmp_lex.finalize();
                    MmapLexicon::save_from_lexicon(&tmp_lex, fingerprint, &tmp_path)?;
                }

                // Atomically publish cache; tolerate concurrent writers safely
                if fs::rename(&tmp_path, cache_path).is_err() {
                    if MmapLexicon::open(cache_path, Some(fingerprint)).is_ok() {
                        let _ = fs::remove_file(&tmp_path);
                    } else {
                        let _ = fs::remove_file(cache_path);
                        if fs::rename(&tmp_path, cache_path).is_err() {
                            let _ = fs::remove_file(&tmp_path);
                            return Self::load_from_dict_lists(zh_paths, en_paths, jianpin_min_freq);
                        }
                    }
                }

                Arc::new(MmapLexicon::open(cache_path, Some(fingerprint))?)
            }
        };

        let mut lex = Self {
            is_large_corpus_freq: mmap_lex.is_large_corpus_freq(),
            max_jianpin_len: mmap_lex.max_jianpin_len(),
            base_max_jianpin_len: mmap_lex.max_jianpin_len(),
            jianpin_min_freq,
            static_mmap: Some(mmap_lex),
            // Empty tries (no root_children allocation until dynamic user words are added)
            syllable_trie: SyllableTrie {
                nodes: vec![ArenaTrieNode::default()],
                root_children: Vec::new(),
            },
            jianpin_map: HashMap::new(),
            en_words: HashMap::new(),
            zh_word_freq: HashMap::new(),
            user_syllable_trie: SyllableTrie {
                nodes: vec![ArenaTrieNode::default()],
                root_children: Vec::new(),
            },
            user_jianpin_map: HashMap::new(),
            user_zh_word_freq: HashMap::new(),
            base_en_words: HashMap::new(),
            base_max_en_len: 0,
            char_to_syllables: HashMap::new(),
            high_freq_chars: HashSet::new(),
            max_en_len: 0,
            en_typo_keys: Vec::new(),
            en_typo_buckets: HashMap::new(),
        };
        lex.rebuild_high_freq_chars();

        for path in en_paths {
            let content = fs::read_to_string(path)
                .map_err(|e| format!("无法读取英文词库 {}: {}", path.display(), e))?;
            let is_rime_yaml = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.ends_with(".yaml") || n.ends_with(".yml"))
                .unwrap_or(false);
            lex.parse_en_dict(&content, is_rime_yaml);
        }
        lex.finalize_en_words();
        Ok(lex)
    }

    pub fn load_from_str(zh_tsv: &str, en_tsv: &str) -> Self {
        let mut lex = Self::default();
        lex.parse_zh_dict(zh_tsv, false);
        lex.parse_en_dict(en_tsv, false);
        lex.finalize();
        lex
    }

    #[inline]
    pub fn is_high_freq_stop_char(&self, ch: char) -> bool {
        self.high_freq_chars.contains(&ch)
    }

    #[inline]
    pub fn high_freq_chars(&self) -> &HashSet<char> {
        &self.high_freq_chars
    }

    /// Derive the top high-frequency single CJK characters purely from loaded lexicon frequencies.
    fn rebuild_high_freq_chars(&mut self) {
        let mut char_freq: HashMap<char, u64> = HashMap::new();
        let trie = self.primary_trie();
        let syl_count = crate::pinyin::syllable_count() as u16;
        for syl_id in 0..syl_count {
            if let Some(node_idx) = trie.child_of(0, syl_id) {
                let wcnt = trie.word_count(node_idx);
                for wi in 0..wcnt {
                    let entry = trie.word_at(node_idx, wi);
                    let mut it = entry.word.chars();
                    if let (Some(ch), None) = (it.next(), it.next()) {
                        if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
                            *char_freq.entry(ch).or_insert(0) += entry.freq;
                        }
                    }
                }
            }
        }
        self.high_freq_chars.clear();
        // Only derive stop-characters when a meaningful dictionary is loaded
        if char_freq.len() < 100 {
            return;
        }
        let mut ranked: Vec<(char, u64)> = char_freq.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // Top ~1.2% highest-frequency single characters (up to 100 for full dictionaries, 50 for small ones)
        let take_n = if ranked.len() >= 2000 { 100 } else { 50 };
        for (ch, _) in ranked.into_iter().take(take_n) {
            self.high_freq_chars.insert(ch);
        }
    }

    #[inline]
    pub fn is_mmap(&self) -> bool {
        self.static_mmap.is_some()
    }

    #[inline]
    pub fn mmap_arc(&self) -> Option<Arc<MmapLexicon>> {
        self.static_mmap.clone()
    }

    #[inline]
    pub fn primary_trie(&self) -> TrieView<'_> {
        if let Some(m) = &self.static_mmap {
            TrieView::Mmap(m.as_ref())
        } else {
            TrieView::Memory(&self.syllable_trie)
        }
    }

    #[inline]
    pub fn overlay_trie(&self) -> Option<TrieView<'_>> {
        if !self.user_syllable_trie.is_empty() {
            Some(TrieView::Memory(&self.user_syllable_trie))
        } else {
            None
        }
    }

    #[inline]
    pub fn contains_zh_word(&self, word: &str) -> bool {
        if let Some(m) = &self.static_mmap {
            if m.contains_zh_word(word) {
                return true;
            }
        }
        (!self.zh_word_freq.is_empty() && self.zh_word_freq.contains_key(word))
            || (!self.user_zh_word_freq.is_empty() && self.user_zh_word_freq.contains_key(word))
    }

    #[inline]
    pub fn contains_base_zh_word(&self, word: &str) -> bool {
        if let Some(m) = &self.static_mmap {
            if m.contains_zh_word(word) {
                return true;
            }
        }
        !self.zh_word_freq.is_empty() && self.zh_word_freq.contains_key(word)
    }

    #[inline]
    pub fn zh_word_freq(&self, word: &str) -> Option<u64> {
        let base_f = self.zh_word_freq.get(word).copied();
        let user_f = self.user_zh_word_freq.get(word).copied();
        let mmap_f = self.static_mmap.as_ref().and_then(|m| m.zh_word_freq(word));
        [mmap_f, base_f, user_f].into_iter().flatten().max()
    }

    #[inline]
    pub fn zh_word_count(&self) -> usize {
        self.static_mmap
            .as_ref()
            .map(|m| m.zh_word_count())
            .unwrap_or(0)
            + self.zh_word_freq.len()
            + self.user_zh_word_freq.len()
    }

    #[inline]
    pub fn jianpin_count(&self) -> usize {
        self.static_mmap
            .as_ref()
            .map(|m| m.jianpin_count())
            .unwrap_or(0)
            + self.jianpin_map.len()
            + self.user_jianpin_map.len()
    }

    #[inline]
    pub fn en_word_count(&self) -> usize {
        self.en_words.len()
    }

    #[inline]
    pub fn has_jianpin(&self, key: &str) -> bool {
        if let Some(m) = &self.static_mmap {
            if m.has_jianpin(key) {
                return true;
            }
        }
        (!self.jianpin_map.is_empty() && self.jianpin_map.contains_key(key))
            || (!self.user_jianpin_map.is_empty() && self.user_jianpin_map.contains_key(key))
    }

    #[inline]
    pub fn for_each_jianpin<F: FnMut(WordRef<'_>)>(&self, key: &str, max_cap: usize, mut f: F) {
        if let Some(m) = &self.static_mmap {
            m.for_each_jianpin(key, max_cap, &mut f);
        }
        if !self.jianpin_map.is_empty() {
            if let Some(entries) = self.jianpin_map.get(key) {
                for entry in entries.iter().take(max_cap) {
                    f(WordRef {
                        word: entry.word.as_str(),
                        freq: entry.freq,
                        log_prob: entry.log_prob,
                    });
                }
            }
        }
        if !self.user_jianpin_map.is_empty() {
            if let Some(entries) = self.user_jianpin_map.get(key) {
                for entry in entries.iter().take(max_cap.max(16)) {
                    f(WordRef {
                        word: entry.word.as_str(),
                        freq: entry.freq,
                        log_prob: entry.log_prob,
                    });
                }
            }
        }
    }

    #[inline]
    pub fn char_syllables(&self, ch: char, out: &mut [u16; 3]) -> usize {
        if let Some(m) = &self.static_mmap {
            let n = m.char_syllables(ch, out);
            if n > 0 {
                return n;
            }
        }
        if let Some(list) = self.char_to_syllables.get(&ch) {
            let n = list.len().min(3);
            out[..n].copy_from_slice(&list[..n]);
            return n;
        }
        0
    }

    pub fn parse_zh_dict(&mut self, content: &str, is_rime_yaml: bool) {
        let mut in_body = !is_rime_yaml;
        let mut syl_ids: Vec<u16> = Vec::with_capacity(8);
        let mut jp_buf = String::with_capacity(8);

        for line in content.lines() {
            let trimmed = line.trim();
            if is_rime_yaml && !in_body {
                if trimmed == "..." {
                    in_body = true;
                }
                continue;
            }
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            let mut parts = trimmed.split('\t');
            let word = match parts.next() {
                Some(w) if !w.trim().is_empty() => w.trim(),
                _ => continue,
            };
            let py_col = match parts.next() {
                Some(p) if !p.trim().is_empty() => p.trim(),
                _ => continue,
            };
            let freq: u64 = parts
                .next()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(1000);
            if freq == 0 {
                continue;
            }

            syl_ids.clear();
            jp_buf.clear();
            let mut all_valid = true;
            for raw_syl in py_col.split_whitespace() {
                let lower = if raw_syl.is_ascii() && raw_syl.bytes().all(|b| !b.is_ascii_uppercase())
                {
                    raw_syl
                } else {
                    all_valid = false;
                    break;
                };
                if let Some(id) = syllable_to_id(lower) {
                    syl_ids.push(id);
                    if let Some(init_ch) = syllable_initial_char(lower) {
                        jp_buf.push(init_ch);
                    }
                } else {
                    all_valid = false;
                    break;
                }
            }

            if !all_valid || syl_ids.is_empty() {
                continue;
            }

            let entry_freq = self.zh_word_freq.entry(word.to_string()).or_insert(0);
            if freq > *entry_freq {
                *entry_freq = freq;
            }

            self.syllable_trie.insert(&syl_ids, word, freq);

            // Index high-frequency multi-syllable words into Jianpin map
            if (2..=8).contains(&syl_ids.len())
                && freq >= self.jianpin_min_freq
                && jp_buf.len() == syl_ids.len()
            {
                if jp_buf.len() > self.max_jianpin_len {
                    self.max_jianpin_len = jp_buf.len();
                }
                let list = self.jianpin_map.entry(jp_buf.clone()).or_default();
                upsert_word(list, word, freq);
            }
        }
    }

    pub fn parse_en_dict(&mut self, content: &str, is_rime_yaml: bool) {
        let mut in_body = !is_rime_yaml;
        for line in content.lines() {
            let trimmed = line.trim();
            if is_rime_yaml && !in_body {
                if trimmed == "..." {
                    in_body = true;
                }
                continue;
            }
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = trimmed.split('\t').collect();
            let word = parts[0].trim();
            if word.is_empty() {
                continue;
            }
            let freq: u64 = if is_rime_yaml {
                parts
                    .get(2)
                    .and_then(|s| s.trim().parse().ok())
                    .unwrap_or(50000)
            } else {
                parts
                    .get(1)
                    .and_then(|s| s.trim().parse().ok())
                    .unwrap_or(50000)
            };
            self.add_en_word(word, freq);
        }
    }

    pub fn add_en_word(&mut self, word: &str, freq: u64) {
        let lower = word.to_ascii_lowercase();
        let len = lower.chars().count();
        if len > self.max_en_len {
            self.max_en_len = len;
        }
        let existing = self.en_words.entry(lower).or_insert_with(|| WordEntry {
            word: word.to_string(),
            freq,
            log_prob: 0.0,
        });
        if freq > existing.freq {
            existing.freq = freq;
            existing.word = word.to_string();
        }
    }

    /// Dynamically insert a user Chinese word into the isolated user-profile overlay SyllableTrie & Jianpin index.
    pub fn add_user_zh_word(&mut self, word: &str, pinyin: &str, freq: u64) -> bool {
        let mut syl_ids = Vec::new();
        let mut jp_buf = String::new();
        for raw_syl in pinyin.split_whitespace() {
            let norm = crate::pinyin::normalize_syllable(raw_syl);
            if let Some(id) = syllable_to_id(&norm) {
                syl_ids.push(id);
                if let Some(init_ch) = syllable_initial_char(&norm) {
                    jp_buf.push(init_ch);
                }
            } else {
                return false;
            }
        }
        if syl_ids.is_empty() {
            return false;
        }

        let entry_freq = self.user_zh_word_freq.entry(word.to_string()).or_insert(0);
        if freq > *entry_freq {
            *entry_freq = freq;
        }

        self.user_syllable_trie.insert(&syl_ids, word, freq);
        let mut cur = 0u32;
        let mut ok = true;
        for &sid in &syl_ids {
            if let Some(next) = self.user_syllable_trie.child_of(cur, sid) {
                cur = next;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            sort_cap_normalize(&mut self.user_syllable_trie.nodes[cur as usize].words, 24);
        }

        if syl_ids.len() >= 2 && syl_ids.len() <= 8 && jp_buf.len() == syl_ids.len() {
            if jp_buf.len() > self.max_jianpin_len {
                self.max_jianpin_len = jp_buf.len();
            }
            let list = self.user_jianpin_map.entry(jp_buf).or_default();
            upsert_word(list, word, freq);
            sort_cap_normalize(list, 24);
        }
        true
    }

    /// Dynamically index a committed multi-char Chinese word into `user_jianpin_map`
    /// so frequently used words (e.g. `神经` -> `sj`, `好好好` -> `hhh`) are never truncated
    /// out of Jianpin candidates even when base `jianpin_map` is capped.
    pub fn add_user_jianpin_word(&mut self, word: &str, syl_ids: &[u16], freq: u64) {
        self.add_user_jianpin_word_raw(word, syl_ids, freq, true);
    }

    /// Insert into `user_jianpin_map` without sorting immediately; call `finalize_user_jianpin`
    /// once after a bulk startup sync to avoid O(N²) re-sorting.
    pub fn add_user_jianpin_word_deferred(&mut self, word: &str, syl_ids: &[u16], freq: u64) {
        self.add_user_jianpin_word_raw(word, syl_ids, freq, false);
    }

    fn add_user_jianpin_word_raw(&mut self, word: &str, syl_ids: &[u16], freq: u64, sort_now: bool) {
        if !(2..=8).contains(&syl_ids.len()) {
            return;
        }
        if let Some(jp) = Self::syllable_path_jianpin(syl_ids) {
            if jp.len() == syl_ids.len() {
                if jp.len() > self.max_jianpin_len {
                    self.max_jianpin_len = jp.len();
                }
                let list = self.user_jianpin_map.entry(jp).or_default();
                upsert_word(list, word, freq);
                if sort_now {
                    sort_cap_normalize(list, 24);
                }
            }
        }
    }

    pub fn finalize_user_jianpin(&mut self) {
        for list in self.user_jianpin_map.values_mut() {
            sort_cap_normalize(list, 24);
        }
    }

    /// Dynamically insert a user English word into the live English lexicon.
    pub fn add_user_en_word(&mut self, word: &str, freq: u64) {
        self.add_en_word(word, freq);
        let en_max: f64 = self
            .en_words
            .values()
            .map(|e| e.freq as f64)
            .fold(1.0, f64::max);
        let lower = word.to_ascii_lowercase();
        if let Some(entry) = self.en_words.get_mut(&lower) {
            entry.log_prob = ((entry.freq as f64) / en_max).ln();
        }
        self.index_en_typo_key(&lower);
    }

    /// Bulk-insert user English words during startup profile sync, computing `en_max` once
    /// instead of scanning the entire English dictionary per word.
    pub fn add_user_en_words_batch(&mut self, words: &[(&str, u64)]) {
        if words.is_empty() {
            return;
        }
        let mut touched: Vec<String> = Vec::with_capacity(words.len());
        for &(word, freq) in words {
            self.add_en_word(word, freq);
            touched.push(word.to_ascii_lowercase());
        }
        let en_max: f64 = self
            .en_words
            .values()
            .map(|e| e.freq as f64)
            .fold(1.0, f64::max);
        for lower in &touched {
            if let Some(entry) = self.en_words.get_mut(lower) {
                entry.log_prob = ((entry.freq as f64) / en_max).ln();
            }
            self.index_en_typo_key(lower);
        }
    }

    fn index_en_typo_key(&mut self, lower: &str) {
        let bytes = lower.as_bytes();
        let len = bytes.len();
        if !(3..=16).contains(&len) || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
            return;
        }
        let key = (len as u8, bytes[0], bytes[len - 1]);
        let list = self.en_typo_buckets.entry(key).or_default();
        if !list.iter().any(|&idx| self.en_typo_keys[idx as usize] == lower) {
            let idx = self.en_typo_keys.len() as u32;
            self.en_typo_keys.push(lower.to_string());
            list.push(idx);
        }
    }

    fn rebuild_en_typo_buckets(&mut self) {
        self.en_typo_keys.clear();
        self.en_typo_buckets.clear();
        self.en_typo_keys.reserve(self.en_words.len().min(80_000));
        for lower in self.en_words.keys() {
            let bytes = lower.as_bytes();
            let len = bytes.len();
            if (3..=16).contains(&len) && bytes.iter().all(|b| b.is_ascii_lowercase()) {
                let idx = self.en_typo_keys.len() as u32;
                self.en_typo_keys.push(lower.clone());
                self.en_typo_buckets
                    .entry((len as u8, bytes[0], bytes[len - 1]))
                    .or_default()
                    .push(idx);
            }
        }
    }

    /// Remove all dynamically inserted user-profile words (Chinese, Jianpin, and English)
    /// while preserving the static base lexicon cleanly for profile isolation & switching.
    pub fn clear_user_words(&mut self) {
        self.user_syllable_trie = SyllableTrie {
            nodes: vec![ArenaTrieNode::default()],
            root_children: Vec::new(),
        };
        self.user_jianpin_map.clear();
        self.user_zh_word_freq.clear();
        self.en_words = self.base_en_words.clone();
        self.max_jianpin_len = self.base_max_jianpin_len;
        self.max_en_len = self.base_max_en_len;
        self.rebuild_en_typo_buckets();
    }

    fn finalize_en_words(&mut self) {
        let en_max: f64 = self
            .en_words
            .values()
            .map(|e| e.freq as f64)
            .fold(1.0, f64::max);
        for entry in self.en_words.values_mut() {
            entry.log_prob = ((entry.freq as f64) / en_max).ln();
        }
        self.base_en_words = self.en_words.clone();
        self.base_max_en_len = self.max_en_len;
        self.rebuild_en_typo_buckets();
    }

    pub fn finalize(&mut self) {
        self.is_large_corpus_freq = self.zh_word_count() > 20_000;
        self.base_max_jianpin_len = self.max_jianpin_len;
        self.syllable_trie.finalize(24, 256);

        // Build reverse CJK char -> top syllable IDs (sorted by descending frequency)
        let mut char_readings: HashMap<char, Vec<(u16, u64)>> = HashMap::new();
        for (syl_idx, &node_idx) in self.syllable_trie.root_children.iter().enumerate() {
            if node_idx == 0 {
                continue;
            }
            let syl_id = syl_idx as u16;
            for entry in &self.syllable_trie.nodes[node_idx as usize].words {
                let mut it = entry.word.chars();
                if let (Some(ch), None) = (it.next(), it.next()) {
                    let list = char_readings.entry(ch).or_default();
                    if let Some(existing) = list.iter_mut().find(|x| x.0 == syl_id) {
                        if entry.freq > existing.1 {
                            existing.1 = entry.freq;
                        }
                    } else {
                        list.push((syl_id, entry.freq));
                    }
                }
            }
        }
        self.char_to_syllables.clear();
        self.char_to_syllables.reserve(char_readings.len());
        for (ch, mut list) in char_readings {
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            list.truncate(3);
            self.char_to_syllables
                .insert(ch, list.into_iter().map(|x| x.0).collect());
        }

        for list in self.jianpin_map.values_mut() {
            sort_cap_normalize(list, 16);
        }

        self.rebuild_high_freq_chars();
        self.finalize_en_words();
    }

    /// Convert an arbitrary Chinese phrase (including OOV person names / group names like `朱佳伟`,
    /// `你捏了捏朱佳伟`) into up to `max_paths` candidate pinyin syllable-ID paths using single-char readings.
    pub fn phrase_to_syllable_paths(&self, phrase: &str, max_paths: usize) -> Vec<Vec<u16>> {
        let chars: Vec<char> = phrase.chars().collect();
        let len = chars.len();
        if !(2..=12).contains(&len) || max_paths == 0 {
            return Vec::new();
        }
        let mut per_char: Vec<([u16; 3], usize)> = Vec::with_capacity(len);
        for &ch in &chars {
            let mut buf = [0u16; 3];
            let cnt = self.char_syllables(ch, &mut buf);
            if cnt == 0 {
                return Vec::new();
            }
            per_char.push((buf, cnt));
        }

        // Start with the highest-frequency primary reading and expand polyphones within `max_paths` budget
        let max_alt_per_char = if len <= 4 { 2 } else { 1 };
        let mut paths: Vec<Vec<u16>> = vec![Vec::with_capacity(len)];
        for (syls, cnt) in per_char {
            let take_n = cnt.min(max_alt_per_char);
            let mut next_paths: Vec<Vec<u16>> =
                Vec::with_capacity((paths.len() * take_n).min(max_paths));
            for p in &paths {
                for &sid in &syls[..take_n] {
                    if next_paths.len() >= max_paths {
                        break;
                    }
                    let mut np = p.clone();
                    np.push(sid);
                    next_paths.push(np);
                }
                if next_paths.len() >= max_paths {
                    break;
                }
            }
            paths = next_paths;
            if paths.is_empty() {
                break;
            }
        }
        paths
    }

    /// Build a Jianpin key string (e.g. `zjw` for `[zhu, jia, wei]`) from a syllable-ID path.
    pub fn syllable_path_jianpin(syl_path: &[u16]) -> Option<String> {
        let mut jp = String::with_capacity(syl_path.len());
        for &sid in syl_path {
            let syl = id_to_syllable(sid)?;
            let init = syllable_initial_char(syl)?;
            jp.push(init);
        }
        Some(jp)
    }
}

fn compute_dict_fingerprint(zh_paths: &[&Path], jianpin_min_freq: u64) -> Result<u64, String> {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(LEX_MAGIC_V1);
    buf.extend_from_slice(&jianpin_min_freq.to_le_bytes());
    buf.extend_from_slice(&(zh_paths.len() as u64).to_le_bytes());
    for path in zh_paths {
        let meta = fs::metadata(path)
            .map_err(|e| format!("无法读取词库元数据 {}: {}", path.display(), e))?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified() {
            if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                buf.extend_from_slice(&dur.as_secs().to_le_bytes());
                buf.extend_from_slice(&dur.subsec_nanos().to_le_bytes());
            }
        }
    }
    Ok(stable_hash_bytes(&buf))
}

fn unique_tmp_path(base: &Path) -> std::path::PathBuf {
    let pid = std::process::id();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = base
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("lexicon.zlex");
    base.with_file_name(format!("{}.{}.{}.tmp", file_name, pid, seq))
}

fn write_u16_slice<W: Write>(w: &mut W, slice: &[u16]) -> Result<(), String> {
    for &v in slice {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_u32_slice<W: Write>(w: &mut W, slice: &[u32]) -> Result<(), String> {
    for &v in slice {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> Result<(), String> {
    for &v in slice {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn upsert_word(list: &mut Vec<WordEntry>, word: &str, freq: u64) {
    if let Some(existing) = list.iter_mut().find(|e| e.word == word) {
        if freq > existing.freq {
            existing.freq = freq;
        }
    } else {
        list.push(WordEntry {
            word: word.to_string(),
            freq,
            log_prob: 0.0,
        });
    }
}

fn sort_cap_normalize(list: &mut Vec<WordEntry>, max_cap: usize) {
    list.sort_by(|a, b| b.freq.cmp(&a.freq).then_with(|| a.word.cmp(&b.word)));
    if list.len() > max_cap {
        list.truncate(max_cap);
    }
    let max_f = list.first().map(|e| e.freq as f64).unwrap_or(1.0).max(1.0);
    for entry in list.iter_mut() {
        entry.log_prob = ((entry.freq as f64) / max_f).ln();
    }
}
