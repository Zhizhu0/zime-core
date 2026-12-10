use crate::config::ChannelKind;
use crate::context::{
    compile_mixed_phrase, is_cjk_char, is_code_compound_char, is_code_connector, is_context_space,
    normalize_ascii_key, upsert_surface_variant, MixedAtom, MixedPhrase,
};
use crate::lexicon::{Lexicon, SyllableTrie};
use crate::pinyin::{id_to_syllable, syllable_initial_char, syllable_to_id};
use crate::t2s;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

fn default_true() -> bool {
    true
}

fn default_pack_boost() -> f64 {
    3.6
}

fn default_max_pack_boost() -> f64 {
    6.0
}

/// Configuration for a single external dictionary / hotword pack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DictPackEntryConfig {
    /// Unique identifier for this dictionary pack (e.g. `"medical"`, `"dev"`, `"trending"`).
    pub id: String,
    /// Path to the dictionary file (relative to workspace root or absolute).
    pub path: String,
    /// Whether this dictionary pack is currently enabled.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Pack-level maximum additive boost (caps and normalizes all entry weights within this pack).
    #[serde(default = "default_pack_boost")]
    pub boost: f64,
}

/// Global configuration for external pluggable dictionary packs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictPacksConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Hard global ceiling on the boost any single lattice edge can receive from dictionary packs,
    /// preventing external packs from overriding page context (`ContextIndex`) or hijacking sentences.
    #[serde(default = "default_max_pack_boost")]
    pub max_boost_per_edge: f64,
    /// Default pack-level boost when mounting a new pack without an explicit value.
    #[serde(default = "default_pack_boost")]
    pub default_boost: f64,
    /// Configured external dictionary packs.
    #[serde(default)]
    pub packs: Vec<DictPackEntryConfig>,
}

impl Default for DictPacksConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_boost_per_edge: default_max_pack_boost(),
            default_boost: default_pack_boost(),
            packs: Vec::new(),
        }
    }
}

/// Summary statistics for a loaded dictionary pack.
#[derive(Debug, Clone, Serialize)]
pub struct DictPackStats {
    pub id: String,
    pub path: Option<String>,
    pub enabled: bool,
    pub boost: f64,
    pub total_entries: usize,
    pub zh_entries: usize,
    pub en_entries: usize,
    pub mixed_entries: usize,
    pub skipped_entries: usize,
}

#[derive(Debug, Clone)]
struct RawPackEntry {
    word: String,
    pinyin: Option<String>,
    raw_weight: Option<f64>,
    display_text: Option<String>,
}

#[derive(Debug, Clone)]
struct NormalizedPackEntry {
    word: String,
    pinyin: Option<String>,
    /// Intra-pack log-normalized relative prominence in `[0.0, 1.0]`.
    rel_weight: f64,
    display_text: Option<String>,
}

#[derive(Debug, Clone)]
struct LoadedDictPack {
    id: String,
    source_path: Option<String>,
    enabled: bool,
    boost: f64,
    entries: Vec<NormalizedPackEntry>,
    zh_count: usize,
    en_count: usize,
    mixed_count: usize,
    skipped_count: usize,
}

/// Pre-compiled O(1) runtime overlay index built from all currently enabled external dictionary packs.
/// Rebuilt only when packs are added/removed/toggled/reweighted/reloaded—never during per-keystroke decoding.
#[derive(Debug, Clone, Default)]
pub struct DictPackIndex {
    /// Dynamic SyllableTrie for Chinese pack entries (supports explicit polyphone pinyin & auto-inferred pinyin).
    pub zh_trie: SyllableTrie,
    /// Jianpin lookup for Chinese pack entries (length 2..=8).
    pub zh_jianpin: HashMap<String, Vec<String>>,
    pub max_zh_jianpin_len: usize,
    /// Chinese surface -> normalized capped boost (union of explicit-reading and unconstrained entries).
    pub zh_boost: HashMap<String, f64>,
    /// Explicit-pinyin Chinese pack boost keyed by `(word, syllable_ids)` so polyphone packs
    /// (e.g. `不了 -> bu liao`) NEVER boost unrelated/mispronounced readings (`不了 -> bu le`).
    pub zh_reading_boost: HashMap<(String, Vec<u16>), f64>,
    /// Explicit standard readings approved by normal/polyphone packs (excluding mispronunciation
    /// tolerance packs like `cuoyin`), which must not be flagged as mispronunciations.
    pub zh_approved_readings: HashSet<(String, Vec<u16>)>,
    /// Word-level Chinese pack boost for entries loaded WITHOUT an explicit pinyin column.
    pub zh_unconstrained_boost: HashMap<String, f64>,
    /// Characters referenced by pack entries so base-lexicon truncation never drops rare domain chars.
    pub protected_chars: HashSet<char>,
    /// Compact lowercase ASCII key -> `(surface, boost)` variants (e.g. `"vibecoding"` -> `"Vibe Coding"`).
    pub en_words: HashMap<String, Vec<(String, f64)>>,
    pub max_en_len: usize,
    /// Compound code/path/symbol literal tokens -> `(surface, boost)` variants (e.g. `"c++"`, `"node.js"`).
    pub literal_tokens: HashMap<String, Vec<(String, f64)>>,
    pub max_literal_len: usize,
    /// Space-preserving mixed-script / alphanumeric phrases (e.g. `"MCP协议"`, `"Gemini 4 Neon"`, `"4090显卡"`).
    pub mixed_phrases: Vec<MixedPhrase>,
    /// Fast first-byte dispatch table for `mixed_phrases`: ASCII lowercase letter / digit -> indices.
    pub mixed_by_ascii: HashMap<u8, Vec<usize>>,
    /// Indices of `mixed_phrases` whose first atom is a CJK char or optional symbol.
    pub mixed_cjk_indices: Vec<usize>,
    /// Mixed phrase surface -> normalized capped boost.
    pub mixed_boost: HashMap<String, f64>,
    /// Optional explicit display text keyed by `(commit_word, matched_syllable_ids)`
    /// (e.g. `("一模一样", [yi, mo, yi, yang]) -> "一模（mú）一样"`), so display text differs from commit text.
    pub zh_display: HashMap<(String, Vec<u16>), String>,
    /// Fallback explicit display text keyed by commit word when no syllable path is attached.
    pub zh_display_word: HashMap<String, String>,
}

impl DictPackIndex {
    /// Look up optional custom display text for a committed candidate word + matched syllable path.
    #[inline]
    pub fn display_text_for(&self, word: &str, syl_ids: &[u16]) -> Option<&str> {
        if !syl_ids.is_empty() {
            if let Some(d) = self.zh_display.get(&(word.to_string(), syl_ids.to_vec())) {
                return Some(d.as_str());
            }
        }
        self.zh_display_word.get(word).map(|s| s.as_str())
    }
    /// Returns true if an active pack explicitly declared `(word, syl_ids)` as a reading.
    #[inline]
    pub fn has_explicit_reading(&self, word: &str, syl_ids: &[u16]) -> bool {
        !syl_ids.is_empty()
            && self
                .zh_reading_boost
                .contains_key(&(word.to_string(), syl_ids.to_vec()))
    }

    /// Returns true if an active non-mispronunciation pack explicitly approved `(word, syl_ids)`
    /// as a valid standard reading (so auto mispronunciation annotation must not override it).
    #[inline]
    pub fn approves_standard_reading(&self, word: &str, syl_ids: &[u16]) -> bool {
        !syl_ids.is_empty()
            && self
                .zh_approved_readings
                .contains(&(word.to_string(), syl_ids.to_vec()))
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.zh_trie.is_empty()
            && self.zh_boost.is_empty()
            && self.en_words.is_empty()
            && self.literal_tokens.is_empty()
            && self.mixed_phrases.is_empty()
    }

    /// Compute the guarded, capped additive score boost for a lattice edge from all active dictionary packs.
    ///
    /// Safety guarantees:
    /// 1. Intra-pack log-normalization ensures huge file weights only affect rank *within* that pack.
    /// 2. Multi-pack overlap takes `max` (never sums) and is hard-capped at `max_boost`.
    /// 3. Short-token / Jianpin hijack guard scales down 1-char Chinese, 2-letter English, and Jianpin edges.
    #[inline]
    pub fn edge_boost(&self, text: &str, channel: ChannelKind, max_boost: f64) -> f64 {
        self.edge_boost_for_reading(text, &[], channel, max_boost)
    }

    /// Reading-aware variant of `edge_boost`: when `syl_ids` is non-empty for a Shuangpin/Quanpin
    /// Chinese edge, explicit-pinyin pack entries (such as `polyphone_fixes`) only boost edges
    /// whose matched syllables match the declared reading.
    #[inline]
    pub fn edge_boost_for_reading(
        &self,
        text: &str,
        syl_ids: &[u16],
        channel: ChannelKind,
        max_boost: f64,
    ) -> f64 {
        if self.is_empty() || max_boost <= 0.0 {
            return 0.0;
        }
        let raw = match channel {
            ChannelKind::Shuangpin | ChannelKind::Quanpin => {
                let b = if !syl_ids.is_empty() {
                    let rb = self
                        .zh_reading_boost
                        .get(&(text.to_string(), syl_ids.to_vec()))
                        .copied()
                        .unwrap_or(0.0);
                    let ub = self
                        .zh_unconstrained_boost
                        .get(text)
                        .copied()
                        .unwrap_or(0.0);
                    let best_zh = rb.max(ub);
                    if best_zh > 0.0 {
                        best_zh
                    } else {
                        self.mixed_boost.get(text).copied().unwrap_or(0.0)
                    }
                } else {
                    self.zh_boost
                        .get(text)
                        .copied()
                        .or_else(|| self.mixed_boost.get(text).copied())
                        .unwrap_or(0.0)
                };
                if b <= 0.0 {
                    0.0
                } else if text.chars().count() <= 1 {
                    b * 0.40
                } else {
                    b
                }
            }
            ChannelKind::Jianpin => self
                .zh_boost
                .get(text)
                .copied()
                .map(|b| b * 0.45)
                .unwrap_or(0.0),
            ChannelKind::English => {
                let key = normalize_ascii_key(text);
                let mut best = 0.0_f64;
                if let Some(variants) = self.en_words.get(&key) {
                    if let Some(&(_, b)) = variants.iter().find(|(s, _)| s == text) {
                        best = best.max(b);
                    }
                }
                if best == 0.0 {
                    let lower = text.to_ascii_lowercase();
                    if let Some(variants) = self.literal_tokens.get(&lower) {
                        if let Some(&(_, b)) = variants.iter().find(|(s, _)| s == text) {
                            best = best.max(b);
                        }
                    }
                }
                if best == 0.0 {
                    if let Some(&b) = self.mixed_boost.get(text) {
                        best = best.max(b);
                    }
                }
                if best <= 0.0 {
                    0.0
                } else {
                    best * en_pack_len_scale(key.len())
                }
            }
            ChannelKind::Number | ChannelKind::Symbol | ChannelKind::Raw => 0.0,
        };
        raw.clamp(0.0, max_boost)
    }

    pub fn stats(&self) -> (usize, usize, usize, usize) {
        (
            self.zh_boost.len(),
            self.en_words.len() + self.literal_tokens.len(),
            self.mixed_phrases.len(),
            self.zh_jianpin.len(),
        )
    }
}

/// Manages multiple pluggable external dictionary / hotword packs and compiles them into a single
/// fast `DictPackIndex` without touching or rebuilding the base mmap `lexicon.zlex`.
#[derive(Debug, Clone, Default)]
pub struct DictPackManager {
    packs: Vec<LoadedDictPack>,
    index: DictPackIndex,
}

impl DictPackManager {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn index(&self) -> &DictPackIndex {
        &self.index
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.packs.is_empty()
    }

    pub fn pack_count(&self) -> usize {
        self.packs.len()
    }

    pub fn enabled_pack_count(&self) -> usize {
        self.packs.iter().filter(|p| p.enabled).count()
    }

    pub fn list_stats(&self) -> Vec<DictPackStats> {
        self.packs
            .iter()
            .map(|p| DictPackStats {
                id: p.id.clone(),
                path: p.source_path.clone(),
                enabled: p.enabled,
                boost: p.boost,
                total_entries: p.entries.len(),
                zh_entries: p.zh_count,
                en_entries: p.en_count,
                mixed_entries: p.mixed_count,
                skipped_entries: p.skipped_count,
            })
            .collect()
    }

    pub fn get_stats(&self, id: &str) -> Option<DictPackStats> {
        self.packs.iter().find(|p| p.id == id).map(|p| DictPackStats {
            id: p.id.clone(),
            path: p.source_path.clone(),
            enabled: p.enabled,
            boost: p.boost,
            total_entries: p.entries.len(),
            zh_entries: p.zh_count,
            en_entries: p.en_count,
            mixed_entries: p.mixed_count,
            skipped_entries: p.skipped_count,
        })
    }

    /// Stage (or replace by `id`) a dictionary pack from in-memory text without immediately
    /// rebuilding the combined runtime index. Call `rebuild_index` once after staging a batch.
    pub fn stage_pack_from_str(
        &mut self,
        id: String,
        content: &str,
        source_path: Option<String>,
        enabled: bool,
        boost: f64,
    ) -> Result<(), String> {
        let id = id.trim().to_string();
        if id.is_empty() {
            return Err("词典包 ID 不能为空".to_string());
        }
        let raw_entries = parse_pack_content(content);
        let normalized = normalize_pack_weights(raw_entries);
        let pack = LoadedDictPack {
            id: id.clone(),
            source_path,
            enabled,
            boost: boost.max(0.0),
            entries: normalized,
            zh_count: 0,
            en_count: 0,
            mixed_count: 0,
            skipped_count: 0,
        };
        if let Some(existing) = self.packs.iter_mut().find(|p| p.id == id) {
            *existing = pack;
        } else {
            self.packs.push(pack);
        }
        Ok(())
    }

    /// Load (or replace by `id`) a dictionary pack from in-memory text content.
    ///
    /// Supports all 4 formats (even mixed inside the same file):
    /// 1. `<word>`
    /// 2. `<word>\t<pinyin>`
    /// 3. `<word>\t<weight>`
    /// 4. `<word>\t<pinyin>\t<weight>` (also resilient to Rime `.dict.yaml` headers and comments)
    #[allow(clippy::too_many_arguments)]
    pub fn load_pack_from_str(
        &mut self,
        id: String,
        content: &str,
        source_path: Option<String>,
        enabled: bool,
        boost: f64,
        lexicon: &Lexicon,
        max_boost: f64,
    ) -> Result<DictPackStats, String> {
        self.stage_pack_from_str(id.clone(), content, source_path, enabled, boost)?;
        let id = id.trim().to_string();
        self.rebuild_index(lexicon, max_boost);
        Ok(self.get_stats(&id).unwrap())
    }

    pub fn remove_pack(&mut self, id: &str, lexicon: &Lexicon, max_boost: f64) -> bool {
        let before = self.packs.len();
        self.packs.retain(|p| p.id != id);
        if self.packs.len() != before {
            self.rebuild_index(lexicon, max_boost);
            true
        } else {
            false
        }
    }

    pub fn set_pack_enabled(
        &mut self,
        id: &str,
        enabled: bool,
        lexicon: &Lexicon,
        max_boost: f64,
    ) -> bool {
        if let Some(p) = self.packs.iter_mut().find(|p| p.id == id) {
            p.enabled = enabled;
            self.rebuild_index(lexicon, max_boost);
            true
        } else {
            false
        }
    }

    pub fn set_pack_boost(
        &mut self,
        id: &str,
        boost: f64,
        lexicon: &Lexicon,
        max_boost: f64,
    ) -> bool {
        if let Some(p) = self.packs.iter_mut().find(|p| p.id == id) {
            p.boost = boost.max(0.0);
            self.rebuild_index(lexicon, max_boost);
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        self.packs.clear();
        self.index = DictPackIndex::default();
    }

    /// Recompile all enabled packs into `self.index` (and refresh per-pack entry category counts).
    pub fn rebuild_index(&mut self, lexicon: &Lexicon, max_boost: f64) {
        let mut idx = DictPackIndex::default();
        let cap = max_boost.max(0.0);

        let mut zh_pack_seen: HashMap<String, usize> = HashMap::new();

        for (pack_idx, pack) in self.packs.iter_mut().enumerate() {
            pack.zh_count = 0;
            pack.en_count = 0;
            pack.mixed_count = 0;
            pack.skipped_count = 0;

            // Size-aware specificity attenuation: small focused domain packs (<= 2,000 entries)
            // receive full configured boost, whereas giant encyclopedic coverage packs (e.g. 30k-126k
            // place/celebrity dictionaries) scale down smoothly so rare entries improve recall
            // without hijacking everyday common words.
            let pack_len = pack.entries.len();
            let size_scale = if pack_len <= 2_000 {
                1.0
            } else {
                (2_000.0 / (pack_len as f64)).powf(0.55).clamp(0.12, 1.0)
            };
            let eff_pack_boost = (pack.boost.clamp(0.0, cap)) * size_scale;
            let is_curated_unweighted = !pack.entries.is_empty()
                && pack.entries.iter().all(|e| (e.rel_weight - 0.5).abs() < 1e-6);

            for entry in &pack.entries {
                let entry_boost = if eff_pack_boost > 0.0 {
                    let scale = if is_curated_unweighted {
                        0.85
                    } else {
                        0.35 + 0.65 * entry.rel_weight
                    };
                    (eff_pack_boost * scale).clamp(0.0, cap)
                } else {
                    0.0
                };
                let rank_freq = (50_000.0 + entry.rel_weight * 100_000.0 + entry_boost * 10_000.0) as u64;

                match classify_entry(&entry.word) {
                    EntryKind::PureChinese => {
                        let paths = resolve_zh_syllable_paths(
                            &entry.word,
                            entry.pinyin.as_deref(),
                            lexicon,
                        );
                        if paths.is_empty() {
                            pack.skipped_count += 1;
                            continue;
                        }
                        pack.zh_count += 1;
                        if !pack.enabled {
                            continue;
                        }
                        for ch in entry.word.chars().filter(|c| !is_context_space(*c)) {
                            idx.protected_chars.insert(t2s::to_simplified_char(ch));
                        }
                        for syl_path in &paths {
                            idx.zh_trie.insert(syl_path, &entry.word, rank_freq);
                            if let Some(disp) = &entry.display_text {
                                idx.zh_display
                                    .entry((entry.word.clone(), syl_path.clone()))
                                    .or_insert_with(|| disp.clone());
                            }
                            if (2..=8).contains(&syl_path.len()) {
                                let jp: String = syl_path
                                    .iter()
                                    .filter_map(|&id| {
                                        id_to_syllable(id).and_then(syllable_initial_char)
                                    })
                                    .collect();
                                if jp.len() == syl_path.len() {
                                    if jp.len() > idx.max_zh_jianpin_len {
                                        idx.max_zh_jianpin_len = jp.len();
                                    }
                                    let list = idx.zh_jianpin.entry(jp).or_default();
                                    list.push(entry.word.clone());
                                }
                            }
                        }
                        let prev_pack = zh_pack_seen.insert(entry.word.clone(), pack_idx);
                        let multi_pack_bonus = if prev_pack.is_some() && prev_pack != Some(pack_idx) {
                            0.55
                        } else {
                            0.0
                        };
                        idx.zh_boost
                            .entry(entry.word.clone())
                            .and_modify(|v| {
                                *v = (v.max(entry_boost) + multi_pack_bonus).min(cap);
                            })
                            .or_insert(entry_boost);
                        if entry.pinyin.is_some() {
                            let id_lower = pack.id.to_ascii_lowercase();
                            let is_mispron_pack = id_lower.contains("cuoyin")
                                || id_lower.contains("mispron");
                            for syl_path in &paths {
                                idx.zh_reading_boost
                                    .entry((entry.word.clone(), syl_path.clone()))
                                    .and_modify(|v| {
                                        *v = (v.max(entry_boost) + multi_pack_bonus).min(cap);
                                    })
                                    .or_insert(entry_boost);
                                if !is_mispron_pack && entry.display_text.is_none() {
                                    idx.zh_approved_readings
                                        .insert((entry.word.clone(), syl_path.clone()));
                                }
                            }
                        } else {
                            idx.zh_unconstrained_boost
                                .entry(entry.word.clone())
                                .and_modify(|v| {
                                    *v = (v.max(entry_boost) + multi_pack_bonus).min(cap);
                                })
                                .or_insert(entry_boost);
                        }
                    }
                    EntryKind::PureEnglish => {
                        let key = normalize_ascii_key(&entry.word);
                        if !(2..=32).contains(&key.len()) {
                            pack.skipped_count += 1;
                            continue;
                        }
                        pack.en_count += 1;
                        if !pack.enabled {
                            continue;
                        }
                        if key.len() > idx.max_en_len {
                            idx.max_en_len = key.len();
                        }
                        upsert_surface_variant(
                            &mut idx.en_words,
                            key,
                            entry.word.clone(),
                            entry_boost,
                            6,
                        );
                    }
                    EntryKind::CodeCompound => {
                        let lower = entry.word.to_ascii_lowercase();
                        if !(2..=48).contains(&lower.len()) {
                            pack.skipped_count += 1;
                            continue;
                        }
                        pack.en_count += 1;
                        if !pack.enabled {
                            continue;
                        }
                        if lower.len() > idx.max_literal_len {
                            idx.max_literal_len = lower.len();
                        }
                        upsert_surface_variant(
                            &mut idx.literal_tokens,
                            lower.clone(),
                            entry.word.clone(),
                            entry_boost,
                            4,
                        );

                        // Also register modeless symbol-free form when alphabetic (`zime-core` -> `zimecore`)
                        let stripped: String =
                            lower.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
                        let has_digit = stripped.bytes().any(|b| b.is_ascii_digit());
                        let has_alpha = stripped.bytes().any(|b| b.is_ascii_alphabetic());
                        if has_alpha && !has_digit && (3..=32).contains(&stripped.len()) {
                            if stripped.len() > idx.max_en_len {
                                idx.max_en_len = stripped.len();
                            }
                            upsert_surface_variant(
                                &mut idx.en_words,
                                stripped,
                                entry.word.clone(),
                                entry_boost,
                                6,
                            );
                        } else if has_alpha && has_digit && (2..=24).contains(&stripped.len()) {
                            if let Some(mp) = compile_mixed_phrase(&entry.word, entry_boost, lexicon)
                            {
                                upsert_mixed_phrase(&mut idx, mp, entry_boost);
                            }
                        }
                    }
                    EntryKind::Mixed => {
                        let mp_opt = compile_pack_mixed_phrase(
                            &entry.word,
                            entry.pinyin.as_deref(),
                            entry_boost,
                            lexicon,
                        );
                        let Some(mp) = mp_opt else {
                            pack.skipped_count += 1;
                            continue;
                        };
                        pack.mixed_count += 1;
                        if !pack.enabled {
                            continue;
                        }
                        upsert_mixed_phrase(&mut idx, mp, entry_boost);
                    }
                    EntryKind::Unsupported => {
                        pack.skipped_count += 1;
                    }
                }
            }
        }

        // Finalize zh_trie sorting so higher-priority entries come first inside each syllable node.
        idx.zh_trie.finalize(16, 24);
        // Sort Jianpin candidate lists by descending boost and deduplicate cleanly.
        for list in idx.zh_jianpin.values_mut() {
            list.sort_by(|a, b| {
                let ba = idx.zh_boost.get(a).copied().unwrap_or(0.0);
                let bb = idx.zh_boost.get(b).copied().unwrap_or(0.0);
                bb.total_cmp(&ba).then_with(|| a.cmp(b))
            });
            list.dedup();
            list.truncate(32);
        }
        // Sort mixed phrases by descending boost for deterministic priority.
        idx.mixed_phrases
            .sort_by(|a, b| b.boost.total_cmp(&a.boost));
        // Build O(1) first-atom dispatch index so long sentences never linearly scan thousands of mixed phrases.
        idx.mixed_by_ascii.clear();
        idx.mixed_cjk_indices.clear();
        for (mi, mp) in idx.mixed_phrases.iter().enumerate() {
            match mp.atoms.first() {
                Some(MixedAtom::AsciiAlpha(s)) => {
                    if let Some(&b) = s.as_bytes().first() {
                        idx.mixed_by_ascii.entry(b).or_default().push(mi);
                    }
                }
                Some(MixedAtom::Digit(d)) => {
                    idx.mixed_by_ascii.entry(*d as u8).or_default().push(mi);
                }
                Some(MixedAtom::ZhChar(..)) | Some(MixedAtom::OptSymbol(..)) => {
                    idx.mixed_cjk_indices.push(mi);
                }
                None => {}
            }
        }

        self.index = idx;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    PureChinese,
    PureEnglish,
    CodeCompound,
    Mixed,
    Unsupported,
}

fn classify_entry(word: &str) -> EntryKind {
    let trimmed = word.trim();
    if trimmed.is_empty() {
        return EntryKind::Unsupported;
    }
    let mut has_cjk = false;
    let mut has_ascii_alpha = false;
    let mut has_digit = false;
    let mut has_connector = false;
    let mut has_space = false;
    let mut has_other = false;

    for ch in trimmed.chars() {
        if is_context_space(ch) {
            has_space = true;
        } else if is_cjk_char(ch) {
            has_cjk = true;
        } else if ch.is_ascii_alphabetic() {
            has_ascii_alpha = true;
        } else if ch.is_ascii_digit() {
            has_digit = true;
        } else if is_code_connector(ch) {
            has_connector = true;
        } else {
            has_other = true;
        }
    }

    if has_other {
        return EntryKind::Unsupported;
    }
    if has_cjk && !has_ascii_alpha && !has_digit && !has_connector {
        return EntryKind::PureChinese;
    }
    if !has_cjk && has_ascii_alpha && !has_digit && !has_connector {
        return EntryKind::PureEnglish;
    }
    if !has_cjk
        && !has_space
        && has_ascii_alpha
        && (has_connector || has_digit)
        && trimmed.chars().all(is_code_compound_char)
    {
        return EntryKind::CodeCompound;
    }
    if has_cjk || (has_ascii_alpha && (has_digit || has_connector)) {
        return EntryKind::Mixed;
    }
    EntryKind::Unsupported
}

/// Parse dictionary pack content supporting all 4 formats:
/// - `<word>`
/// - `<word>\t<pinyin>`
/// - `<word>\t<weight>`
/// - `<word>\t<pinyin>\t<weight>` (or `<word>\t<weight>\t<pinyin>`)
///
/// Also automatically skips Rime `.dict.yaml` YAML headers (`---` ... `...`), comments `#`, and empty lines.
fn parse_pack_content(content: &str) -> Vec<RawPackEntry> {
    let clean = content.strip_prefix('\u{feff}').unwrap_or(content);
    let lines: Vec<&str> = clean.lines().collect();

    // Detect optional Rime `.dict.yaml` header ending with `...`
    let mut start_idx = 0usize;
    let first_non_empty = lines.iter().position(|l| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with('#')
    });
    if let Some(first_i) = first_non_empty {
        let first_line = lines[first_i].trim();
        let looks_like_yaml = first_line == "---"
            || first_line.starts_with("name:")
            || first_line.starts_with("version:")
            || first_line.starts_with("sort:");
        if looks_like_yaml {
            if let Some(end_rel) = lines[first_i..].iter().position(|l| l.trim() == "...") {
                start_idx = first_i + end_rel + 1;
            }
        }
    }

    let mut out = Vec::new();
    for line in &lines[start_idx..] {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed
            .split('\t')
            .map(|c| c.trim())
            .filter(|c| !c.is_empty())
            .collect();
        if cols.is_empty() {
            continue;
        }
        let word = cols[0].to_string();
        match cols.len() {
            1 => out.push(RawPackEntry {
                word,
                pinyin: None,
                raw_weight: None,
                display_text: None,
            }),
            2 => {
                if let Some(w) = parse_weight_token(cols[1]) {
                    out.push(RawPackEntry {
                        word,
                        pinyin: None,
                        raw_weight: Some(w),
                        display_text: None,
                    });
                } else {
                    out.push(RawPackEntry {
                        word,
                        pinyin: Some(cols[1].to_string()),
                        raw_weight: None,
                        display_text: None,
                    });
                }
            }
            3 => {
                if let Some(w) = parse_weight_token(cols[2]) {
                    out.push(RawPackEntry {
                        word,
                        pinyin: Some(cols[1].to_string()),
                        raw_weight: Some(w),
                        display_text: None,
                    });
                } else if let Some(w) = parse_weight_token(cols[1]) {
                    out.push(RawPackEntry {
                        word,
                        pinyin: Some(cols[2].to_string()),
                        raw_weight: Some(w),
                        display_text: None,
                    });
                } else {
                    // `<word>\t<pinyin>\t<display_text>` when col[2] is non-numeric
                    out.push(RawPackEntry {
                        word,
                        pinyin: Some(cols[1].to_string()),
                        raw_weight: None,
                        display_text: Some(cols[2].to_string()),
                    });
                }
            }
            _ => {
                // `<word>\t<pinyin>\t<weight>\t<display_text>` (or `<word>\t<weight>\t<pinyin>\t<display_text>`)
                let disp = Some(cols[3].to_string());
                if let Some(w) = parse_weight_token(cols[2]) {
                    out.push(RawPackEntry {
                        word,
                        pinyin: Some(cols[1].to_string()),
                        raw_weight: Some(w),
                        display_text: disp,
                    });
                } else if let Some(w) = parse_weight_token(cols[1]) {
                    out.push(RawPackEntry {
                        word,
                        pinyin: Some(cols[2].to_string()),
                        raw_weight: Some(w),
                        display_text: disp,
                    });
                } else {
                    out.push(RawPackEntry {
                        word,
                        pinyin: Some(cols[1].to_string()),
                        raw_weight: None,
                        display_text: Some(cols[2].to_string()),
                    });
                }
            }
        }
    }
    out
}

/// Parse a numeric weight token (supports integers, floats, scientific notation, and Rime `%` suffix).
fn parse_weight_token(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let num_str = trimmed.strip_suffix('%').unwrap_or(trimmed);
    let val = num_str.parse::<f64>().ok()?;
    if val.is_finite() {
        Some(val.max(0.0))
    } else {
        None
    }
}

/// Intra-pack log-normalization: compresses arbitrary raw weights into `rel_weight ∈ [0.0, 1.0]`.
/// Unweighted entries (or packs where all weights are identical) receive neutral `0.5`.
fn normalize_pack_weights(raw: Vec<RawPackEntry>) -> Vec<NormalizedPackEntry> {
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut weighted_count = 0usize;

    for e in &raw {
        if let Some(w) = e.raw_weight {
            let v = w.max(0.0).ln_1p();
            if v < v_min {
                v_min = v;
            }
            if v > v_max {
                v_max = v;
            }
            weighted_count += 1;
        }
    }

    let span = if weighted_count >= 2 && (v_max - v_min) > 1e-9 {
        Some(v_max - v_min)
    } else {
        None
    };

    raw.into_iter()
        .map(|e| {
            let rel_weight = match (e.raw_weight, span) {
                (Some(w), Some(sp)) => ((w.max(0.0).ln_1p() - v_min) / sp).clamp(0.0, 1.0),
                _ => 0.5,
            };
            NormalizedPackEntry {
                word: e.word,
                pinyin: e.pinyin,
                rel_weight,
                display_text: e.display_text,
            }
        })
        .collect()
}

/// Parse an explicit space/apostrophe/hyphen-separated pinyin string into syllable IDs.
fn parse_explicit_pinyin_ids(pinyin: &str) -> Option<Vec<u16>> {
    let mut ids = Vec::new();
    for raw_tok in pinyin.split(|c: char| c.is_whitespace() || c == '\'' || c == '-') {
        let cleaned: String = raw_tok
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if cleaned.is_empty() {
            continue;
        }
        let id = syllable_to_id(&cleaned)?;
        ids.push(id);
    }
    if ids.is_empty() {
        None
    } else {
        Some(ids)
    }
}

fn resolve_zh_syllable_paths(
    surface: &str,
    explicit_pinyin: Option<&str>,
    lexicon: &Lexicon,
) -> Vec<Vec<u16>> {
    let compact: String = surface
        .chars()
        .filter(|c| !is_context_space(*c))
        .collect();
    let char_len = compact.chars().count();
    if !(1..=12).contains(&char_len) {
        return Vec::new();
    }

    if let Some(py) = explicit_pinyin {
        if let Some(ids) = parse_explicit_pinyin_ids(py) {
            if ids.len() == char_len {
                return vec![ids];
            }
        }
    }

    let simp = t2s::to_simplified(&compact);
    if char_len == 1 {
        let ch = simp.chars().next().unwrap();
        let mut buf = [0u16; 3];
        let cnt = lexicon.char_syllables(ch, &mut buf);
        return (0..cnt).map(|i| vec![buf[i]]).collect();
    }

    lexicon.phrase_to_syllable_paths(&simp, 6)
}

/// Compile a mixed-script phrase (e.g. `"MCP协议"`, `"重仓BTC"`, `"Gemini 4 Neon"`),
/// applying explicit CJK pinyin syllables when supplied.
fn compile_pack_mixed_phrase(
    surface: &str,
    explicit_pinyin: Option<&str>,
    boost: f64,
    lexicon: &Lexicon,
) -> Option<MixedPhrase> {
    let mut mp = compile_mixed_phrase(surface, boost, lexicon)?;
    if let Some(py) = explicit_pinyin {
        if let Some(ids) = parse_explicit_pinyin_ids(py) {
            let cjk_atom_count = mp
                .atoms
                .iter()
                .filter(|a| matches!(a, MixedAtom::ZhChar(..)))
                .count();
            if ids.len() == cjk_atom_count && cjk_atom_count > 0 {
                let mut id_iter = ids.into_iter();
                for atom in &mut mp.atoms {
                    if let MixedAtom::ZhChar(arr, cnt) = atom {
                        if let Some(sid) = id_iter.next() {
                            *arr = [sid, 0, 0];
                            *cnt = 1;
                        }
                    }
                }
            }
        }
    }
    Some(mp)
}

fn upsert_mixed_phrase(idx: &mut DictPackIndex, phrase: MixedPhrase, boost: f64) {
    if let Some(existing) = idx
        .mixed_phrases
        .iter_mut()
        .find(|p| p.surface == phrase.surface)
    {
        if boost > existing.boost {
            existing.boost = boost;
        }
    } else {
        idx.mixed_phrases.push(phrase.clone());
    }
    idx.mixed_boost
        .entry(phrase.surface.clone())
        .and_modify(|v| *v = v.max(boost))
        .or_insert(boost);
    if phrase.has_cjk {
        idx.zh_boost
            .entry(phrase.surface)
            .and_modify(|v| *v = v.max(boost))
            .or_insert(boost);
    } else {
        let key = normalize_ascii_key(&phrase.surface);
        if key.len() > idx.max_en_len {
            idx.max_en_len = key.len();
        }
        upsert_surface_variant(&mut idx.en_words, key, phrase.surface, boost, 6);
    }
}

#[inline]
fn en_pack_len_scale(len: usize) -> f64 {
    match len {
        0..=2 => 0.15,
        3 => 0.70,
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_all_four_formats_and_yaml_header() {
        let sample = "\
---
name: demo_pack
version: \"1.0\"
sort: by_weight
...
# comment line
阿莫西林
重仓\tchong cang
心肌梗死\t50000
银行\tyin hang\t999999
Vibe Coding\t3.5
MCP协议\txie yi\t120
";
        let entries = parse_pack_content(sample);
        assert_eq!(entries.len(), 6);
        assert_eq!(entries[0].word, "阿莫西林");
        assert_eq!(entries[0].pinyin, None);
        assert_eq!(entries[0].raw_weight, None);

        assert_eq!(entries[1].word, "重仓");
        assert_eq!(entries[1].pinyin.as_deref(), Some("chong cang"));
        assert_eq!(entries[1].raw_weight, None);

        assert_eq!(entries[2].word, "心肌梗死");
        assert_eq!(entries[2].pinyin, None);
        assert_eq!(entries[2].raw_weight, Some(50000.0));

        assert_eq!(entries[3].word, "银行");
        assert_eq!(entries[3].pinyin.as_deref(), Some("yin hang"));
        assert_eq!(entries[3].raw_weight, Some(999999.0));

        assert_eq!(entries[4].word, "Vibe Coding");
        assert_eq!(entries[4].pinyin, None);
        assert_eq!(entries[4].raw_weight, Some(3.5));

        assert_eq!(entries[5].word, "MCP协议");
        assert_eq!(entries[5].pinyin.as_deref(), Some("xie yi"));
        assert_eq!(entries[5].raw_weight, Some(120.0));
    }

    #[test]
    fn test_intra_pack_log_normalization_caps_extreme_weights() {
        let raw = vec![
            RawPackEntry {
                word: "低频词".into(),
                pinyin: None,
                raw_weight: Some(10.0),
                display_text: None,
            },
            RawPackEntry {
                word: "中频词".into(),
                pinyin: None,
                raw_weight: Some(1000.0),
                display_text: None,
            },
            RawPackEntry {
                word: "核弹词".into(),
                pinyin: None,
                raw_weight: Some(999_999_999.0),
                display_text: None,
            },
            RawPackEntry {
                word: "无权词".into(),
                pinyin: None,
                raw_weight: None,
                display_text: None,
            },
        ];
        let norm = normalize_pack_weights(raw);
        assert!((norm[0].rel_weight - 0.0).abs() < 1e-6);
        assert!(norm[1].rel_weight > 0.15 && norm[1].rel_weight < 0.5);
        assert!((norm[2].rel_weight - 1.0).abs() < 1e-6);
        assert!((norm[3].rel_weight - 0.5).abs() < 1e-6);
    }
}
