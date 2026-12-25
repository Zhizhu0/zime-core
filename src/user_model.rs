use crate::context::{MixedAtom, MixedPhrase};
use crate::lexicon::{
    sort_cap_normalize, upsert_word, ArenaTrieNode, Lexicon, SyllableTrie, TrieView, WordEntry,
    WordRef,
};
use crate::pinyin::{normalize_syllable, syllable_initial_char, syllable_to_id};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecayedCount {
    /// Decayed effective frequency at `last_ts`
    pub weight: f64,
    /// Lifetime raw commit count
    pub commits: u64,
    /// Last updated Unix timestamp (seconds)
    pub last_ts: u64,
}

impl DecayedCount {
    pub fn new(weight: f64, ts: u64) -> Self {
        Self {
            weight,
            commits: 1,
            last_ts: ts,
        }
    }

    /// Exponential time decay: w(t) = w0 * 2^(-(t - t0) / half_life_secs)
    #[inline]
    pub fn value_at(&self, now_ts: u64, half_life_secs: f64) -> f64 {
        if self.weight <= 0.0 {
            return 0.0;
        }
        if half_life_secs <= 0.0 || now_ts <= self.last_ts {
            return self.weight;
        }
        let elapsed = (now_ts - self.last_ts) as f64;
        self.weight * 2.0_f64.powf(-elapsed / half_life_secs)
    }

    pub fn reinforce(&mut self, delta: f64, now_ts: u64, half_life_secs: f64) {
        let current = self.value_at(now_ts, half_life_secs);
        self.weight = current + delta;
        self.commits = self.commits.saturating_add(1);
        self.last_ts = now_ts.max(self.last_ts);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserZhWord {
    pub word: String,
    pub pinyin: String,
    pub count: DecayedCount,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserEnWord {
    pub word: String,
    pub count: DecayedCount,
}

/// Single keystroke-matching atom inside a user-composed mixed/symbol/emoji phrase
/// (e.g. `big🥚` = `[Literal("big"), Pinyin(dan)]`, `斗⬆️` = `[Pinyin(dou), Pinyin(shang)]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "k", content = "v", rename_all = "snake_case")]
pub enum UserPhraseAtom {
    /// Lowercase ASCII literal keys (e.g. `"big"`, `";"`, `"+"`)
    Literal(String),
    /// Single ASCII digit ('0'..='9')
    Digit(char),
    /// Pinyin syllable ID (matches both active Shuangpin and Quanpin)
    Pinyin(u16),
}

/// User-learned custom phrase containing symbols/emojis or mixed scripts (e.g. `big🥚`, `斗⬆️`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserCustomPhrase {
    pub surface: String,
    pub atoms: Vec<UserPhraseAtom>,
    pub count: DecayedCount,
}

/// Persistent User Dictionary + Personalized Exponential Time-Decaying 1/2/3-gram Language Model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserProfile {
    pub half_life_hours: f64,
    pub zh_words: Vec<UserZhWord>,
    pub en_words: Vec<UserEnWord>,
    /// Key: token
    pub unigrams: HashMap<String, DecayedCount>,
    /// Key: "prev1\tcurr"
    pub bigrams: HashMap<String, DecayedCount>,
    /// Key: "prev2\tprev1\tcurr"
    pub trigrams: HashMap<String, DecayedCount>,
    /// Key-conditioned selection memory: Key = "raw_code_lower\tword" (e.g. "yg\t应该").
    /// Prevents frequent full-Shuangpin commits (`yige` -> `一个`) from overshadowing
    /// explicit short-code/Jianpin preferences (`yg` -> `应该`).
    #[serde(default)]
    pub code_prefs: HashMap<String, DecayedCount>,
    /// User-composed mixed/symbol/emoji phrases (e.g. `big🥚`, `斗⬆️`, `牛🍺`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_phrases: Vec<UserCustomPhrase>,
}

impl Default for UserProfile {
    fn default() -> Self {
        Self {
            half_life_hours: 168.0, // 7-day default half-life
            zh_words: Vec::new(),
            en_words: Vec::new(),
            unigrams: HashMap::new(),
            bigrams: HashMap::new(),
            trigrams: HashMap::new(),
            code_prefs: HashMap::new(),
            custom_phrases: Vec::new(),
        }
    }
}

impl UserProfile {
    pub fn half_life_secs(&self) -> f64 {
        (self.half_life_hours.max(0.01)) * 3600.0
    }

    /// Custom user dictionary words (`zh_words`/`en_words`) decay 5x slower than transient n-grams
    /// so personal names & custom terms (e.g. `徐支`, `未审先知`) don't vanish after a day or two.
    #[inline]
    pub fn vocab_half_life_secs(&self) -> f64 {
        self.half_life_secs() * 5.0
    }

    /// Reinforce an existing custom `zh_words` entry when committed again so its timestamp and weight stay fresh.
    pub fn reinforce_existing_zh_word(&mut self, word: &str, delta: f64, now_ts: u64) -> bool {
        let vhl = self.vocab_half_life_secs();
        let mut hit = false;
        for zw in &mut self.zh_words {
            if zw.word == word {
                zw.count.reinforce(delta, now_ts, vhl);
                hit = true;
            }
        }
        hit
    }

    /// Reinforce an existing custom `en_words` entry when committed again.
    pub fn reinforce_existing_en_word(&mut self, word: &str, delta: f64, now_ts: u64) -> bool {
        let vhl = self.vocab_half_life_secs();
        let mut hit = false;
        for ew in &mut self.en_words {
            if ew.word.eq_ignore_ascii_case(word) {
                ew.count.reinforce(delta, now_ts, vhl);
                hit = true;
            }
        }
        hit
    }

    /// Compute the static time-decayed phrase bonus for an explicitly learned `zh_words` entry.
    /// Precomputed once per lattice edge outside the beam search inner loop.
    #[inline]
    pub fn zh_word_phrase_bonus(&self, word: &str, now_ts: u64) -> f64 {
        if self.zh_words.is_empty() || word.chars().count() <= 1 {
            return 0.0;
        }
        let vhl = self.vocab_half_life_secs();
        self.zh_words
            .iter()
            .find(|w| w.word == word)
            .map(|w| {
                let pw = w.count.value_at(now_ts, vhl);
                let floor = 0.55 * (1.0 + w.count.commits as f64).ln();
                let eff = pw.max(floor);
                if eff > 0.0 {
                    2.6 * (1.0 + eff).ln()
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| format!("解析用户画像 JSON 失败: {}", e))
    }

    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("序列化用户画像失败: {}", e))
    }

    pub fn add_or_boost_zh_word(&mut self, word: &str, pinyin: &str, delta: f64, now_ts: u64) {
        let vhl = self.vocab_half_life_secs();
        let norm_py = pinyin
            .split_whitespace()
            .map(|s| s.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join(" ");
        if let Some(existing) = self
            .zh_words
            .iter_mut()
            .find(|w| w.word == word && w.pinyin == norm_py)
        {
            existing.count.reinforce(delta, now_ts, vhl);
        } else {
            self.zh_words.push(UserZhWord {
                word: word.to_string(),
                pinyin: norm_py,
                count: DecayedCount::new(delta, now_ts),
            });
        }
        self.reinforce_unigram(word, delta, now_ts);
    }

    pub fn add_or_boost_custom_phrase(
        &mut self,
        surface: &str,
        atoms: Vec<UserPhraseAtom>,
        delta: f64,
        now_ts: u64,
    ) {
        if surface.is_empty() || atoms.len() < 2 || atoms.len() > 20 {
            return;
        }
        let vhl = self.vocab_half_life_secs();
        if let Some(existing) = self
            .custom_phrases
            .iter_mut()
            .find(|p| p.surface == surface && p.atoms == atoms)
        {
            existing.count.reinforce(delta, now_ts, vhl);
        } else {
            if self.custom_phrases.len() >= 512 {
                if let Some((min_idx, _)) = self
                    .custom_phrases
                    .iter()
                    .enumerate()
                    .min_by(|a, b| {
                        a.1.count
                            .value_at(now_ts, vhl)
                            .total_cmp(&b.1.count.value_at(now_ts, vhl))
                    })
                {
                    self.custom_phrases.remove(min_idx);
                }
            }
            self.custom_phrases.push(UserCustomPhrase {
                surface: surface.to_string(),
                atoms,
                count: DecayedCount::new(delta, now_ts),
            });
        }
        self.reinforce_unigram(surface, delta, now_ts);
    }

    pub fn reinforce_existing_custom_phrase(
        &mut self,
        surface: &str,
        delta: f64,
        now_ts: u64,
    ) -> bool {
        let vhl = self.vocab_half_life_secs();
        let mut matched = false;
        for p in &mut self.custom_phrases {
            if p.surface == surface {
                p.count.reinforce(delta, now_ts, vhl);
                matched = true;
            }
        }
        matched
    }

    #[inline]
    pub fn custom_phrase_bonus(&self, surface: &str, now_ts: u64) -> f64 {
        if self.custom_phrases.is_empty() {
            return 0.0;
        }
        let vhl = self.vocab_half_life_secs();
        self.custom_phrases
            .iter()
            .filter(|p| p.surface == surface)
            .map(|p| {
                let pw = p.count.value_at(now_ts, vhl);
                let floor = 0.55 * (1.0 + p.count.commits as f64).ln();
                let eff = pw.max(floor);
                if eff > 0.0 {
                    2.6 * (1.0 + eff).ln()
                } else {
                    0.0
                }
            })
            .fold(0.0_f64, f64::max)
    }

    pub fn add_or_boost_en_word(&mut self, word: &str, delta: f64, now_ts: u64) {
        let vhl = self.vocab_half_life_secs();
        let lower = word.to_ascii_lowercase();
        if let Some(existing) = self
            .en_words
            .iter_mut()
            .find(|w| w.word.eq_ignore_ascii_case(&lower))
        {
            existing.count.reinforce(delta, now_ts, vhl);
        } else {
            self.en_words.push(UserEnWord {
                word: word.to_string(),
                count: DecayedCount::new(delta, now_ts),
            });
        }
        self.reinforce_unigram(&lower, delta, now_ts);
    }

    pub fn reinforce_unigram(&mut self, tok: &str, delta: f64, now_ts: u64) {
        let hl = self.half_life_secs();
        self.unigrams
            .entry(tok.to_string())
            .and_modify(|c| c.reinforce(delta, now_ts, hl))
            .or_insert_with(|| DecayedCount::new(delta, now_ts));
    }

    /// Apply negative feedback when the user explicitly rejects `rejected_word` (which ranked #1
    /// for `raw_code`) and selects a different candidate instead. Prevents an accidental commit of
    /// an OOV/auto-learned Chinese phrase (e.g. `收写`, `22题交`) or English token (e.g. `asb`) from
    /// permanently hijacking common words.
    /// Returns `true` if `zh_words` or `en_words` was structurally modified and the lexicon overlay should rebuild.
    pub fn demote_rejected_top1(
        &mut self,
        raw_code: &str,
        rejected_word: &str,
        now_ts: u64,
    ) -> bool {
        if rejected_word.is_empty() {
            return false;
        }
        let vhl = self.vocab_half_life_secs();
        let hl = self.half_life_secs();
        let mut vocab_changed = false;
        let mut was_zh_word = false;
        let mut was_en_word = false;
        let rejected_lower = rejected_word.to_ascii_lowercase();

        self.zh_words.retain_mut(|w| {
            if w.word == rejected_word {
                was_zh_word = true;
                let cur = w.count.value_at(now_ts, vhl);
                w.count.weight = cur * 0.4;
                w.count.commits = w.count.commits.saturating_sub(1);
                w.count.last_ts = now_ts;
                if w.count.weight < 0.75 && w.count.commits == 0 {
                    vocab_changed = true;
                    return false;
                }
                vocab_changed = true;
            }
            true
        });

        if rejected_word.is_ascii() {
            self.en_words.retain_mut(|w| {
                if w.word.eq_ignore_ascii_case(&rejected_lower) {
                    was_en_word = true;
                    let cur = w.count.value_at(now_ts, vhl);
                    w.count.weight = cur * 0.4;
                    w.count.commits = w.count.commits.saturating_sub(1);
                    w.count.last_ts = now_ts;
                    if w.count.weight < 0.75 && w.count.commits == 0 {
                        vocab_changed = true;
                        return false;
                    }
                    vocab_changed = true;
                }
                true
            });
        }

        let decay_unigram = |map: &mut HashMap<String, DecayedCount>, key: &str, force_if_zero: bool| {
            let mut remove = false;
            if let Some(u) = map.get_mut(key) {
                if !force_if_zero || u.commits == 0 {
                    let cur = u.value_at(now_ts, hl);
                    u.weight = cur * 0.5;
                    u.commits = u.commits.saturating_sub(1);
                    u.last_ts = now_ts;
                    if u.weight < 0.5 && u.commits == 0 {
                        remove = true;
                    }
                }
            }
            if remove {
                map.remove(key);
            }
        };
        decay_unigram(&mut self.unigrams, rejected_word, !was_zh_word);
        if was_en_word || rejected_lower != rejected_word || !was_zh_word {
            decay_unigram(&mut self.unigrams, &rejected_lower, !was_en_word);
        }

        if raw_code.len() >= 2 {
            let norm_code = raw_code.trim().to_ascii_lowercase();
            let decay_cp = |map: &mut HashMap<String, DecayedCount>, word: &str| {
                let key = format!("{}\t{}", norm_code, word);
                let mut remove_key = false;
                if let Some(c) = map.get_mut(&key) {
                    let cur = c.value_at(now_ts, hl);
                    c.weight = cur * 0.4;
                    c.commits = c.commits.saturating_sub(1);
                    c.last_ts = now_ts;
                    if c.weight < 0.3 && c.commits == 0 {
                        remove_key = true;
                    }
                }
                if remove_key {
                    map.remove(&key);
                }
            };
            decay_cp(&mut self.code_prefs, rejected_word);
            if rejected_lower != rejected_word {
                decay_cp(&mut self.code_prefs, &rejected_lower);
            }
        }

        vocab_changed
    }

    /// Record a committed token sequence into the personalized time-decaying 1/2/3-gram LM.
    pub fn record_commit_tokens(&mut self, tokens: &[String], now_ts: u64) {
        self.record_commit_tokens_with_history("<s>", "<s>", tokens, now_ts);
    }

    /// Record a committed token sequence bridged with preceding context `(prev2, prev1)`
    /// (including words AND punctuation/symbols!) so typing one word at a time naturally forms
    /// real personalized 2-grams and 3-grams without storing useless `<s>` BOS n-grams.
    pub fn record_commit_tokens_with_history(
        &mut self,
        prev2: &str,
        prev1: &str,
        tokens: &[String],
        now_ts: u64,
    ) {
        if tokens.is_empty() {
            return;
        }
        let hl = self.half_life_secs();
        let p2 = if prev2.is_empty() { "<s>" } else { prev2 };
        let p1 = if prev1.is_empty() { "<s>" } else { prev1 };

        let mut seq: Vec<&str> = Vec::with_capacity(tokens.len() + 2);
        seq.push(p2);
        seq.push(p1);
        for t in tokens {
            seq.push(t.as_str());
        }

        for i in 2..seq.len() {
            let w0 = seq[i - 2];
            let w1 = seq[i - 1];
            let w2 = seq[i];

            self.unigrams
                .entry(w2.to_string())
                .and_modify(|c| c.reinforce(1.0, now_ts, hl))
                .or_insert_with(|| DecayedCount::new(1.0, now_ts));

            // Only store real bigrams (skip sentence-start `<s>`)
            if w1 != "<s>" {
                let bi_key = format!("{}\t{}", w1, w2);
                self.bigrams
                    .entry(bi_key)
                    .and_modify(|c| c.reinforce(1.0, now_ts, hl))
                    .or_insert_with(|| DecayedCount::new(1.0, now_ts));
            }

            // Only store real trigrams (skip sentence-start `<s>`)
            if w0 != "<s>" && w1 != "<s>" {
                let tri_key = format!("{}\t{}\t{}", w0, w1, w2);
                self.trigrams
                    .entry(tri_key)
                    .and_modify(|c| c.reinforce(1.0, now_ts, hl))
                    .or_insert_with(|| DecayedCount::new(1.0, now_ts));
            }
        }
    }

    /// Compute personalized time-decayed boost for emitting `curr` after `(prev2, prev1)` at `now_ts`.
    #[allow(clippy::too_many_arguments)]
    pub fn score_boost(
        &self,
        prev2: &str,
        prev1: &str,
        curr: &str,
        now_ts: u64,
        uni_weight: f64,
        bi_weight: f64,
        tri_weight: f64,
        max_boost: f64,
    ) -> f64 {
        let phrase_bonus = self.zh_word_phrase_bonus(curr, now_ts);
        self.score_boost_with_phrase(
            prev2,
            prev1,
            curr,
            now_ts,
            uni_weight,
            bi_weight,
            tri_weight,
            max_boost,
            phrase_bonus,
            false,
        )
    }

    /// Fast beam-search scoring variant taking a precomputed `phrase_bonus` and `is_subspan` flag.
    /// When `is_subspan` is true for a non-custom base word, caps the unigram-only component so
    /// high-frequency sub-words (`密码`, `一次`, `的事`) cannot stack unigram boosts to hijack
    /// first-time typing of longer dictionary words (`密码框`, `一次性`, `选的是`), while
    /// keeping personalized bigrams/trigrams and custom `zh_words` at full strength!
    #[allow(clippy::too_many_arguments)]
    pub fn score_boost_with_phrase(
        &self,
        prev2: &str,
        prev1: &str,
        curr: &str,
        now_ts: u64,
        uni_weight: f64,
        bi_weight: f64,
        tri_weight: f64,
        max_boost: f64,
        phrase_bonus: f64,
        is_subspan: bool,
    ) -> f64 {
        if self.unigrams.is_empty()
            && self.bigrams.is_empty()
            && self.trigrams.is_empty()
            && phrase_bonus <= 0.0
        {
            return 0.0;
        }
        let hl = self.half_life_secs();

        let u = self
            .unigrams
            .get(curr)
            .map(|c| c.value_at(now_ts, hl))
            .unwrap_or(0.0);

        // Every bigram/trigram target is also recorded in `unigrams`; skip formatting & lookups when absent!
        if u <= 0.0 && phrase_bonus <= 0.0 {
            return 0.0;
        }

        let char_cnt = curr.chars().count();
        let is_single_char = char_cnt == 1;
        let (eff_uni_weight, eff_bi_weight, eff_tri_weight, eff_max_boost) = if is_single_char {
            if is_subspan {
                // Single-char sub-spans inside a multi-segment split (`有`+`一`+`中`) execute
                // once per character; keep their per-edge ceiling proportional to a single
                // character's share so 3 fragmented chars cannot out-stack a cohesive word.
                (
                    uni_weight * 0.20,
                    bi_weight * 0.30,
                    tri_weight * 0.35,
                    max_boost.min(1.5),
                )
            } else {
                (
                    uni_weight * 0.20,
                    bi_weight * 0.55,
                    tri_weight * 0.65,
                    max_boost.min(3.0),
                )
            }
        } else {
            (uni_weight * 1.15, bi_weight, tri_weight, max_boost)
        };

        let b = if u > 0.0 && prev1 != "<s>" && !self.bigrams.is_empty() {
            let bi_key = format!("{}\t{}", prev1, curr);
            self.bigrams
                .get(&bi_key)
                .map(|c| c.value_at(now_ts, hl))
                .unwrap_or(0.0)
        } else {
            0.0
        };

        let t = if b > 0.0 && prev1 != "<s>" && prev2 != "<s>" && !self.trigrams.is_empty() {
            let tri_key = format!("{}\t{}\t{}", prev2, prev1, curr);
            self.trigrams
                .get(&tri_key)
                .map(|c| c.value_at(now_ts, hl))
                .unwrap_or(0.0)
        } else {
            0.0
        };

        let mut uni_term = eff_uni_weight * (1.0 + u).ln();
        if is_subspan && phrase_bonus < 1.0 {
            // Single-char sub-spans (`不`, `的`, `加`, `早`) already carry massive base-LM unigram
            // priors; capping their unconditioned user unigram boost tightly (0.15) prevents
            // fragmented splits (`不+充`, `加+数据`, `早+一个`, `觉+的`) from hijacking cohesive
            // multi-character dictionary words, while preserving full personalized bigrams/trigrams
            // and full standalone single-character boosts.
            let sub_cap = if is_single_char { 0.15 } else { 1.10 };
            uni_term = uni_term.min(sub_cap);
        } else if is_single_char {
            // Prevent runaway Matthew effect where ubiquitous single chars (`吧`/`有`/`在`/`是`)
            // overpower grammatical counterparts (`把`/`又`/`再`/`时`) purely via raw unigram volume.
            uni_term = uni_term.min(0.95);
        }

        // Cap unconditioned 2-char sub-spans (no user bigram/trigram context) so an accidentally
        // learned 2-char OOV word (`是刷`) cannot stack full `max_boost` inside a longer phrase
        // and hijack cohesive dictionary words (`实时刷新`), while full-input matches and 3+ char
        // custom phrases retain full `max_boost`.
        let final_cap = if is_subspan && char_cnt == 2 && b <= 0.0 && t <= 0.0 {
            eff_max_boost.min(2.8)
        } else {
            eff_max_boost
        };

        let raw = uni_term
            + phrase_bonus
            + eff_bi_weight * (1.0 + b).ln()
            + eff_tri_weight * (1.0 + t).ln();
        raw.min(final_cap)
    }

    /// Record a keystroke-conditioned selection (`raw_code` -> `word`, e.g. `yg` -> `应该`),
    /// gently decaying competing words previously bound to the exact same `raw_code` so
    /// switching preference (e.g. `基米豆` -> `基米斗` on `jimidou`) converges quickly even
    /// under strong page-context competition.
    pub fn record_code_pref(&mut self, raw_code: &str, word: &str, delta: f64, now_ts: u64) {
        let code = raw_code.trim().to_ascii_lowercase();
        if code.len() < 2 || code.len() > 24 || word.is_empty() {
            return;
        }
        let hl = self.half_life_secs();
        let prefix = format!("{}\t", code);
        let key = format!("{}{}", prefix, word);
        for (existing_key, cnt) in &mut self.code_prefs {
            if existing_key.starts_with(&prefix) && existing_key != &key {
                let decayed = cnt.value_at(now_ts, hl) * 0.72;
                cnt.weight = decayed;
                cnt.last_ts = now_ts;
            }
        }
        self.code_prefs
            .entry(key)
            .and_modify(|c| {
                c.reinforce(delta, now_ts, hl);
                // Cap runaway weights so switching user preference converges in a few commits.
                if c.weight > 24.0 {
                    c.weight = 24.0;
                }
            })
            .or_insert_with(|| DecayedCount::new(delta.min(24.0), now_ts));
    }

    /// Time-decayed raw weight for `(raw_code, word)` (0.0 if absent).
    #[inline]
    pub fn code_pref_weight(&self, raw_code: &str, word: &str, now_ts: u64) -> f64 {
        if self.code_prefs.is_empty() || raw_code.len() < 2 || raw_code.len() > 24 {
            return 0.0;
        }
        let key = format!("{}\t{}", raw_code.to_ascii_lowercase(), word);
        self.code_prefs
            .get(&key)
            .map(|c| c.value_at(now_ts, self.half_life_secs()))
            .unwrap_or(0.0)
    }

    /// Highest decayed `code_pref` weight among all words bound to `raw_code`.
    pub fn max_code_pref_weight(&self, raw_code: &str, now_ts: u64) -> f64 {
        if self.code_prefs.is_empty() || raw_code.len() < 2 || raw_code.len() > 24 {
            return 0.0;
        }
        let hl = self.half_life_secs();
        let prefix = format!("{}\t", raw_code.to_ascii_lowercase());
        let mut best = 0.0_f64;
        for (k, c) in &self.code_prefs {
            if k.starts_with(&prefix) {
                let v = c.value_at(now_ts, hl);
                if v > best {
                    best = v;
                }
            }
        }
        best
    }

    /// Time-decayed boost for selecting `word` specifically when typing `raw_code`.
    #[inline]
    pub fn code_pref_boost(
        &self,
        raw_code: &str,
        word: &str,
        now_ts: u64,
        weight: f64,
        max_boost: f64,
    ) -> f64 {
        let v = self.code_pref_weight(raw_code, word, now_ts);
        if v <= 0.0 {
            return 0.0;
        }
        (weight * (1.0 + v).ln()).min(max_boost)
    }

    /// Prune entries whose decayed weight dropped below `min_weight` (plus zero-commit residues).
    pub fn prune_stale(&mut self, now_ts: u64, min_weight: f64) {
        let hl = self.half_life_secs();
        let vhl = self.vocab_half_life_secs();
        let dead_vocab_floor = min_weight.max(0.5);
        let dead_ng_floor = min_weight.max(0.25);
        self.unigrams
            .retain(|_, c| c.value_at(now_ts, hl) >= min_weight && (c.commits > 0 || c.value_at(now_ts, hl) >= dead_ng_floor));
        self.bigrams
            .retain(|_, c| c.value_at(now_ts, hl) >= min_weight && (c.commits > 0 || c.value_at(now_ts, hl) >= dead_ng_floor));
        self.trigrams
            .retain(|_, c| c.value_at(now_ts, hl) >= min_weight && (c.commits > 0 || c.value_at(now_ts, hl) >= dead_ng_floor));
        self.code_prefs
            .retain(|_, c| c.value_at(now_ts, hl) >= min_weight && (c.commits > 0 || c.value_at(now_ts, hl) >= dead_ng_floor));
        self.zh_words
            .retain(|w| w.count.commits > 0 || w.count.value_at(now_ts, vhl) >= dead_vocab_floor);
        self.en_words
            .retain(|w| w.count.commits > 0 || w.count.value_at(now_ts, vhl) >= dead_vocab_floor);
        self.custom_phrases
            .retain(|p| p.count.commits > 0 || p.count.value_at(now_ts, vhl) >= dead_vocab_floor);
    }

    /// Return frequent ASCII / alphanumeric / code-compound completions matching `prefix_lower`,
    /// supporting ZIME letter-mapped digits (`number_map`, e.g. `zimer` -> `zime4windows`) and
    /// connector-stripped prefixes (e.g. `zimec` -> `zime-core`).
    ///
    /// Aggregates from:
    /// 1. `en_words` (explicit + auto-learned custom English / code compounds)
    /// 2. `unigrams` (frequent ASCII identifiers such as `zimeForAndroid`)
    /// 3. `trigrams` (retroactive bridged ASCII compounds such as `zime\t4\twindows` -> `zime4windows`
    ///    and `zime\t-\tcore` -> `zime-core`)
    ///
    /// Returns `(surface, decayed_weight, commits)` sorted descending by weight.
    pub fn prefix_completions(
        &self,
        prefix_lower: &str,
        now_ts: u64,
        number_map: &HashMap<char, char>,
        limit: usize,
    ) -> Vec<(String, f64, u64)> {
        if limit == 0 || prefix_lower.len() < 3 || prefix_lower.len() > 20 {
            return Vec::new();
        }
        let pref_bytes = prefix_lower.as_bytes();
        if !pref_bytes[0].is_ascii_lowercase()
            || !pref_bytes.iter().all(|&b| {
                b.is_ascii_lowercase()
                    || b.is_ascii_digit()
                    || matches!(b, b'-' | b'_' | b'.' | b'/')
            })
        {
            return Vec::new();
        }
        let first_byte = pref_bytes[0];
        let pref_has_sep = pref_bytes
            .iter()
            .any(|&b| matches!(b, b'-' | b'_' | b'.' | b'/'));

        let mut best: HashMap<String, (String, f64, u64, bool)> = HashMap::new();

        let mut consider =
            |surface: &str, weight: f64, commits: u64, prefer_surface: bool| {
                if !is_valid_ascii_completion(surface) {
                    return;
                }
                let cand_lower = surface.to_ascii_lowercase();
                let has_digit_or_sep = cand_lower
                    .bytes()
                    .any(|b| b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.' | b'/'));
                if cand_lower.len() < prefix_lower.len()
                    || (cand_lower.len() == prefix_lower.len() && !has_digit_or_sep)
                {
                    return;
                }
                if !matches_completion_prefix(
                    &cand_lower,
                    prefix_lower,
                    pref_has_sep,
                    number_map,
                ) {
                    return;
                }
                best.entry(cand_lower)
                    .and_modify(|entry| {
                        let new_commits = entry.2.max(commits);
                        if weight > entry.1 || (prefer_surface && !entry.3) {
                            let chosen_surface = if prefer_surface
                                || (weight > entry.1 && !entry.3)
                            {
                                surface.to_string()
                            } else {
                                entry.0.clone()
                            };
                            *entry = (
                                chosen_surface,
                                entry.1.max(weight),
                                new_commits,
                                entry.3 || prefer_surface,
                            );
                        } else {
                            entry.2 = new_commits;
                        }
                    })
                    .or_insert_with(|| (surface.to_string(), weight, commits, prefer_surface));
            };

        // 1. Custom / auto-learned English & compound words (`en_words`)
        let vhl = self.vocab_half_life_secs();
        for ew in &self.en_words {
            if !ew.word.is_ascii() {
                continue;
            }
            if ew
                .word
                .as_bytes()
                .first()
                .map(|b| b.to_ascii_lowercase())
                != Some(first_byte)
            {
                continue;
            }
            let w = ew.count.value_at(now_ts, vhl);
            if ew.count.commits >= 2 || w >= 1.5 {
                consider(&ew.word, w, ew.count.commits, true);
            }
        }

        // 2. Frequent ASCII identifiers in `unigrams`
        let hl = self.half_life_secs();
        for (tok, cnt) in &self.unigrams {
            if !tok.is_ascii() {
                continue;
            }
            if tok
                .as_bytes()
                .first()
                .map(|b| b.to_ascii_lowercase())
                != Some(first_byte)
            {
                continue;
            }
            if cnt.commits < 2 {
                continue;
            }
            let w = cnt.value_at(now_ts, hl);
            if w >= 1.2 {
                consider(tok, w, cnt.commits, false);
            }
        }

        // 3. Retroactive bridged ASCII compounds in `trigrams` (`zime\t4\twindows`, `zime\t-\tcore`)
        for (key, cnt) in &self.trigrams {
            if !key.is_ascii() {
                continue;
            }
            if key
                .as_bytes()
                .first()
                .map(|b| b.to_ascii_lowercase())
                != Some(first_byte)
            {
                continue;
            }
            let w = cnt.value_at(now_ts, hl);
            if w < 0.8 {
                continue;
            }
            let mut parts = key.split('\t');
            let (Some(a), Some(b), Some(c), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if is_bridged_ascii_trigram(a, b, c) {
                let mut stitched = String::with_capacity(a.len() + b.len() + c.len());
                stitched.push_str(a);
                stitched.push_str(b);
                stitched.push_str(c);
                consider(&stitched, w, cnt.commits, false);
            }
        }

        let mut results: Vec<(String, f64, u64)> = best
            .into_values()
            .map(|(surf, w, commits, _)| (surf, w, commits))
            .collect();
        results.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.len().cmp(&b.0.len()))
                .then_with(|| a.0.cmp(&b.0))
        });
        results.truncate(limit);
        results
    }

    pub fn is_empty(&self) -> bool {
        self.zh_words.is_empty()
            && self.en_words.is_empty()
            && self.custom_phrases.is_empty()
            && self.unigrams.is_empty()
            && self.bigrams.is_empty()
            && self.trigrams.is_empty()
            && self.code_prefs.is_empty()
    }
}

/// Immutable compiled user-dictionary + personalized-LM snapshot passed read-only into `zime-core`.
///
/// Managed and updated exclusively by the runtime layer (e.g. `zime-runtime`); `zime-core` never
/// owns or mutates user dictionaries or profiles.
#[derive(Debug, Clone)]
pub struct UserLexiconView {
    pub profile: UserProfile,
    pub syllable_trie: SyllableTrie,
    pub jianpin_map: HashMap<String, Vec<WordEntry>>,
    pub zh_word_freq: HashMap<String, u64>,
    pub en_words: HashMap<String, WordEntry>,
    pub en_typo_keys: Vec<String>,
    pub en_typo_buckets: HashMap<(u8, u8, u8), Vec<u32>>,
    pub max_jianpin_len: usize,
    pub max_en_len: usize,
    /// Compiled user custom mixed/symbol/emoji phrases (e.g. `big🥚`, `斗⬆️`).
    pub mixed_phrases: Vec<MixedPhrase>,
}

impl Default for UserLexiconView {
    fn default() -> Self {
        Self {
            profile: UserProfile::default(),
            syllable_trie: SyllableTrie {
                nodes: vec![ArenaTrieNode::default()],
                root_children: Vec::new(),
            },
            jianpin_map: HashMap::new(),
            zh_word_freq: HashMap::new(),
            en_words: HashMap::new(),
            en_typo_keys: Vec::new(),
            en_typo_buckets: HashMap::new(),
            max_jianpin_len: 0,
            max_en_len: 0,
            mixed_phrases: Vec::new(),
        }
    }
}

impl UserLexiconView {
    /// Compile an immutable `UserLexiconView` from a `UserProfile` and base `Lexicon`.
    pub fn build(profile: UserProfile, base_lexicon: &Lexicon) -> Self {
        let mut view = Self {
            profile,
            ..Self::default()
        };
        let zh_words: Vec<(String, String, u64)> = view
            .profile
            .zh_words
            .iter()
            .map(|zw| {
                (
                    zw.word.clone(),
                    zw.pinyin.clone(),
                    (50_000.0 + zw.count.weight * 20_000.0) as u64,
                )
            })
            .collect();
        for (word, pinyin, freq) in &zh_words {
            view.index_zh_word(word, pinyin, *freq);
        }

        // Index committed multi-char Chinese words into user Jianpin map so frequently typed
        // words (e.g. `神经` -> `sj`, `好好好` -> `hhh`) are never truncated out of base Jianpin.
        let uni_words: Vec<(String, u64)> = view
            .profile
            .unigrams
            .iter()
            .filter_map(|(word, cnt)| {
                let clen = word.chars().count();
                if (2..=6).contains(&clen)
                    && cnt.commits >= 1
                    && word.chars().all(crate::context::is_cjk_char)
                {
                    Some((word.clone(), (60_000.0 + cnt.weight * 10_000.0) as u64))
                } else {
                    None
                }
            })
            .collect();
        for (word, freq) in &uni_words {
            for path in base_lexicon.phrase_to_syllable_paths(word, 2) {
                view.index_jianpin_path(word, &path, *freq);
            }
        }
        for list in view.jianpin_map.values_mut() {
            sort_cap_normalize(list, 24);
        }

        // Compile user English words & typo buckets
        let mut en_max = base_lexicon.en_max_freq.max(1.0);
        for ew in &view.profile.en_words {
            let freq = (80_000.0 + ew.count.weight * 10_000.0) as u64;
            if (freq as f64) > en_max {
                en_max = freq as f64;
            }
            let lower = ew.word.to_ascii_lowercase();
            let len = lower.chars().count();
            if len > view.max_en_len {
                view.max_en_len = len;
            }
            let entry = view.en_words.entry(lower).or_insert_with(|| WordEntry {
                word: ew.word.clone(),
                freq,
                log_prob: 0.0,
                is_explicit: true,
            });
            if freq > entry.freq {
                entry.freq = freq;
                entry.word = ew.word.clone();
            }
        }
        for (lower, entry) in &mut view.en_words {
            entry.log_prob = ((entry.freq as f64) / en_max).ln();
            let bytes = lower.as_bytes();
            let len = bytes.len();
            if (3..=16).contains(&len) && bytes.iter().all(|b| b.is_ascii_lowercase()) {
                let idx = view.en_typo_keys.len() as u32;
                view.en_typo_keys.push(lower.clone());
                view.en_typo_buckets
                    .entry((len as u8, bytes[0], bytes[len - 1]))
                    .or_default()
                    .push(idx);
            }
        }

        // Compile user custom mixed/symbol/emoji phrases (`big🥚`, `斗⬆️`)
        for cp in &view.profile.custom_phrases {
            if cp.surface.is_empty() || cp.atoms.len() < 2 {
                continue;
            }
            let mut atoms = Vec::with_capacity(cp.atoms.len());
            let mut has_cjk = false;
            for a in &cp.atoms {
                match a {
                    UserPhraseAtom::Literal(s) => {
                        if !s.is_empty() {
                            atoms.push(MixedAtom::AsciiAlpha(s.to_ascii_lowercase()));
                        }
                    }
                    UserPhraseAtom::Digit(d) => atoms.push(MixedAtom::Digit(*d)),
                    UserPhraseAtom::Pinyin(sid) => {
                        has_cjk = true;
                        atoms.push(MixedAtom::ZhChar([*sid, 0, 0], 1));
                    }
                }
            }
            if atoms.len() >= 2 {
                let lm_text: String = cp
                    .surface
                    .chars()
                    .filter(|&c| crate::context::is_cjk_char(c))
                    .map(crate::t2s::to_simplified_char)
                    .collect();
                view.mixed_phrases.push(MixedPhrase {
                    surface: cp.surface.clone(),
                    has_cjk,
                    lm_text,
                    atoms,
                    boost: 0.0,
                });
            }
        }

        view
    }

    fn index_zh_word(&mut self, word: &str, pinyin: &str, freq: u64) {
        let mut syl_ids = Vec::new();
        let mut jp_buf = String::new();
        for raw_syl in pinyin.split_whitespace() {
            let norm = normalize_syllable(raw_syl);
            if let Some(id) = syllable_to_id(&norm) {
                syl_ids.push(id);
                if let Some(init_ch) = syllable_initial_char(&norm) {
                    jp_buf.push(init_ch);
                }
            } else {
                return;
            }
        }
        if syl_ids.is_empty() {
            return;
        }
        let entry_freq = self.zh_word_freq.entry(word.to_string()).or_insert(0);
        if freq > *entry_freq {
            *entry_freq = freq;
        }
        self.syllable_trie.insert(&syl_ids, word, freq);
        let mut cur = 0u32;
        let mut ok = true;
        for &sid in &syl_ids {
            if let Some(next) = self.syllable_trie.child_of(cur, sid) {
                cur = next;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            sort_cap_normalize(&mut self.syllable_trie.nodes[cur as usize].words, 24);
        }
        if (2..=8).contains(&syl_ids.len()) && jp_buf.len() == syl_ids.len() {
            if jp_buf.len() > self.max_jianpin_len {
                self.max_jianpin_len = jp_buf.len();
            }
            let list = self.jianpin_map.entry(jp_buf).or_default();
            upsert_word(list, word, freq);
        }
    }

    fn index_jianpin_path(&mut self, word: &str, syl_ids: &[u16], freq: u64) {
        if !(2..=8).contains(&syl_ids.len()) {
            return;
        }
        if let Some(jp) = Lexicon::syllable_path_jianpin(syl_ids) {
            if jp.len() == syl_ids.len() {
                if jp.len() > self.max_jianpin_len {
                    self.max_jianpin_len = jp.len();
                }
                let list = self.jianpin_map.entry(jp).or_default();
                upsert_word(list, word, freq);
            }
        }
    }

    #[inline]
    pub fn overlay_trie(&self) -> Option<TrieView<'_>> {
        if !self.syllable_trie.is_empty() {
            Some(TrieView::Memory(&self.syllable_trie))
        } else {
            None
        }
    }

    #[inline]
    pub fn contains_zh_word(&self, word: &str) -> bool {
        !self.zh_word_freq.is_empty() && self.zh_word_freq.contains_key(word)
    }

    #[inline]
    pub fn zh_word_freq(&self, word: &str) -> Option<u64> {
        self.zh_word_freq.get(word).copied()
    }

    #[inline]
    pub fn has_jianpin(&self, key: &str) -> bool {
        !self.jianpin_map.is_empty() && self.jianpin_map.contains_key(key)
    }

    #[inline]
    pub fn for_each_jianpin<F: FnMut(WordRef<'_>)>(&self, key: &str, max_cap: usize, mut f: F) {
        if !self.jianpin_map.is_empty() {
            if let Some(entries) = self.jianpin_map.get(key) {
                for entry in entries.iter().take(max_cap.max(16)) {
                    f(WordRef {
                        word: entry.word.as_str(),
                        freq: entry.freq,
                        log_prob: entry.log_prob,
                        is_explicit: entry.is_explicit,
                    });
                }
            }
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.profile.is_empty()
            && self.syllable_trie.is_empty()
            && self.jianpin_map.is_empty()
            && self.en_words.is_empty()
    }

    /// Return frequent user-learned Chinese phrase completions whose syllable path strictly
    /// extends `prefix_syls` by 1..=2 syllables (e.g. `[ha, ji]` -> `哈基米` `[ha, ji, mi]`).
    pub fn zh_prefix_completions(
        &self,
        prefix_syls: &[u16],
        now_ts: u64,
        limit: usize,
    ) -> Vec<(String, Vec<u16>, f64, u64)> {
        if limit == 0 || prefix_syls.len() < 2 || self.syllable_trie.is_empty() {
            return Vec::new();
        }
        let mut cur = 0u32;
        for &sid in prefix_syls {
            let Some(next) = self.syllable_trie.child_of(cur, sid) else {
                return Vec::new();
            };
            cur = next;
        }
        let vhl = self.profile.vocab_half_life_secs();
        let mut path = prefix_syls.to_vec();
        let mut hits: Vec<(String, Vec<u16>, f64, u64)> = Vec::new();

        fn collect_descendants(
            trie: &SyllableTrie,
            profile: &UserProfile,
            node_idx: u32,
            extra_depth: usize,
            vhl: f64,
            now_ts: u64,
            path: &mut Vec<u16>,
            hits: &mut Vec<(String, Vec<u16>, f64, u64)>,
        ) {
            if extra_depth >= 2 {
                return;
            }
            for &(sid, child_idx) in &trie.nodes[node_idx as usize].children {
                path.push(sid);
                for w in &trie.nodes[child_idx as usize].words {
                    if let Some(zw) = profile.zh_words.iter().find(|z| z.word == w.word) {
                        let weight = zw.count.value_at(now_ts, vhl);
                        if zw.count.commits >= 3 && weight >= 2.5 {
                            hits.push((w.word.clone(), path.clone(), weight, zw.count.commits));
                        }
                    }
                }
                collect_descendants(
                    trie,
                    profile,
                    child_idx,
                    extra_depth + 1,
                    vhl,
                    now_ts,
                    path,
                    hits,
                );
                path.pop();
            }
        }

        collect_descendants(
            &self.syllable_trie,
            &self.profile,
            cur,
            0,
            vhl,
            now_ts,
            &mut path,
            &mut hits,
        );
        if hits.is_empty() {
            return hits;
        }
        hits.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.len().cmp(&b.0.len()))
        });
        let mut deduped: Vec<(String, Vec<u16>, f64, u64)> =
            Vec::with_capacity(limit.min(hits.len()));
        for item in hits {
            if !deduped.iter().any(|d| d.0 == item.0) {
                deduped.push(item);
                if deduped.len() >= limit {
                    break;
                }
            }
        }
        deduped
    }
}

pub fn is_valid_ascii_completion(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 4 || bytes.len() > 36 {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic() || !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
        return false;
    }
    let mut letter_count = 0usize;
    let mut prev_sep = false;
    for &b in bytes {
        let is_sep = matches!(b, b'-' | b'_' | b'.' | b'/');
        if b.is_ascii_alphabetic() {
            letter_count += 1;
            prev_sep = false;
        } else if b.is_ascii_digit() {
            prev_sep = false;
        } else if is_sep {
            if prev_sep {
                return false;
            }
            prev_sep = true;
        } else {
            return false;
        }
    }
    letter_count >= 2
}

fn is_bridged_ascii_trigram(a: &str, b: &str, c: &str) -> bool {
    if a.len() < 2 || c.len() < 2 {
        return false;
    }
    let ab = a.as_bytes();
    if !ab[0].is_ascii_alphabetic() || !ab.iter().all(|ch| ch.is_ascii_alphanumeric()) {
        return false;
    }
    let b_ok = matches!(b, "-" | "_" | "." | "/")
        || (!b.is_empty() && b.len() <= 3 && b.bytes().all(|ch| ch.is_ascii_digit()));
    if !b_ok {
        return false;
    }
    let cb = c.as_bytes();
    cb[0].is_ascii_alphanumeric() && cb.iter().all(|ch| ch.is_ascii_alphanumeric())
}

fn prefix_matches_seq(cand: &[u8], pref: &[u8], number_map: &HashMap<char, char>) -> bool {
    if pref.len() > cand.len() {
        return false;
    }
    for (&cb, &pb) in cand.iter().zip(pref.iter()) {
        if cb == pb {
            continue;
        }
        if cb.is_ascii_digit()
            && number_map.get(&(pb as char)).copied() == Some(cb as char)
        {
            continue;
        }
        return false;
    }
    true
}

fn matches_completion_prefix(
    cand_lower: &str,
    prefix_lower: &str,
    pref_has_sep: bool,
    number_map: &HashMap<char, char>,
) -> bool {
    if prefix_matches_seq(cand_lower.as_bytes(), prefix_lower.as_bytes(), number_map) {
        return true;
    }
    if !pref_has_sep
        && cand_lower
            .bytes()
            .any(|b| matches!(b, b'-' | b'_' | b'.' | b'/'))
    {
        let stripped: String = cand_lower
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | '.' | '/'))
            .collect();
        if stripped.len() >= prefix_lower.len()
            && prefix_matches_seq(stripped.as_bytes(), prefix_lower.as_bytes(), number_map)
        {
            return true;
        }
    }
    false
}
