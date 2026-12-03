use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn current_unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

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

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("无法读取用户画像 {}: {}", path.display(), e))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("解析用户画像 {} 失败: {}", path.display(), e))
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("序列化用户画像失败: {}", e))?;
        fs::write(path, text)
            .map_err(|e| format!("保存用户画像 {} 失败: {}", path.display(), e))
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

        let is_single_char = curr.chars().count() == 1;
        let (eff_uni_weight, eff_bi_weight, eff_tri_weight, eff_max_boost) = if is_single_char {
            (
                uni_weight * 0.20,
                bi_weight * 0.55,
                tri_weight * 0.65,
                max_boost.min(3.0),
            )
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
        if is_subspan && phrase_bonus <= 0.0 {
            let sub_cap = if is_single_char { 0.80 } else { 1.25 };
            uni_term = uni_term.min(sub_cap);
        }

        let raw = uni_term
            + phrase_bonus
            + eff_bi_weight * (1.0 + b).ln()
            + eff_tri_weight * (1.0 + t).ln();
        raw.min(eff_max_boost)
    }

    /// Record a keystroke-conditioned selection (`raw_code` -> `word`, e.g. `yg` -> `应该`).
    pub fn record_code_pref(&mut self, raw_code: &str, word: &str, delta: f64, now_ts: u64) {
        let code = raw_code.trim().to_ascii_lowercase();
        if code.len() < 2 || code.len() > 24 || word.is_empty() {
            return;
        }
        let hl = self.half_life_secs();
        let key = format!("{}\t{}", code, word);
        self.code_prefs
            .entry(key)
            .and_modify(|c| c.reinforce(delta, now_ts, hl))
            .or_insert_with(|| DecayedCount::new(delta, now_ts));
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
        if self.code_prefs.is_empty() || raw_code.len() < 2 || raw_code.len() > 24 {
            return 0.0;
        }
        let key = format!("{}\t{}", raw_code.to_ascii_lowercase(), word);
        let Some(c) = self.code_prefs.get(&key) else {
            return 0.0;
        };
        let v = c.value_at(now_ts, self.half_life_secs());
        if v <= 0.0 {
            return 0.0;
        }
        (weight * (1.0 + v).ln()).min(max_boost)
    }

    /// Prune entries whose decayed weight dropped below `min_weight`
    pub fn prune_stale(&mut self, now_ts: u64, min_weight: f64) {
        let hl = self.half_life_secs();
        self.unigrams.retain(|_, c| c.value_at(now_ts, hl) >= min_weight);
        self.bigrams.retain(|_, c| c.value_at(now_ts, hl) >= min_weight);
        self.trigrams.retain(|_, c| c.value_at(now_ts, hl) >= min_weight);
        self.code_prefs
            .retain(|_, c| c.value_at(now_ts, hl) >= min_weight);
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
            && self.unigrams.is_empty()
            && self.bigrams.is_empty()
            && self.trigrams.is_empty()
            && self.code_prefs.is_empty()
    }
}

pub(crate) fn is_valid_ascii_completion(s: &str) -> bool {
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
