use crate::config::ChannelKind;
use crate::decoder::{Candidate, SegmentDetail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

fn default_true_emoji() -> bool {
    true
}

fn default_max_emoji_per_word() -> usize {
    1
}

/// Configuration for post-ranking Emoji candidate augmentation (Rime-ice / OpenCC style).
///
/// Rather than competing inside the N-gram Lattice (where Emoji have no corpus LM probability and
/// risk hijacking normal Chinese words), matched Emoji are injected immediately after their
/// corresponding Chinese word/character candidate (e.g. `蛋` at #2 -> `🥚` at #3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmojiConfig {
    #[serde(default = "default_true_emoji")]
    pub enabled: bool,
    /// Paths to Rime/OpenCC-compatible TSV emoji mapping files (`<word>\t<emoji1> <emoji2>...`).
    #[serde(default)]
    pub dict_paths: Vec<String>,
    /// Maximum number of Emoji candidates injected immediately after each matched word/char candidate.
    #[serde(default = "default_max_emoji_per_word")]
    pub max_per_word: usize,
}

impl Default for EmojiConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            dict_paths: Vec::new(),
            max_per_word: default_max_emoji_per_word(),
        }
    }
}

/// Lightweight O(1) word/char -> Emoji mapping table compatible with Rime-ice / OpenCC `emoji_word.txt`.
#[derive(Debug, Clone, Default)]
pub struct EmojiMapper {
    map: HashMap<String, Vec<String>>,
}

impl EmojiMapper {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }

    /// Parse Rime-ice / OpenCC format lines:
    /// - `<word>\t<emoji1> <emoji2>...`
    /// - `<word>\t<word> <emoji1> <emoji2>...` (OpenCC style where the first token echoes `<word>` — auto-skipped)
    /// Skips comments (`#`), blank lines, and optional YAML headers (`---` ... `...`).
    pub fn load_from_str(&mut self, content: &str) -> usize {
        let clean = content.strip_prefix('\u{feff}').unwrap_or(content);
        let lines: Vec<&str> = clean.lines().collect();
        let mut start_idx = 0usize;
        if let Some(first_i) = lines.iter().position(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#')
        }) {
            let fl = lines[first_i].trim();
            if fl == "---" || fl.starts_with("name:") || fl.starts_with("version:") {
                if let Some(end_rel) = lines[first_i..].iter().position(|l| l.trim() == "...") {
                    start_idx = first_i + end_rel + 1;
                }
            }
        }

        let mut added = 0usize;
        for line in &lines[start_idx..] {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((raw_key, raw_vals)) = trimmed.split_once('\t') else {
                continue;
            };
            let key = raw_key.trim();
            if key.is_empty() {
                continue;
            }
            let entry = self.map.entry(key.to_string()).or_default();
            for tok in raw_vals.split_whitespace() {
                let tok = tok.trim();
                if tok.is_empty() || tok == key {
                    continue;
                }
                if !entry.iter().any(|e| e == tok) {
                    entry.push(tok.to_string());
                    added += 1;
                }
            }
            if entry.is_empty() {
                self.map.remove(key);
            }
        }
        added
    }

    pub fn load_from_file(&mut self, path: &Path) -> Result<usize, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("无法读取 Emoji 映射表 {}: {}", path.display(), e))?;
        Ok(self.load_from_str(&content))
    }

    #[inline]
    pub fn get(&self, word: &str) -> Option<&[String]> {
        self.map.get(word).map(|v| v.as_slice())
    }

    /// Inject matching Emoji candidates immediately after each matched Chinese word/char candidate
    /// (e.g. if `蛋` is at position #2, `🥚` is placed at position #3).
    ///
    /// Committing an Emoji candidate uses `ChannelKind::Symbol` so it never pollutes Chinese
    /// 3-gram word history.
    pub fn augment_candidates(
        &self,
        candidates: Vec<Candidate>,
        max_per_word: usize,
        max_total: usize,
    ) -> Vec<Candidate> {
        if self.map.is_empty() || max_per_word == 0 || candidates.is_empty() {
            return candidates;
        }
        let mut out: Vec<Candidate> = Vec::with_capacity((candidates.len() + 8).min(max_total.max(candidates.len())));
        let mut seen_emoji: HashSet<(String, usize)> = HashSet::new();

        for cand in candidates {
            let lookup_key = cand.text.clone();
            let consumed = cand.consumed_len;
            let kind = cand.kind;
            let base_score = cand.score;
            let raw_concat: String = cand.segments.iter().map(|s| s.raw.as_str()).collect();
            let is_zh_like = cand.segments.iter().any(|s| {
                matches!(
                    s.channel,
                    ChannelKind::Shuangpin | ChannelKind::Quanpin | ChannelKind::Jianpin
                )
            });

            out.push(cand);
            if out.len() >= max_total {
                break;
            }

            if is_zh_like {
                if let Some(emojis) = self.map.get(&lookup_key) {
                    let mut injected = 0usize;
                    for em in emojis {
                        if injected >= max_per_word || out.len() >= max_total {
                            break;
                        }
                        if !seen_emoji.insert((em.clone(), consumed)) {
                            continue;
                        }
                        let seg = SegmentDetail {
                            raw: raw_concat.clone(),
                            raw_parts: Vec::new(),
                            text: em.clone(),
                            display_text: None,
                            channel: ChannelKind::Symbol,
                            syl_ids: Vec::new(),
                            lm_score: 0.0,
                            char_lm_score: 0.0,
                            user_score: 0.0,
                            ctx_score: 0.0,
                            pack_score: 0.0,
                            typo_score: 0.0,
                            is_typo: false,
                            lex_score: 0.0,
                            channel_score: 0.0,
                            switch_score: 0.0,
                        };
                        out.push(Candidate {
                            text: em.clone(),
                            display_text: None,
                            score: base_score - 0.01 * ((injected + 1) as f64),
                            eos_lm_score: 0.0,
                            consumed_len: consumed,
                            kind,
                            segments: vec![seg],
                        });
                        injected += 1;
                    }
                }
            }
        }
        out
    }
}
