use crate::decoder::{Candidate, DecoderHistory, SegmentDetail};
use crate::engine::{ContextHint, DecodeResources, ZimeEngine};
use crate::input::InputToken;

/// Outcome of selecting a candidate during an incremental IME composition session.
#[derive(Debug, Clone)]
pub enum SelectOutcome {
    /// Selected a prefix candidate (single character or word). More input tokens remain,
    /// and the session has automatically re-decoded the remaining tail conditioned on the
    /// committed prefix as 3-gram left context.
    Partial {
        selected_text: String,
        committed_so_far: String,
        remaining_tokens: usize,
    },
    /// Selected candidate consumed the rest of the buffer.
    /// Caller (e.g. `zime-runtime`) is responsible for updating user dictionaries / profiles.
    Finished {
        final_text: String,
        segments: Vec<SegmentDetail>,
        from_partial_selection: bool,
    },
    /// Candidate index was out of range.
    InvalidIndex,
}

/// Stateful incremental IME composition session taking strictly read-only `&ZimeEngine`
/// and `&DecodeResources`.
#[derive(Debug, Clone)]
pub struct CompositionSession {
    tokens: Vec<InputToken>,
    cursor: usize,
    committed_segments: Vec<SegmentDetail>,
    undo_stack: Vec<(usize, usize)>,
    candidates: Vec<Candidate>,
    page: usize,
    page_size: usize,
    single_char_only: bool,
    context: ContextHint,
}

impl Default for CompositionSession {
    fn default() -> Self {
        Self::new(9)
    }
}

impl CompositionSession {
    pub fn new(page_size: usize) -> Self {
        Self {
            tokens: Vec::new(),
            cursor: 0,
            committed_segments: Vec::new(),
            undo_stack: Vec::new(),
            candidates: Vec::new(),
            page: 0,
            page_size: page_size.max(1),
            single_char_only: false,
            context: ContextHint::default(),
        }
    }

    pub fn set_page_size(&mut self, page_size: usize) {
        self.page_size = page_size.max(1);
        self.clamp_page();
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn set_context(&mut self, context: ContextHint) {
        self.context = context;
    }

    pub fn context(&self) -> &ContextHint {
        &self.context
    }

    pub fn is_active(&self) -> bool {
        self.cursor < self.tokens.len()
    }

    pub fn single_char_only(&self) -> bool {
        self.single_char_only
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn remaining_len(&self) -> usize {
        self.tokens.len().saturating_sub(self.cursor)
    }

    pub fn remaining_tokens(&self) -> &[InputToken] {
        if self.cursor >= self.tokens.len() {
            &[]
        } else {
            &self.tokens[self.cursor..]
        }
    }

    pub fn committed_text(&self) -> String {
        self.committed_segments
            .iter()
            .map(|s| s.text.as_str())
            .collect()
    }

    pub fn committed_segments(&self) -> &[SegmentDetail] {
        &self.committed_segments
    }

    fn tokens_to_raw(tokens: &[InputToken]) -> String {
        Self::tokens_to_display_keys(tokens, None)
    }

    fn tokens_to_display_keys(
        tokens: &[InputToken],
        layout: Option<&crate::input::KeyboardLayout>,
    ) -> String {
        tokens
            .iter()
            .map(|t| match t {
                InputToken::PhysicalKey { key, .. } => key.to_string(),
                InputToken::TouchPoint { x, y, .. } => {
                    if let Some(l) = layout {
                        if let Some((ch, _)) = l.nearest_keys(*x, *y, 10.0, 1).first() {
                            return ch.to_string();
                        }
                    }
                    format!("@({:.2},{:.2})", x, y)
                }
                InputToken::SoftKeys { candidates, .. } => candidates
                    .first()
                    .map(|(k, _)| {
                        if layout.is_some() {
                            k.to_string()
                        } else {
                            format!("~{}", k)
                        }
                    })
                    .unwrap_or_else(|| "?".to_string()),
            })
            .collect()
    }

    pub fn remaining_raw(&self) -> String {
        Self::tokens_to_raw(&self.tokens[self.cursor..])
    }

    /// Format the remaining uncommitted input string by automatically inserting `sep` (e.g. `'\''`)
    /// according to the syllable/segment boundaries of the first overall candidate (`all_candidates()[0]`).
    pub fn formatted_preedit(&self, sep: char, manual_sep: Option<char>) -> String {
        self.formatted_preedit_for_candidate(0, sep, manual_sep)
    }

    /// Format the remaining uncommitted input string by inserting `sep` (e.g. `'\''`)
    /// according to the syllable/segment boundaries of candidate `cand_idx` in `all_candidates()`
    /// (falls back to candidate `0` if `cand_idx` is out of range).
    pub fn formatted_preedit_for_candidate(
        &self,
        cand_idx: usize,
        sep: char,
        manual_sep: Option<char>,
    ) -> String {
        self.formatted_preedit_for_candidate_with_options(
            cand_idx, sep, manual_sep, None, None, false,
        )
    }

    /// Format the remaining uncommitted input string with optional layout key translation for
    /// `TouchPoint` tokens (never showing raw `@(x,y)` coordinates in UI), corrected pinyin/keys
    /// when typo or spatial correction fired, and optional Shuangpin full-pinyin expansion
    /// (`ni'hc` -> `ni'hao`).
    pub fn formatted_preedit_for_candidate_with_options(
        &self,
        cand_idx: usize,
        sep: char,
        manual_sep: Option<char>,
        layout: Option<&crate::input::KeyboardLayout>,
        sp_decoder: Option<&crate::pinyin::ShuangpinDecoder>,
        show_full_pinyin_for_shuangpin: bool,
    ) -> String {
        self.formatted_preedit_for_candidate_with_correction(
            cand_idx,
            sep,
            manual_sep,
            layout,
            sp_decoder,
            show_full_pinyin_for_shuangpin,
            true,
        )
    }

    /// Format the remaining uncommitted input string with full control over layout key translation,
    /// Shuangpin full-pinyin expansion (`ni'hc` -> `ni'hao`), and whether actual typo/spatial
    /// corrections rewrite the displayed preedit. Prefix completions (e.g. `w` -> `wo` in Quanpin)
    /// and non-typo fuzzy pinyin matches are NEVER rewritten as corrections.
    #[allow(clippy::too_many_arguments)]
    pub fn formatted_preedit_for_candidate_with_correction(
        &self,
        cand_idx: usize,
        sep: char,
        manual_sep: Option<char>,
        layout: Option<&crate::input::KeyboardLayout>,
        sp_decoder: Option<&crate::pinyin::ShuangpinDecoder>,
        show_full_pinyin_for_shuangpin: bool,
        show_corrected_preedit: bool,
    ) -> String {
        let remaining = &self.tokens[self.cursor..];
        if remaining.is_empty() {
            return String::new();
        }
        let Some(target) = self
            .candidates
            .get(cand_idx)
            .or_else(|| self.candidates.first())
        else {
            return Self::tokens_to_display_keys(remaining, layout);
        };
        if target.segments.is_empty() {
            return Self::tokens_to_display_keys(remaining, layout);
        }

        let is_punct_str = |s: &str| {
            !s.is_empty() && s.chars().all(|c| !c.is_ascii_alphanumeric())
        };
        let is_ascii_prefix_completion = |raw_part: &str, syl: &str| -> bool {
            !raw_part.is_empty()
                && raw_part.len() < syl.len()
                && raw_part.bytes().all(|b| b.is_ascii_lowercase())
                && syl.starts_with(raw_part)
        };

        let sanitize_part = |part: &str| -> String {
            let Some(l) = layout else {
                return part.to_string();
            };
            if !part.contains("@(") {
                return part.to_string();
            }
            let chars: Vec<char> = part.chars().collect();
            let n = chars.len();
            let mut res = String::with_capacity(part.len());
            let mut idx = 0;
            while idx < n {
                if chars[idx] == '@' && idx + 1 < n && chars[idx + 1] == '(' {
                    if let Some(rel_close) = chars[(idx + 2)..n].iter().position(|&c| c == ')') {
                        let close = idx + 2 + rel_close;
                        let inner: String = chars[(idx + 2)..close].iter().collect();
                        let nums: Vec<f64> = inner
                            .split(',')
                            .filter_map(|s| s.trim().parse::<f64>().ok())
                            .collect();
                        if nums.len() >= 2 {
                            if let Some((ch, _)) = l.nearest_keys(nums[0], nums[1], 10.0, 1).first()
                            {
                                res.push(*ch);
                                idx = close + 1;
                                continue;
                            }
                        }
                    }
                }
                res.push(chars[idx]);
                idx += 1;
            }
            res
        };

        let mut out = String::new();
        let mut prev_was_punct = false;
        for seg in &target.segments {
            let curr_is_punct = seg.channel == crate::config::ChannelKind::Symbol
                && is_punct_str(&seg.raw);
            let orig_parts: Vec<&str> = if !seg.raw_parts.is_empty() {
                seg.raw_parts.iter().map(|s| s.as_str()).collect()
            } else if !seg.raw.is_empty() {
                vec![seg.raw.as_str()]
            } else {
                Vec::new()
            };
            let raw_parts: Vec<String> = orig_parts.iter().map(|s| sanitize_part(s)).collect();

            let push_part = |out: &mut String, prev_was_punct: &mut bool, part: &str| {
                if part.is_empty() {
                    return;
                }
                if !out.is_empty() && !*prev_was_punct && !curr_is_punct {
                    out.push(sep);
                }
                out.push_str(part);
                *prev_was_punct = curr_is_punct;
            };

            if seg.channel == crate::config::ChannelKind::Shuangpin && !seg.syl_ids.is_empty() {
                let n = raw_parts.len().max(seg.syl_ids.len());
                for i in 0..n {
                    let orig_part = orig_parts.get(i).copied().unwrap_or("");
                    let raw_part = raw_parts.get(i).map(|s| s.as_str()).unwrap_or("");
                    let part_had_touch = orig_part.contains("@(");
                    if raw_part.chars().count() == 1 {
                        // Incomplete single initial key in Shuangpin: display pressed key until 2nd key completes syllable
                        push_part(&mut out, &mut prev_was_punct, raw_part);
                    } else if show_full_pinyin_for_shuangpin {
                        let full = seg
                            .syl_ids
                            .get(i)
                            .and_then(|&sid| crate::pinyin::id_to_syllable(sid))
                            .unwrap_or(raw_part);
                        push_part(&mut out, &mut prev_was_punct, full);
                    } else if layout.is_some()
                        && show_corrected_preedit
                        && (seg.is_typo || part_had_touch)
                    {
                        // Show corrected Shuangpin keys only for real typo/spatial corrections
                        let sp_keys = seg
                            .syl_ids
                            .get(i)
                            .and_then(|&sid| sp_decoder.and_then(|sp| sp.encode_syllable(sid)))
                            .map(|(a, b)| format!("{}{}", a, b));
                        push_part(
                            &mut out,
                            &mut prev_was_punct,
                            sp_keys.as_deref().unwrap_or(raw_part),
                        );
                    } else {
                        push_part(&mut out, &mut prev_was_punct, raw_part);
                    }
                }
            } else if layout.is_some()
                && show_corrected_preedit
                && seg.channel == crate::config::ChannelKind::Quanpin
                && !seg.syl_ids.is_empty()
                && !seg.is_abbr
            {
                // Show corrected Quanpin syllables ONLY for actual typo/spatial corrections,
                // never rewriting prefix completions (`w` -> `wo`) or non-typo fuzzy preferences.
                for (i, &sid) in seg.syl_ids.iter().enumerate() {
                    let orig_part = orig_parts.get(i).copied().unwrap_or("");
                    let fallback = raw_parts.get(i).map(|s| s.as_str()).unwrap_or("");
                    let part_had_touch = orig_part.contains("@(");
                    if seg.is_typo || part_had_touch {
                        if let Some(syl) = crate::pinyin::id_to_syllable(sid) {
                            if !is_ascii_prefix_completion(fallback, syl) {
                                push_part(&mut out, &mut prev_was_punct, syl);
                                continue;
                            }
                        }
                    }
                    push_part(&mut out, &mut prev_was_punct, fallback);
                }
            } else if layout.is_some()
                && show_corrected_preedit
                && seg.channel == crate::config::ChannelKind::English
                && seg.is_typo
                && !seg.text.is_empty()
            {
                // Show corrected English word when typo/spatial correction applied
                push_part(&mut out, &mut prev_was_punct, &seg.text);
            } else {
                for part in &raw_parts {
                    push_part(&mut out, &mut prev_was_punct, part);
                }
            }
        }

        let consumed = target.consumed_len.min(remaining.len());
        if consumed < remaining.len() {
            let tail = Self::tokens_to_display_keys(&remaining[consumed..], layout);
            if !tail.is_empty() {
                let tail_starts_punct = tail
                    .chars()
                    .next()
                    .map(|c| !c.is_ascii_alphanumeric())
                    .unwrap_or(false);
                if !out.is_empty() && !prev_was_punct && !tail_starts_punct {
                    out.push(sep);
                }
                out.push_str(&tail);
            }
        } else if let Some(msep) = manual_sep {
            let ends_with_manual_sep = matches!(
                remaining.last(),
                Some(InputToken::PhysicalKey { key, .. }) if *key == msep
            );
            if ends_with_manual_sep && !out.is_empty() && !out.ends_with(sep) {
                out.push(sep);
            }
        }

        if out.is_empty() {
            Self::tokens_to_display_keys(remaining, layout)
        } else {
            out
        }
    }

    pub fn all_candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    pub fn page(&self) -> usize {
        self.page
    }

    pub fn total_pages(&self) -> usize {
        if self.candidates.is_empty() {
            0
        } else {
            self.candidates.len().div_ceil(self.page_size)
        }
    }

    pub fn current_page_candidates(&self) -> &[Candidate] {
        if self.candidates.is_empty() {
            return &[];
        }
        let start = self.page * self.page_size;
        if start >= self.candidates.len() {
            return &[];
        }
        let end = (start + self.page_size).min(self.candidates.len());
        &self.candidates[start..end]
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.cursor = 0;
        self.committed_segments.clear();
        self.undo_stack.clear();
        self.candidates.clear();
        self.page = 0;
        self.single_char_only = false;
    }

    pub fn start_mixed(
        &mut self,
        input: &str,
        engine: &ZimeEngine,
        res: &DecodeResources<'_>,
    ) -> Result<&[Candidate], String> {
        let tokens = if input.contains("@(") {
            InputToken::parse_mixed(input)?
        } else {
            InputToken::from_text(input)
        };
        self.start_tokens(tokens, engine, res);
        Ok(&self.candidates)
    }

    pub fn start_tokens(
        &mut self,
        tokens: Vec<InputToken>,
        engine: &ZimeEngine,
        res: &DecodeResources<'_>,
    ) {
        self.tokens = tokens;
        self.cursor = 0;
        self.committed_segments.clear();
        self.undo_stack.clear();
        self.page = 0;
        self.single_char_only = false;
        self.refresh(engine, res);
    }

    pub fn append_tokens(
        &mut self,
        more: &[InputToken],
        engine: &ZimeEngine,
        res: &DecodeResources<'_>,
    ) {
        self.tokens.extend_from_slice(more);
        self.page = 0;
        self.refresh(engine, res);
    }

    pub fn toggle_single_char_only(
        &mut self,
        engine: &ZimeEngine,
        res: &DecodeResources<'_>,
    ) -> bool {
        self.single_char_only = !self.single_char_only;
        self.page = 0;
        self.refresh(engine, res);
        self.single_char_only
    }

    pub fn set_single_char_only(
        &mut self,
        on: bool,
        engine: &ZimeEngine,
        res: &DecodeResources<'_>,
    ) {
        self.single_char_only = on;
        self.page = 0;
        self.refresh(engine, res);
    }

    pub fn next_page(&mut self) -> bool {
        let total = self.total_pages();
        if total > 0 && self.page + 1 < total {
            self.page += 1;
            true
        } else {
            false
        }
    }

    pub fn prev_page(&mut self) -> bool {
        if self.page > 0 {
            self.page -= 1;
            true
        } else {
            false
        }
    }

    pub fn backspace(&mut self, engine: &ZimeEngine, res: &DecodeResources<'_>) -> bool {
        if let Some((prev_cursor, prev_seg_len)) = self.undo_stack.pop() {
            self.cursor = prev_cursor;
            self.committed_segments.truncate(prev_seg_len);
            self.page = 0;
            self.refresh(engine, res);
            true
        } else if !self.tokens.is_empty() {
            self.tokens.pop();
            self.page = 0;
            self.refresh(engine, res);
            true
        } else {
            false
        }
    }

    /// Select candidate by 1-based slot on the CURRENT page (e.g. pressing keys `1`..`9`).
    pub fn select_on_page(
        &mut self,
        slot_1based: usize,
        engine: &ZimeEngine,
        res: &DecodeResources<'_>,
    ) -> SelectOutcome {
        if slot_1based == 0 || slot_1based > self.page_size {
            return SelectOutcome::InvalidIndex;
        }
        let global_idx = self.page * self.page_size + (slot_1based - 1);
        self.select_global(global_idx, engine, res)
    }

    /// Select candidate by 0-based index in `all_candidates()`.
    pub fn select_global(
        &mut self,
        global_idx: usize,
        engine: &ZimeEngine,
        res: &DecodeResources<'_>,
    ) -> SelectOutcome {
        let cand = match self.candidates.get(global_idx) {
            Some(c) => c.clone(),
            None => return SelectOutcome::InvalidIndex,
        };
        if cand.consumed_len == 0 {
            return SelectOutcome::InvalidIndex;
        }

        self.undo_stack
            .push((self.cursor, self.committed_segments.len()));
        self.committed_segments
            .extend(cand.segments.iter().cloned());
        self.cursor = (self.cursor + cand.consumed_len).min(self.tokens.len());
        self.page = 0;

        if self.cursor >= self.tokens.len() {
            let final_segments = self.committed_segments.clone();
            let final_text: String = final_segments.iter().map(|s| s.text.as_str()).collect();
            let from_partial_selection = self.undo_stack.len() >= 2;
            self.clear();
            SelectOutcome::Finished {
                final_text,
                segments: final_segments,
                from_partial_selection,
            }
        } else {
            self.refresh(engine, res);
            SelectOutcome::Partial {
                selected_text: cand.text,
                committed_so_far: self.committed_text(),
                remaining_tokens: self.remaining_len(),
            }
        }
    }

    /// Re-decode the remaining uncommitted slice conditioned on committed prefix (or `context.left_context`).
    pub fn refresh(&mut self, engine: &ZimeEngine, res: &DecodeResources<'_>) {
        if self.cursor >= self.tokens.len() {
            self.candidates.clear();
            self.page = 0;
            return;
        }

        let base_history = engine.build_left_history(&self.context.left_context);
        let history = if !self.committed_segments.is_empty() {
            DecoderHistory::from_segments_with_base(&self.committed_segments, Some(&base_history))
        } else {
            base_history
        };

        let remaining = &self.tokens[self.cursor..];
        if self.single_char_only {
            self.candidates = engine.decode_single_chars_with_history(
                remaining,
                &self.context,
                &history,
                256,
                res,
            );
        } else {
            let full_limit = match remaining.len() {
                0..=2 => 24,
                3..=5 => 12,
                6..=8 => 6,
                _ => 4,
            };
            self.candidates = engine.decode_ime_candidates_with_history(
                remaining,
                &self.context,
                &history,
                full_limit,
                256,
                res,
            );
        }
        self.clamp_page();
    }

    fn clamp_page(&mut self) {
        let total = self.total_pages();
        if total == 0 {
            self.page = 0;
        } else if self.page >= total {
            self.page = total - 1;
        }
    }
}
