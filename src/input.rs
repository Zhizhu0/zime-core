use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Geometric specification of a single key in normalized [0.0, 1.0] x [0.0, 1.0] space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyGeometry {
    pub key: char,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Configurable 2D keyboard layout in normalized [0.0, 1.0] x [0.0, 1.0] coordinates.
/// Supports staggered desktop QWERTY, mobile QWERTY, or arbitrary custom layouts (e.g. T9, split).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyboardLayout {
    pub name: String,
    /// Horizontal pitch of 1 key-unit in normalized X coordinates (e.g. 0.10 for 10-column QWERTY).
    pub unit_x: f64,
    /// Vertical pitch of 1 key-unit in normalized Y coordinates (e.g. 0.30 for 3-row QWERTY).
    pub unit_y: f64,
    /// Canonical ordered list of keys (defines deterministic anchor indices for vector embeddings).
    pub keys: Vec<KeyGeometry>,
}

/// Spatial model & continuous vector tokenization parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialConfig {
    /// Active built-in layout preset ("qwerty" or "mobile").
    pub layout_name: String,
    /// Optional custom keyboard layout overriding `layout_name`.
    pub custom_layout: Option<KeyboardLayout>,
    /// Default touch uncertainty (in key-width units) when not specified per touch event.
    pub default_sigma: f64,
    /// Scale factor applied to Gaussian spatial log-likelihood:
    /// score = -spatial_weight * d_key^2 / (2 * sigma^2).
    /// With default_sigma=0.50 and spatial_weight=2.6, d=1.0 key yields -5.2 (aligned with typo.sub_penalty).
    pub spatial_weight: f64,
    /// Maximum candidate keys retained per continuous touch point.
    pub max_touch_candidates: usize,
    /// Maximum search radius in key-units around a touch point (nearest 1 key is always kept).
    pub touch_radius: f64,
    /// RBF kernel bandwidth (in key-units) for high-dimensional continuous token embeddings.
    pub embedding_rbf_sigma: f64,
    /// Number of 2D Fourier positional encoding frequency bands in token embeddings.
    pub embedding_fourier_freqs: usize,
    /// Optional 1-to-many physical key expansion groups (e.g. T9 9-key numpad:
    /// `'2' -> ['a','b','c']`, `'7' -> ['p','q','r','s']`). Every mapped letter receives
    /// zero spatial penalty (`0.0`) so Quanpin/Shuangpin/Jianpin/English work natively.
    #[serde(default)]
    pub key_groups: HashMap<char, Vec<char>>,
}

impl Default for SpatialConfig {
    fn default() -> Self {
        Self {
            layout_name: "qwerty".to_string(),
            custom_layout: None,
            default_sigma: 0.50,
            spatial_weight: 2.6,
            max_touch_candidates: 4,
            touch_radius: 1.25,
            embedding_rbf_sigma: 0.85,
            embedding_fourier_freqs: 8,
            key_groups: HashMap::new(),
        }
    }
}

impl SpatialConfig {
    pub fn active_layout(&self) -> KeyboardLayout {
        if let Some(custom) = &self.custom_layout {
            return custom.clone();
        }
        KeyboardLayout::by_name(&self.layout_name).unwrap_or_else(KeyboardLayout::qwerty_staggered)
    }
}

impl KeyboardLayout {
    /// Standard staggered QWERTY layout normalized to [0.0, 1.0] x [0.0, 1.0].
    /// Row 0 (y=0.20): q..p  (x = 0.05 + i*0.10)
    /// Row 1 (y=0.50): a..;  (x = 0.075 + i*0.10, +0.25 key stagger)
    /// Row 2 (y=0.80): z...  (x = 0.125 + i*0.10, +0.75 key stagger)
    pub fn qwerty_staggered() -> Self {
        let unit_x = 0.10;
        let unit_y = 0.30;
        let mut keys = Vec::with_capacity(29);

        let row0 = ['q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p'];
        for (i, &k) in row0.iter().enumerate() {
            keys.push(KeyGeometry {
                key: k,
                x: 0.05 + (i as f64) * unit_x,
                y: 0.20,
                width: unit_x,
                height: unit_y,
            });
        }

        let row1 = ['a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';'];
        for (i, &k) in row1.iter().enumerate() {
            keys.push(KeyGeometry {
                key: k,
                x: 0.075 + (i as f64) * unit_x,
                y: 0.50,
                width: unit_x,
                height: unit_y,
            });
        }

        let row2 = ['z', 'x', 'c', 'v', 'b', 'n', 'm', ',', '.'];
        for (i, &k) in row2.iter().enumerate() {
            keys.push(KeyGeometry {
                key: k,
                x: 0.125 + (i as f64) * unit_x,
                y: 0.80,
                width: unit_x,
                height: unit_y,
            });
        }

        Self {
            name: "qwerty".to_string(),
            unit_x,
            unit_y,
            keys,
        }
    }

    /// Mobile 26-key centered QWERTY layout normalized to [0.0, 1.0] x [0.0, 1.0].
    /// Row 0 (y=0.20): q..p  (10 keys, x = 0.05 + i*0.10)
    /// Row 1 (y=0.50): a..l  (9 keys centered, x = 0.10 + i*0.10) + ; at 0.96
    /// Row 2 (y=0.80): z..m  (7 keys centered, x = 0.20 + i*0.10) + , at 0.10 + . at 0.90
    pub fn mobile_qwerty() -> Self {
        let unit_x = 0.10;
        let unit_y = 0.30;
        let mut keys = Vec::with_capacity(29);

        let row0 = ['q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p'];
        for (i, &k) in row0.iter().enumerate() {
            keys.push(KeyGeometry {
                key: k,
                x: 0.05 + (i as f64) * unit_x,
                y: 0.20,
                width: unit_x,
                height: unit_y,
            });
        }

        let row1 = ['a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l'];
        for (i, &k) in row1.iter().enumerate() {
            keys.push(KeyGeometry {
                key: k,
                x: 0.10 + (i as f64) * unit_x,
                y: 0.50,
                width: unit_x,
                height: unit_y,
            });
        }
        keys.push(KeyGeometry {
            key: ';',
            x: 0.96,
            y: 0.50,
            width: 0.08,
            height: unit_y,
        });

        keys.push(KeyGeometry {
            key: ',',
            x: 0.10,
            y: 0.80,
            width: unit_x,
            height: unit_y,
        });
        let row2 = ['z', 'x', 'c', 'v', 'b', 'n', 'm'];
        for (i, &k) in row2.iter().enumerate() {
            keys.push(KeyGeometry {
                key: k,
                x: 0.20 + (i as f64) * unit_x,
                y: 0.80,
                width: unit_x,
                height: unit_y,
            });
        }
        keys.push(KeyGeometry {
            key: '.',
            x: 0.90,
            y: 0.80,
            width: unit_x,
            height: unit_y,
        });

        Self {
            name: "mobile".to_string(),
            unit_x,
            unit_y,
            keys,
        }
    }

    pub fn by_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "qwerty" | "pc" | "desktop" | "staggered" => Some(Self::qwerty_staggered()),
            "mobile" | "phone" | "touch" => Some(Self::mobile_qwerty()),
            _ => None,
        }
    }

    pub fn key_pos(&self, ch: char) -> Option<(f64, f64)> {
        let lower = ch.to_ascii_lowercase();
        self.keys
            .iter()
            .find(|g| g.key.eq_ignore_ascii_case(&lower))
            .map(|g| (g.x, g.y))
    }

    /// Distance in key-units between two normalized coordinates (anisotropic by unit_x / unit_y).
    #[inline]
    pub fn key_unit_distance(&self, p1: (f64, f64), p2: (f64, f64)) -> f64 {
        let ux = self.unit_x.max(1e-6);
        let uy = self.unit_y.max(1e-6);
        let dx = (p1.0 - p2.0) / ux;
        let dy = (p1.1 - p2.1) / uy;
        (dx * dx + dy * dy).sqrt()
    }

    /// Distance in key-units between two keys on this layout (`99.0` if either key is absent).
    #[inline]
    pub fn key_distance(&self, a: char, b: char) -> f64 {
        if a.eq_ignore_ascii_case(&b) {
            return 0.0;
        }
        match (self.key_pos(a), self.key_pos(b)) {
            (Some(p1), Some(p2)) => self.key_unit_distance(p1, p2),
            _ => 99.0,
        }
    }

    /// Return keys sorted ascending by key-unit distance from `(x, y)`.
    /// Always retains at least the single nearest key even if outside `radius`.
    pub fn nearest_keys(&self, x: f64, y: f64, radius: f64, max_count: usize) -> Vec<(char, f64)> {
        if self.keys.is_empty() || max_count == 0 {
            return Vec::new();
        }
        let mut all: Vec<(char, f64)> = self
            .keys
            .iter()
            .map(|g| (g.key, self.key_unit_distance((x, y), (g.x, g.y))))
            .collect();
        all.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut out = Vec::with_capacity(max_count.min(all.len()));
        for (idx, &(k, d)) in all.iter().enumerate() {
            if idx == 0 || d <= radius {
                out.push((k, d));
                if out.len() >= max_count {
                    break;
                }
            } else {
                break;
            }
        }
        out
    }

    /// Dimensionality of the continuous high-dimensional token embedding.
    /// Layout RBF anchors (`keys.len()`) + 2D multi-scale Fourier positional encoding (`4 * fourier_freqs`).
    #[inline]
    pub fn embedding_dim(&self, fourier_freqs: usize) -> usize {
        self.keys.len() + 4 * fourier_freqs
    }

    /// Map a continuous normalized coordinate `(x, y)` into an L2-normalized high-dimensional vector.
    /// A physical key `k` is mapped via its canonical layout center `(x_k, y_k)`, so any touch point
    /// near `(x_k, y_k)` naturally achieves cosine similarity close to 1.0 with `embed_key(k)`.
    pub fn embed_point(
        &self,
        x: f64,
        y: f64,
        rbf_sigma: f64,
        fourier_freqs: usize,
    ) -> Vec<f32> {
        let dim = self.embedding_dim(fourier_freqs);
        let mut vec = Vec::with_capacity(dim);
        let sig = rbf_sigma.max(0.1);
        let denom = 2.0 * sig * sig;

        // 1. Key-anchor RBF basis: smoothly encodes proximity to every key on the keyboard
        for g in &self.keys {
            let d = self.key_unit_distance((x, y), (g.x, g.y));
            let rbf = (-(d * d) / denom).exp();
            vec.push(rbf as f32);
        }

        // 2. Multi-scale 2D Fourier positional encoding: preserves continuous geometry for swipe trajectories
        if fourier_freqs > 0 {
            let f_scale = 0.25 / ((2 * fourier_freqs) as f64).sqrt();
            for f in 0..fourier_freqs {
                let omega = (1u32 << (f.min(10))) as f64 * PI;
                vec.push((f_scale * (omega * x).sin()) as f32);
                vec.push((f_scale * (omega * x).cos()) as f32);
                vec.push((f_scale * (omega * y).sin()) as f32);
                vec.push((f_scale * (omega * y).cos()) as f32);
            }
        }

        l2_normalize(&mut vec);
        vec
    }

    /// Map a discrete physical key into the same high-dimensional vector space as `embed_point`.
    pub fn embed_key(&self, ch: char, rbf_sigma: f64, fourier_freqs: usize) -> Vec<f32> {
        if let Some((kx, ky)) = self.key_pos(ch) {
            self.embed_point(kx, ky, rbf_sigma, fourier_freqs)
        } else {
            // Deterministic fallback embedding for non-layout chars (e.g. digits, rare punctuation)
            let dim = self.embedding_dim(fourier_freqs);
            let mut vec = vec![0.0f32; dim];
            if dim > 0 {
                let mut h = (ch as u32).wrapping_mul(2654435761);
                for v in vec.iter_mut().take(dim) {
                    h = h.wrapping_mul(1664525).wrapping_add(1013904223);
                    let bits = ((h >> 16) & 0xffff) as f32 / 32768.0 - 1.0;
                    *v = bits;
                }
                l2_normalize(&mut vec);
            }
            vec
        }
    }

    /// Rank keys in this layout by cosine similarity to an arbitrary embedding vector.
    pub fn rank_keys_by_embedding(
        &self,
        embedding: &[f32],
        rbf_sigma: f64,
        fourier_freqs: usize,
        top_k: usize,
    ) -> Vec<(char, f32)> {
        let mut scores: Vec<(char, f32)> = self
            .keys
            .iter()
            .map(|g| {
                let kv = self.embed_point(g.x, g.y, rbf_sigma, fourier_freqs);
                (g.key, cosine_similarity(embedding, &kv))
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(top_k);
        scores
    }

    /// Build a fast key -> (x, y) lookup table.
    pub fn pos_map(&self) -> HashMap<char, (f64, f64)> {
        self.keys.iter().map(|g| (g.key, (g.x, g.y))).collect()
    }
}

/// Unified input observation token bridging physical keyboards, touch coordinates,
/// and future neural/swipe soft-key encoders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InputToken {
    /// Exact physical key press (e.g. PC keyboard `'q'`, `';'`, `'1'`).
    PhysicalKey {
        key: char,
        timestamp_ms: Option<u64>,
    },
    /// Continuous touch coordinate in normalized `[0.0, 1.0] x [0.0, 1.0]` keyboard space.
    TouchPoint {
        x: f64,
        y: f64,
        /// Spatial uncertainty (in key-width units). If `None`, uses `SpatialConfig::default_sigma`.
        sigma: Option<f64>,
        timestamp_ms: Option<u64>,
    },
    /// Pre-computed soft key distribution (e.g. from a neural swipe/CTC encoder frame).
    SoftKeys {
        /// `(key_char, log_prob <= 0.0)` sorted descending.
        candidates: Vec<(char, f64)>,
        /// Optional coordinate for embedding projection.
        pos: Option<(f64, f64)>,
        timestamp_ms: Option<u64>,
    },
}

/// Relative log-prob delta below which a candidate key in `ResolvedToken::soft_keys` is treated
/// as a hard spatial typo deviation (subject to `max_word_typos` and anti-hijack attenuation),
/// rather than an ambiguous touch-boundary candidate near `best_log_prob()`.
pub const HARD_TYPO_DELTA_LP: f64 = -3.0;

/// Resolved token ready for unified Lattice construction across physical keys,
/// touch coordinates, and neural soft-key streams.
#[derive(Debug, Clone)]
pub struct ResolvedToken {
    pub raw_label: String,
    /// Lowercase primary key character (exact char for PhysicalKey, nearest key for TouchPoint/SoftKeys).
    pub primary_char: char,
    /// Original character preserving case for raw fallback display.
    pub display_char: char,
    /// True if originating from continuous TouchPoint/SoftKeys (for metadata/debug);
    /// Lattice decoding treats all tokens uniformly through `soft_keys` and `is_hard_deviation`.
    pub is_soft: bool,
    /// Candidate `(lowercase_key, spatial_log_prob <= 0.0)` sorted descending by score.
    pub soft_keys: Vec<(char, f64)>,
}

impl ResolvedToken {
    #[inline]
    pub fn best_log_prob(&self) -> f64 {
        self.soft_keys.first().map(|x| x.1).unwrap_or(0.0)
    }

    /// True if selecting a key with score `lp` from this token is a significant spatial deviation
    /// (e.g. adjacent-key typo on a physical keyboard or dead-center tap on the wrong key),
    /// as opposed to an ambiguous tap near the boundary between two keys.
    #[inline]
    pub fn is_hard_deviation(&self, lp: f64) -> bool {
        (lp - self.best_log_prob()) < HARD_TYPO_DELTA_LP
    }

    /// Iterate over non-hard spatial candidates (primary key plus any ambiguous touch-boundary keys).
    #[inline]
    pub fn soft_primary_keys(&self) -> impl Iterator<Item = (char, f64)> + '_ {
        let best = self.best_log_prob();
        self.soft_keys
            .iter()
            .copied()
            .filter(move |&(_, lp)| (lp - best) >= HARD_TYPO_DELTA_LP)
    }

    /// True if this token originated from a multi-character key group (such as T9 9-key numpad),
    /// where multiple equally-weighted candidate characters share one physical/touch key.
    #[inline]
    pub fn is_key_group(&self) -> bool {
        self.is_soft
            && self.soft_keys.len() >= 2
            && self.soft_keys[0].1 >= -1e-6
            && self.soft_keys[1].1 >= -0.06
    }
}

impl InputToken {
    pub fn key(ch: char) -> Self {
        Self::PhysicalKey {
            key: ch,
            timestamp_ms: None,
        }
    }

    pub fn point(x: f64, y: f64) -> Self {
        Self::TouchPoint {
            x,
            y,
            sigma: None,
            timestamp_ms: None,
        }
    }

    pub fn point_with_sigma(x: f64, y: f64, sigma: f64) -> Self {
        Self::TouchPoint {
            x,
            y,
            sigma: Some(sigma),
            timestamp_ms: None,
        }
    }

    pub fn soft(candidates: Vec<(char, f64)>) -> Self {
        Self::SoftKeys {
            candidates,
            pos: None,
            timestamp_ms: None,
        }
    }

    /// Convert a plain character string into a stream of `PhysicalKey` tokens.
    pub fn from_text(s: &str) -> Vec<Self> {
        s.chars().map(Self::key).collect()
    }

    /// Parse mixed text + inline touch coordinates:
    /// - Regular characters become `PhysicalKey`
    /// - `@(x,y)` or `@(x,y,sigma)` becomes `TouchPoint`
    ///
    /// Example: `"ni@(0.515,0.50)c"` -> `[Key('n'), Key('i'), Point(0.515, 0.50), Key('c')]`
    pub fn parse_mixed(input: &str) -> Result<Vec<Self>, String> {
        let chars: Vec<char> = input.chars().collect();
        let n = chars.len();
        let mut out = Vec::with_capacity(n);
        let mut i = 0;

        while i < n {
            if chars[i] == '@' && i + 1 < n && chars[i + 1] == '(' {
                let close = chars[(i + 2)..n]
                    .iter()
                    .position(|&c| c == ')')
                    .map(|rel| i + 2 + rel);
                let close_idx = close.ok_or_else(|| {
                    format!("坐标语法缺少右括号 ')'，位置 {}", i)
                })?;
                let inner: String = chars[(i + 2)..close_idx].iter().collect();
                let nums: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
                if nums.len() != 2 && nums.len() != 3 {
                    return Err(format!(
                        "坐标 '@({})' 需要 2 或 3 个数值: @(x,y) 或 @(x,y,sigma)",
                        inner
                    ));
                }
                let x = nums[0]
                    .parse::<f64>()
                    .map_err(|_| format!("无效 X 坐标 '{}'", nums[0]))?;
                let y = nums[1]
                    .parse::<f64>()
                    .map_err(|_| format!("无效 Y 坐标 '{}'", nums[1]))?;
                let sigma = if nums.len() == 3 {
                    Some(
                        nums[2]
                            .parse::<f64>()
                            .map_err(|_| format!("无效 sigma '{}'", nums[2]))?,
                    )
                } else {
                    None
                };
                out.push(InputToken::TouchPoint {
                    x,
                    y,
                    sigma,
                    timestamp_ms: None,
                });
                i = close_idx + 1;
            } else {
                out.push(InputToken::key(chars[i]));
                i += 1;
            }
        }
        Ok(out)
    }

    /// Encode this input token into a high-dimensional L2-normalized continuous vector.
    /// Physical key `'q'` and a touch point near `'q'` map to vectors with cosine similarity near 1.0.
    pub fn to_embedding(&self, layout: &KeyboardLayout, cfg: &SpatialConfig) -> Vec<f32> {
        match self {
            InputToken::PhysicalKey { key, .. } => {
                layout.embed_key(*key, cfg.embedding_rbf_sigma, cfg.embedding_fourier_freqs)
            }
            InputToken::TouchPoint { x, y, sigma, .. } => {
                // Wider touch uncertainty gently smooths the RBF kernel width
                let s = sigma.unwrap_or(cfg.default_sigma);
                let eff_rbf = (cfg.embedding_rbf_sigma * cfg.embedding_rbf_sigma
                    + (s - cfg.default_sigma).max(0.0).powi(2))
                .sqrt();
                layout.embed_point(*x, *y, eff_rbf, cfg.embedding_fourier_freqs)
            }
            InputToken::SoftKeys {
                candidates, pos, ..
            } => {
                if let Some((x, y)) = pos {
                    return layout.embed_point(
                        *x,
                        *y,
                        cfg.embedding_rbf_sigma,
                        cfg.embedding_fourier_freqs,
                    );
                }
                let dim = layout.embedding_dim(cfg.embedding_fourier_freqs);
                let mut acc = vec![0.0f32; dim];
                for &(k, lp) in candidates {
                    let w = lp.exp() as f32;
                    let kv = layout.embed_key(k, cfg.embedding_rbf_sigma, cfg.embedding_fourier_freqs);
                    for (a, &b) in acc.iter_mut().zip(kv.iter()) {
                        *a += w * b;
                    }
                }
                l2_normalize(&mut acc);
                acc
            }
        }
    }

    /// Project this token into a sparse soft-key log-probability distribution `[(key, log_prob)]`.
    pub fn to_soft_keys(&self, layout: &KeyboardLayout, cfg: &SpatialConfig) -> Vec<(char, f64)> {
        match self {
            InputToken::PhysicalKey { key, .. } => {
                let lower = key.to_ascii_lowercase();
                let mut out = vec![(lower, 0.0)];
                if let Some((kx, ky)) = layout.key_pos(lower) {
                    let sig = cfg.default_sigma.max(0.15);
                    let denom = 2.0 * sig * sig;
                    for (nb, d) in layout.nearest_keys(
                        kx,
                        ky,
                        cfg.touch_radius,
                        cfg.max_touch_candidates + 1,
                    ) {
                        if nb == lower {
                            continue;
                        }
                        let lp = -cfg.spatial_weight * (d * d) / denom;
                        out.push((nb, lp));
                        if out.len() >= cfg.max_touch_candidates {
                            break;
                        }
                    }
                }
                out
            }
            InputToken::TouchPoint { x, y, sigma, .. } => {
                let sig = sigma.unwrap_or(cfg.default_sigma).max(0.15);
                let denom = 2.0 * sig * sig;
                layout
                    .nearest_keys(*x, *y, cfg.touch_radius, cfg.max_touch_candidates.max(1))
                    .into_iter()
                    .map(|(k, d)| {
                        let lp = -cfg.spatial_weight * (d * d) / denom;
                        (k, lp)
                    })
                    .collect()
            }
            InputToken::SoftKeys { candidates, .. } => {
                let mut sorted: Vec<(char, f64)> = candidates
                    .iter()
                    .map(|&(k, lp)| (k.to_ascii_lowercase(), lp.min(0.0)))
                    .collect();
                sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
                sorted.truncate(cfg.max_touch_candidates.max(1));
                sorted
            }
        }
    }

    /// Resolve this token for unified Lattice construction (defaulting to layout-aware typo neighbors).
    pub fn resolve(&self, layout: &KeyboardLayout, cfg: &SpatialConfig) -> ResolvedToken {
        self.resolve_with_typo(layout, cfg, true, -6.2)
    }

    /// Resolve any `InputToken` (`PhysicalKey`, `TouchPoint`, `SoftKeys`) into a single unified
    /// `ResolvedToken` whose `soft_keys` carry both ambiguous touch-boundary candidates (when any)
    /// and layout-aware adjacent-key typo neighbors (when `allow_typo` is enabled).
    pub fn resolve_with_typo(
        &self,
        layout: &KeyboardLayout,
        cfg: &SpatialConfig,
        allow_typo: bool,
        sub_penalty: f64,
    ) -> ResolvedToken {
        let append_layout_neighbors =
            |soft_keys: &mut Vec<(char, f64)>, anchor: char, base_lp: f64| {
                if !allow_typo || !anchor.is_ascii_lowercase() {
                    return;
                }
                let Some((kx, ky)) = layout.key_pos(anchor) else {
                    return;
                };
                let radius = cfg.touch_radius.max(1.28);
                for (nb, dist) in layout.nearest_keys(kx, ky, radius, 10) {
                    let nb_lower = nb.to_ascii_lowercase();
                    if nb_lower == anchor || !nb_lower.is_ascii_lowercase() {
                        continue;
                    }
                    let nb_lp = base_lp + sub_penalty - 0.35 * (dist - 1.0).max(0.0);
                    if let Some(existing) = soft_keys.iter_mut().find(|x| x.0 == nb_lower) {
                        if nb_lp > existing.1 {
                            existing.1 = nb_lp;
                        }
                    } else {
                        soft_keys.push((nb_lower, nb_lp));
                    }
                }
                soft_keys.sort_by(|a, b| b.1.total_cmp(&a.1));
            };

        match self {
            InputToken::PhysicalKey { key, .. } => {
                let lower = key.to_ascii_lowercase();
                if let Some(group) = cfg.key_groups.get(&lower) {
                    if !group.is_empty() {
                        let mut soft_keys: Vec<(char, f64)> = Vec::with_capacity(group.len() + 1);
                        for &ch in group {
                            let c = ch.to_ascii_lowercase();
                            if !soft_keys.iter().any(|&(existing, _)| existing == c) {
                                soft_keys.push((c, 0.0));
                            }
                        }
                        if !soft_keys.iter().any(|&(existing, _)| existing == lower) {
                            soft_keys.push((lower, -0.05));
                        }
                        let primary = soft_keys.first().map(|&(c, _)| c).unwrap_or(lower);
                        return ResolvedToken {
                            raw_label: key.to_string(),
                            primary_char: primary,
                            display_char: *key,
                            is_soft: true,
                            soft_keys,
                        };
                    }
                }
                let mut soft_keys = vec![(lower, 0.0)];
                append_layout_neighbors(&mut soft_keys, lower, 0.0);
                ResolvedToken {
                    raw_label: key.to_string(),
                    primary_char: lower,
                    display_char: *key,
                    is_soft: false,
                    soft_keys,
                }
            }
            InputToken::TouchPoint { x, y, .. } => {
                let mut soft_keys = self.to_soft_keys(layout, cfg);
                let primary = soft_keys.first().map(|&(k, _)| k).unwrap_or('?');
                let lower_primary = primary.to_ascii_lowercase();
                if let Some(group) = cfg.key_groups.get(&lower_primary) {
                    if !group.is_empty() {
                        let mut expanded: Vec<(char, f64)> = Vec::with_capacity(group.len() + 1);
                        for &ch in group {
                            let c = ch.to_ascii_lowercase();
                            if !expanded.iter().any(|&(existing, _)| existing == c) {
                                expanded.push((c, 0.0));
                            }
                        }
                        if !expanded.iter().any(|&(existing, _)| existing == lower_primary) {
                            expanded.push((lower_primary, -0.05));
                        }
                        let grp_primary = expanded.first().map(|&(c, _)| c).unwrap_or(lower_primary);
                        return ResolvedToken {
                            raw_label: lower_primary.to_string(),
                            primary_char: grp_primary,
                            display_char: primary,
                            is_soft: true,
                            soft_keys: expanded,
                        };
                    }
                }
                let base_lp = soft_keys.first().map(|&(_, lp)| lp).unwrap_or(0.0);
                append_layout_neighbors(&mut soft_keys, primary, base_lp);
                ResolvedToken {
                    raw_label: format!("@({:.2},{:.2})", x, y),
                    primary_char: primary,
                    display_char: primary,
                    is_soft: true,
                    soft_keys,
                }
            }
            InputToken::SoftKeys { .. } => {
                let mut soft_keys = self.to_soft_keys(layout, cfg);
                let primary = soft_keys.first().map(|&(k, _)| k).unwrap_or('?');
                let base_lp = soft_keys.first().map(|&(_, lp)| lp).unwrap_or(0.0);
                append_layout_neighbors(&mut soft_keys, primary, base_lp);
                ResolvedToken {
                    raw_label: format!("~{}", primary),
                    primary_char: primary,
                    display_char: primary,
                    is_soft: true,
                    soft_keys,
                }
            }
        }
    }
}

#[inline]
pub fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 {
        dot / denom
    } else {
        0.0
    }
}
