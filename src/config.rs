use crate::context::ContextConfig;
use crate::dict_pack::DictPacksConfig;
use crate::emoji::EmojiConfig;
use crate::input::SpatialConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChannelKind {
    Shuangpin,
    Quanpin,
    Jianpin,
    Number,
    English,
    Symbol,
    Raw,
}

impl ChannelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ChannelKind::Shuangpin => "shuangpin",
            ChannelKind::Quanpin => "quanpin",
            ChannelKind::Jianpin => "jianpin",
            ChannelKind::Number => "number",
            ChannelKind::English => "english",
            ChannelKind::Symbol => "symbol",
            ChannelKind::Raw => "raw",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "shuangpin" | "sp" | "双拼" => Some(ChannelKind::Shuangpin),
            "quanpin" | "qp" | "全拼" => Some(ChannelKind::Quanpin),
            "jianpin" | "jp" | "简拼" => Some(ChannelKind::Jianpin),
            "number" | "num" | "数字" => Some(ChannelKind::Number),
            "english" | "en" | "eng" | "英文" => Some(ChannelKind::English),
            "symbol" | "sym" | "符号" => Some(ChannelKind::Symbol),
            "raw" => Some(ChannelKind::Raw),
            _ => None,
        }
    }

    pub fn all_configurable() -> [ChannelKind; 6] {
        [
            ChannelKind::Shuangpin,
            ChannelKind::Quanpin,
            ChannelKind::Jianpin,
            ChannelKind::Number,
            ChannelKind::English,
            ChannelKind::Symbol,
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelConfig {
    pub enabled: bool,
    /// Per-input-character priority weight (higher = higher priority)
    pub weight: f64,
    /// Per-edge constant bias (controls fragmentation / channel preference)
    pub edge_bias: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelsConfig {
    pub shuangpin: ChannelConfig,
    pub quanpin: ChannelConfig,
    pub jianpin: ChannelConfig,
    pub number: ChannelConfig,
    pub english: ChannelConfig,
    pub symbol: ChannelConfig,
}

impl ChannelsConfig {
    pub fn get(&self, kind: ChannelKind) -> Option<&ChannelConfig> {
        match kind {
            ChannelKind::Shuangpin => Some(&self.shuangpin),
            ChannelKind::Quanpin => Some(&self.quanpin),
            ChannelKind::Jianpin => Some(&self.jianpin),
            ChannelKind::Number => Some(&self.number),
            ChannelKind::English => Some(&self.english),
            ChannelKind::Symbol => Some(&self.symbol),
            ChannelKind::Raw => None,
        }
    }

    pub fn get_mut(&mut self, kind: ChannelKind) -> Option<&mut ChannelConfig> {
        match kind {
            ChannelKind::Shuangpin => Some(&mut self.shuangpin),
            ChannelKind::Quanpin => Some(&mut self.quanpin),
            ChannelKind::Jianpin => Some(&mut self.jianpin),
            ChannelKind::Number => Some(&mut self.number),
            ChannelKind::English => Some(&mut self.english),
            ChannelKind::Symbol => Some(&mut self.symbol),
            ChannelKind::Raw => None,
        }
    }

    pub fn is_enabled(&self, kind: ChannelKind) -> bool {
        self.get(kind).map(|c| c.enabled).unwrap_or(false)
    }

    pub fn set_only(&mut self, keep: &[ChannelKind]) {
        for kind in ChannelKind::all_configurable() {
            if let Some(cfg) = self.get_mut(kind) {
                cfg.enabled = keep.contains(&kind);
            }
        }
    }
}

impl Default for ChannelsConfig {
    fn default() -> Self {
        Self {
            shuangpin: ChannelConfig {
                enabled: true,
                weight: 3.4,
                edge_bias: 0.0,
            },
            quanpin: ChannelConfig {
                enabled: true,
                weight: 2.2,
                edge_bias: 0.0,
            },
            jianpin: ChannelConfig {
                enabled: true,
                weight: 1.2,
                edge_bias: -1.0,
            },
            number: ChannelConfig {
                enabled: true,
                weight: 1.4,
                edge_bias: -3.2,
            },
            english: ChannelConfig {
                enabled: true,
                weight: 1.5,
                edge_bias: -1.2,
            },
            symbol: ChannelConfig {
                enabled: true,
                weight: 1.2,
                edge_bias: -0.2,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShuangpinScheme {
    pub name: String,
    /// Key char -> Mandarin initial ("b", "sh", "zh", "ch", etc.)
    pub initials: HashMap<char, String>,
    /// Key char -> Possible Mandarin finals ("ao", "uo", "ing", etc.)
    pub finals: HashMap<char, Vec<String>>,
    /// 2-key sequence -> Zero-initial Mandarin syllable ("aa" -> "a", "ah" -> "ang", etc.)
    pub zero_initial: HashMap<String, String>,
}

impl ShuangpinScheme {
    fn base_single_initials() -> HashMap<char, String> {
        let mut m = HashMap::new();
        for ch in [
            'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c',
            's', 'y', 'w',
        ] {
            m.insert(ch, ch.to_string());
        }
        m
    }

    /// 小鹤双拼 (Xiaohe)
    pub fn xiaohe() -> Self {
        let mut initials = Self::base_single_initials();
        initials.insert('u', "sh".to_string());
        initials.insert('i', "ch".to_string());
        initials.insert('v', "zh".to_string());

        let finals_pairs: &[(char, &[&str])] = &[
            ('q', &["iu"]),
            ('w', &["ei"]),
            ('e', &["e"]),
            ('r', &["uan"]),
            ('t', &["ue", "ve"]),
            ('y', &["un"]),
            ('u', &["u"]),
            ('i', &["i"]),
            ('o', &["o", "uo"]),
            ('p', &["ie"]),
            ('a', &["a"]),
            ('s', &["ong", "iong"]),
            ('d', &["ai"]),
            ('f', &["en"]),
            ('g', &["eng"]),
            ('h', &["ang"]),
            ('j', &["an"]),
            ('k', &["uai", "ing"]),
            ('l', &["uang", "iang"]),
            ('z', &["ou"]),
            ('x', &["ia", "ua"]),
            ('c', &["ao"]),
            ('v', &["v", "ui"]),
            ('b', &["in"]),
            ('n', &["iao"]),
            ('m', &["ian"]),
        ];
        let finals = finals_pairs
            .iter()
            .map(|(k, vs)| (*k, vs.iter().map(|s| s.to_string()).collect()))
            .collect();

        let zero_pairs: &[(&str, &str)] = &[
            ("aa", "a"),
            ("ee", "e"),
            ("oo", "o"),
            ("ai", "ai"),
            ("an", "an"),
            ("ao", "ao"),
            ("ei", "ei"),
            ("en", "en"),
            ("er", "er"),
            ("ou", "ou"),
            ("ah", "ang"),
            ("eg", "eng"),
        ];
        let zero_initial = zero_pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();

        Self {
            name: "xiaohe".to_string(),
            initials,
            finals,
            zero_initial,
        }
    }

    /// 自然码双拼 (Ziranma)
    pub fn ziranma() -> Self {
        let mut initials = Self::base_single_initials();
        initials.insert('u', "sh".to_string());
        initials.insert('i', "ch".to_string());
        initials.insert('v', "zh".to_string());

        let finals_pairs: &[(char, &[&str])] = &[
            ('q', &["iu"]),
            ('w', &["ia", "ua"]),
            ('e', &["e"]),
            ('r', &["uan"]),
            ('t', &["ue", "ve"]),
            ('y', &["uai", "ing"]),
            ('u', &["u"]),
            ('i', &["i"]),
            ('o', &["o", "uo"]),
            ('p', &["un"]),
            ('a', &["a"]),
            ('s', &["ong", "iong"]),
            ('d', &["uang", "iang"]),
            ('f', &["en"]),
            ('g', &["eng"]),
            ('h', &["ang"]),
            ('j', &["an"]),
            ('k', &["ao"]),
            ('l', &["ai"]),
            ('z', &["ei"]),
            ('x', &["ie"]),
            ('c', &["iao"]),
            ('v', &["v", "ui"]),
            ('b', &["ou"]),
            ('n', &["in"]),
            ('m', &["ian"]),
        ];
        let finals = finals_pairs
            .iter()
            .map(|(k, vs)| (*k, vs.iter().map(|s| s.to_string()).collect()))
            .collect();

        let zero_pairs: &[(&str, &str)] = &[
            ("aa", "a"),
            ("ee", "e"),
            ("oo", "o"),
            ("ai", "ai"),
            ("an", "an"),
            ("ao", "ao"),
            ("ei", "ei"),
            ("en", "en"),
            ("er", "er"),
            ("ou", "ou"),
            ("ah", "ang"),
            ("eg", "eng"),
        ];
        let zero_initial = zero_pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();

        Self {
            name: "ziranma".to_string(),
            initials,
            finals,
            zero_initial,
        }
    }

    /// 微软双拼 (Microsoft)
    pub fn microsoft() -> Self {
        let mut initials = Self::base_single_initials();
        initials.insert('u', "sh".to_string());
        initials.insert('i', "ch".to_string());
        initials.insert('v', "zh".to_string());

        let finals_pairs: &[(char, &[&str])] = &[
            ('q', &["iu"]),
            ('w', &["ia", "ua"]),
            ('e', &["e"]),
            ('r', &["uan"]),
            ('t', &["ue"]),
            ('y', &["uai", "v"]),
            ('u', &["u"]),
            ('i', &["i"]),
            ('o', &["o", "uo"]),
            ('p', &["un"]),
            ('a', &["a"]),
            ('s', &["ong", "iong"]),
            ('d', &["uang", "iang"]),
            ('f', &["en"]),
            ('g', &["eng"]),
            ('h', &["ang"]),
            ('j', &["an"]),
            ('k', &["ao"]),
            ('l', &["ai"]),
            (';', &["ing"]),
            ('z', &["ei"]),
            ('x', &["ie"]),
            ('c', &["iao"]),
            ('v', &["ui", "ve"]),
            ('b', &["ou"]),
            ('n', &["in"]),
            ('m', &["ian"]),
        ];
        let finals = finals_pairs
            .iter()
            .map(|(k, vs)| (*k, vs.iter().map(|s| s.to_string()).collect()))
            .collect();

        let zero_pairs: &[(&str, &str)] = &[
            ("oa", "a"),
            ("oe", "e"),
            ("oo", "o"),
            ("ol", "ai"),
            ("oj", "an"),
            ("ok", "ao"),
            ("oz", "ei"),
            ("of", "en"),
            ("or", "er"),
            ("ob", "ou"),
            ("oh", "ang"),
            ("og", "eng"),
        ];
        let zero_initial = zero_pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();

        Self {
            name: "microsoft".to_string(),
            initials,
            finals,
            zero_initial,
        }
    }

    pub fn by_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "xiaohe" | "xh" | "小鹤" => Some(Self::xiaohe()),
            "ziranma" | "zrm" | "自然码" => Some(Self::ziranma()),
            "microsoft" | "ms" | "微软" => Some(Self::microsoft()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecoderConfig {
    pub lm_weight: f64,
    #[serde(default = "default_char_lm_weight")]
    pub char_lm_weight: f64,
    pub lex_weight: f64,
    pub switch_penalty: f64,
    pub raw_char_penalty: f64,
    pub raw_edge_bias: f64,
    pub allow_raw_fallback: bool,
    pub beam_size: usize,
    pub max_per_state: usize,
    pub jianpin_min_len: usize,
    pub english_min_len: usize,
    pub max_number_len: usize,
    pub max_single_char_candidates: usize,
    pub max_word_candidates: usize,
    /// When true, candidates matched via a non-standard pronunciation (e.g. `yi mo yi yang` -> `一模一样`)
    /// automatically populate `display_text` with a pronunciation hint (`一模（mu）一样`) while committing `text` (`一模一样`).
    #[serde(default = "default_true_dec")]
    pub annotate_mispronunciation: bool,
}

fn default_char_lm_weight() -> f64 {
    0.75
}

fn default_true_dec() -> bool {
    true
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            lm_weight: 0.50,
            char_lm_weight: default_char_lm_weight(),
            lex_weight: 0.35,
            switch_penalty: 0.35,
            raw_char_penalty: -12.0,
            raw_edge_bias: -2.0,
            allow_raw_fallback: true,
            beam_size: 96,
            max_per_state: 6,
            jianpin_min_len: 2,
            english_min_len: 2,
            max_number_len: 16,
            max_single_char_candidates: 12,
            max_word_candidates: 10,
            annotate_mispronunciation: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TypoConfig {
    pub enabled: bool,
    pub fuzzy_enabled: bool,
    pub sub_penalty: f64,
    pub transpose_penalty: f64,
    pub fuzzy_penalty: f64,
    pub max_word_typos: usize,
}

impl Default for TypoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            fuzzy_enabled: false,
            sub_penalty: -6.2,
            transpose_penalty: -5.2,
            fuzzy_penalty: -2.0,
            max_word_typos: 1,
        }
    }
}

fn deserialize_optional_profile_path<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    Ok(opt.unwrap_or_default())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserModelConfig {
    pub enabled: bool,
    /// Path to the active user profile JSON file. Empty string (`""`) or JSON `null`
    /// selects ephemeral in-memory mode (learns in memory only, never persists to disk).
    #[serde(default, deserialize_with = "deserialize_optional_profile_path")]
    pub profile_path: String,
    pub half_life_hours: f64,
    pub uni_weight: f64,
    pub bi_weight: f64,
    pub tri_weight: f64,
    pub max_boost: f64,
}

impl UserModelConfig {
    /// Returns the trimmed profile JSON path when file-backed persistence is configured,
    /// or `None` when running in ephemeral in-memory mode (empty / `null` path).
    pub fn effective_profile_path(&self) -> Option<&str> {
        let trimmed = self.profile_path.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }
}

impl Default for UserModelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            profile_path: "data/user_profile.json".to_string(),
            half_life_hours: 168.0,
            uni_weight: 1.6,
            bi_weight: 2.6,
            tri_weight: 3.6,
            max_boost: 7.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub shuangpin_scheme: String,
    pub custom_shuangpin: Option<ShuangpinScheme>,
    #[serde(default = "default_zh_dicts")]
    pub zh_dicts: Vec<String>,
    #[serde(default = "default_en_dicts")]
    pub en_dicts: Vec<String>,
    #[serde(default = "default_lm_bin")]
    pub lm_bin: Option<String>,
    #[serde(default = "default_char_lm_bin")]
    pub char_lm_bin: Option<String>,
    #[serde(default = "default_corpus_path")]
    pub corpus_path: Option<String>,
    #[serde(default = "default_jianpin_min_freq")]
    pub jianpin_min_freq: u64,
    pub channels: ChannelsConfig,
    pub number_map: HashMap<char, char>,
    pub allow_literal_digits: bool,
    pub symbol_map: HashMap<String, Vec<String>>,
    pub decoder: DecoderConfig,
    #[serde(default)]
    pub typo: TypoConfig,
    #[serde(default)]
    pub user_model: UserModelConfig,
    #[serde(default)]
    pub spatial: SpatialConfig,
    #[serde(default)]
    pub context: ContextConfig,
    #[serde(default)]
    pub dict_packs: DictPacksConfig,
    /// Optional syllable segmentation delimiter inserted between pinyin syllables while composing
    /// (default: `` Some('`') ``, e.g. `` xi`an `` -> `西安` instead of `先`).
    #[serde(default = "default_syllable_separator")]
    pub syllable_separator: Option<char>,
    /// Post-ranking Emoji augmentation settings (Rime-ice / OpenCC style).
    #[serde(default)]
    pub emoji: EmojiConfig,
}

fn default_syllable_separator() -> Option<char> {
    Some('`')
}

fn default_zh_dicts() -> Vec<String> {
    vec![
        "data/rime_ice_zh.tsv".to_string(),
        "data/zh_lexicon.tsv".to_string(),
    ]
}

fn default_en_dicts() -> Vec<String> {
    vec!["data/en_lexicon.tsv".to_string()]
}

fn default_lm_bin() -> Option<String> {
    Some("data/zh_trigram.bin".to_string())
}

fn default_char_lm_bin() -> Option<String> {
    Some("data/zh_char_trigram.bin".to_string())
}

fn default_corpus_path() -> Option<String> {
    Some("data/corpus.txt".to_string())
}

fn default_jianpin_min_freq() -> u64 {
    3000
}

impl Default for EngineConfig {
    fn default() -> Self {
        let mut number_map = HashMap::new();
        for (k, d) in [
            ('q', '1'),
            ('w', '2'),
            ('e', '3'),
            ('r', '4'),
            ('t', '5'),
            ('y', '6'),
            ('u', '7'),
            ('i', '8'),
            ('o', '9'),
            ('p', '0'),
        ] {
            number_map.insert(k, d);
        }

        let mut symbol_map = HashMap::new();
        symbol_map.insert("n".to_string(), vec!["，".to_string()]);
        symbol_map.insert("m".to_string(), vec!["？".to_string()]);
        symbol_map.insert(
            ";".to_string(),
            [
                "，", "。", "？", "！", "：", "；", "、",
                "（", "）", "“", "”", "《", "》", "【", "】",
                "……", "——", "·", "￥", "‘", "’", "「", "」",
                ",", ".", "?", "!", ":", ";",
                "(", ")", "[", "]", "{", "}", "<", ">",
                "\"", "'", "`",
                "/", "\\", "_", "-", "+", "=", "@", "#", "$", "%", "&", "*", "|", "~", "^",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        );
        symbol_map.insert(",".to_string(), vec!["，".into(), "、".into(), ",".into()]);
        symbol_map.insert(".".to_string(), vec!["。".into(), "……".into(), ".".into()]);
        symbol_map.insert("?".to_string(), vec!["？".into(), "?".into()]);
        symbol_map.insert("!".to_string(), vec!["！".into(), "!".into()]);
        symbol_map.insert(":".to_string(), vec!["：".into(), ":".into()]);
        symbol_map.insert("\\".to_string(), vec!["、".into(), "\\".into()]);
        symbol_map.insert("[".to_string(), vec!["【".into(), "「".into(), "[".into()]);
        symbol_map.insert("]".to_string(), vec!["】".into(), "」".into(), "]".into()]);
        symbol_map.insert("(".to_string(), vec!["（".into(), "(".into()]);
        symbol_map.insert(")".to_string(), vec!["）".into(), ")".into()]);
        symbol_map.insert("<".to_string(), vec!["《".into(), "<".into()]);
        symbol_map.insert(">".to_string(), vec!["》".into(), ">".into()]);
        symbol_map.insert("\"".to_string(), vec!["“".into(), "”".into(), "\"".into()]);
        symbol_map.insert("'".to_string(), vec!["‘".into(), "’".into(), "'".into()]);
        symbol_map.insert("^".to_string(), vec!["……".into(), "^".into()]);
        symbol_map.insert("_".to_string(), vec!["——".into(), "_".into()]);
        symbol_map.insert("$".to_string(), vec!["￥".into(), "$".into()]);
        symbol_map.insert("`".to_string(), vec!["·".into(), "`".into()]);

        Self {
            shuangpin_scheme: "xiaohe".to_string(),
            custom_shuangpin: None,
            zh_dicts: default_zh_dicts(),
            en_dicts: default_en_dicts(),
            lm_bin: default_lm_bin(),
            char_lm_bin: default_char_lm_bin(),
            corpus_path: default_corpus_path(),
            jianpin_min_freq: default_jianpin_min_freq(),
            channels: ChannelsConfig::default(),
            number_map,
            allow_literal_digits: true,
            symbol_map,
            decoder: DecoderConfig::default(),
            typo: TypoConfig::default(),
            user_model: UserModelConfig::default(),
            spatial: SpatialConfig::default(),
            context: ContextConfig::default(),
            dict_packs: DictPacksConfig::default(),
            syllable_separator: default_syllable_separator(),
            emoji: EmojiConfig::default(),
        }
    }
}

impl EngineConfig {
    /// Create a pack-neutral empty configuration with no bundled dictionary paths,
    /// LM paths, or key mappings (intended for pack-first host apps like `zime4windows`
    /// that populate assets exclusively from `zime-packs`).
    pub fn empty() -> Self {
        let empty_sp = ShuangpinScheme {
            name: String::new(),
            initials: HashMap::new(),
            finals: HashMap::new(),
            zero_initial: HashMap::new(),
        };
        let empty_layout = crate::input::KeyboardLayout {
            name: String::new(),
            unit_x: 0.10,
            unit_y: 0.30,
            keys: Vec::new(),
        };
        Self {
            shuangpin_scheme: String::new(),
            custom_shuangpin: Some(empty_sp),
            zh_dicts: Vec::new(),
            en_dicts: Vec::new(),
            lm_bin: None,
            char_lm_bin: None,
            corpus_path: None,
            jianpin_min_freq: default_jianpin_min_freq(),
            channels: ChannelsConfig::default(),
            number_map: HashMap::new(),
            allow_literal_digits: true,
            symbol_map: HashMap::new(),
            decoder: DecoderConfig::default(),
            typo: TypoConfig::default(),
            user_model: UserModelConfig {
                profile_path: String::new(),
                ..UserModelConfig::default()
            },
            spatial: SpatialConfig {
                layout_name: String::new(),
                custom_layout: Some(empty_layout),
                ..SpatialConfig::default()
            },
            context: ContextConfig::default(),
            dict_packs: DictPacksConfig::default(),
            syllable_separator: default_syllable_separator(),
            emoji: EmojiConfig::default(),
        }
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("无法读取配置文件 {}: {}", path.display(), e))?;
        serde_json::from_str(&content)
            .map_err(|e| format!("解析配置文件 {} 失败: {}", path.display(), e))
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let content = serde_json::to_string_pretty(self)
            .map_err(|e| format!("序列化配置失败: {}", e))?;
        fs::write(path, content)
            .map_err(|e| format!("写入配置文件 {} 失败: {}", path.display(), e))
    }

    pub fn active_shuangpin(&self) -> ShuangpinScheme {
        if let Some(custom) = &self.custom_shuangpin {
            return custom.clone();
        }
        ShuangpinScheme::by_name(&self.shuangpin_scheme).unwrap_or_else(ShuangpinScheme::xiaohe)
    }
}
