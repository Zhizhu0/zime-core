use crate::config::ShuangpinScheme;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const RAW_SYLLABLES: &str = "
a ai an ang ao
ba bai ban bang bao bei ben beng bi bian biao bie bin bing bo bu
ca cai can cang cao ce cen ceng cha chai chan chang chao che chen cheng chi chong chou chu chua chuai chuan chuang chui chun chuo ci cong cou cu cuan cui cun cuo
da dai dan dang dao de dei den deng di dia dian diao die ding diu dong dou du duan dui dun duo
e ei en eng er
fa fan fang fei fen feng fo fou fu
ga gai gan gang gao ge gei gen geng gong gou gu gua guai guan guang gui gun guo
ha hai han hang hao he hei hen heng hong hou hu hua huai huan huang hui hun huo
ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun
ka kai kan kang kao ke kei ken keng kong kou ku kua kuai kuan kuang kui kun kuo
la lai lan lang lao le lei leng li lia lian liang liao lie lin ling liu lo long lou lu luan lun luo lv lve
ma mai man mang mao me mei men meng mi mian miao mie min ming miu mo mou mu
na nai nan nang nao ne nei nen neng ni nian niang niao nie nin ning niu nong nou nu nuan nun nuo nv nve
o ou
pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu
qi qia qian qiang qiao qie qin qing qiong qiu qu quan que qun
ran rang rao re ren reng ri rong rou ru rua ruan rui run ruo
sa sai san sang sao se sen seng sha shai shan shang shao she shei shen sheng shi shou shu shua shuai shuan shuang shui shun shuo si song sou su suan sui sun suo
ta tai tan tang tao te tei teng ti tian tiao tie ting tong tou tu tuan tui tun tuo
wa wai wan wang wei wen weng wo wu
xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun
ya yan yang yao ye yi yin ying yo yong you yu yuan yue yun
za zai zan zang zao ze zei zen zeng zha zhai zhan zhang zhao zhe zhei zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui zun zuo
";

struct SyllableTable {
    set: HashSet<&'static str>,
    prefixes: HashSet<String>,
    to_id: HashMap<&'static str, u16>,
    from_id: Vec<&'static str>,
    /// Letter `'a'..='z'` -> all Mandarin syllable IDs starting with that letter (for Quanpin 1-key initial)
    by_first_letter: [Vec<u16>; 26],
}

static SYLLABLE_TABLE: OnceLock<SyllableTable> = OnceLock::new();

/// Extract the canonical Mandarin initial of a normalized syllable (e.g. "shi" -> "sh", "si" -> "s", "ai" -> "").
pub fn mandarin_initial(syl: &str) -> &'static str {
    if syl.starts_with("zh") {
        "zh"
    } else if syl.starts_with("ch") {
        "ch"
    } else if syl.starts_with("sh") {
        "sh"
    } else {
        match syl.as_bytes().first().copied() {
            Some(b'b') => "b",
            Some(b'p') => "p",
            Some(b'm') => "m",
            Some(b'f') => "f",
            Some(b'd') => "d",
            Some(b't') => "t",
            Some(b'n') => "n",
            Some(b'l') => "l",
            Some(b'g') => "g",
            Some(b'k') => "k",
            Some(b'h') => "h",
            Some(b'j') => "j",
            Some(b'q') => "q",
            Some(b'x') => "x",
            Some(b'r') => "r",
            Some(b'z') => "z",
            Some(b'c') => "c",
            Some(b's') => "s",
            Some(b'y') => "y",
            Some(b'w') => "w",
            _ => "",
        }
    }
}

fn table() -> &'static SyllableTable {
    SYLLABLE_TABLE.get_or_init(|| {
        let mut set = HashSet::new();
        let mut prefixes = HashSet::new();
        let mut to_id = HashMap::new();
        let mut from_id = Vec::new();
        let mut by_first_letter: [Vec<u16>; 26] = std::array::from_fn(|_| Vec::new());
        for syl in RAW_SYLLABLES.split_whitespace() {
            if set.insert(syl) {
                let id = from_id.len() as u16;
                to_id.insert(syl, id);
                from_id.push(syl);
                if let Some(&b) = syl.as_bytes().first() {
                    if b.is_ascii_lowercase() {
                        by_first_letter[(b - b'a') as usize].push(id);
                    }
                }
                for end in 1..=syl.len() {
                    prefixes.insert(syl[..end].to_string());
                }
            }
        }
        for alias in ["nue", "lue"] {
            for end in 1..=alias.len() {
                prefixes.insert(alias[..end].to_string());
            }
        }
        SyllableTable {
            set,
            prefixes,
            to_id,
            from_id,
            by_first_letter,
        }
    })
}

pub fn quanpin_initial_syllable_ids(key: char) -> &'static [u16] {
    let lower = key.to_ascii_lowercase();
    if lower.is_ascii_lowercase() {
        &table().by_first_letter[(lower as u8 - b'a') as usize]
    } else {
        &[]
    }
}

pub fn valid_syllables() -> &'static HashSet<&'static str> {
    &table().set
}

pub fn is_syllable_prefix(prefix: &str) -> bool {
    table().prefixes.contains(prefix)
}

pub fn syllable_count() -> usize {
    table().from_id.len()
}

pub fn syllable_to_id(s: &str) -> Option<u16> {
    let norm = match s {
        "nue" => "nve",
        "lue" => "lve",
        other => other,
    };
    table().to_id.get(norm).copied()
}

/// Returns `true` when `ch` alone forms a complete single-letter Mandarin syllable (e.g. `a`, `e`, `o`).
#[inline]
pub fn is_complete_single_letter_syllable(ch: char) -> bool {
    let b = ch.to_ascii_lowercase() as u8;
    if !b.is_ascii_lowercase() {
        return false;
    }
    let buf = [b];
    std::str::from_utf8(&buf)
        .ok()
        .and_then(syllable_to_id)
        .is_some()
}

pub fn id_to_syllable(id: u16) -> Option<&'static str> {
    table().from_id.get(id as usize).copied()
}

pub fn is_valid_syllable(s: &str) -> bool {
    valid_syllables().contains(s)
}

pub fn normalize_syllable(s: &str) -> String {
    let lower = s.trim().to_ascii_lowercase().replace('ü', "v");
    match lower.as_str() {
        "nue" => "nve".to_string(),
        "lue" => "lve".to_string(),
        _ => lower,
    }
}

pub fn syllable_initial_char(syl: &str) -> Option<char> {
    syl.chars().next()
}

/// Fast O(1) lookup decoder for any configurable Shuangpin scheme
#[derive(Debug, Clone)]
pub struct ShuangpinDecoder {
    scheme: ShuangpinScheme,
    pair_cache: HashMap<(char, char), Vec<String>>,
    pair_id_cache: HashMap<(char, char), Vec<u16>>,
    /// Reverse lookup: Mandarin syllable ID -> canonical 2-key Shuangpin sequence.
    encode_id_cache: HashMap<u16, (char, char)>,
    /// Single initial key (`'a'..='z'`) -> all Mandarin syllable IDs matching that key in this Shuangpin scheme
    initial_key_syls: [Vec<u16>; 26],
}

impl ShuangpinDecoder {
    pub fn new(scheme: ShuangpinScheme) -> Self {
        let mut pair_cache: HashMap<(char, char), Vec<String>> = HashMap::new();
        let mut pair_id_cache: HashMap<(char, char), Vec<u16>> = HashMap::new();
        let mut encode_id_cache: HashMap<u16, (char, char)> = HashMap::new();
        let mut initial_key_syls: [Vec<u16>; 26] = std::array::from_fn(|_| Vec::new());

        // 1. Register explicit zero-initial mappings (e.g. "aa" -> "a", "ah" -> "ang")
        let mut zero_entries: Vec<(&String, &String)> = scheme.zero_initial.iter().collect();
        zero_entries.sort_by(|a, b| a.0.cmp(b.0));
        for (seq, syl) in zero_entries {
            let mut it = seq.chars();
            if let (Some(a), Some(b), None) = (it.next(), it.next(), it.next()) {
                let norm = normalize_syllable(syl);
                if let Some(id) = syllable_to_id(&norm) {
                    let key = (a.to_ascii_lowercase(), b.to_ascii_lowercase());
                    let ids = pair_id_cache.entry(key).or_default();
                    if !ids.contains(&id) {
                        ids.push(id);
                        pair_cache.entry(key).or_default().push(norm);
                    }
                    encode_id_cache.entry(id).or_insert(key);
                }
            }
        }

        // 2. Register all (initial_key, final_key) combinations that form valid Mandarin syllables
        let mut init_entries: Vec<(&char, &String)> = scheme.initials.iter().collect();
        init_entries.sort_by_key(|(k, _)| **k);
        let mut fin_entries: Vec<(&char, &Vec<String>)> = scheme.finals.iter().collect();
        fin_entries.sort_by_key(|(k, _)| **k);
        for (&ik, init_str) in init_entries {
            for (&fk, final_list) in &fin_entries {
                for fin_str in *final_list {
                    let candidate = normalize_syllable(&format!("{}{}", init_str, fin_str));
                    if let Some(id) = syllable_to_id(&candidate) {
                        let key = (ik.to_ascii_lowercase(), fk.to_ascii_lowercase());
                        let ids = pair_id_cache.entry(key).or_default();
                        if !ids.contains(&id) {
                            ids.push(id);
                            pair_cache.entry(key).or_default().push(candidate);
                        }
                        encode_id_cache.entry(id).or_insert(key);
                    }
                }
            }
        }

        // 3. Precompute 1-key initial syllable sets for single-letter Chinese output
        let tbl = table();
        for ch in 'a'..='z' {
            let slot = (ch as u8 - b'a') as usize;
            let mut list: Vec<u16> = Vec::new();
            if let Some(init_str) = scheme.initials.get(&ch) {
                for (id, &syl) in tbl.from_id.iter().enumerate() {
                    if mandarin_initial(syl) == init_str.as_str() {
                        list.push(id as u16);
                    }
                }
            }
            // Include zero-initial syllables whose first key in `scheme.zero_initial` is `ch`
            for (seq, syl) in &scheme.zero_initial {
                if seq.chars().next().map(|c| c.to_ascii_lowercase()) == Some(ch) {
                    let norm = normalize_syllable(syl);
                    if let Some(id) = syllable_to_id(&norm) {
                        if !list.contains(&id) {
                            list.push(id);
                        }
                    }
                }
            }
            initial_key_syls[slot] = list;
        }

        Self {
            scheme,
            pair_cache,
            pair_id_cache,
            encode_id_cache,
            initial_key_syls,
        }
    }

    /// Return all Mandarin syllable IDs whose Shuangpin initial key is `key` (e.g. Xiaohe `'u'` -> `sh*`, `'v'` -> `zh*`, `'w'` -> `w*`).
    pub fn initial_key_syllable_ids(&self, key: char) -> &[u16] {
        let lower = key.to_ascii_lowercase();
        if lower.is_ascii_lowercase() {
            &self.initial_key_syls[(lower as u8 - b'a') as usize]
        } else {
            &[]
        }
    }

    pub fn scheme(&self) -> &ShuangpinScheme {
        &self.scheme
    }

    /// Returns `true` if a non-empty Shuangpin scheme is loaded (false on fresh install with `EngineConfig::empty()`).
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.scheme.initials.is_empty()
    }

    pub fn decode_pair(&self, a: char, b: char) -> &[String] {
        self.pair_cache
            .get(&(a.to_ascii_lowercase(), b.to_ascii_lowercase()))
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn decode_pair_ids(&self, a: char, b: char) -> &[u16] {
        self.pair_id_cache
            .get(&(a.to_ascii_lowercase(), b.to_ascii_lowercase()))
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Encode a Mandarin syllable ID into its canonical 2-key Shuangpin sequence.
    pub fn encode_syllable(&self, syl_id: u16) -> Option<(char, char)> {
        self.encode_id_cache.get(&syl_id).copied()
    }
}

/// Match all valid Quanpin syllable IDs starting at `pos` in `lower_chars` (length 1..=6)
pub fn match_quanpin_ids_at(lower_chars: &[char], pos: usize) -> Vec<(u16, usize)> {
    let mut results = Vec::new();
    let max_len = (lower_chars.len() - pos).min(6);
    let mut buf = [0u8; 6];

    for len in 1..=max_len {
        let ch = lower_chars[pos + len - 1];
        if !ch.is_ascii_lowercase() {
            break;
        }
        buf[len - 1] = ch as u8;
        if let Ok(s) = std::str::from_utf8(&buf[..len]) {
            if let Some(id) = syllable_to_id(s) {
                results.push((id, len));
            }
        }
    }
    results
}
