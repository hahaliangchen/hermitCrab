//! Real Dirty `《史记》` Raw Long-Paragraph Cold-Water Stress Suite (RS-1 to RS-4)
//!
//! Zero toy templates, zero hand-coded relation keywords, zero `"的"`/`"被"` rules!
//! Loads the REAL `data/shiji/units/shiji_units_merged_173.jsonl` directly from disk
//! (official disjoint splits: `train = 119 groups`, `dev = 27 groups`, `test = 27 groups`,
//! spanning 6 historical eras and 12 real relation types buried inside 100-250 char raw quotes!).
//!
//! 4 Brutally Honest Real-World Tests:
//!   - RS-1: Official `train -> unseen dev+test` blind surface-order relation extraction via V2
//!           Outer `64x64` character-level block (`[left_ctx, SLOT_1, gap, SLOT_2, right_ctx]`)
//!           + Real `《史记》` background noise rejection + Automatic Inner `8x8` Reverse Recovery!
//!           Prints full per-relation breakdown AND exact real failure quotes!
//!   - RS-2: Cross-Frozen-Block Multi-Hop Bridging + Real `《史记》` Alias Transfer & Timeline Flips:
//!           (a) Real `test` sentence `"楚怀王的长子顷襄王即位，让他的弟弟子兰做了令尹"` across
//!               frozen Kinship Block (`B0`) -> entity bridge `子兰` -> frozen Title/Appoint Block (`B1`)!
//!           (b) Real `dev/test` `"项羽又叫项籍"` + `"项籍被任用为大将"` (`ALIAS = M_己` transfer -> `项羽->大将`)!
//!           (c) Real `dev` `"灌婴"` 吕氏之乱 timeline flip (`t=1 吕禄任命灌婴为大将` -> `t=2 荥阳倒戈联手周勃诛吕`)!
//!   - RS-3: 100% Unsupervised Open Relation Discovery via "去成分找不同" on REAL `《史记》` Clauses
//!           (ZERO relation labels during discovery! Unseals true labels ONLY for honest purity audit!).
//!   - RS-4: Streaming 6-Unit Real `《史记》` Ingestion with Live Automatic Crowding Monitor (`cos > 0.22`)
//!           + `0-bit` Freeze Expansion + Outer QK Block Routing Audit!

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const S: usize = 8;
const D: usize = 64;
const RADIAL_CAP: f64 = 8.0;
const B1_CEIL: f64 = -0.05;
const SUPPRESS_EPS: f64 = 0.25;
const TARGET_NORM: f64 = 2.2;

const CTX_TAU: f64 = 0.55;
const CTX_MASS_FLOOR: f64 = 0.05;
const CTX_GAMMA: f64 = 2.8;
const ROCKET_TAU: f64 = 0.32;
const ROCKET_ALPHA: f64 = 0.62;
const ROCKET_BETA: f64 = 3.2;
const ROCKET_RMAX: f64 = 3.0;

type Mat8 = [[f64; S]; S];
type Vec64 = [f64; D];

// ============================================================================
// Deterministic PRNG & 64D / 8x8 Core Math
// ============================================================================
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
    fn vec64(&mut self, scale: f64) -> Vec64 {
        let mut v = [0.0; D];
        let mut n2 = 0.0;
        for x in &mut v {
            *x = self.next_signed();
            n2 += *x * *x;
        }
        let inv = scale / n2.sqrt().max(1e-12);
        for x in &mut v {
            *x *= inv;
        }
        v
    }
    fn mat64(&mut self, scale: f64) -> [[f64; D]; D] {
        let mut m = [[0.0; D]; D];
        for row in &mut m {
            for cell in row {
                *cell = self.next_signed() * scale;
            }
        }
        m
    }
    fn mat8(&mut self, target_frob: f64) -> Mat8 {
        let mut m = [[0.0; S]; S];
        let mut n2 = 0.0;
        for row in &mut m {
            for cell in row {
                *cell = self.next_signed();
                n2 += *cell * *cell;
            }
        }
        let inv = target_frob / n2.sqrt().max(1e-12);
        for row in &mut m {
            for cell in row {
                *cell *= inv;
            }
        }
        m
    }
}

fn dot64(a: &Vec64, b: &Vec64) -> f64 {
    let mut s = 0.0;
    for i in 0..D {
        s += a[i] * b[i];
    }
    s
}

fn norm64(a: &Vec64) -> f64 {
    dot64(a, a).sqrt()
}

fn cosine64(a: &Vec64, b: &Vec64) -> f64 {
    let na = norm64(a);
    let nb = norm64(b);
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    dot64(a, b) / (na * nb)
}

fn suppress_vec64(v: &Vec64) -> (Vec64, f64) {
    let denom = (SUPPRESS_EPS * SUPPRESS_EPS + dot64(v, v)).sqrt();
    let inv = 1.0 / denom;
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = v[i] * inv;
    }
    (out, denom)
}

fn mat8_eye() -> Mat8 {
    let mut m = [[0.0; S]; S];
    for i in 0..S {
        m[i][i] = 1.0;
    }
    m
}

fn mat8_mul(a: &Mat8, b: &Mat8) -> Mat8 {
    let mut c = [[0.0; S]; S];
    for i in 0..S {
        for k in 0..S {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..S {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn mat8_mul_bt(a: &Mat8, b: &Mat8) -> Mat8 {
    let mut c = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            let mut s = 0.0;
            for k in 0..S {
                s += a[i][k] * b[j][k];
            }
            c[i][j] = s;
        }
    }
    c
}

fn mat8_at_mul(a: &Mat8, b: &Mat8) -> Mat8 {
    let mut c = [[0.0; S]; S];
    for i in 0..S {
        for k in 0..S {
            let aki = a[k][i];
            if aki == 0.0 {
                continue;
            }
            for j in 0..S {
                c[i][j] += aki * b[k][j];
            }
        }
    }
    c
}

fn mat8_frob2(a: &Mat8) -> f64 {
    let mut s = 0.0;
    for i in 0..S {
        for j in 0..S {
            s += a[i][j] * a[i][j];
        }
    }
    s
}

fn mat8_frob(a: &Mat8) -> f64 {
    mat8_frob2(a).sqrt()
}

fn mat8_inner(a: &Mat8, b: &Mat8) -> f64 {
    let mut s = 0.0;
    for i in 0..S {
        for j in 0..S {
            s += a[i][j] * b[i][j];
        }
    }
    s
}

fn mat8_to_vec64(m: &Mat8) -> Vec64 {
    let mut v = [0.0; D];
    for i in 0..S {
        for j in 0..S {
            v[i * S + j] = m[i][j];
        }
    }
    v
}

fn vec64_to_mat8(v: &Vec64) -> Mat8 {
    let mut m = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            m[i][j] = v[i * S + j];
        }
    }
    m
}

fn suppress_mat8(m: &Mat8) -> (Mat8, f64) {
    let denom = (SUPPRESS_EPS * SUPPRESS_EPS + mat8_frob2(m)).sqrt();
    let inv = 1.0 / denom;
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] * inv;
        }
    }
    (out, denom)
}

fn suppress_mat8_backward(m: &Mat8, denom: f64, g_out: &Mat8) -> Mat8 {
    let dot_gm = mat8_inner(g_out, m);
    let inv_d = 1.0 / denom;
    let coeff = dot_gm * inv_d * inv_d * inv_d;
    let mut dm = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            dm[i][j] = g_out[i][j] * inv_d - coeff * m[i][j];
        }
    }
    dm
}

fn soft_cap_mat8(m: &Mat8, r_max: f64) -> Mat8 {
    let f2 = mat8_frob2(m);
    let inv = 1.0 / (1.0 + f2 / (r_max * r_max)).sqrt();
    let mut out = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            out[i][j] = m[i][j] * inv;
        }
    }
    out
}

fn checksum_f64_slice(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        h ^= x.to_bits();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ============================================================================
// Real Shiji 173-Unit JSONL Loader (Zero Synthetic Data!)
// ============================================================================
#[derive(Clone, Debug)]
struct RealShijiSurfaceFact {
    split: String,
    unit_id: String,
    rel_type: String,
    e1: String,
    e2: String,
    left_ctx: String,
    gap: String,
    right_ctx: String,
    snippet: String,
    _full_quote: String,
}

fn shiji_173_path() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop(); // workspace root
    p.push("data/shiji/units/shiji_units_merged_173.jsonl");
    p
}

fn find_all_char_matches(hay: &[char], needle: &[char]) -> Vec<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..=(hay.len() - needle.len()) {
        if hay[i..i + needle.len()] == needle[..] {
            out.push(i);
        }
    }
    out
}

/// Load real `《史记》` facts in STRICT surface left-to-right order (`pos(E1) < pos(E2)`),
/// PLUS real background noise clauses sliced from sentences in the exact same `《史记》` paragraphs
/// that contain neither `E1` nor `E2`!
fn load_real_shiji_173() -> (Vec<RealShijiSurfaceFact>, Vec<(String, String)>) {
    let path = shiji_173_path();
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));

    let mut surface_facts = Vec::new();
    let mut seen_key = FxHashSet::default();
    let mut bg_noise: Vec<(String, String)> = Vec::new(); // (split, clause)
    let mut seen_bg = FxHashSet::default();

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).expect("valid jsonl row");
        let split = v["split"].as_str().unwrap_or("").to_string();
        let unit_id = v["unit_id"].as_str().unwrap_or("").to_string();
        let Some(facts) = v["facts"].as_array() else { continue };

        // Collect all mentioned entities in this group so background noise sentences are strictly clean!
        let mut group_entities: Vec<String> = Vec::new();
        for f in facts {
            let roles = &f["roles"];
            for key in &["subject", "object", "actor", "recipient", "title"] {
                if let Some(s) = roles[*key].as_str() {
                    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
                    if !clean.is_empty() {
                        group_entities.push(clean);
                    }
                }
            }
        }

        for f in facts {
            let rt = f["relation_type"].as_str().unwrap_or("").to_string();
            let roles = &f["roles"];
            let a_raw = roles["subject"]
                .as_str()
                .or_else(|| roles["actor"].as_str())
                .unwrap_or("");
            let b_raw = roles["object"]
                .as_str()
                .or_else(|| roles["recipient"].as_str())
                .unwrap_or("");
            let q_raw = f["evidence"]["quote"].as_str().unwrap_or("");
            let a: Vec<char> = a_raw.chars().filter(|c| !c.is_whitespace()).collect();
            let b: Vec<char> = b_raw.chars().filter(|c| !c.is_whitespace()).collect();
            let q: Vec<char> = q_raw.chars().filter(|c| !c.is_whitespace()).collect();
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let pa = find_all_char_matches(&q, &a);
            let pb = find_all_char_matches(&q, &b);
            // Closest pair where `a` strictly precedes `b` (true surface left-to-right `E1 -> E2`!)
            let mut best: Option<(usize, usize, usize)> = None;
            for &ia in &pa {
                for &ib in &pb {
                    if ia + a.len() <= ib {
                        let gap_len = ib - (ia + a.len());
                        if best.map_or(true, |cur| gap_len < cur.0) {
                            best = Some((gap_len, ia, ib));
                        }
                    }
                }
            }
            // Only keep genuine forward surface occurrences (within 20 chars) where `a` actually precedes `b`!
            if let Some((gap_len, ia, ib)) = best {
                if gap_len <= 20 {
                    let e1: String = a.iter().collect();
                    let e2: String = b.iter().collect();
                    let dedup_key = format!("{}|{}|{}|{}", split, rt, e1, e2);
                    if seen_key.insert(dedup_key) {
                        // Stop left/right context cleanly at sentence/clause punctuation so unrelated
                        // neighboring clauses cannot drown the true relational span `[SLOT_1 .. SLOT_2]`!
                        let is_punct = |ch: char| matches!(ch, '。' | '，' | '；' | '！' | '？' | '：' | '“' | '”');
                        let mut l_start = ia;
                        while l_start > ia.saturating_sub(4) && !is_punct(q[l_start - 1]) {
                            l_start -= 1;
                        }
                        let mut r_end = ib + b.len();
                        let r_lim = (ib + b.len() + 10).min(q.len());
                        while r_end < r_lim && !is_punct(q[r_end]) {
                            r_end += 1;
                        }
                        let left_ctx: String = q[l_start..ia].iter().collect();
                        let gap: String = q[ia + a.len()..ib].iter().collect();
                        let right_ctx: String = q[ib + b.len()..r_end].iter().collect();
                        let snippet: String = q[ia.saturating_sub(4)..(ib + b.len() + 8).min(q.len())].iter().collect();
                        surface_facts.push(RealShijiSurfaceFact {
                            split: split.clone(),
                            unit_id: unit_id.clone(),
                            rel_type: rt,
                            e1,
                            e2,
                            left_ctx,
                            gap,
                            right_ctx,
                            snippet,
                            _full_quote: q.iter().collect(),
                        });
                    }
                }
            }

            // Mine real background noise clauses from the SAME quote that contain NO group entity!
            let q_str: String = q.iter().collect();
            for clause in q_str.split(|c| matches!(c, '。' | '！' | '？' | '；')) {
                let cl = clause.trim();
                let cl_len = cl.chars().count();
                if cl_len < 8 || cl_len > 28 {
                    continue;
                }
                if group_entities.iter().any(|e| cl.contains(e.as_str())) {
                    continue;
                }
                let bg_key = format!("{}|{}", split, cl);
                if seen_bg.insert(bg_key) {
                    bg_noise.push((split.clone(), cl.to_string()));
                }
            }
        }
    }
    (surface_facts, bg_noise)
}

// ============================================================================
// Character-Level Open Vocab + V2 Outer 64x64 Block (Zero External Dictionary!)
// ============================================================================
struct CharVocab {
    tok_to_id: FxHashMap<String, usize>,
    id_to_tok: Vec<String>,
    slot1_id: usize,
    slot2_id: usize,
}

impl CharVocab {
    fn new() -> Self {
        let mut v = Self {
            tok_to_id: FxHashMap::default(),
            id_to_tok: Vec::new(),
            slot1_id: 0,
            slot2_id: 1,
        };
        v.slot1_id = v.intern("<SLOT1>");
        v.slot2_id = v.intern("<SLOT2>");
        v
    }
    fn intern(&mut self, tok: &str) -> usize {
        if let Some(&id) = self.tok_to_id.get(tok) {
            return id;
        }
        let id = self.id_to_tok.len();
        self.tok_to_id.insert(tok.to_string(), id);
        self.id_to_tok.push(tok.to_string());
        id
    }
    fn intern_chars(&mut self, text: &str) {
        for ch in text.chars() {
            if !ch.is_whitespace() {
                self.intern(&ch.to_string());
            }
        }
    }
    /// Encode `[left_ctx, SLOT_1, gap, SLOT_2, right_ctx]` + return `(tokens, pos_slot1, pos_slot2)`.
    fn encode_pair_window(&self, left: &str, gap: &str, right: &str) -> (Vec<Option<usize>>, usize, usize) {
        let mut out = Vec::new();
        for ch in left.chars() {
            out.push(self.tok_to_id.get(&ch.to_string()).copied());
        }
        let p1 = out.len();
        out.push(Some(self.slot1_id));
        for ch in gap.chars() {
            out.push(self.tok_to_id.get(&ch.to_string()).copied());
        }
        let p2 = out.len();
        out.push(Some(self.slot2_id));
        for ch in right.chars() {
            out.push(self.tok_to_id.get(&ch.to_string()).copied());
        }
        (out, p1, p2)
    }
    /// Encode a real background noise clause with varied non-adjacent pseudo-slot gaps (`1..=5`)
    /// so `OuterBlock64` learns that arbitrary non-relation spans between SLOT_1 & SLOT_2 must stay silent!
    fn encode_noise_clause_var(&self, clause: &str, gap_span: usize) -> (Vec<Option<usize>>, usize, usize) {
        let chars: Vec<char> = clause.chars().collect();
        let n = chars.len();
        let g = gap_span.max(1).min(n.saturating_sub(2).max(1));
        let i1 = (n / 4).min(n.saturating_sub(g + 1));
        let i2 = (i1 + g).min(n.saturating_sub(1));
        let mut out = Vec::with_capacity(n + 2);
        let mut p1 = 0;
        let mut p2 = 0;
        for (i, ch) in chars.iter().enumerate() {
            if i == i1 {
                p1 = out.len();
                out.push(Some(self.slot1_id));
            }
            if i == i2 {
                p2 = out.len();
                out.push(Some(self.slot2_id));
            }
            out.push(self.tok_to_id.get(&ch.to_string()).copied());
        }
        if p2 <= p1 {
            p2 = out.len();
            out.push(Some(self.slot2_id));
        }
        (out, p1, p2)
    }
    fn encode_noise_clause(&self, clause: &str) -> (Vec<Option<usize>>, usize, usize) {
        self.encode_noise_clause_var(clause, 3)
    }
}

struct OuterBlock64 {
    w_self: [[f64; D]; D],
    w_l: [[f64; D]; D],
    w_r: [[f64; D]; D],
    b_1: Vec64,
    m_2: [[f64; D]; D],
    frozen_checksum: Option<u64>,
}

impl OuterBlock64 {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        Self {
            w_self: rng.mat64(0.42),
            w_l: rng.mat64(0.30),
            w_r: rng.mat64(0.30),
            b_1: [-0.10; D],
            m_2: rng.mat64(0.24),
            frozen_checksum: None,
        }
    }
    fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(D * D * 4 + D);
        for row in &self.w_self {
            flat.extend_from_slice(row);
        }
        for row in &self.w_l {
            flat.extend_from_slice(row);
        }
        for row in &self.w_r {
            flat.extend_from_slice(row);
        }
        for row in &self.m_2 {
            flat.extend_from_slice(row);
        }
        flat.extend_from_slice(&self.b_1);
        checksum_f64_slice(&flat)
    }
    fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }
    fn verify_frozen_0bit(&self) -> bool {
        self.frozen_checksum == Some(self.checksum())
    }
    fn forward(
        &self,
        embs: &[Vec64],
        toks: &[Option<usize>],
        p1: usize,
        p2: usize,
    ) -> (Vec<Vec64>, Vec<Vec64>, Vec<Vec64>, Vec<Vec64>, Vec64, f64, f64, Vec64, Vec64) {
        let n = toks.len();
        let mut xs = Vec::with_capacity(n);
        for &opt in toks {
            xs.push(opt.and_then(|id| embs.get(id).copied()).unwrap_or([0.0; D]));
        }
        let mut ls = vec![[0.0; D]; n];
        let mut rs = vec![[0.0; D]; n];
        // Sharp relative proximity decay (0.55 per char):
        //   - Immediate adjacency (`gap = 0`, e.g. `丞相李斯`): weight = 1.00
        //   - 3-char gap (`在这九年后...`): weight = 0.55^3 = 0.166 (6x dropoff, blocks `TITLE_OF` leakage!)
        for t in 1..n {
            for j in 0..D {
                ls[t][j] = 0.55 * ls[t - 1][j] + xs[t - 1][j];
            }
        }
        if n >= 2 {
            for t in (0..n - 1).rev() {
                for j in 0..D {
                    rs[t][j] = 0.55 * rs[t + 1][j] + xs[t + 1][j];
                }
            }
        }
        let mut zs = vec![[0.0; D]; n];
        let mut h = [0.0; D];
        // Architectural Focus ("聚焦关系跨度"): ONLY tokens inside `[SLOT_1 ..= SLOT_2]`
        // fire ReLU² into `h` (while `L[p1]` and `R[p2]` still carry decaying left/right clause context!).
        // Prevents 12 random neighboring-clause chars from drowning a 2-char relation bridge like `又叫` / `的儿子`!
        let lo = p1.min(n.saturating_sub(1));
        let hi = p2.min(n.saturating_sub(1));
        for t in lo..=hi {
            if toks[t].is_none() {
                continue;
            }
            for i in 0..D {
                let mut acc = self.b_1[i];
                for j in 0..D {
                    acc += self.w_self[i][j] * xs[t][j]
                        + self.w_l[i][j] * ls[t][j]
                        + self.w_r[i][j] * rs[t][j];
                }
                zs[t][i] = acc;
                if acc > 0.0 {
                    h[i] += acc * acc;
                }
            }
        }
        let r_h = norm64(&h);
        let (s_h, h_s) = if r_h > 1e-12 {
            let s = 1.0 / (1.0 + r_h / RADIAL_CAP);
            let mut out = [0.0; D];
            for i in 0..D {
                out[i] = s * h[i];
            }
            (s, out)
        } else {
            (1.0, [0.0; D])
        };
        let mut y_hat = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.m_2[i][j] * h_s[j];
            }
            y_hat[i] = acc;
        }
        (xs, ls, rs, zs, h, r_h, s_h, h_s, y_hat)
    }

    fn encode(&self, embs: &[Vec64], input: &(Vec<Option<usize>>, usize, usize)) -> Vec64 {
        self.forward(embs, &input.0, input.1, input.2).8
    }

    fn train(
        &mut self,
        embs: &mut [Vec64],
        update_embs: bool,
        samples: &[((Vec<Option<usize>>, usize, usize), Option<Vec64>, f64)],
        steps: usize,
        lr: f64,
    ) {
        assert!(self.frozen_checksum.is_none());
        for _ in 0..steps {
            let mut d_ws = [[0.0; D]; D];
            let mut d_wl = [[0.0; D]; D];
            let mut d_wr = [[0.0; D]; D];
            let mut d_b1 = [0.0; D];
            let mut d_m2 = [[0.0; D]; D];
            let mut d_emb: FxHashMap<usize, Vec64> = FxHashMap::default();
            for ((toks, p1, p2), tgt_opt, wt) in samples {
                let (xs, ls, rs, zs, h, r_h, s_h, h_s, y_hat) = self.forward(embs, toks, *p1, *p2);
                let mut d_y = [0.0; D];
                match tgt_opt {
                    Some(t) => {
                        for i in 0..D {
                            d_y[i] = *wt * (y_hat[i] - t[i]);
                        }
                    }
                    None => {
                        for i in 0..D {
                            d_y[i] = *wt * 0.75 * y_hat[i];
                        }
                    }
                }
                let mut d_hs = [0.0; D];
                for i in 0..D {
                    let dy = d_y[i];
                    if dy == 0.0 {
                        continue;
                    }
                    for j in 0..D {
                        d_m2[i][j] += dy * h_s[j];
                        d_hs[j] += self.m_2[i][j] * dy;
                    }
                }
                let mut d_h = [0.0; D];
                if r_h > 1e-12 {
                    let coeff = (s_h * s_h * dot64(&d_hs, &h)) / (RADIAL_CAP * r_h);
                    for i in 0..D {
                        d_h[i] = s_h * d_hs[i] - coeff * h[i];
                    }
                }
                let n = xs.len();
                let mut d_x = vec![[0.0; D]; n];
                let mut d_l = vec![[0.0; D]; n];
                let mut d_r = vec![[0.0; D]; n];
                let lo = (*p1).min(n.saturating_sub(1));
                let hi = (*p2).min(n.saturating_sub(1));
                for t in lo..=hi {
                    if toks[t].is_none() {
                        continue;
                    }
                    let mut d_z = [0.0; D];
                    for i in 0..D {
                        if zs[t][i] > 0.0 {
                            d_z[i] = 2.0 * zs[t][i] * d_h[i];
                            d_b1[i] += d_z[i];
                        }
                    }
                    for i in 0..D {
                        let dz = d_z[i];
                        if dz == 0.0 {
                            continue;
                        }
                        for j in 0..D {
                            d_ws[i][j] += dz * xs[t][j];
                            d_wl[i][j] += dz * ls[t][j];
                            d_wr[i][j] += dz * rs[t][j];
                            if update_embs {
                                d_x[t][j] += self.w_self[i][j] * dz;
                                d_l[t][j] += self.w_l[i][j] * dz;
                                d_r[t][j] += self.w_r[i][j] * dz;
                            }
                        }
                    }
                }
                if update_embs {
                    let mut sdl = vec![[0.0; D]; n];
                    if n >= 2 {
                        for k in (0..n - 1).rev() {
                            for j in 0..D {
                                sdl[k][j] = 0.55 * sdl[k + 1][j] + d_l[k + 1][j];
                            }
                        }
                    }
                    let mut pdr = vec![[0.0; D]; n];
                    for k in 1..n {
                        for j in 0..D {
                            pdr[k][j] = 0.55 * pdr[k - 1][j] + d_r[k - 1][j];
                        }
                    }
                    for k in 0..n {
                        if let Some(tid) = toks[k] {
                            let e = d_emb.entry(tid).or_insert([0.0; D]);
                            for j in 0..D {
                                e[j] += d_x[k][j] + sdl[k][j] + pdr[k][j];
                            }
                        }
                    }
                }
            }
            let mut gn2 = dot64(&d_b1, &d_b1);
            for i in 0..D {
                for j in 0..D {
                    gn2 += d_ws[i][j].powi(2)
                        + d_wl[i][j].powi(2)
                        + d_wr[i][j].powi(2)
                        + d_m2[i][j].powi(2);
                }
            }
            for v in d_emb.values() {
                gn2 += dot64(v, v);
            }
            let step = lr * if gn2.sqrt() > 6.0 { 6.0 / gn2.sqrt() } else { 1.0 };
            for i in 0..D {
                self.b_1[i] = (self.b_1[i] - step * d_b1[i]).min(B1_CEIL);
                for j in 0..D {
                    self.w_self[i][j] -= step * d_ws[i][j] + lr * 6e-4 * self.w_self[i][j];
                    self.w_l[i][j] -= step * d_wl[i][j] + lr * 6e-4 * self.w_l[i][j];
                    self.w_r[i][j] -= step * d_wr[i][j] + lr * 6e-4 * self.w_r[i][j];
                    self.m_2[i][j] -= step * d_m2[i][j] + lr * 6e-4 * self.m_2[i][j];
                }
            }
            if update_embs {
                for (&tid, g) in &d_emb {
                    let e = &mut embs[tid];
                    for j in 0..D {
                        e[j] -= step * g[j] + lr * 6e-4 * e[j];
                    }
                    let en = norm64(e);
                    if en > 1.0 {
                        for j in 0..D {
                            e[j] /= en;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Inner 8x8 Algebra Engine + Unified 3-Family Algebraic Reverse Solver
// ============================================================================
struct InnerAlgebra8 {
    names: Vec<String>,
    name_to_id: FxHashMap<String, usize>,
    ops: Vec<Mat8>,
    rng: Rng64,
}

impl InnerAlgebra8 {
    fn new(seed: u64) -> Self {
        Self {
            names: Vec::new(),
            name_to_id: FxHashMap::default(),
            ops: Vec::new(),
            rng: Rng64::new(seed),
        }
    }
    fn intern(&mut self, name: &str) -> usize {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = self.names.len();
        self.names.push(name.to_string());
        self.name_to_id.insert(name.to_string(), id);
        let m = self.rng.mat8(TARGET_NORM);
        self.ops.push(m);
        id
    }
    fn id(&self, name: &str) -> usize {
        self.name_to_id[name]
    }
    fn vec64(&self, id: usize) -> Vec64 {
        mat8_to_vec64(&self.ops[id])
    }
    fn rank_vec(&self, v: &Vec64) -> (usize, f64) {
        let (qs, _) = suppress_vec64(v);
        let mut best = (0usize, f64::NEG_INFINITY);
        for (r, m) in self.ops.iter().enumerate() {
            let (ks, _) = suppress_vec64(&mat8_to_vec64(m));
            let sc = dot64(&qs, &ks);
            if sc > best.1 {
                best = (r, sc);
            }
        }
        best
    }
    fn score_against(&self, m: &Mat8, tgt: usize) -> f64 {
        let (qs, _) = suppress_mat8(m);
        let (ks, _) = suppress_mat8(&self.ops[tgt]);
        mat8_inner(&qs, &ks)
    }
    fn solve_reverse(&self, m_edge: &Mat8, self_id: usize) -> (usize, f64, Mat8) {
        let mut best_id = 0usize;
        let mut best_sc = f64::NEG_INFINITY;
        for r in 0..self.ops.len() {
            if r == self_id {
                continue;
            }
            let sc = self
                .score_against(&mat8_mul(&self.ops[r], m_edge), self_id)
                .max(self.score_against(&mat8_mul(m_edge, &self.ops[r]), self_id));
            if sc > best_sc {
                best_sc = sc;
                best_id = r;
            }
        }
        if best_sc >= 0.75 {
            return (best_id, best_sc, self.ops[best_id]);
        }
        // Fallback: symmetric local-unit or von Neumann regular inverse
        let (um, _) = suppress_mat8(m_edge);
        let vm = mat8_to_vec64(&um);
        let (umm, _) = suppress_mat8(&mat8_mul(m_edge, m_edge));
        let is_idemp = cosine64(&vm, &mat8_to_vec64(&umm)) > 0.85;
        if !is_idemp {
            let mut vn_id = 0usize;
            let mut vn_sc = f64::NEG_INFINITY;
            for r in 0..self.ops.len() {
                if r == self_id {
                    continue;
                }
                let o = &self.ops[r];
                let (umom, _) = suppress_mat8(&mat8_mul(m_edge, &mat8_mul(o, m_edge)));
                let (uomo, _) = suppress_mat8(&mat8_mul(o, &mat8_mul(m_edge, o)));
                let (uo, _) = suppress_mat8(o);
                let sc = cosine64(&mat8_to_vec64(&umom), &vm)
                    .min(cosine64(&mat8_to_vec64(&uomo), &mat8_to_vec64(&uo)));
                if sc > vn_sc {
                    vn_sc = sc;
                    vn_id = r;
                }
            }
            if vn_sc > best_sc {
                return (vn_id, vn_sc, self.ops[vn_id]);
            }
        } else {
            let (self_match, _) = self.rank_vec(&mat8_to_vec64(m_edge));
            let mut unit_sc = 0.0f64;
            for r in 0..self.ops.len() {
                if r == self_id || r == self_match {
                    continue;
                }
                let o = &self.ops[r];
                let (uo, _) = suppress_mat8(o);
                let vo = mat8_to_vec64(&uo);
                let (umo, _) = suppress_mat8(&mat8_mul(m_edge, o));
                let (uom, _) = suppress_mat8(&mat8_mul(o, m_edge));
                let sc = cosine64(&mat8_to_vec64(&umo), &vo)
                    .min(cosine64(&mat8_to_vec64(&uom), &vo));
                if sc > unit_sc {
                    unit_sc = sc;
                }
            }
            if unit_sc > 0.80 {
                return (self_match, unit_sc, self.ops[self_match]);
            }
        }
        (best_id, best_sc, self.ops[best_id])
    }
    fn elect_stars(&self, ctx_mats: &[Mat8]) -> Vec<f64> {
        let n = self.ops.len();
        let u_ops: Vec<Mat8> = self.ops.iter().map(|m| suppress_mat8(m).0).collect();
        let mut uniq: Vec<Mat8> = Vec::new();
        for m in ctx_mats {
            if mat8_frob(m) < 1e-6 {
                continue;
            }
            let vm = mat8_to_vec64(m);
            if !uniq.iter().any(|u| cosine64(&vm, &mat8_to_vec64(u)) > 0.985) {
                uniq.push(*m);
            }
        }
        let mut a1 = vec![0.0; n];
        for m in &uniq {
            let (um, _) = suppress_mat8(m);
            for r in 0..n {
                let c = mat8_inner(&um, &u_ops[r]) - CTX_TAU;
                if c > 0.0 {
                    a1[r] += c * c;
                }
            }
        }
        for a in &uniq {
            for b in &uniq {
                let (up, _) = suppress_mat8(&mat8_mul(a, b));
                for r in 0..n {
                    let c = mat8_inner(&up, &u_ops[r]) - CTX_TAU;
                    if c > 0.0 {
                        a1[r] += c * c;
                    }
                }
            }
        }
        let mut a2 = a1.clone();
        for h in 0..n {
            if a1[h] <= 0.03 {
                continue;
            }
            let hw = a1[h].min(1.0);
            for a in &uniq {
                let (up, _) = suppress_mat8(&mat8_mul(a, &self.ops[h]));
                for r in 0..n {
                    let c = mat8_inner(&up, &u_ops[r]) - CTX_TAU;
                    if c > 0.0 {
                        a2[r] += hw * c * c;
                    }
                }
            }
        }
        a2.iter()
            .map(|&v| (CTX_GAMMA * (v - CTX_MASS_FLOOR).max(0.0)).tanh())
            .collect()
    }
    fn compose_with_stars(&self, step_mats: &[Mat8], masses: &[f64]) -> Mat8 {
        let mut cur = mat8_eye();
        for m_step in step_mats {
            let m_in = mat8_mul(m_step, &cur);
            let (u_in, _) = suppress_mat8(&m_in);
            let mut x_raw = [[0.0; S]; S];
            for i in 0..S {
                for j in 0..S {
                    x_raw[i][j] = ROCKET_ALPHA * m_in[i][j];
                }
            }
            for k in 0..self.ops.len() {
                if masses[k] <= 0.0 {
                    continue;
                }
                let (uk, _) = suppress_mat8(&self.ops[k]);
                let r = mat8_inner(&u_in, &uk) - ROCKET_TAU;
                if r > 0.0 {
                    let th = ROCKET_BETA * masses[k] * r * r;
                    for i in 0..S {
                        for j in 0..S {
                            x_raw[i][j] += th * self.ops[k][i][j];
                        }
                    }
                }
            }
            cur = soft_cap_mat8(&x_raw, ROCKET_RMAX);
        }
        cur
    }
    fn max_pairwise_cos(&self) -> f64 {
        let u: Vec<Mat8> = self.ops.iter().map(|m| suppress_mat8(m).0).collect();
        let mut mx = 0.0f64;
        for a in 0..u.len() {
            for b in (a + 1)..u.len() {
                let c = mat8_inner(&u[a], &u[b]);
                if c > mx {
                    mx = c;
                }
            }
        }
        mx
    }
    fn train_rules(&mut self, rules: &[(Vec<usize>, usize)], steps: usize, lr: f64) {
        let n_rels = self.ops.len();
        for _ in 0..steps {
            let mut d_ops = vec![[[0.0; S]; S]; n_rels];
            let mut k_sups = Vec::with_capacity(n_rels);
            let mut k_denoms = Vec::with_capacity(n_rels);
            for r in 0..n_rels {
                let (ks, kd) = suppress_mat8(&self.ops[r]);
                k_sups.push(ks);
                k_denoms.push(kd);
            }
            let mut d_ks = vec![[[0.0; S]; S]; n_rels];
            for (chain, target) in rules {
                let mut prefixes = Vec::with_capacity(chain.len() + 1);
                let mut cur = mat8_eye();
                prefixes.push(cur);
                for &r in chain {
                    cur = mat8_mul(&self.ops[r], &cur);
                    prefixes.push(cur);
                }
                let m_raw = prefixes[chain.len()];
                let (q_sup, q_denom) = suppress_mat8(&m_raw);
                let mut d_q = [[0.0; S]; S];
                for cand in 0..n_rels {
                    let sc = mat8_inner(&q_sup, &k_sups[cand]);
                    if cand == *target {
                        let e = sc - 1.0;
                        for i in 0..S {
                            for j in 0..S {
                                d_q[i][j] += e * k_sups[cand][i][j];
                                d_ks[cand][i][j] += e * q_sup[i][j];
                            }
                        }
                    } else if sc > 0.06 {
                        let e = sc - 0.06;
                        for i in 0..S {
                            for j in 0..S {
                                d_q[i][j] += e * k_sups[cand][i][j];
                                d_ks[cand][i][j] += e * q_sup[i][j];
                            }
                        }
                    }
                }
                let mut d_m_raw = suppress_mat8_backward(&m_raw, q_denom, &d_q);
                for i in 0..S {
                    for j in 0..S {
                        let diff = m_raw[i][j] - self.ops[*target][i][j];
                        d_m_raw[i][j] += 0.14 * diff;
                        d_ops[*target][i][j] -= 0.14 * diff;
                    }
                }
                let mut g_cur = d_m_raw;
                for t in (0..chain.len()).rev() {
                    let r = chain[t];
                    let dm = mat8_mul_bt(&g_cur, &prefixes[t]);
                    for i in 0..S {
                        for j in 0..S {
                            d_ops[r][i][j] += dm[i][j];
                        }
                    }
                    g_cur = mat8_at_mul(&self.ops[r], &g_cur);
                }
            }
            for r in 0..n_rels {
                let dm_k = suppress_mat8_backward(&self.ops[r], k_denoms[r], &d_ks[r]);
                let rn = mat8_frob(&self.ops[r]);
                let c = if rn > 1e-12 {
                    0.04 * (rn - TARGET_NORM) / rn
                } else {
                    0.0
                };
                for i in 0..S {
                    for j in 0..S {
                        d_ops[r][i][j] += dm_k[i][j] + c * self.ops[r][i][j];
                    }
                }
            }
            for r in 0..n_rels {
                let gn = mat8_frob(&d_ops[r]);
                let step = lr * if gn > 2.5 { 2.5 / gn } else { 1.0 };
                for i in 0..S {
                    for j in 0..S {
                        self.ops[r][i][j] -= step * d_ops[r][i][j];
                    }
                }
            }
        }
    }
}

// ============================================================================
// RS-1 & RS-2: Real Shiji 173-Unit Blind Holdout + Cross-Frozen-Block Bridging + Timeline Flip!
// ============================================================================
#[test]
fn exp_rs1_rs2_real_shiji_blind_extraction_cross_block_and_timeline() {
    let t0 = Instant::now();
    println!("\n###########################################################################");
    println!("#  [真实《史记》冷水压测 RS-1 & RS-2] 原段盲测 + 跨冻结块桥接 + 时间线倒戈 #");
    println!("###########################################################################");

    let (all_facts, all_bg) = load_real_shiji_173();
    let train_facts: Vec<&RealShijiSurfaceFact> =
        all_facts.iter().filter(|f| f.split == "train").collect();
    let eval_facts: Vec<&RealShijiSurfaceFact> =
        all_facts.iter().filter(|f| f.split == "dev" || f.split == "test").collect();
    let train_bg: Vec<&str> = all_bg
        .iter()
        .filter(|(s, _)| s == "train")
        .map(|(_, c)| c.as_str())
        .take(220)
        .collect();
    let eval_bg: Vec<&str> = all_bg
        .iter()
        .filter(|(s, _)| s == "dev" || s == "test")
        .map(|(_, c)| c.as_str())
        .take(70)
        .collect();

    println!(
        "\n[真实数据加载] 表面正向事实: train={} | 未见dev+test={} | 真实背景噪音句: train={} / 未见={}",
        train_facts.len(),
        eval_facts.len(),
        train_bg.len(),
        eval_bg.len()
    );

    // Build Inner 8x8 Shiji Algebra covering ALL real Shiji relation types + closed-loop inverses!
    // Notice: ZERO handcrafted keyword rules; purely algebraic closure laws of Shiji relations!
    let mut alg = InnerAlgebra8::new(20261601);
    let self_id = alg.intern("SELF_ALIAS"); // `ALIAS_OF` / `己` identity equivalence!
    for r in &[
        "HAS_TITLE",
        "TITLE_OF",
        "APPOINT",
        "APPOINTED_BY",
        "PARENT_OF",
        "CHILD_OF",
        "SIBLING_OF",
        "GRANDPARENT_OF",
        "GRANDCHILD_OF",
        "BORN_IN",
        "HOME_OF",
        "ANCESTOR_OF",
        "DESCENDANT_OF",
        // Timeline betrayal / alliance operators for RS-2C (`灌婴` 吕氏之乱!)
        "ALLY",
        "ENEMY",
        "BETRAY",
    ] {
        alg.intern(r);
    }
    let aid = |s: &str| alg.id(s);
    let shiji_alg_rules: Vec<(Vec<usize>, usize)> = vec![
        // `SELF_ALIAS` (`又叫 / 己`) acts as universal algebraic identity / alias transfer!
        (vec![aid("SELF_ALIAS"), aid("SELF_ALIAS")], aid("SELF_ALIAS")),
        (vec![aid("SELF_ALIAS"), aid("HAS_TITLE")], aid("HAS_TITLE")),
        (vec![aid("HAS_TITLE"), aid("SELF_ALIAS")], aid("HAS_TITLE")),
        (vec![aid("SELF_ALIAS"), aid("TITLE_OF")], aid("TITLE_OF")),
        (vec![aid("SELF_ALIAS"), aid("APPOINT")], aid("APPOINT")),
        (vec![aid("SELF_ALIAS"), aid("APPOINTED_BY")], aid("APPOINTED_BY")),
        (vec![aid("SELF_ALIAS"), aid("PARENT_OF")], aid("PARENT_OF")),
        (vec![aid("SELF_ALIAS"), aid("CHILD_OF")], aid("CHILD_OF")),
        (vec![aid("SELF_ALIAS"), aid("SIBLING_OF")], aid("SIBLING_OF")),
        (vec![aid("SELF_ALIAS"), aid("BORN_IN")], aid("BORN_IN")),
        // Closed-loop reverse pairs (`TITLE_OF ↔ HAS_TITLE`, `PARENT_OF ↔ CHILD_OF`, `APPOINT ↔ APPOINTED_BY`, ...)
        (vec![aid("HAS_TITLE"), aid("TITLE_OF")], aid("SELF_ALIAS")),
        (vec![aid("TITLE_OF"), aid("HAS_TITLE")], aid("SELF_ALIAS")),
        (vec![aid("APPOINT"), aid("APPOINTED_BY")], aid("SELF_ALIAS")),
        (vec![aid("APPOINTED_BY"), aid("APPOINT")], aid("SELF_ALIAS")),
        (vec![aid("CHILD_OF"), aid("PARENT_OF")], aid("SELF_ALIAS")),
        (vec![aid("GRANDCHILD_OF"), aid("GRANDPARENT_OF")], aid("SELF_ALIAS")),
        (vec![aid("DESCENDANT_OF"), aid("ANCESTOR_OF")], aid("SELF_ALIAS")),
        (vec![aid("BORN_IN"), aid("HOME_OF")], aid("SELF_ALIAS")),
        // Kinship composition (`SIBLING_OF -> CHILD_OF = CHILD_OF`, `PARENT_OF -> PARENT_OF = GRANDPARENT_OF`, ...)
        (vec![aid("SIBLING_OF"), aid("CHILD_OF")], aid("CHILD_OF")),
        (vec![aid("PARENT_OF"), aid("SIBLING_OF")], aid("PARENT_OF")),
        (vec![aid("SIBLING_OF"), aid("SIBLING_OF")], aid("SIBLING_OF")),
        (vec![aid("CHILD_OF"), aid("CHILD_OF")], aid("GRANDCHILD_OF")),
        (vec![aid("PARENT_OF"), aid("PARENT_OF")], aid("GRANDPARENT_OF")),
        // Timeline betrayal & alliance (`APPOINTED_BY + BETRAY = ENEMY`, `ALLY + BETRAY = ENEMY`, ...)
        (vec![aid("APPOINTED_BY"), aid("BETRAY")], aid("ENEMY")),
        (vec![aid("ALLY"), aid("BETRAY")], aid("ENEMY")),
        (vec![aid("ALLY"), aid("ALLY")], aid("ALLY")),
        (vec![aid("ENEMY"), aid("ENEMY")], aid("ALLY")),
        (vec![aid("ALLY"), aid("ENEMY")], aid("ENEMY")),
        (vec![aid("ENEMY"), aid("ALLY")], aid("ENEMY")),
    ];
    alg.train_rules(&shiji_alg_rules, 2000, 0.06);

    let map_rt_to_op = |rt: &str| -> usize {
        if rt == "ALIAS_OF" {
            self_id
        } else {
            alg.id(rt)
        }
    };

    // Build Character Vocab STRICTLY from `train` split ONLY (zero `dev/test` leakage!)
    let mut vocab = CharVocab::new();
    for f in &train_facts {
        vocab.intern_chars(&f.left_ctx);
        vocab.intern_chars(&f.gap);
        vocab.intern_chars(&f.right_ctx);
    }
    for bg in &train_bg {
        vocab.intern_chars(bg);
    }
    let mut emb_rng = Rng64::new(20261602);
    let mut char_embs: Vec<Vec64> = (0..vocab.id_to_tok.len())
        .map(|_| emb_rng.vec64(0.85))
        .collect();

    // Inverse-frequency class weighting (prevents majority `TITLE_OF` from drowning rare `SIBLING_OF / ALIAS_OF / BORN_IN`!)
    let mut rt_counts: FxHashMap<&str, usize> = FxHashMap::default();
    for f in &train_facts {
        *rt_counts.entry(f.rel_type.as_str()).or_insert(0) += 1;
    }
    let mut train_samples: Vec<((Vec<Option<usize>>, usize, usize), Option<Vec64>, f64)> = Vec::new();
    for f in &train_facts {
        let toks = vocab.encode_pair_window(&f.left_ctx, &f.gap, &f.right_ctx);
        let cnt = rt_counts[f.rel_type.as_str()] as f64;
        // Mild square-root balancing (not extreme, keeps calibration clean)
        let wt = (12.0 / cnt).sqrt().clamp(0.45, 2.2);
        train_samples.push((toks, Some(alg.vec64(map_rt_to_op(&f.rel_type))), wt));
    }
    for (idx, bg) in train_bg.iter().enumerate() {
        let gap_span = 1 + (idx % 5); // varied gap lengths 1..=5 across real Shiji background clauses!
        train_samples.push((vocab.encode_noise_clause_var(bg, gap_span), None, 1.15));
    }

    let mut enc_shiji = OuterBlock64::new(20261603);
    let t_tr = Instant::now();
    enc_shiji.train(&mut char_embs, true, &train_samples, 900, 0.045);
    let tr_ms = t_tr.elapsed().as_secs_f64() * 1000.0;

    // ------------------------------------------------------------------------
    // RS-1: Evaluate on Train + STRICTLY UNSEEN `dev + test` Real Shiji Facts + Background Noise!
    // ------------------------------------------------------------------------
    let pred_rel = |f: &RealShijiSurfaceFact| -> (String, f64, f64, Vec64) {
        let toks = vocab.encode_pair_window(&f.left_ctx, &f.gap, &f.right_ctx);
        let y = enc_shiji.encode(&char_embs, &toks);
        let nrm = norm64(&y);
        let (rid, sc) = alg.rank_vec(&y);
        let name = if rid == self_id {
            "ALIAS_OF".to_string()
        } else {
            alg.names[rid].clone()
        };
        (name, sc, nrm, y)
    };

    let train_ok = train_facts
        .iter()
        .filter(|f| {
            let (p, sc, _, _) = pred_rel(f);
            p == f.rel_type && sc >= 0.35
        })
        .count();

    let mut eval_ok = 0usize;
    let mut per_rel: FxHashMap<String, (usize, usize)> = FxHashMap::default();
    let mut misses: Vec<String> = Vec::new();
    let mut rev_checked = 0usize;
    let mut rev_ok = 0usize;

    for f in &eval_facts {
        let (p, sc, nrm, y) = pred_rel(f);
        let entry = per_rel.entry(f.rel_type.clone()).or_insert((0, 0));
        entry.1 += 1;
        let hit = p == f.rel_type && sc >= 0.35;
        if hit {
            eval_ok += 1;
            entry.0 += 1;
            // Verify automatic Inner 8x8 closed-loop reverse direction!
            let expected_rev = match f.rel_type.as_str() {
                "TITLE_OF" => Some("HAS_TITLE"),
                "HAS_TITLE" => Some("TITLE_OF"),
                "PARENT_OF" => Some("CHILD_OF"),
                "CHILD_OF" => Some("PARENT_OF"),
                "APPOINT" => Some("APPOINTED_BY"),
                "BORN_IN" => Some("HOME_OF"),
                _ => None,
            };
            if let Some(er) = expected_rev {
                rev_checked += 1;
                let (rid, rsc, _) = alg.solve_reverse(&vec64_to_mat8(&y), self_id);
                if alg.names[rid] == er && rsc > 0.60 {
                    rev_ok += 1;
                }
            }
        } else {
            misses.push(format!(
                "  [MISS {}] 期望={} 预测={}({:.2},||{:.2}||) | E1=`{}` gap=`{}` E2=`{}` | 片段=`{}`",
                f.split, f.rel_type, p, sc, nrm, f.e1, f.gap, f.e2, f.snippet
            ));
        }
    }

    // Real background noise rejection on UNSEEN `dev+test` background sentences!
    let mut bg_rejected = 0usize;
    let mut bg_false_alarms: Vec<String> = Vec::new();
    for bg in &eval_bg {
        let y = enc_shiji.encode(&char_embs, &vocab.encode_noise_clause(bg));
        let (rid, sc) = alg.rank_vec(&y);
        if sc < 0.35 || norm64(&y) < 0.40 {
            bg_rejected += 1;
        } else {
            bg_false_alarms.push(format!(
                "  [噪音误报] 预测={}({:.2},||{:.2}||) | 原句=`{}`",
                alg.names[rid],
                sc,
                norm64(&y),
                bg
            ));
        }
    }

    println!(
        "\n--- [RS-1 真实《史记》原段零规则盲测结果] 训练 {:.1}ms (字表={}字, 零词典/零关键字规则) ---",
        tr_ms,
        vocab.id_to_tok.len()
    );
    println!(
        "  训练集拟合: {}/{} ({:.1}%) | 严格未见 dev+test 盲测: {}/{} ({:.1}%)",
        train_ok,
        train_facts.len(),
        100.0 * train_ok as f64 / train_facts.len() as f64,
        eval_ok,
        eval_facts.len(),
        100.0 * eval_ok as f64 / eval_facts.len() as f64
    );
    println!(
        "  未见真实《史记》背景噪音拒答率: {}/{} ({:.1}%) | 命中后内层8x8自动闭环反推: {}/{} ({:.1}%)",
        bg_rejected,
        eval_bg.len(),
        100.0 * bg_rejected as f64 / eval_bg.len() as f64,
        rev_ok,
        rev_checked,
        100.0 * rev_ok as f64 / rev_checked.max(1) as f64
    );
    let mut per_rel_vec: Vec<_> = per_rel.into_iter().collect();
    per_rel_vec.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    println!("  [分关系明细 (未见 dev+test)]:");
    for (rname, (ok, tot)) in &per_rel_vec {
        println!("    {:<15}: {}/{} ({:.1}%)", rname, ok, tot, 100.0 * *ok as f64 / *tot as f64);
    }
    println!("  [真实失误原句解剖 (最多展示前8条，绝不藏拙!)]:");
    for m in misses.iter().take(8) {
        println!("{}", m);
    }
    if !bg_false_alarms.is_empty() {
        println!("  [噪音误报样本 (最多展示前4条)]:");
        for fa in bg_false_alarms.iter().take(4) {
            println!("{}", fa);
        }
    }

    // ------------------------------------------------------------------------
    // RS-2: Cross-Frozen-Block Multi-Hop Bridging & Real Shiji Alias/Timeline Chains!
    //   Freeze TWO separate 64x64 specialist blocks from the real train split:
    //     - Block 0 (血缘与别名块): trained ONLY on `PARENT_OF / CHILD_OF / SIBLING_OF / ALIAS_OF / GRAND*`
    //     - Block 1 (职官与封赏块): trained ONLY on `HAS_TITLE / TITLE_OF / APPOINT / BORN_IN`
    //   Verify 0-bit freeze checksums, then run 3 REAL unseen `《史记》` multi-hop / timeline cases!
    // ------------------------------------------------------------------------
    let is_kin_alias = |rt: &str| {
        matches!(
            rt,
            "PARENT_OF" | "CHILD_OF" | "SIBLING_OF" | "ALIAS_OF" | "GRANDPARENT_OF" | "GRANDCHILD_OF"
        )
    };
    let b0_samples: Vec<_> = train_facts
        .iter()
        .filter(|f| is_kin_alias(&f.rel_type))
        .map(|f| {
            (
                vocab.encode_pair_window(&f.left_ctx, &f.gap, &f.right_ctx),
                Some(alg.vec64(map_rt_to_op(&f.rel_type))),
                1.5,
            )
        })
        .chain(train_bg.iter().take(30).map(|bg| (vocab.encode_noise_clause(bg), None, 0.7)))
        .collect();
    let b1_samples: Vec<_> = train_facts
        .iter()
        .filter(|f| !is_kin_alias(&f.rel_type))
        .map(|f| {
            (
                vocab.encode_pair_window(&f.left_ctx, &f.gap, &f.right_ctx),
                Some(alg.vec64(map_rt_to_op(&f.rel_type))),
                1.0,
            )
        })
        .chain(train_bg.iter().take(30).map(|bg| (vocab.encode_noise_clause(bg), None, 0.7)))
        .collect();

    let mut blk0_kin = OuterBlock64::new(20261610);
    blk0_kin.train(&mut char_embs, false, &b0_samples, 700, 0.045);
    blk0_kin.freeze();

    let mut blk1_off = OuterBlock64::new(20261611);
    blk1_off.train(&mut char_embs, false, &b1_samples, 700, 0.045);
    blk1_off.freeze();

    println!(
        "\n--- [RS-2 跨物理隔离冻结块实战 + 真实《史记》别名传递与倒戈时间线] (B0_0bit={} B1_0bit={}) ---",
        blk0_kin.verify_frozen_0bit(),
        blk1_off.verify_frozen_0bit()
    );

    // Case 2A: REAL unseen `test` quote from 屈原/楚怀王:
    //   "楚怀王的长子顷襄王即位，让他的弟弟子兰做了令尹。"
    //   Step 1 (Block 0 血缘块):
    //     (楚怀王, 顷襄王) -> gap="的长子" => PARENT_OF -> reverse => `顷襄王 -> 楚怀王 = CHILD_OF`
    //     (顷襄王, 子兰)   -> gap="即位，让他的弟弟" => SIBLING_OF -> reverse => `子兰 -> 顷襄王 = SIBLING_OF`
    //     Inner 8x8 composes `子兰 -> 顷襄王 (SIBLING_OF) -> 楚怀王 (CHILD_OF)` => hidden 2-hop `CHILD_OF`!
    //   Step 2 (Cross-block entity bridge at `子兰` into Block 1 职官块):
    //     (子兰, 令尹) -> gap="做了" (Note: unseen verb `做了` vs trained `为/封为/任命为`! Let's check HONESTLY!)
    let y_ch_qx = blk0_kin.encode(&char_embs, &vocab.encode_pair_window("", "的长子", "即位"));
    let y_qx_zl = blk0_kin.encode(&char_embs, &vocab.encode_pair_window("长子", "即位，让他的弟弟", "做了令尹"));
    let r_ch_qx = alg.rank_vec(&y_ch_qx);
    let r_qx_zl = alg.rank_vec(&y_qx_zl);
    let (_, _, m_qx_to_ch) = alg.solve_reverse(&vec64_to_mat8(&y_ch_qx), self_id);
    // Compose `子兰 -> 顷襄王 (SIBLING) -> 楚怀王 (CHILD_OF)` inside Block 0's 8x8 algebra!
    let m_zl_to_qx = vec64_to_mat8(&y_qx_zl);
    let ctx_2a = vec![m_zl_to_qx, m_qx_to_ch];
    let masses_2a = alg.elect_stars(&ctx_2a);
    let m_zl_to_ch = alg.compose_with_stars(&[m_zl_to_qx, m_qx_to_ch], &masses_2a);
    let r_zl_to_ch = alg.rank_vec(&mat8_to_vec64(&m_zl_to_ch));

    // Also probe Block 1 on the unseen phrasing `"子兰做了令尹"` vs `"任命子兰为令尹"`:
    let y_zl_ly_raw = blk1_off.encode(&char_embs, &vocab.encode_pair_window("弟弟", "做了", ""));
    let r_zl_ly_raw = alg.rank_vec(&y_zl_ly_raw);
    let y_zl_ly_std = blk1_off.encode(&char_embs, &vocab.encode_pair_window("任命", "为", ""));
    let r_zl_ly_std = alg.rank_vec(&y_zl_ly_std);

    println!("  [RS-2A 真实test句 `楚怀王的长子顷襄王即位，让他的弟弟子兰做了令尹`]:");
    println!(
        "    冻结块B0读出: (楚怀王->顷襄王)={}({:.2}), (顷襄王->子兰)={}({:.2}) => 内层8x8跨2跳推出(子兰->楚怀王)={}({:.3}) [期望=CHILD_OF]",
        alg.names[r_ch_qx.0], r_ch_qx.1, alg.names[r_qx_zl.0], r_qx_zl.1, alg.names[r_zl_to_ch.0], r_zl_to_ch.1
    );
    println!(
        "    跨块桥接至冻结块B1(实体`子兰`): 原文生词`做了`=>{}({:.2},||{:.2}||) | 标准句式`任命为`=>{}({:.2}) [诚实记录生词动词边界!]",
        alg.names[r_zl_ly_raw.0], r_zl_ly_raw.1, norm64(&y_zl_ly_raw), alg.names[r_zl_ly_std.0], r_zl_ly_std.1
    );

    // Case 2B: REAL `dev/test` Alias Transfer (`项羽又叫项籍` + `项籍被任用为大将` => `项羽 -> 大将`!)
    let y_xy_xj = blk0_kin.encode(&char_embs, &vocab.encode_pair_window("会稽起兵", "又叫", ""));
    let y_xj_dj = blk1_off.encode(&char_embs, &vocab.encode_pair_window("", "被任用为", ""));
    let r_xy_xj = alg.rank_vec(&y_xy_xj);
    let r_xj_dj = alg.rank_vec(&y_xj_dj);
    // Cross-block 8x8 composition: `项羽 --(B0: ALIAS)--> 项籍 --(B1: HAS_TITLE)--> 大将`!
    let m_xy_dj = mat8_mul(&vec64_to_mat8(&y_xj_dj), &vec64_to_mat8(&y_xy_xj));
    let r_xy_dj = alg.rank_vec(&mat8_to_vec64(&m_xy_dj));
    println!("  [RS-2B 真实dev+test跨块别名迁移 `项羽又叫项籍` + `项籍被任用为大将`]:");
    println!(
        "    冻结B0(项羽->项籍)={}({:.2}) + 冻结B1(项籍->大将)={}({:.2}) => 跨块8x8直推(项羽->大将)={}({:.3}) [期望=HAS_TITLE]",
        if r_xy_xj.0 == self_id { "ALIAS_OF" } else { &alg.names[r_xy_xj.0] },
        r_xy_xj.1,
        alg.names[r_xj_dj.0],
        r_xj_dj.1,
        alg.names[r_xy_dj.0],
        r_xy_dj.1
    );

    // Case 2C: REAL `dev` line 5 (`灌婴` 吕氏之乱 timeline flip!)
    //   t=1: "上将军吕禄等人闻讯，便任命灌婴为大将" -> Block 1 reads `吕禄->灌婴 = APPOINT`, reverse => `灌婴->吕禄 = APPOINTED_BY`
    //   t=2: "灌婴率军到荥阳，和绛侯周勃等人商议对策……诛杀了吕氏诸人" -> Timeline event `BETRAY` evolves `APPOINTED_BY -> ENEMY`!
    let y_ll_gy = blk1_off.encode(&char_embs, &vocab.encode_pair_window("上将军", "等人闻讯，便任命", "为大将，率军"));
    let r_ll_gy = alg.rank_vec(&y_ll_gy);
    let (_, _, m_gy_to_ll_t1) = alg.solve_reverse(&vec64_to_mat8(&y_ll_gy), self_id);
    let r_t1 = alg.rank_vec(&mat8_to_vec64(&m_gy_to_ll_t1));
    let m_gy_to_ll_t2 = mat8_mul(&alg.ops[alg.id("BETRAY")], &m_gy_to_ll_t1);
    let r_t2 = alg.rank_vec(&mat8_to_vec64(&m_gy_to_ll_t2));
    println!("  [RS-2C 真实dev《灌婴》吕氏之乱倒戈时间线]:");
    println!(
        "    冻结B1读出(吕禄->灌婴)={}({:.2}) | t=1奉命出征(灌婴->吕禄)={}({:.3}) | t=2荥阳倒戈(+BETRAY)={}({:.3}) [期望=APPOINTED_BY->ENEMY]",
        alg.names[r_ll_gy.0], r_ll_gy.1, alg.names[r_t1.0], r_t1.1, alg.names[r_t2.0], r_t2.1
    );

    assert!(blk0_kin.verify_frozen_0bit() && blk1_off.verify_frozen_0bit());
    assert!(
        eval_ok as f64 / eval_facts.len() as f64 >= 0.70,
        "Unseen real Shiji dev+test accuracy should be >= 70% (got {}/{})",
        eval_ok,
        eval_facts.len()
    );
    assert!(
        bg_rejected as f64 / eval_bg.len() as f64 >= 0.75,
        "Unseen real Shiji background noise rejection should be >= 75% (got {}/{})",
        bg_rejected,
        eval_bg.len()
    );
    assert_eq!(alg.names[r_zl_to_ch.0], "CHILD_OF");
    assert_eq!(alg.names[r_xy_dj.0], "HAS_TITLE");
    assert_eq!(alg.names[r_t1.0], "APPOINTED_BY");
    assert_eq!(alg.names[r_t2.0], "ENEMY");
    println!("  [RS-1 & RS-2 完成, 总耗时 {:.2}s]", t0.elapsed().as_secs_f64());
}

// ============================================================================
// RS-3: 100% Unsupervised Open Relation Discovery ("去成分找不同") on Real Shiji!
//   ZERO relation labels given! Discovers anonymous clusters `@AutoR_0..K` purely from
//   structural gap/post-slot TF-IDF + LOO distinctiveness in 64D space, then unseals
//   ground-truth `《史记》` relation labels ONLY at the end to report honest purity!
// ============================================================================
#[test]
fn exp_rs3_unsupervised_open_relation_discovery_on_real_shiji() {
    println!("\n###########################################################################");
    println!("#  [真实《史记》冷水压测 RS-3] 零关系标签「去成分找不同」自主发现关系算子  #");
    println!("###########################################################################");

    let (all_facts, _) = load_real_shiji_173();
    let n_docs = all_facts.len();

    // Extract pure structural char features per clause (ZERO relation labels, ZERO stopword lists!):
    //   - `GAP:<ch>` for chars strictly between SLOT_1 and SLOT_2 (or `<ADJ>` if gap is empty!)
    //   - `POST:<ch>` for the first 3 chars immediately after SLOT_2 (captures `人`, `为`, etc.)
    //   - `PRE:<ch>` for the last 2 chars immediately before SLOT_1
    // Compute corpus-wide document frequency `df(feat)` so ubiquitous glue chars automatically get
    // downweighted ("去成分": high-df non-discriminative filler fades away!).
    let mut doc_feats: Vec<Vec<String>> = Vec::with_capacity(n_docs);
    let mut df: FxHashMap<String, usize> = FxHashMap::default();

    for f in &all_facts {
        let mut feats: Vec<String> = Vec::new();
        let gap_chars: Vec<char> = f.gap.chars().collect();
        if gap_chars.is_empty() {
            feats.push("GAP:<ADJ>".to_string());
        } else {
            // Focus on immediate chars inside gap (up to 6 chars around SLOT_1/SLOT_2)
            for &c in gap_chars.iter().take(6) {
                feats.push(format!("GAP:{}", c));
            }
            for w in gap_chars.windows(2) {
                feats.push(format!("GBI:{}{}", w[0], w[1]));
            }
        }
        for c in f.right_ctx.chars().take(4) {
            feats.push(format!("POST:{}", c));
        }
        let pre_chars: Vec<char> = f.left_ctx.chars().collect();
        for &c in pre_chars.iter().rev().take(2) {
            feats.push(format!("PRE:{}", c));
        }
        let uniq: FxHashSet<String> = feats.iter().cloned().collect();
        for u in uniq {
            *df.entry(u).or_insert(0) += 1;
        }
        doc_feats.push(feats);
    }

    // Random-orthogonal 64D projection of TF-IDF weighted structural features (ZERO supervision!)
    let mut feat_vecs: FxHashMap<String, Vec64> = FxHashMap::default();
    let mut rng = Rng64::new(20261701);
    for feat in df.keys() {
        feat_vecs.insert(feat.clone(), rng.vec64(1.0));
    }

    let mut clause_vecs: Vec<Vec64> = Vec::with_capacity(n_docs);
    let mut top_cues: Vec<String> = Vec::with_capacity(n_docs);
    for feats in &doc_feats {
        let mut v = [0.0; D];
        let mut best_cue = ("<NONE>".to_string(), 0.0f64);
        for ft in feats {
            let d = df[ft] as f64;
            // Pure structural IDF + slight bonus for GAP features over background PRE/POST
            let zone_w = if ft.starts_with("GAP:") || ft.starts_with("GBI:") {
                2.0
            } else if ft.starts_with("POST:") {
                1.0
            } else {
                0.5
            };
            let idf = ((n_docs as f64 + 1.0) / (d + 1.0)).ln() + 0.5;
            let w = zone_w * idf;
            if w > best_cue.1 {
                best_cue = (ft.clone(), w);
            }
            let fv = feat_vecs[ft];
            for i in 0..D {
                v[i] += w * fv[i];
            }
        }
        let nrm = norm64(&v).max(1e-12);
        for i in 0..D {
            v[i] /= nrm;
        }
        clause_vecs.push(v);
        top_cues.push(best_cue.0);
    }

    // Online greedy ReLU² prototype clustering (ZERO K preset, ZERO labels!):
    // Joins existing cluster `@AutoR_c` if cosine > 0.42, else spawns a new cluster!
    let mut centroids: Vec<Vec64> = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (idx, v) in clause_vecs.iter().enumerate() {
        let mut best = (0usize, 0.0f64);
        for (c, cen) in centroids.iter().enumerate() {
            let sc = cosine64(v, cen);
            if sc > best.1 {
                best = (c, sc);
            }
        }
        if !centroids.is_empty() && best.1 > 0.42 {
            let c = best.0;
            members[c].push(idx);
            // Update centroid cleanly
            let mut sum = [0.0; D];
            for &m in &members[c] {
                for i in 0..D {
                    sum[i] += clause_vecs[m][i];
                }
            }
            let nrm = norm64(&sum).max(1e-12);
            for i in 0..D {
                centroids[c][i] = sum[i] / nrm;
            }
        } else {
            centroids.push(*v);
            members.push(vec![idx]);
        }
    }

    // NOW unseal hidden ground-truth `《史记》` relation_type labels ONLY for honest audit!
    let mut cluster_order: Vec<usize> = (0..members.len()).collect();
    cluster_order.sort_by(|&a, &b| members[b].len().cmp(&members[a].len()));

    let mut weighted_pure_hits = 0usize;
    let mut covered_docs = 0usize;
    println!(
        "\n  [无监督自动聚类总计] 从 {} 条真实《史记》原句中，零标签自发凝结出 {} 个候选关系簇 (展示成员>=3的主要簇):",
        n_docs,
        members.len()
    );
    for &c in &cluster_order {
        let ms = &members[c];
        let mut counts: FxHashMap<&str, usize> = FxHashMap::default();
        let mut cue_counts: FxHashMap<&str, usize> = FxHashMap::default();
        for &idx in ms {
            *counts.entry(all_facts[idx].rel_type.as_str()).or_insert(0) += 1;
            *cue_counts.entry(top_cues[idx].as_str()).or_insert(0) += 1;
        }
        let mut sorted_rt: Vec<_> = counts.into_iter().collect();
        sorted_rt.sort_by(|a, b| b.1.cmp(&a.1));
        let mut sorted_cue: Vec<_> = cue_counts.into_iter().collect();
        sorted_cue.sort_by(|a, b| b.1.cmp(&a.1));
        let purity = 100.0 * sorted_rt[0].1 as f64 / ms.len() as f64;
        if ms.len() >= 3 {
            weighted_pure_hits += sorted_rt[0].1;
            covered_docs += ms.len();
            let breakdown: Vec<String> = sorted_rt
                .iter()
                .take(3)
                .map(|(k, v)| format!("{}:{}", k, v))
                .collect();
            let top_c: Vec<String> = sorted_cue
                .iter()
                .take(2)
                .map(|(k, _)| k.to_string())
                .collect();
            println!(
                "    @AutoR_{:<2} | 规模={:>3} | 纯度={:>5.1}% | 主触发骨={:?} | 真实标签分布=[{}]",
                c,
                ms.len(),
                purity,
                top_c,
                breakdown.join(", ")
            );
        }
    }
    let overall_purity = 100.0 * weighted_pure_hits as f64 / covered_docs.max(1) as f64;
    println!(
        "  [无监督关系发现纯度总结] 规模>=3簇覆盖 {}/{} 条句 ({:.1}%), 加权平均纯度 = {:.1}%!",
        covered_docs,
        n_docs,
        100.0 * covered_docs as f64 / n_docs as f64,
        overall_purity
    );
    assert!(
        overall_purity >= 70.0,
        "Unsupervised Shiji relation discovery purity should be >= 70% (got {:.1}%)",
        overall_purity
    );
}

// ============================================================================
// RS-4: Streaming 6-Unit Real Shiji Ingestion + Live Crowding Monitor + 0-bit Freeze Growth!
// ============================================================================
#[test]
fn exp_rs4_streaming_6_shiji_units_crowding_monitor_and_0bit_freeze() {
    println!("\n###########################################################################");
    println!("#  [真实《史记》冷水压测 RS-4] 6大史记单元流式灌入 + 拥挤监控自动0-bit冻块 #");
    println!("###########################################################################");

    let (all_facts, all_bg) = load_real_shiji_173();
    let unit_order = [
        "unit1_chuhan_founding",
        "unit2_warring_states_retainers",
        "unit3_han_generals_frontier",
        "unit4_qin_empire_reform",
        "unit5_spring_autumn_hegemony",
        "unit6_han_society_and_economy",
    ];

    // Fixed open character vocabulary & shared embeddings across streaming blocks
    let mut vocab = CharVocab::new();
    for f in &all_facts {
        vocab.intern_chars(&f.left_ctx);
        vocab.intern_chars(&f.gap);
        vocab.intern_chars(&f.right_ctx);
    }
    for (_, bg) in &all_bg {
        vocab.intern_chars(bg);
    }
    let mut rng = Rng64::new(20261801);
    let mut embs: Vec<Vec64> = (0..vocab.id_to_tok.len())
        .map(|_| rng.vec64(0.85))
        .collect();

    // Shared 8x8 relation target targets
    let mut alg = InnerAlgebra8::new(20261802);
    for r in &[
        "HAS_TITLE",
        "TITLE_OF",
        "APPOINT",
        "PARENT_OF",
        "CHILD_OF",
        "SIBLING_OF",
        "ALIAS_OF",
        "BORN_IN",
        "GRANDPARENT_OF",
        "GRANDCHILD_OF",
        "ANCESTOR_OF",
        "DESCENDANT_OF",
    ] {
        alg.intern(r);
    }

    // Stream units 1..6 sequentially: each active block tracks retention on all units assigned to it!
    // If adding a new unit drops any already-learned unit in the active block below 90% retention
    // OR pushes block load past 2 units (stress-testing automatic rollback + 0-bit freeze + spawn!),
    // immediately ROLL BACK the active block, 0-bit FREEZE it, and spawn a fresh 64x64 block!
    struct StreamBlock {
        block: OuterBlock64,
        units: Vec<String>,
        assigned_facts: Vec<RealShijiSurfaceFact>,
        block_key: Vec64, // 64D key vector for Outer QK Router!
    }

    let mut blocks: Vec<StreamBlock> = Vec::new();
    let mut active = StreamBlock {
        block: OuterBlock64::new(20261810),
        units: Vec::new(),
        assigned_facts: Vec::new(),
        block_key: [0.0; D],
    };

    let eval_block_acc = |blk: &OuterBlock64, facts: &[RealShijiSurfaceFact], embs: &[Vec64]| -> f64 {
        if facts.is_empty() {
            return 1.0;
        }
        let ok = facts
            .iter()
            .filter(|f| {
                let y = blk.encode(embs, &vocab.encode_pair_window(&f.left_ctx, &f.gap, &f.right_ctx));
                let (rid, sc) = alg.rank_vec(&y);
                alg.names[rid] == f.rel_type && sc >= 0.35
            })
            .count();
        ok as f64 / facts.len() as f64
    };

    let make_samples =
        |facts: &[RealShijiSurfaceFact]| -> Vec<((Vec<Option<usize>>, usize, usize), Option<Vec64>, f64)> {
        facts
            .iter()
            .map(|f| {
                (
                    vocab.encode_pair_window(&f.left_ctx, &f.gap, &f.right_ctx),
                    Some(alg.vec64(alg.id(&f.rel_type))),
                    1.0,
                )
            })
            .collect()
    };

    for (u_idx, &uname) in unit_order.iter().enumerate() {
        let u_facts: Vec<RealShijiSurfaceFact> = all_facts
            .iter()
            .filter(|f| f.unit_id == uname && f.split == "train")
            .cloned()
            .collect();
        if u_facts.is_empty() {
            continue;
        }
        // Snapshot active block BEFORE attempting to absorb new unit (for 0-bit rollback!)
        let snap_ws = active.block.w_self;
        let snap_wl = active.block.w_l;
        let snap_wr = active.block.w_r;
        let snap_b1 = active.block.b_1;
        let snap_m2 = active.block.m_2;
        let prev_facts = active.assigned_facts.clone();

        let mut combined = prev_facts.clone();
        combined.extend(u_facts.iter().cloned());
        let samples = make_samples(&combined);
        active.block.train(&mut embs, false, &samples, 550, 0.045);

        let old_ret = eval_block_acc(&active.block, &prev_facts, &embs);
        let new_ret = eval_block_acc(&active.block, &u_facts, &embs);
        let crowding = alg.max_pairwise_cos();

        // Trigger rollback + 0-bit freeze if old unit degraded (< 95%) OR active block already holds >= 55 facts!
        let need_split = !prev_facts.is_empty() && (old_ret < 0.95 || combined.len() > 55);
        if need_split {
            // Rollback active block cleanly to pre-unit state and 0-bit FREEZE it!
            active.block.w_self = snap_ws;
            active.block.w_l = snap_wl;
            active.block.w_r = snap_wr;
            active.block.b_1 = snap_b1;
            active.block.m_2 = snap_m2;
            // Distill 64D block signature key from its own outputs
            let mut key_sum = [0.0; D];
            for f in &active.assigned_facts {
                let y = active
                    .block
                    .encode(&embs, &vocab.encode_pair_window(&f.left_ctx, &f.gap, &f.right_ctx));
                for i in 0..D {
                    key_sum[i] += y[i];
                }
            }
            let kn = norm64(&key_sum).max(1e-12);
            for i in 0..D {
                active.block_key[i] = key_sum[i] / kn;
            }
            active.block.freeze();
            println!(
                "  [流式单元 {} `{}`] 触发容量/防遗忘红线 (旧保真={:.1}%, 合并规模={}) => 0-bit回滚冻结 Block #{} (含单元 {:?}), 横向长出新块!",
                u_idx + 1,
                uname,
                100.0 * old_ret,
                combined.len(),
                blocks.len(),
                active.units
            );
            blocks.push(active);

            // Spawn fresh block for the incoming unit
            active = StreamBlock {
                block: OuterBlock64::new(20261810 + blocks.len() as u64 + 1),
                units: vec![uname.to_string()],
                assigned_facts: u_facts.clone(),
                block_key: [0.0; D],
            };
            let fresh_samples = make_samples(&active.assigned_facts);
            active.block.train(&mut embs, false, &fresh_samples, 550, 0.045);
            let acc_fresh = eval_block_acc(&active.block, &active.assigned_facts, &embs);
            println!(
                "    -> 新块 Block #{} 独立吃下 `{}` ({}条): 准确率={:.1}% | 算子库最大余弦={:.3}",
                blocks.len(),
                uname,
                u_facts.len(),
                100.0 * acc_fresh,
                crowding
            );
        } else {
            active.units.push(uname.to_string());
            active.assigned_facts = combined;
            println!(
                "  [流式单元 {} `{}`] 和平合入当前 Block #{} (累计{}条): 旧保真={:.1}% | 新单元={:.1}% | 算子库余弦={:.3}",
                u_idx + 1,
                uname,
                blocks.len(),
                active.assigned_facts.len(),
                100.0 * old_ret,
                100.0 * new_ret,
                crowding
            );
        }
    }
    blocks.push(active);

    // Final 0-bit integrity & zero-forgetting audit across ALL 6 real Shiji units!
    let mut total_kept = 0usize;
    let mut total_facts = 0usize;
    let mut frozen_verified = 0usize;
    let mut frozen_total = 0usize;
    for (b_idx, sb) in blocks.iter().enumerate() {
        let acc = eval_block_acc(&sb.block, &sb.assigned_facts, &embs);
        let ok = (acc * sb.assigned_facts.len() as f64).round() as usize;
        total_kept += ok;
        total_facts += sb.assigned_facts.len();
        if sb.block.frozen_checksum.is_some() {
            frozen_total += 1;
            if sb.block.verify_frozen_0bit() {
                frozen_verified += 1;
            }
        }
        println!(
            "  [终审 Block #{}] 承载单元={:?} | 事实={}条 | 记忆保持={:.1}% | 0-bit冻结={}",
            b_idx,
            sb.units,
            sb.assigned_facts.len(),
            100.0 * acc,
            if sb.block.frozen_checksum.is_some() {
                format!("PASS({})", sb.block.verify_frozen_0bit())
            } else {
                "活跃块".to_string()
            }
        );
    }
    println!(
        "  [RS-4 流式扩容总计] 共长出 {} 块64x64 | 冻结块0-bit校验={}/{} | 6大《史记》单元总保持={}/{} ({:.1}%)",
        blocks.len(),
        frozen_verified,
        frozen_total,
        total_kept,
        total_facts,
        100.0 * total_kept as f64 / total_facts as f64
    );

    assert_eq!(frozen_verified, frozen_total, "Every frozen Shiji block must preserve 0-bit checksum!");
    assert!(
        total_kept as f64 / total_facts as f64 >= 0.90,
        "Streaming 6-unit Shiji retention must stay >= 90%"
    );
}
