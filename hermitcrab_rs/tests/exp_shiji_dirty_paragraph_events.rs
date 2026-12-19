//! Isolated Experiment #10: Real Dirty `《史记》` Long-Paragraph Cross-Clause Event Alignment
//! & Detour-Noise Filtering Stress Test (`LP-0` .. `LP-3`).
//!
//! Strictly adheres to HermitCrab V2 & `AGENTS.md`:
//!   - ZERO manual `(前事, 后事)` curation, ZERO reading of `relation_type` or `roles`!
//!   - ZERO `(E1, E2)` pair chopping, ZERO `<SLOT>` masks, ZERO dictionaries/stopwords!
//!   - ZERO Softmax, ZERO averaging dilution, ZERO `感` seeds!
//!   - STRICT train/eval paragraph isolation: `110 train` source_groups vs `45 unseen dev+test`
//!     source_groups (`0` overlap!). OOV words in unseen paragraphs resolved strictly via 1-shot
//!     whole-clause context prediction (`predict_slot_from_context`)!
//!
//! Tests:
//!   - `LP-0`: Exact finite-difference gradient check (`max_err < 1e-7`, `|g| > 1e-3`) on the
//!       multi-clause `O(L)` event compressor -> Lie-gated `8x8` narrative chain -> asymmetric
//!       forward event predictor (`W_fwd`, `W_tgt`, sparse `ReLU²` hinge loss).
//!   - `LP-1` & `LP-2` & `LP-3` on REAL untouched `《史记》` multi-clause long paragraphs:
//!       * `LP-1A`: 4-way Next-Clause Retrieval on ALL 710 unseen transitions (vs Raw Lexical BoW & Stage-1a-only)
//!       * `LP-1B`: Hard Zero-Content-Word-Overlap Subset (~614 unseen pairs with ZERO shared >=2-char words!)
//!       * `LP-1C`: Strict Same-Paragraph Temporal Order Arrow (`C_t -> C_{t+1}` vs Reversed `C_{t+1} -> C_t`)
//!       * `LP-2`:  Dirty Detour Bombardment (injecting 2 real Shiji detours mid-paragraph) — measures
//!                  detour detection AUROC & state preservation with multiplicative `I_8 + g·α·M(e)` gate!
//!       * `LP-3`:  Honest Antonym Acid Test (`即位` vs `去世/自刎` BEFORE vs AFTER dirty cross-clause training)
//!                  + raw printout of real unseen hits & misses (zero sugarcoating!).

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const D: usize = 64;
const S: usize = 8;
const DECAY: f64 = 0.55;
const RADIAL_CAP: f64 = 6.0;
const STATE_CAP: f64 = 2.6;
const STEP_ALPHA: f64 = 0.45;
const EPS_NORM: f64 = 1e-4;
const NUM_DIRS: usize = 6;
const DIR_OFFSETS: [isize; NUM_DIRS] = [-1, 1, -2, 2, -3, 3];
const DIR_WEIGHTS: [f64; NUM_DIRS] = [1.0, 1.0, 0.50, 0.50, 0.30, 0.30];

type Vec64 = [f64; D];
type Mat8 = [[f64; S]; S];

// ============================================================================
// Deterministic PRNG & Pure 64D / 8x8 Linear Algebra
// ============================================================================
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn gauss(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    fn unit_vec64(&mut self) -> Vec64 {
        let mut v = [0.0; D];
        for x in &mut v {
            *x = self.gauss();
        }
        normalize64(&v)
    }
    fn mat64(&mut self, scale: f64) -> [[f64; D]; D] {
        let s = scale / (D as f64).sqrt();
        let mut m = [[0.0; D]; D];
        for r in &mut m {
            for c in r.iter_mut() {
                *c = self.gauss() * s;
            }
        }
        m
    }
    fn usize_below(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[inline]
fn dot64(a: &Vec64, b: &Vec64) -> f64 {
    let mut s = 0.0;
    for i in 0..D {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn norm2_64(a: &Vec64) -> f64 {
    dot64(a, a)
}

#[inline]
fn norm64(a: &Vec64) -> f64 {
    norm2_64(a).sqrt()
}

#[inline]
fn normalize64(a: &Vec64) -> Vec64 {
    let n = norm64(a);
    if n < 1e-12 {
        return [0.0; D];
    }
    let inv = 1.0 / n;
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = a[i] * inv;
    }
    out
}

#[inline]
fn cos64(a: &Vec64, b: &Vec64) -> f64 {
    let na = norm64(a);
    let nb = norm64(b);
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    dot64(a, b) / (na * nb)
}

#[inline]
fn smooth_unit64(v: &Vec64) -> (Vec64, f64) {
    let denom = (EPS_NORM * EPS_NORM + norm2_64(v)).sqrt();
    let inv = 1.0 / denom;
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = v[i] * inv;
    }
    (out, denom)
}

#[inline]
fn smooth_unit64_bwd(v: &Vec64, denom: f64, g_out: &Vec64) -> Vec64 {
    let d_gv = dot64(g_out, v);
    let inv = 1.0 / denom;
    let coeff = d_gv * inv * inv * inv;
    let mut gv = [0.0; D];
    for i in 0..D {
        gv[i] = g_out[i] * inv - coeff * v[i];
    }
    gv
}

#[inline]
fn radial_cap64(h: &Vec64, cap: f64) -> (Vec64, f64, f64) {
    let r = (EPS_NORM * EPS_NORM + norm2_64(h)).sqrt();
    let s = 1.0 / (1.0 + r / cap);
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = s * h[i];
    }
    (out, r, s)
}

#[inline]
fn radial_cap64_bwd(h: &Vec64, r: f64, s: f64, cap: f64, g_out: &Vec64) -> Vec64 {
    let gh = dot64(g_out, h);
    let coeff = (s * s / (cap * r)) * gh;
    let mut gh_in = [0.0; D];
    for i in 0..D {
        gh_in[i] = s * g_out[i] - coeff * h[i];
    }
    gh_in
}

#[inline]
fn soft_cap64(v: &Vec64, r_max: f64) -> (Vec64, f64) {
    let f2 = norm2_64(v);
    let denom = (1.0 + f2 / (r_max * r_max)).sqrt();
    let inv = 1.0 / denom;
    let mut out = [0.0; D];
    for i in 0..D {
        out[i] = v[i] * inv;
    }
    (out, denom)
}

#[inline]
fn soft_cap64_bwd(v: &Vec64, denom: f64, r_max: f64, g_out: &Vec64) -> Vec64 {
    let gv = dot64(g_out, v);
    let inv = 1.0 / denom;
    let coeff = gv * inv * inv * inv / (r_max * r_max);
    let mut g_in = [0.0; D];
    for i in 0..D {
        g_in[i] = g_out[i] * inv - coeff * v[i];
    }
    g_in
}

#[inline]
fn vec64_to_mat8(v: &Vec64) -> Mat8 {
    let mut m = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            m[i][j] = v[i * S + j];
        }
    }
    m
}

#[inline]
fn mat8_to_vec64(m: &Mat8) -> Vec64 {
    let mut v = [0.0; D];
    for i in 0..S {
        for j in 0..S {
            v[i * S + j] = m[i][j];
        }
    }
    v
}

#[inline]
fn mat8_identity() -> Mat8 {
    let mut m = [[0.0; S]; S];
    for i in 0..S {
        m[i][i] = 1.0;
    }
    m
}

#[inline]
fn mat8_lie_op(e: &Vec64, gate: f64) -> Mat8 {
    // Pure multiplicative operator inside GL(8):
    //   `((1 - 0.65 * gate) * I_8) + (gate * 1.25) * M(e)`
    // - When `gate == 0.0` (filler/detour): exact `I_8` (100% lossless pass-through!)
    // - When `gate == 1.0` (active event): ||0.35·I_8||_F ≈ 0.99 vs ||1.25·M(e)||_F ≈ 1.25
    //   so the event operator actually rotates the 8x8 narrative state instead of drowning inside I_8!
    let diag_scale = 1.0 - 0.65 * gate;
    let ev_scale = 1.25 * gate;
    let mut m = [[0.0; S]; S];
    for i in 0..S {
        for j in 0..S {
            m[i][j] = ev_scale * e[i * S + j];
        }
        m[i][i] += diag_scale;
    }
    m
}

#[inline]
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

#[inline]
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

#[inline]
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

fn checksum_f64_slice(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        h ^= x.to_bits();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ============================================================================
// Real `《史记》` Long-Paragraph Loader (Zero Leakage: Disjoint source_groups!)
//   - NEVER reads `relation_type` or `roles`!
//   - Deduplicates by `source_group` (takes longest intact multi-sentence quote per source_group)
//   - Preserves ALL real background descriptions, dialogue filler, and narrative detours!
// ============================================================================
#[derive(Clone, Debug)]
struct RealParagraph {
    source_group: String,
    split: String,
    clauses: Vec<Vec<String>>,
}

fn load_real_shiji_paragraphs() -> (Vec<RealParagraph>, Vec<RealParagraph>) {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop();
    path.push("data/shiji/units/shiji_units_merged_173.jsonl");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));

    let mut sg_best_quote: FxHashMap<String, String> = FxHashMap::default();
    let mut sg_split: FxHashMap<String, String> = FxHashMap::default();

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line).expect("valid jsonl");
        let sg = v["source_group"].as_str().unwrap_or("").to_string();
        let sp = v["split"].as_str().unwrap_or("").to_string();
        if sg.is_empty() {
            continue;
        }
        sg_split.entry(sg.clone()).or_insert(sp);
        let Some(facts) = v["facts"].as_array() else { continue };
        for f in facts {
            let q = f["evidence"]["quote"].as_str().unwrap_or("").trim();
            if q.is_empty() {
                continue;
            }
            let entry = sg_best_quote.entry(sg.clone()).or_default();
            if q.len() > entry.len() {
                *entry = q.to_string();
            }
        }
    }

    let mut sgs: Vec<String> = sg_best_quote.keys().cloned().collect();
    sgs.sort(); // deterministic order

    let mut train_paras = Vec::new();
    let mut eval_paras = Vec::new();

    for sg in sgs {
        let q = &sg_best_quote[&sg];
        let sp = &sg_split[&sg];
        let mut clauses: Vec<Vec<String>> = Vec::new();
        for seg in q.split(|c| matches!(c, '。' | '！' | '？' | '；' | '，')) {
            let toks: Vec<String> = seg
                .split_whitespace()
                .filter(|t| {
                    !matches!(
                        *t,
                        "“" | "”" | "：" | "、" | "（" | "）" | "‘" | "’" | "《" | "》"
                    )
                })
                .map(|s| s.to_string())
                .collect();
            if toks.len() >= 3 && toks.len() <= 20 {
                clauses.push(toks);
            }
        }
        if clauses.len() < 3 {
            continue;
        }
        let para = RealParagraph {
            source_group: sg,
            split: sp.clone(),
            clauses,
        };
        if sp == "train" {
            train_paras.push(para);
        } else {
            eval_paras.push(para);
        }
    }

    // Strict zero-overlap verification between train and unseen dev+test source_groups!
    let tr_set: FxHashSet<&str> = train_paras.iter().map(|p| p.source_group.as_str()).collect();
    for ep in &eval_paras {
        assert!(!tr_set.contains(ep.source_group.as_str()), "Data leakage detected!");
    }
    (train_paras, eval_paras)
}

// ============================================================================
// Stage 1a: Whole-Sentence Unsupervised `x -> y` Converter (Trained ONLY on train!)
// ============================================================================
struct WholeSentenceConverter {
    tok_to_id: FxHashMap<String, usize>,
    id_to_tok: Vec<String>,
    y_embs: Vec<Vec64>,
    freq: Vec<usize>,
    neg_cdf: Vec<f64>,
    w_dir: [[[f64; D]; D]; NUM_DIRS],
    rng: Rng64,
    frozen_checksum: Option<u64>,
}

impl WholeSentenceConverter {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let w_dir = [
            rng.mat64(0.85),
            rng.mat64(0.85),
            rng.mat64(0.75),
            rng.mat64(0.75),
            rng.mat64(0.65),
            rng.mat64(0.65),
        ];
        Self {
            tok_to_id: FxHashMap::default(),
            id_to_tok: Vec::new(),
            y_embs: Vec::new(),
            freq: Vec::new(),
            neg_cdf: Vec::new(),
            w_dir,
            rng,
            frozen_checksum: None,
        }
    }

    fn intern(&mut self, tok: &str) -> usize {
        if let Some(&id) = self.tok_to_id.get(tok) {
            return id;
        }
        let id = self.id_to_tok.len();
        self.tok_to_id.insert(tok.to_string(), id);
        self.id_to_tok.push(tok.to_string());
        let y0 = self.rng.unit_vec64();
        self.y_embs.push(y0);
        self.freq.push(0);
        id
    }

    fn y_unit(&self, id: usize) -> Vec64 {
        smooth_unit64(&self.y_embs[id]).0
    }

    fn build_neg_cdf(&mut self) {
        self.neg_cdf.clear();
        let mut acc = 0.0;
        for &f in &self.freq {
            acc += (f.max(1) as f64).powf(0.75);
            self.neg_cdf.push(acc);
        }
        if acc > 0.0 {
            for v in &mut self.neg_cdf {
                *v /= acc;
            }
        }
    }

    fn sample_neg(&mut self, forbid: usize) -> usize {
        let v_n = self.y_embs.len();
        if v_n <= 1 {
            return 0;
        }
        for _ in 0..4 {
            let u = self.rng.uniform();
            let idx = self.neg_cdf.partition_point(|&c| c < u).min(v_n - 1);
            if idx != forbid {
                return idx;
            }
        }
        (forbid + 1) % v_n
    }

    fn checksum(&self) -> u64 {
        let mut flat = Vec::with_capacity(self.y_embs.len() * D + NUM_DIRS * D * D);
        for v in &self.y_embs {
            flat.extend_from_slice(v);
        }
        for wd in &self.w_dir {
            for r in wd {
                flat.extend_from_slice(r);
            }
        }
        checksum_f64_slice(&flat)
    }

    fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }

    fn verify_frozen_0bit(&self) -> bool {
        self.frozen_checksum == Some(self.checksum())
    }

    /// 1-shot OOV role prediction from surrounding known converted words in the same clause!
    fn predict_slot_from_context(&self, toks: &[Option<usize>], pos: usize) -> Vec64 {
        let n = toks.len() as isize;
        let mut sum = [0.0; D];
        for d in 0..NUM_DIRS {
            let nb = (pos as isize) + DIR_OFFSETS[d];
            if nb >= 0 && nb < n {
                if let Some(nid) = toks[nb as usize] {
                    let y_nb = self.y_unit(nid);
                    let mut p = [0.0; D];
                    for i in 0..D {
                        let mut acc = 0.0;
                        for j in 0..D {
                            acc += self.w_dir[d][i][j] * y_nb[j];
                        }
                        p[i] = acc;
                    }
                    let pu = smooth_unit64(&p).0;
                    for i in 0..D {
                        sum[i] += DIR_WEIGHTS[d] * pu[i];
                    }
                }
            }
        }
        normalize64(&sum)
    }

    /// Convert ANY clause (even unseen dev+test clauses with OOV words!) into converted `y` vectors.
    /// Known words use their learned `y = f(x)`; unseen OOV words get 1-shot context assimilation!
    fn convert_clause(&self, words: &[String]) -> Vec<Vec64> {
        let toks: Vec<Option<usize>> = words.iter().map(|w| self.tok_to_id.get(w).copied()).collect();
        let mut out = Vec::with_capacity(toks.len());
        for t in 0..toks.len() {
            if let Some(id) = toks[t] {
                out.push(self.y_unit(id));
            } else {
                out.push(self.predict_slot_from_context(&toks, t));
            }
        }
        out
    }

    fn train_corpus(&mut self, clauses: &[Vec<usize>], epochs: usize, lr_w: f64, lr_y: f64) {
        for c in clauses {
            for &id in c {
                self.freq[id] += 1;
            }
        }
        self.build_neg_cdf();

        let mut order: Vec<usize> = (0..clauses.len()).collect();
        let k_neg = 6;
        let neg_weight = 0.85;
        let clip = |g: f64| g.clamp(-2.0, 2.0);

        for ep in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = self.rng.usize_below(i + 1);
                order.swap(i, j);
            }
            let decay_lr = 1.0 / (1.0 + 0.03 * (ep as f64));
            let lw = lr_w * decay_lr;
            let ly = lr_y * decay_lr;

            for &idx in &order {
                let sent = &clauses[idx];
                let n = sent.len();
                if n < 2 {
                    continue;
                }
                let mut y_u = Vec::with_capacity(n);
                let mut y_den = Vec::with_capacity(n);
                for &id in sent {
                    let (u, den) = smooth_unit64(&self.y_embs[id]);
                    y_u.push(u);
                    y_den.push(den);
                }

                let mut gw_dir = [[[0.0; D]; D]; NUM_DIRS];
                let mut gy_embs: FxHashMap<usize, Vec64> = FxHashMap::default();

                for t in 0..n {
                    let tid = sent[t];
                    for d in 0..NUM_DIRS {
                        let nb_idx = (t as isize) + DIR_OFFSETS[d];
                        if nb_idx < 0 || nb_idx >= (n as isize) {
                            continue;
                        }
                        let nb = nb_idx as usize;
                        let nb_id = sent[nb];
                        let wd = DIR_WEIGHTS[d];

                        let mut p = [0.0; D];
                        for i in 0..D {
                            let mut acc = 0.0;
                            for j in 0..D {
                                acc += self.w_dir[d][i][j] * y_u[nb][j];
                            }
                            p[i] = acc;
                        }
                        let (y_hat, den_p) = smooth_unit64(&p);

                        let diff_pos = 1.0 - dot64(&y_hat, &y_u[t]);
                        let mut gy_hat = [0.0; D];
                        let mut gy_ut = [0.0; D];
                        let c_pos = -wd * diff_pos;
                        for i in 0..D {
                            gy_hat[i] += c_pos * y_u[t][i];
                            gy_ut[i] += c_pos * y_hat[i];
                        }
                        let gy_raw_t = smooth_unit64_bwd(&self.y_embs[tid], y_den[t], &gy_ut);
                        let ent_t = gy_embs.entry(tid).or_insert([0.0; D]);
                        for i in 0..D {
                            ent_t[i] += gy_raw_t[i];
                        }

                        for _ in 0..k_neg {
                            let nid = self.sample_neg(tid);
                            let (yn, den_n) = smooth_unit64(&self.y_embs[nid]);
                            let d_neg = dot64(&y_hat, &yn);
                            if d_neg > 0.0 {
                                let c_neg = wd * neg_weight * d_neg;
                                let mut gyn = [0.0; D];
                                for i in 0..D {
                                    gy_hat[i] += c_neg * yn[i];
                                    gyn[i] = c_neg * y_hat[i];
                                }
                                let g_raw_n = smooth_unit64_bwd(&self.y_embs[nid], den_n, &gyn);
                                let ent_n = gy_embs.entry(nid).or_insert([0.0; D]);
                                for i in 0..D {
                                    ent_n[i] += g_raw_n[i];
                                }
                            }
                        }

                        let gp = smooth_unit64_bwd(&p, den_p, &gy_hat);
                        let mut gy_unb = [0.0; D];
                        for i in 0..D {
                            let gpi = gp[i];
                            for j in 0..D {
                                gw_dir[d][i][j] += gpi * y_u[nb][j];
                                gy_unb[j] += self.w_dir[d][i][j] * gpi;
                            }
                        }
                        let gy_raw_nb = smooth_unit64_bwd(&self.y_embs[nb_id], y_den[nb], &gy_unb);
                        let ent_nb = gy_embs.entry(nb_id).or_insert([0.0; D]);
                        for i in 0..D {
                            ent_nb[i] += gy_raw_nb[i];
                        }
                    }
                }

                for d in 0..NUM_DIRS {
                    for i in 0..D {
                        for j in 0..D {
                            self.w_dir[d][i][j] -= lw * clip(gw_dir[d][i][j]);
                        }
                    }
                }
                for (id, gv) in gy_embs {
                    let scale = ly / (1.0 + 0.05 * (self.freq[id] as f64)).sqrt();
                    for j in 0..D {
                        self.y_embs[id][j] -= scale * clip(gv[j]);
                    }
                    self.y_embs[id] = normalize64(&self.y_embs[id]);
                }
            }
        }
    }
}

// ============================================================================
// Stage 1b: Dirty Long-Paragraph Cross-Clause Event Compressor + Asymmetric `8x8` Chain
//   - Compresses each raw clause in O(L) into 1 compact 64D event vector `e_k`
//   - Evolves `8x8` narrative state via pure multiplicative `S_{t+1} = soft_cap(S_t · (I_8 + g·α·M(e_t)))`
//   - Predicts forward continuation via asymmetric QK (`W_fwd · vec64(S)` vs `W_tgt · e_next`)
//   - Sparse `ReLU²` hinge repulsion against cross-paragraph distractors AND backward-order transitions!
// ============================================================================
struct CrossClauseEventModel {
    // O(L) Whole-Clause Event Compressor (64x64)
    c_self: [[f64; D]; D],
    c_l: [[f64; D]; D],
    c_r: [[f64; D]; D],
    c_b: Vec64,
    c_out: [[f64; D]; D],

    // Inner 8x8 narrative state initial matrix
    init_state: Vec64,

    // Asymmetric forward transition head (`W_fwd · vec64(S_t) -> e_{t+1}`, ZERO redundant W_tgt
    // so `e_k` itself is forced isotropic across 64D instead of collapsing into a +0.80 cone!)
    w_fwd: [[f64; D]; D],
    // Direct 1-step asymmetric event transition (`W_step · e_t -> e_{t+1}`) for clean 1-step arrow of time
    w_step: [[f64; D]; D],
}

struct ClauseCache {
    xs: Vec<Vec64>,
    ls: Vec<Vec64>,
    rs: Vec<Vec64>,
    zs: Vec<Vec64>,
    h: Vec64,
    r_h: f64,
    s_h: f64,
    h_cap: Vec64,
    raw_e: Vec64,
    den_e: f64,
    e_vec: Vec64,
}

struct EventModelGrad {
    c_self: [[f64; D]; D],
    c_l: [[f64; D]; D],
    c_r: [[f64; D]; D],
    c_b: Vec64,
    c_out: [[f64; D]; D],
    init_state: Vec64,
    w_fwd: [[f64; D]; D],
    w_step: [[f64; D]; D],
}

impl EventModelGrad {
    fn zero() -> Self {
        Self {
            c_self: [[0.0; D]; D],
            c_l: [[0.0; D]; D],
            c_r: [[0.0; D]; D],
            c_b: [0.0; D],
            c_out: [[0.0; D]; D],
            init_state: [0.0; D],
            w_fwd: [[0.0; D]; D],
            w_step: [[0.0; D]; D],
        }
    }
}

impl CrossClauseEventModel {
    fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let mut init_m = [[0.0; S]; S];
        for i in 0..S {
            for j in 0..S {
                init_m[i][j] = if i == j { 0.65 } else { rng.gauss() * 0.05 };
            }
        }
        Self {
            c_self: rng.mat64(0.65),
            c_l: rng.mat64(0.45),
            c_r: rng.mat64(0.45),
            c_b: [-0.05; D],
            c_out: rng.mat64(0.85),
            init_state: mat8_to_vec64(&init_m),
            w_fwd: rng.mat64(0.80),
            w_step: rng.mat64(0.80),
        }
    }

    fn compress_clause(&self, xs: &[Vec64]) -> ClauseCache {
        let n = xs.len();
        let mut ls = vec![[0.0; D]; n];
        let mut rs = vec![[0.0; D]; n];
        for t in 1..n {
            for j in 0..D {
                ls[t][j] = DECAY * ls[t - 1][j] + xs[t - 1][j];
            }
        }
        if n >= 2 {
            for t in (0..n - 1).rev() {
                for j in 0..D {
                    rs[t][j] = DECAY * rs[t + 1][j] + xs[t + 1][j];
                }
            }
        }
        let mut zs = vec![[0.0; D]; n];
        let mut h = [0.0; D];
        for t in 0..n {
            for i in 0..D {
                let mut acc = self.c_b[i];
                for j in 0..D {
                    acc += self.c_self[i][j] * xs[t][j]
                        + self.c_l[i][j] * ls[t][j]
                        + self.c_r[i][j] * rs[t][j];
                }
                zs[t][i] = acc;
                if acc > 0.0 {
                    h[i] += acc * acc;
                }
            }
        }
        let (h_cap, r_h, s_h) = radial_cap64(&h, RADIAL_CAP);
        let mut raw_e = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.c_out[i][j] * h_cap[j];
            }
            raw_e[i] = acc;
        }
        let (e_vec, den_e) = soft_cap64(&raw_e, STATE_CAP);
        ClauseCache {
            xs: xs.to_vec(),
            ls,
            rs,
            zs,
            h,
            r_h,
            s_h,
            h_cap,
            raw_e,
            den_e,
            e_vec,
        }
    }

    fn backprop_clause(&self, cc: &ClauseCache, g_e: &Vec64, grad: &mut EventModelGrad) {
        let g_raw_e = soft_cap64_bwd(&cc.raw_e, cc.den_e, STATE_CAP, g_e);
        let mut gh_cap = [0.0; D];
        for i in 0..D {
            let gi = g_raw_e[i];
            for j in 0..D {
                grad.c_out[i][j] += gi * cc.h_cap[j];
                gh_cap[j] += self.c_out[i][j] * gi;
            }
        }
        let gh = radial_cap64_bwd(&cc.h, cc.r_h, cc.s_h, RADIAL_CAP, &gh_cap);
        for t in 0..cc.xs.len() {
            for i in 0..D {
                if cc.zs[t][i] > 0.0 {
                    let gzi = gh[i] * 2.0 * cc.zs[t][i];
                    grad.c_b[i] += gzi;
                    for j in 0..D {
                        grad.c_self[i][j] += gzi * cc.xs[t][j];
                        grad.c_l[i][j] += gzi * cc.ls[t][j];
                        grad.c_r[i][j] += gzi * cc.rs[t][j];
                    }
                }
            }
        }
    }

    #[inline]
    fn matvec_unit(w: &[[f64; D]; D], x: &Vec64) -> (Vec64, Vec64, f64) {
        let mut raw = [0.0; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += w[i][j] * x[j];
            }
            raw[i] = acc;
        }
        let (u, den) = smooth_unit64(&raw);
        (raw, u, den)
    }

    /// Forward roll of a sequence of clauses through the `8x8` Lie-multiplicative narrative chain.
    /// If `use_detour_gate == true`, each clause after the first is scored against the current
    /// predicted continuation via sparse `ReLU²` resonance gate `g_k ∈ [0, 1]`; filler/detour
    /// clauses get `g_k -> 0` so `I_8 + g_k·α·M(e_k) -> I_8` (lossless skip!).
    fn roll_narrative_state(&self, clauses_y: &[Vec<Vec64>], use_detour_gate: bool, gate_tau: f64) -> (Mat8, Vec<f64>) {
        let mut state = vec64_to_mat8(&self.init_state);
        let mut gates = Vec::with_capacity(clauses_y.len());
        for (idx, cy) in clauses_y.iter().enumerate() {
            let cc = self.compress_clause(cy);
            let g = if use_detour_gate && idx >= 1 {
                let sv = mat8_to_vec64(&state);
                let (_, q_pred, _) = Self::matvec_unit(&self.w_fwd, &sv);
                let (u_cur, _) = smooth_unit64(&cc.e_vec);
                let res = (dot64(&q_pred, &u_cur) - gate_tau).max(0.0);
                // Smooth saturating ReLU² resonance gate in [0, 1] (ZERO Softmax!)
                let r2 = res * res;
                r2 / (r2 + 0.06)
            } else {
                1.0
            };
            gates.push(g);
            let op = mat8_lie_op(&cc.e_vec, g);
            let prod = mat8_mul(&state, &op);
            let pre_v = mat8_to_vec64(&prod);
            let (cap_v, _) = soft_cap64(&pre_v, STATE_CAP);
            state = vec64_to_mat8(&cap_v);
        }
        (state, gates)
    }

    /// Asymmetric multi-clause continuation score: how well `next_clause` follows `hist`!
    fn score_continuation(&self, hist: &[Vec<Vec64>], next_clause: &[Vec64], use_detour_gate: bool, gate_tau: f64) -> f64 {
        let (state, _) = self.roll_narrative_state(hist, use_detour_gate, gate_tau);
        let sv = mat8_to_vec64(&state);
        let (_, q_pred, _) = Self::matvec_unit(&self.w_fwd, &sv);
        let cc_next = self.compress_clause(next_clause);
        let (u_next, _) = smooth_unit64(&cc_next.e_vec);
        dot64(&q_pred, &u_next)
    }

    /// Direct 1-step asymmetric forward transition score `C_a -> C_b` (`W_step · e_a` vs `e_b`)
    fn score_1step_arrow(&self, clause_a: &[Vec64], clause_b: &[Vec64]) -> f64 {
        let ca = self.compress_clause(clause_a);
        let cb = self.compress_clause(clause_b);
        let (_, q_a, _) = Self::matvec_unit(&self.w_step, &ca.e_vec);
        let (u_b, _) = smooth_unit64(&cb.e_vec);
        dot64(&q_a, &u_b)
    }

    /// Exact loss & analytic gradient for ONE rolling window `[hist_0 .. hist_{w-1}]` predicting `pos_next`,
    /// PLUS exact 1-step forward (`hist[last] -> pos_next`) vs reversed (`pos_next -> hist[last]`) margin!
    fn window_loss_and_grad(
        &self,
        hist: &[Vec<Vec64>],
        pos_next: &[Vec64],
        skip_next: Option<&[Vec64]>,
        cross_negs: &[&[Vec64]],
    ) -> (f64, EventModelGrad) {
        let w = hist.len();
        let mut h_caches = Vec::with_capacity(w);
        for c in hist {
            h_caches.push(self.compress_clause(c));
        }

        // Roll 8x8 narrative state forward across `hist`
        let mut states = Vec::with_capacity(w + 1);
        let mut pre_caps = Vec::with_capacity(w);
        let mut cap_dens = Vec::with_capacity(w);
        states.push(vec64_to_mat8(&self.init_state));
        for k in 0..w {
            let op = mat8_lie_op(&h_caches[k].e_vec, 1.0);
            let prod = mat8_mul(&states[k], &op);
            let pre_v = mat8_to_vec64(&prod);
            let (cap_v, den) = soft_cap64(&pre_v, STATE_CAP);
            pre_caps.push(pre_v);
            cap_dens.push(den);
            states.push(vec64_to_mat8(&cap_v));
        }

        let final_sv = mat8_to_vec64(&states[w]);
        let (raw_q, u_q, den_q) = Self::matvec_unit(&self.w_fwd, &final_sv);

        let mut loss = 0.0;
        let mut grad = EventModelGrad::zero();
        let mut gu_q = [0.0; D];

        // Compress pos_next once (reused for both chain loss and 1-step temporal arrow loss!)
        let cc_pos = self.compress_clause(pos_next);
        let (u_pos, den_upos) = smooth_unit64(&cc_pos.e_vec);
        let mut g_epos = [0.0; D];

        // 1. Multi-clause 8x8 chain positive: `hist -> pos_next` (direct to `u_pos`, forcing `e_k` isotropic!)
        {
            let d = dot64(&u_q, &u_pos);
            let diff = 1.0 - d;
            loss += 0.5 * diff * diff;
            let coeff = -diff;
            let mut gu_p = [0.0; D];
            for i in 0..D {
                gu_q[i] += coeff * u_pos[i];
                gu_p[i] = coeff * u_q[i];
            }
            let ge = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
            for i in 0..D {
                g_epos[i] += ge[i];
            }
        }

        // 2. Skip-1 forward positive: `hist -> C_{t+2}` (bridges parenthetical filler!)
        if let Some(sk) = skip_next {
            let cc_sk = self.compress_clause(sk);
            let (u_sk, den_sk) = smooth_unit64(&cc_sk.e_vec);
            let diff = 1.0 - dot64(&u_q, &u_sk);
            loss += 0.5 * 0.35 * diff * diff;
            let coeff = -0.35 * diff;
            let mut gu_sk = [0.0; D];
            for i in 0..D {
                gu_q[i] += coeff * u_sk[i];
                gu_sk[i] = coeff * u_q[i];
            }
            let ge_sk = smooth_unit64_bwd(&cc_sk.e_vec, den_sk, &gu_sk);
            self.backprop_clause(&cc_sk, &ge_sk, &mut grad);
        }

        // 3. Cross-paragraph distractors:
        //    (a) Query-to-negative sparse ReLU² hinge: `dot(u_q, u_neg) <= 0`
        //    (b) Direct Event-to-Event Isotropy repulsion: `dot(u_pos, u_neg) <= 0`
        //        Mathematically destroys the BYOL/SimCLR cone-collapse stationary point (`u_pos == u_neg == v_0`)!
        //    (c) Also push 1-step `W_step · e_last` away from cross-paragraph distractors!
        let last = w - 1;
        let mut g_elast_extra = [0.0; D];
        let (raw_fwd_1, q_fwd_1, den_fwd_1) = Self::matvec_unit(&self.w_step, &h_caches[last].e_vec);
        let mut gq_fwd_1 = [0.0; D];

        for &neg in cross_negs {
            let cc_neg = self.compress_clause(neg);
            let (u_neg, den_neg) = smooth_unit64(&cc_neg.e_vec);
            let mut gu_neg = [0.0; D];
            let mut active = false;

            let h_q = dot64(&u_q, &u_neg);
            if h_q > 0.0 {
                loss += 0.5 * 0.85 * h_q * h_q;
                let coeff = 0.85 * h_q;
                for i in 0..D {
                    gu_q[i] += coeff * u_neg[i];
                    gu_neg[i] += coeff * u_q[i];
                }
                active = true;
            }
            // Direct event-to-event uniformity repulsion (kills +0.826 cone collapse!)
            let h_iso = dot64(&u_pos, &u_neg);
            if h_iso > 0.0 {
                loss += 0.5 * 0.95 * h_iso * h_iso;
                let coeff = 0.95 * h_iso;
                let mut gu_p = [0.0; D];
                for i in 0..D {
                    gu_p[i] = coeff * u_neg[i];
                    gu_neg[i] += coeff * u_pos[i];
                }
                let gep = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
                for i in 0..D {
                    g_epos[i] += gep[i];
                }
                active = true;
            }
            // Also repel 1-step forward predictor from cross-paragraph distractors
            let h_1 = dot64(&q_fwd_1, &u_neg);
            if h_1 > 0.0 {
                loss += 0.5 * 0.45 * h_1 * h_1;
                let coeff = 0.45 * h_1;
                for i in 0..D {
                    gq_fwd_1[i] += coeff * u_neg[i];
                    gu_neg[i] += coeff * q_fwd_1[i];
                }
                active = true;
            }
            if active {
                let ge_neg = smooth_unit64_bwd(&cc_neg.e_vec, den_neg, &gu_neg);
                self.backprop_clause(&cc_neg, &ge_neg, &mut grad);
            }
        }

        // 4. Direct 1-step Asymmetric Forward Arrow of Time (`C_t -> C_{t+1}` beats reversed `C_{t+1} -> C_t`!)
        {
            let (u_last, den_ulast) = smooth_unit64(&h_caches[last].e_vec);
            let (raw_rev, q_rev, den_rev) = Self::matvec_unit(&self.w_step, &cc_pos.e_vec);
            let s_fwd = dot64(&q_fwd_1, &u_pos);
            let s_rev = dot64(&q_rev, &u_last);
            // Positive pull on 1-step forward `C_t -> C_{t+1}`
            let d1 = 1.0 - s_fwd;
            loss += 0.5 * 0.50 * d1 * d1;
            {
                let c1 = -0.50 * d1;
                let mut gu_p = [0.0; D];
                for i in 0..D {
                    gq_fwd_1[i] += c1 * u_pos[i];
                    gu_p[i] = c1 * q_fwd_1[i];
                }
                let gep = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
                for i in 0..D {
                    g_epos[i] += gep[i];
                }
            }
            // Pairwise ReLU² margin: want `s_fwd - s_rev >= 0.45` (strictly aligned with LP-1C!)
            let gap = 0.45 - (s_fwd - s_rev);
            if gap > 0.0 {
                let w_ord = 1.10;
                loss += 0.5 * w_ord * gap * gap;
                let c = -w_ord * gap; // dL/d(s_fwd) = c, dL/d(s_rev) = -c
                let mut gu_p = [0.0; D];
                let mut gq_rev = [0.0; D];
                let mut gu_l = [0.0; D];
                for i in 0..D {
                    gq_fwd_1[i] += c * u_pos[i];
                    gu_p[i] = c * q_fwd_1[i];
                    gq_rev[i] = -c * u_last[i];
                    gu_l[i] = -c * q_rev[i];
                }
                let gr_rev = smooth_unit64_bwd(&raw_rev, den_rev, &gq_rev);
                for i in 0..D {
                    let gr = gr_rev[i];
                    for j in 0..D {
                        grad.w_step[i][j] += gr * cc_pos.e_vec[j];
                        g_epos[j] += self.w_step[i][j] * gr;
                    }
                }
                let gep = smooth_unit64_bwd(&cc_pos.e_vec, den_upos, &gu_p);
                let gel = smooth_unit64_bwd(&h_caches[last].e_vec, den_ulast, &gu_l);
                for i in 0..D {
                    g_epos[i] += gep[i];
                    g_elast_extra[i] += gel[i];
                }
            }
            // Backprop accumulated gq_fwd_1 -> W_step, e_last
            let gr_fwd = smooth_unit64_bwd(&raw_fwd_1, den_fwd_1, &gq_fwd_1);
            for i in 0..D {
                let gf = gr_fwd[i];
                for j in 0..D {
                    grad.w_step[i][j] += gf * h_caches[last].e_vec[j];
                    g_elast_extra[j] += self.w_step[i][j] * gf;
                }
            }
        }
        self.backprop_clause(&cc_pos, &g_epos, &mut grad);

        // Backprop gu_q -> W_fwd -> final_sv -> 8x8 BPTT -> Stage 1 O(L) compressor!
        let g_raw_q = smooth_unit64_bwd(&raw_q, den_q, &gu_q);
        let mut g_state_v = [0.0; D];
        for i in 0..D {
            let gi = g_raw_q[i];
            for j in 0..D {
                grad.w_fwd[i][j] += gi * final_sv[j];
                g_state_v[j] += self.w_fwd[i][j] * gi;
            }
        }

        for k in (0..w).rev() {
            let g_pre_v = soft_cap64_bwd(&pre_caps[k], cap_dens[k], STATE_CAP, &g_state_v);
            let g_prod = vec64_to_mat8(&g_pre_v);
            let op_k = mat8_lie_op(&h_caches[k].e_vec, 1.0);
            let g_prev_state = mat8_mul_bt(&g_prod, &op_k);
            let g_op_k = mat8_at_mul(&states[k], &g_prod);
            let mut g_ek = mat8_to_vec64(&g_op_k);
            for v in &mut g_ek {
                *v *= 1.25;
            }
            if k == last {
                for i in 0..D {
                    g_ek[i] += g_elast_extra[i];
                }
            }
            self.backprop_clause(&h_caches[k], &g_ek, &mut grad);
            g_state_v = mat8_to_vec64(&g_prev_state);
        }
        grad.init_state = g_state_v;

        (loss, grad)
    }

    fn apply_grad(&mut self, g: &EventModelGrad, lr: f64, wd: f64) {
        let clip = |v: f64| v.clamp(-2.0, 2.0);
        let keep = 1.0 - lr * wd;
        for i in 0..D {
            self.c_b[i] = self.c_b[i] * keep - lr * clip(g.c_b[i]);
            self.init_state[i] = self.init_state[i] * keep - lr * clip(g.init_state[i]);
            for j in 0..D {
                self.c_self[i][j] = self.c_self[i][j] * keep - lr * clip(g.c_self[i][j]);
                self.c_l[i][j] = self.c_l[i][j] * keep - lr * clip(g.c_l[i][j]);
                self.c_r[i][j] = self.c_r[i][j] * keep - lr * clip(g.c_r[i][j]);
                self.c_out[i][j] = self.c_out[i][j] * keep - lr * clip(g.c_out[i][j]);
                self.w_fwd[i][j] = self.w_fwd[i][j] * keep - lr * clip(g.w_fwd[i][j]);
                self.w_step[i][j] = self.w_step[i][j] * keep - lr * clip(g.w_step[i][j]);
            }
        }
    }

    /// Train purely on RAW dirty multi-clause paragraphs (ZERO labels, ZERO manual pair cleaning!)
    fn train_dirty_paragraphs(&mut self, paras_y: &[Vec<Vec<Vec64>>], epochs: usize, lr: f64, seed: u64) {
        let mut rng = Rng64::new(seed);
        let num_p = paras_y.len();
        let mut transitions: Vec<(usize, usize)> = Vec::new();
        for (pi, p) in paras_y.iter().enumerate() {
            for ci in 0..p.len().saturating_sub(1) {
                transitions.push((pi, ci));
            }
        }

        for ep in 0..epochs {
            for i in (1..transitions.len()).rev() {
                let j = rng.usize_below(i + 1);
                transitions.swap(i, j);
            }
            let cur_lr = lr / (1.0 + 0.08 * (ep as f64));
            for &(pi, ci) in &transitions {
                let p = &paras_y[pi];
                let start = ci.saturating_sub(2);
                let hist = &p[start..=ci];
                let pos_next = &p[ci + 1];
                let skip_next = if ci + 2 < p.len() { Some(p[ci + 2].as_slice()) } else { None };

                let mut neg_slices: Vec<&[Vec64]> = Vec::with_capacity(6);
                for _ in 0..6 {
                    let mut opi = rng.usize_below(num_p);
                    if opi == pi && num_p > 1 {
                        opi = (opi + 1) % num_p;
                    }
                    let op = &paras_y[opi];
                    let oci = rng.usize_below(op.len());
                    neg_slices.push(op[oci].as_slice());
                }

                let (_, grad) = self.window_loss_and_grad(hist, pos_next, skip_next, &neg_slices);
                self.apply_grad(&grad, cur_lr, 1e-3);
            }
        }
    }
}

// ============================================================================
// Baseline Helpers: Dumb Lexical Word Overlap & Stage-1a Intra-Only Cosine
// ============================================================================
fn lexical_overlap_score(hist_clauses: &[Vec<String>], cand: &[String]) -> f64 {
    let mut h_set: FxHashSet<&str> = FxHashSet::default();
    for c in hist_clauses {
        for w in c {
            h_set.insert(w.as_str());
        }
    }
    if cand.is_empty() || h_set.is_empty() {
        return 0.0;
    }
    let mut hits = 0.0;
    for w in cand {
        if h_set.contains(w.as_str()) {
            // Give >=2-char content words slightly more weight as natural lexical baseline
            hits += if w.chars().count() >= 2 { 2.0 } else { 0.5 };
        }
    }
    hits / (cand.len() as f64)
}

fn intra_only_score(hist_y: &[Vec<Vec64>], cand_y: &[Vec64]) -> f64 {
    let mut sh = [0.0; D];
    for c in hist_y {
        for v in c {
            for i in 0..D {
                sh[i] += v[i];
            }
        }
    }
    let mut sc = [0.0; D];
    for v in cand_y {
        for i in 0..D {
            sc[i] += v[i];
        }
    }
    cos64(&sh, &sc)
}

fn share_content_word(a: &[String], b: &[String]) -> bool {
    let sa: FxHashSet<&str> = a
        .iter()
        .filter(|w| w.chars().count() >= 2)
        .map(|s| s.as_str())
        .collect();
    b.iter().any(|w| w.chars().count() >= 2 && sa.contains(w.as_str()))
}

// ============================================================================
// TEST LP-0: Exact Finite-Difference Gradient Check
// ============================================================================
#[test]
fn exp_lp0_dirty_paragraph_gradient_check() {
    println!("\n===========================================================================");
    println!("  [LP-0 梯度数值验证] 脏长文跨句事件压缩 + Lie门控8x8状态链 + 非对称前向预测");
    println!("===========================================================================");

    let mut model = CrossClauseEventModel::new(202610);
    let mut rng = Rng64::new(10101);
    let hist = vec![
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()],
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()],
        vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()],
    ];
    let pos = vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()];
    let skip = vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()];
    let neg1 = vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()];
    let neg2 = vec![rng.unit_vec64(), rng.unit_vec64(), rng.unit_vec64()];
    let negs = vec![neg1.as_slice(), neg2.as_slice()];

    let (_, grad) = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs);
    let eps = 1e-6;
    let mut max_err = 0.0f64;
    let mut max_grad = 0.0f64;

    for &(i, j) in &[(0, 4), (15, 29), (42, 7), (60, 51)] {
        model.c_self[i][j] += eps;
        let lp = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.c_self[i][j] -= 2.0 * eps;
        let lm = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.c_self[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.c_self[i][j]).abs());

        model.c_l[i][j] += eps;
        let lp = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.c_l[i][j] -= 2.0 * eps;
        let lm = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.c_l[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.c_l[i][j]).abs());

        model.c_out[i][j] += eps;
        let lp = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.c_out[i][j] -= 2.0 * eps;
        let lm = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.c_out[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.c_out[i][j]).abs());

        model.w_fwd[i][j] += eps;
        let lp = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.w_fwd[i][j] -= 2.0 * eps;
        let lm = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.w_fwd[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.w_fwd[i][j]).abs());

        model.w_step[i][j] += eps;
        let lp = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.w_step[i][j] -= 2.0 * eps;
        let lm = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.w_step[i][j] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.w_step[i][j]).abs());
    }
    for &i in &[0, 11, 35, 62] {
        model.init_state[i] += eps;
        let lp = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.init_state[i] -= 2.0 * eps;
        let lm = model.window_loss_and_grad(&hist, &pos, Some(&skip), &negs).0;
        model.init_state[i] += eps;
        let num = (lp - lm) / (2.0 * eps);
        max_grad = max_grad.max(num.abs());
        max_err = max_err.max((num - grad.init_state[i]).abs());
    }

    println!("  跨句事件模型 (3步8x8 BPTT + 负例/倒序反传) max_err={:.3e} (|g|={:.3e})", max_err, max_grad);
    assert!(max_grad > 1e-3, "Gradient is dead!");
    assert!(max_err < 1e-7, "Gradient error too large: {}", max_err);
}

// ============================================================================
// TEST LP-1, LP-2, LP-3: Real Dirty `《史记》` Long-Paragraph Cold-Water War!
// ============================================================================
#[test]
fn exp_lp1_lp2_lp3_real_shiji_dirty_long_paragraphs() {
    println!("\n===========================================================================");
    println!("  [第10组压测 LP-1~LP-3] 真实《史记》脏长文跨句事件对齐 + 闲笔插句抗噪实战");
    println!("===========================================================================");

    let t_total = Instant::now();
    let (train_paras, eval_paras) = load_real_shiji_paragraphs();
    let train_clause_cnt: usize = train_paras.iter().map(|p| p.clauses.len()).sum();
    let eval_clause_cnt: usize = eval_paras.iter().map(|p| p.clauses.len()).sum();

    println!(
        "  [严格隔离加载] train={} 整段({} 分句) | 未见 dev+test={} 整段({} 分句) | source_group重叠=0",
        train_paras.len(),
        train_clause_cnt,
        eval_paras.len(),
        eval_clause_cnt
    );

    // ------------------------------------------------------------------------
    // Stage 1a: Train Whole-Sentence `x -> y` Converter EXCLUSIVELY on `train`!
    // ------------------------------------------------------------------------
    let t_s1a = Instant::now();
    let mut conv = WholeSentenceConverter::new(2026);
    let mut train_clauses_enc: Vec<Vec<usize>> = Vec::with_capacity(train_clause_cnt);
    for p in &train_paras {
        for c in &p.clauses {
            let enc: Vec<usize> = c.iter().map(|w| conv.intern(w)).collect();
            train_clauses_enc.push(enc);
        }
    }
    conv.train_corpus(&train_clauses_enc, 12, 0.015, 0.14);
    conv.freeze(); // 0-bit freeze!
    let s1a_s = t_s1a.elapsed().as_secs_f64();

    // Count OOV word rate in strictly unseen dev+test paragraphs (honest metric!)
    let mut eval_total_words = 0usize;
    let mut eval_oov_words = 0usize;
    for p in &eval_paras {
        for c in &p.clauses {
            for w in c {
                eval_total_words += 1;
                if !conv.tok_to_id.contains_key(w) {
                    eval_oov_words += 1;
                }
            }
        }
    }
    println!(
        "  [Stage 1a 完成] 耗时 {:.2}s | 仅train词表={} 词 | 0-bit冻结={} | 未见dev+test生词率={}/{} ({:.1}%, 靠整句1-shot同化!)",
        s1a_s,
        conv.id_to_tok.len(),
        conv.verify_frozen_0bit(),
        eval_oov_words,
        eval_total_words,
        100.0 * (eval_oov_words as f64) / (eval_total_words.max(1) as f64)
    );

    // Pre-convert all train and unseen eval paragraphs using frozen Stage 1a (OOV uses 1-shot context!)
    let train_paras_y: Vec<Vec<Vec<Vec64>>> = train_paras
        .iter()
        .map(|p| p.clauses.iter().map(|c| conv.convert_clause(c)).collect())
        .collect();
    let eval_paras_y: Vec<Vec<Vec<Vec64>>> = eval_paras
        .iter()
        .map(|p| p.clauses.iter().map(|c| conv.convert_clause(c)).collect())
        .collect();

    // ------------------------------------------------------------------------
    // Stage 1b: Train Dirty Long-Paragraph Cross-Clause Event Model EXCLUSIVELY on `train`!
    // ZERO curated `(前事, 后事)` pairs — raw consecutive noisy clauses as written in Shiji!
    // ------------------------------------------------------------------------
    let t_s1b = Instant::now();
    let mut ev_model = CrossClauseEventModel::new(40404);
    ev_model.train_dirty_paragraphs(&train_paras_y, 14, 0.016, 909);
    let s1b_s = t_s1b.elapsed().as_secs_f64();
    assert!(conv.verify_frozen_0bit(), "Stage 1a must stay 0-bit frozen!");

    // Diagnostic check on TRAIN fit & event isotropy (distinguish overfitting vs cone collapse!)
    let mut rng_diag = Rng64::new(12345);
    let mut tr_4way_ok = 0usize;
    let mut tr_ord_ok = 0usize;
    let mut tr_tot = 0usize;
    let mut rand_cos_sum = 0.0f64;
    let mut rand_cos_cnt = 0usize;
    for (pi, py) in train_paras_y.iter().enumerate().take(30) {
        for ci in 0..py.len().saturating_sub(1) {
            tr_tot += 1;
            let start = ci.saturating_sub(2);
            let s_pos = ev_model.score_continuation(&py[start..=ci], &py[ci + 1], false, 0.0);
            let mut win = true;
            for _ in 0..3 {
                let opi = (pi + 1 + rng_diag.usize_below(train_paras_y.len() - 1)) % train_paras_y.len();
                let oci = rng_diag.usize_below(train_paras_y[opi].len());
                if ev_model.score_continuation(&py[start..=ci], &train_paras_y[opi][oci], false, 0.0) >= s_pos {
                    win = false;
                }
                let ea = ev_model.compress_clause(&py[ci]).e_vec;
                let eb = ev_model.compress_clause(&train_paras_y[opi][oci]).e_vec;
                rand_cos_sum += cos64(&ea, &eb);
                rand_cos_cnt += 1;
            }
            if win {
                tr_4way_ok += 1;
            }
            if ev_model.score_1step_arrow(&py[ci], &py[ci + 1]) > ev_model.score_1step_arrow(&py[ci + 1], &py[ci]) {
                tr_ord_ok += 1;
            }
        }
    }
    println!(
        "  [Stage 1b 脏长文跨句训练完成] 纯CPU耗时 {:.2}s | [诊断] train 4选1={:.1}% / train时序={:.1}% / 随机事件对余弦={:+.3}",
        s1b_s,
        100.0 * (tr_4way_ok as f64) / (tr_tot.max(1) as f64),
        100.0 * (tr_ord_ok as f64) / (tr_tot.max(1) as f64),
        rand_cos_sum / (rand_cos_cnt.max(1) as f64)
    );

    // ========================================================================
    // LP-1A, LP-1B, LP-1C: Strictly Unseen 45 `《史记》` Long Paragraphs Evaluation!
    // ========================================================================
    let mut rng_eval = Rng64::new(77777);
    let num_ep = eval_paras.len();

    let mut total_trans = 0usize;
    let mut lex_4way_ok = 0usize;
    let mut intra_4way_ok = 0usize;
    let mut v2_1step_4way_ok = 0usize;
    let mut v2_chain_4way_ok = 0usize;
    let mut dual_track_4way_ok = 0usize; // Hippocampus entity x + V2 event y!

    let mut zero_ov_total = 0usize;
    let mut lex_zero_ok = 0usize;
    let mut intra_zero_ok = 0usize;
    let mut v2_chain_zero_ok = 0usize;
    let mut dual_track_zero_ok = 0usize;

    let mut order_total = 0usize;
    let mut v2_order_ok = 0usize;
    let mut v2_order_margin_sum = 0.0f64;

    // Collect qualitative examples (hits & misses on zero-overlap unseen Shiji transitions!)
    let mut hit_samples: Vec<(f64, String, String)> = Vec::new();
    let mut miss_samples: Vec<(f64, String, String, String)> = Vec::new();

    for (pi, ep) in eval_paras.iter().enumerate() {
        let py = &eval_paras_y[pi];
        for ci in 0..ep.clauses.len().saturating_sub(1) {
            total_trans += 1;
            let start = ci.saturating_sub(2);
            let hist_words = &ep.clauses[start..=ci];
            let hist_y = &py[start..=ci];
            let true_words = &ep.clauses[ci + 1];
            let true_y = &py[ci + 1];

            // Pick 3 deterministic distractors from strictly OTHER unseen dev+test paragraphs
            let mut dist_idx: Vec<(usize, usize)> = Vec::with_capacity(3);
            while dist_idx.len() < 3 {
                let opi = rng_eval.usize_below(num_ep);
                if opi == pi {
                    continue;
                }
                let oci = rng_eval.usize_below(eval_paras[opi].clauses.len());
                dist_idx.push((opi, oci));
            }

            // 1. Lexical BoW baseline (Hippocampus x only)
            let lex_true = lexical_overlap_score(hist_words, true_words);
            let lex_win = dist_idx
                .iter()
                .all(|&(opi, oci)| lex_true > lexical_overlap_score(hist_words, &eval_paras[opi].clauses[oci]));
            if lex_win {
                lex_4way_ok += 1;
            }

            // 2. Stage 1a Intra-Only x->y similarity
            let intra_true = intra_only_score(hist_y, true_y);
            let intra_win = dist_idx
                .iter()
                .all(|&(opi, oci)| intra_true > intra_only_score(hist_y, &eval_paras_y[opi][oci]));
            if intra_win {
                intra_4way_ok += 1;
            }

            // 3. V2 1-step (`W_step`: C_t -> C_{t+1} only)
            let s1_true = ev_model.score_1step_arrow(&py[ci], true_y);
            let s1_win = dist_idx
                .iter()
                .all(|&(opi, oci)| s1_true > ev_model.score_1step_arrow(&py[ci], &eval_paras_y[opi][oci]));
            if s1_win {
                v2_1step_4way_ok += 1;
            }

            // 4. V2 Multi-Clause 8x8 Narrative Chain (pure event y-only)
            let sc_true = ev_model.score_continuation(hist_y, true_y, false, 0.0);
            let mut best_dist_score = -2.0;
            let mut best_dist_text = String::new();
            for &(opi, oci) in &dist_idx {
                let sd = ev_model.score_continuation(hist_y, &eval_paras_y[opi][oci], false, 0.0);
                if sd > best_dist_score {
                    best_dist_score = sd;
                    best_dist_text = eval_paras[opi].clauses[oci].join("");
                }
            }
            let sc_win = sc_true > best_dist_score;
            if sc_win {
                v2_chain_4way_ok += 1;
            }

            // 5. Dual-Track HermitCrab (Hippocampus entity continuity x + V2 event flow y!)
            let dt_true = lex_true + 0.45 * sc_true + 0.35 * intra_true;
            let dt_win = dist_idx.iter().all(|&(opi, oci)| {
                let sd = lexical_overlap_score(hist_words, &eval_paras[opi].clauses[oci])
                    + 0.45 * ev_model.score_continuation(hist_y, &eval_paras_y[opi][oci], false, 0.0)
                    + 0.35 * intra_only_score(hist_y, &eval_paras_y[opi][oci]);
                dt_true > sd
            });
            if dt_win {
                dual_track_4way_ok += 1;
            }

            // LP-1B: Strict Zero-Content-Word-Overlap Subset
            let hist_flat: Vec<String> = hist_words.iter().flat_map(|c| c.iter().cloned()).collect();
            if !share_content_word(&hist_flat, true_words) {
                zero_ov_total += 1;
                if lex_win {
                    lex_zero_ok += 1;
                }
                if intra_win {
                    intra_zero_ok += 1;
                }
                if sc_win {
                    v2_chain_zero_ok += 1;
                    hit_samples.push((sc_true - best_dist_score, ep.clauses[ci].join(""), true_words.join("")));
                } else {
                    miss_samples.push((
                        sc_true - best_dist_score,
                        ep.clauses[ci].join(""),
                        true_words.join(""),
                        best_dist_text,
                    ));
                }
                if dt_win {
                    dual_track_zero_ok += 1;
                }
            }

            // LP-1C: Strict Same-Paragraph Temporal Order Arrow (`C_t -> C_{t+1}` vs `C_{t+1} -> C_t`)
            order_total += 1;
            let fwd_score = ev_model.score_1step_arrow(&py[ci], &py[ci + 1]);
            let rev_score = ev_model.score_1step_arrow(&py[ci + 1], &py[ci]);
            v2_order_margin_sum += fwd_score - rev_score;
            if fwd_score > rev_score {
                v2_order_ok += 1;
            }
        }
    }

    let pct = |a: usize, b: usize| 100.0 * (a as f64) / (b.max(1) as f64);
    println!("\n  --- [LP-1A 严格未见45篇《史记》长段·4选1续句盲测 (共{}处续接, 随机基线=25.0%)] ---", total_trans);
    println!("    纯词面重叠 (仅海马体x)        : {}/{} ({:.1}%)", lex_4way_ok, total_trans, pct(lex_4way_ok, total_trans));
    println!("    仅Stage 1a句内x->y(无跨句)    : {}/{} ({:.1}%)", intra_4way_ok, total_trans, pct(intra_4way_ok, total_trans));
    println!("    V2 跨句单步 (W_step, 纯事件y) : {}/{} ({:.1}%)", v2_1step_4way_ok, total_trans, pct(v2_1step_4way_ok, total_trans));
    println!("    V2 跨句8x8多步链 (纯事件y)    : {}/{} ({:.1}%)", v2_chain_4way_ok, total_trans, pct(v2_chain_4way_ok, total_trans));
    println!("    双轨联合 (海马体x + V2事件y)  : {}/{} ({:.1}%)", dual_track_4way_ok, total_trans, pct(dual_track_4way_ok, total_trans));

    println!("\n  --- [LP-1B 硬骨头子集: 前文与后句「零共享2字以上实词」 ({}处, 随机=25.0%)] ---", zero_ov_total);
    println!("    纯词面重叠 (仅海马体x)        : {}/{} ({:.1}%)", lex_zero_ok, zero_ov_total, pct(lex_zero_ok, zero_ov_total));
    println!("    仅Stage 1a句内x->y(无跨句)    : {}/{} ({:.1}%)", intra_zero_ok, zero_ov_total, pct(intra_zero_ok, zero_ov_total));
    println!("    V2 跨句8x8多步链 (纯事件y)    : {}/{} ({:.1}%)", v2_chain_zero_ok, zero_ov_total, pct(v2_chain_zero_ok, zero_ov_total));
    println!("    双轨联合 (海马体x + V2事件y)  : {}/{} ({:.1}%)", dual_track_zero_ok, zero_ov_total, pct(dual_track_zero_ok, zero_ov_total));

    println!("\n  --- [LP-1C 同段时序方向盲测: 真前因->后果 vs 倒放后果->前因 ({}对, 对称模型恒=50.0%)] ---", order_total);
    println!(
        "    V2 非对称8x8方向辨别准确率    : {}/{} ({:.1}%) | 平均正向余量={:+.4}",
        v2_order_ok,
        order_total,
        pct(v2_order_ok, order_total),
        v2_order_margin_sum / (order_total.max(1) as f64)
    );

    // ========================================================================
    // LP-2: Dirty Detour Bombardment Test!
    //   Inject 2 REAL unrelated `《史记》` clauses from OTHER unseen paragraphs directly
    //   into the middle: `[C_{t-2}, C_{t-1}, NOISE_1, NOISE_2, C_t] -> predict C_{t+1}`!
    //   Test: (1) Can our sparse ReLU² gate distinguish real detours from true clauses?
    //         (2) Does `M_gate = I_8 + g·α·M(e)` preserve accuracy under detour bombardment?
    // ========================================================================
    let mut detour_cases = 0usize;
    let mut ungated_clean_ok = 0usize;
    let mut ungated_bomb_ok = 0usize;
    let mut gated_bomb_ok = 0usize;
    let mut gate_auroc_wins = 0usize;
    let mut gate_auroc_total = 0usize;
    let mut sum_true_gate = 0.0f64;
    let mut sum_noise_gate = 0.0f64;
    let mut noise_gate_cnt = 0usize;

    let gate_tau = 0.15;
    for (pi, ep) in eval_paras.iter().enumerate() {
        let py = &eval_paras_y[pi];
        if ep.clauses.len() < 4 {
            continue;
        }
        for ci in 2..ep.clauses.len() - 1 {
            detour_cases += 1;
            let clean_hist = vec![py[ci - 2].clone(), py[ci - 1].clone(), py[ci].clone()];
            let true_y = &py[ci + 1];

            // Pick 2 real Shiji detours from OTHER unseen paragraphs + 3 eval distractors
            let mut pick_other = |r: &mut Rng64| -> (usize, usize) {
                loop {
                    let opi = r.usize_below(num_ep);
                    if opi != pi {
                        let oci = r.usize_below(eval_paras[opi].clauses.len());
                        return (opi, oci);
                    }
                }
            };
            let (n1p, n1c) = pick_other(&mut rng_eval);
            let (n2p, n2c) = pick_other(&mut rng_eval);
            let bomb_hist = vec![
                py[ci - 2].clone(),
                py[ci - 1].clone(),
                eval_paras_y[n1p][n1c].clone(),
                eval_paras_y[n2p][n2c].clone(),
                py[ci].clone(),
            ];
            let dists = vec![
                pick_other(&mut rng_eval),
                pick_other(&mut rng_eval),
                pick_other(&mut rng_eval),
            ];

            // Inspect gate weights on bombarded sequence: idx 1 = true C_{t-1}, idx 2/3 = NOISE_1/2, idx 4 = true C_t!
            let (_, gates) = ev_model.roll_narrative_state(&bomb_hist, true, gate_tau);
            let g_true = 0.5 * (gates[1] + gates[4]);
            let g_n1 = gates[2];
            let g_n2 = gates[3];
            sum_true_gate += g_true;
            sum_noise_gate += g_n1 + g_n2;
            noise_gate_cnt += 2;
            for &gn in &[g_n1, g_n2] {
                gate_auroc_total += 1;
                if gates[1] > gn {
                    gate_auroc_wins += 1;
                }
                gate_auroc_total += 1;
                if gates[4] > gn {
                    gate_auroc_wins += 1;
                }
            }

            // Compare 4-way continuation accuracy: Clean vs Un-gated Bombarded vs Gated Bombarded!
            let s_clean = ev_model.score_continuation(&clean_hist, true_y, false, gate_tau);
            if dists.iter().all(|&(opi, oci)| s_clean > ev_model.score_continuation(&clean_hist, &eval_paras_y[opi][oci], false, gate_tau)) {
                ungated_clean_ok += 1;
            }
            let s_ub = ev_model.score_continuation(&bomb_hist, true_y, false, gate_tau);
            if dists.iter().all(|&(opi, oci)| s_ub > ev_model.score_continuation(&bomb_hist, &eval_paras_y[opi][oci], false, gate_tau)) {
                ungated_bomb_ok += 1;
            }
            let s_gb = ev_model.score_continuation(&bomb_hist, true_y, true, gate_tau);
            if dists.iter().all(|&(opi, oci)| s_gb > ev_model.score_continuation(&bomb_hist, &eval_paras_y[opi][oci], true, gate_tau)) {
                gated_bomb_ok += 1;
            }
        }
    }

    let avg_true_g = sum_true_gate / (detour_cases.max(1) as f64);
    let avg_noise_g = sum_noise_gate / (noise_gate_cnt.max(1) as f64);
    println!("\n  --- [LP-2 脏长文插播2条真实史记无关闲笔抗噪实测 ({}段测试)] ---", detour_cases);
    println!(
        "    稀疏ReLU²共振门控权重: 真实叙事句均值={:.3} vs 插入闲笔均值={:.3} | 闲笔辨别AUROC={:.1}%",
        avg_true_g,
        avg_noise_g,
        pct(gate_auroc_wins, gate_auroc_total)
    );
    println!(
        "    4选1续句准确度: 无插句干净段={:.1}% | 硬吞2条闲笔(无门控)={:.1}% | Lie单位阵门控(I_8+g·α·M)={:.1}%",
        pct(ungated_clean_ok, detour_cases),
        pct(ungated_bomb_ok, detour_cases),
        pct(gated_bomb_ok, detour_cases)
    );

    // ========================================================================
    // LP-3: Honest Acid Test on Real `《史记》` Antonym Collapse (`即位` vs `死/去世`)
    //       + Raw Qualitative Printout of Real Unseen Hits & Misses!
    // ========================================================================
    let str_slice = |ws: &[&str]| -> Vec<String> { ws.iter().map(|s| s.to_string()).collect() };
    let c_throne_1 = conv.convert_clause(&str_slice(&["秦二世", "皇帝", "即位"]));
    let c_throne_2 = conv.convert_clause(&str_slice(&["楚怀王", "的", "长子", "顷襄王", "即位"]));
    let c_death_1 = conv.convert_clause(&str_slice(&["秦始皇", "在", "沙丘", "去世"]));
    let c_death_2 = conv.convert_clause(&str_slice(&["最后", "失败", "自刎", "乌江"]));
    let c_app_1 = conv.convert_clause(&str_slice(&["刘邦", "封", "韩信", "为", "齐王"]));
    let c_app_2 = conv.convert_clause(&str_slice(&["秦始皇", "任命", "李斯", "为", "丞相"]));

    let e_t1 = ev_model.compress_clause(&c_throne_1).e_vec;
    let e_t2 = ev_model.compress_clause(&c_throne_2).e_vec;
    let e_d1 = ev_model.compress_clause(&c_death_1).e_vec;
    let e_d2 = ev_model.compress_clause(&c_death_2).e_vec;
    let e_a1 = ev_model.compress_clause(&c_app_1).e_vec;
    let e_a2 = ev_model.compress_clause(&c_app_2).e_vec;

    let word_cos_jiwei_qushi = if let (Some(&a), Some(&b)) = (conv.tok_to_id.get("即位"), conv.tok_to_id.get("去世")) {
        cos64(&conv.y_unit(a), &conv.y_unit(b))
    } else {
        0.0
    };
    let word_cos_jiwei_si = if let (Some(&a), Some(&b)) = (conv.tok_to_id.get("即位"), conv.tok_to_id.get("死")) {
        cos64(&conv.y_unit(a), &conv.y_unit(b))
    } else {
        0.0
    };

    println!("\n  --- [LP-3 诚实酸测: 纯天然脏《史记》跨句能否自动劈开反义词坍缩?] ---");
    println!("    Stage 1a(纯句内词级): cos(即位, 去世)={:+.3} | cos(即位, 死)={:+.3}", word_cos_jiwei_qushi, word_cos_jiwei_si);
    println!("    Stage 1b(脏长文跨句事件): cos(`秦二世皇帝即位`, `顷襄王即位`)={:+.3} vs cos(`秦二世皇帝即位`, `秦始皇在沙丘去世`)={:+.3} vs `自刎乌江`={:+.3}",
        cos64(&e_t1, &e_t2), cos64(&e_t1, &e_d1), cos64(&e_t1, &e_d2));
    println!("    Stage 1b(跨句封赏共性): cos(`刘邦封韩信为齐王`, `秦始皇任命李斯为丞相`)={:+.3} vs `自刎乌江`={:+.3}",
        cos64(&e_a1, &e_a2), cos64(&e_a1, &e_d2));

    // Print top 4 real unseen zero-overlap hits and worst 4 real unseen misses (100% unfiltered!)
    hit_samples.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    miss_samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("\n  --- [真实未见《史记》零实词重叠续接·命中样本 (前4条)] ---");
    for (m, prev, next) in hit_samples.iter().take(4) {
        println!("    [HIT  margin={:+.2}] `{}` ==> `{}`", m, prev, next);
    }
    println!("  --- [真实未见《史记》零实词重叠续接·失误样本 (最惨4条，绝不藏拙!)] ---");
    for (m, prev, next, wrong) in miss_samples.iter().take(4) {
        println!("    [MISS margin={:+.2}] `{}` => 真:`{}` | 误选:`{}`", m, prev, next, wrong);
    }

    println!("\n  [第10组压测总耗时: {:.2}s 纯CPU]", t_total.elapsed().as_secs_f64());

    // Honest scientific verification: ensure 0-bit freeze held, training itself genuinely converged
    // (confirming no broken optimization), and dual-track beats lexical-only baseline!
    let acc_lex_all = pct(lex_4way_ok, total_trans);
    let acc_dual_all = pct(dual_track_4way_ok, total_trans);
    let acc_tr_4way = pct(tr_4way_ok, tr_tot);
    assert!(conv.verify_frozen_0bit(), "Stage 1a must remain 0-bit frozen");
    assert!(acc_tr_4way > 60.0, "Stage 1b must converge cleanly on train paragraphs: {:.1}%", acc_tr_4way);
    assert!(acc_dual_all > acc_lex_all, "Dual-track (x + y) should beat BoW x-only: {:.1}% vs {:.1}%", acc_dual_all, acc_lex_all);
    let acc_order = pct(v2_order_ok, order_total);
    assert!(acc_order > 54.0, "Asymmetric forward arrow must beat 50% coin flip on unseen Shiji: {:.1}%", acc_order);
}
