//! Entry Organ: Whole-Sentence Unsupervised `x -> y` Converter (`整句不拆转换器`).
//!
//! Strictly adheres to HermitCrab V2 principles:
//! - ZERO `(E1, E2)` pair chopping, ZERO `<SLOT>` entity masks, ZERO NER/POS labels!
//! - Direct relative-offset directional matrices `W_dir[0..6]` (`±1, ±2, ±3`) in `O(L)` per whole clause,
//!   eliminating the overparameterized MLP memorization loophole.
//! - Frequency-balanced (`freq^0.75`) sparse `ReLU²` hinge repulsion (ZERO Softmax, zero cone collapse!).
//! - 1-Shot OOV Context Assimilation (`predict_slot_from_context`) for unseen words/verbs (e.g. `做了`).
//! - Bit-exact `0-bit` freeze & verification (`freeze()` / `verify_frozen_0bit()`).

use crate::v2::math64::{
    checksum_f64_slice, cos64, dot64, normalize64, smooth_unit64, smooth_unit64_bwd, Rng64, Vec64,
    D,
};
use rustc_hash::FxHashMap;

pub const NUM_DIRS: usize = 6; // L1(-1), R1(+1), L2(-2), R2(+2), L3(-3), R3(+3)
pub const DIR_OFFSETS: [isize; NUM_DIRS] = [-1, 1, -2, 2, -3, 3];
pub const DIR_WEIGHTS: [f64; NUM_DIRS] = [1.0, 1.0, 0.50, 0.50, 0.30, 0.30];

/// Unsupervised whole-sentence role converter mapping concrete tokens `x` to abstract 64D role vectors `y = f(x)`.
#[derive(Clone)]
pub struct WholeSentenceConverter {
    tok_to_id: FxHashMap<String, usize>,
    id_to_tok: Vec<String>,
    /// Learned converted 64D role vectors `y = f(x)` (unit-sphere constrained)
    pub y_embs: Vec<Vec64>,
    /// Unconverted static orthogonal raw identity vectors `x` (for raw-signature targets / controls)
    pub x_raw: Vec<Vec64>,
    /// Occurrence counts strictly for `freq^0.75` anti-anisotropy negative sampling & step stability
    pub freq: Vec<usize>,
    neg_cdf: Vec<f64>,
    /// 6 directional `64×64` relative-offset role-transition matrices `W_dir[d] · y_neighbor -> y_target`
    /// (heap-backed length `NUM_DIRS` so `WholeSentenceConverter` stays tiny on stack even on Windows!).
    pub w_dir: Vec<[[f64; D]; D]>,
    rng: Rng64,
    frozen_checksum: Option<u64>,
}

impl WholeSentenceConverter {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng64::new(seed);
        let mut w_dir = Vec::with_capacity(NUM_DIRS);
        for &sc in &[0.85, 0.85, 0.75, 0.75, 0.65, 0.65] {
            w_dir.push(rng.mat64(sc));
        }
        Self {
            tok_to_id: FxHashMap::default(),
            id_to_tok: Vec::new(),
            y_embs: Vec::new(),
            x_raw: Vec::new(),
            freq: Vec::new(),
            neg_cdf: Vec::new(),
            w_dir,
            rng,
            frozen_checksum: None,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_tok.len()
    }

    pub fn token_id(&self, tok: &str) -> Option<usize> {
        self.tok_to_id.get(tok).copied()
    }

    pub fn token_str(&self, id: usize) -> &str {
        &self.id_to_tok[id]
    }

    /// Dynamically admit a new token into the open converter vocabulary.
    pub fn intern(&mut self, tok: &str) -> usize {
        if let Some(&id) = self.tok_to_id.get(tok) {
            return id;
        }
        let id = self.id_to_tok.len();
        self.tok_to_id.insert(tok.to_string(), id);
        self.id_to_tok.push(tok.to_string());
        let y0 = self.rng.unit_vec64();
        let x0 = self.rng.unit_vec64();
        self.y_embs.push(y0);
        self.x_raw.push(x0);
        self.freq.push(0);
        id
    }

    pub fn encode_clause_mut(&mut self, words: &[&str]) -> Vec<usize> {
        words.iter().map(|w| self.intern(w)).collect()
    }

    pub fn encode_strings_mut(&mut self, words: &[String]) -> Vec<usize> {
        words.iter().map(|w| self.intern(w)).collect()
    }

    pub fn encode_clause_ro(&self, words: &[&str]) -> Vec<Option<usize>> {
        words.iter().map(|w| self.tok_to_id.get(*w).copied()).collect()
    }

    pub fn y_unit(&self, id: usize) -> Vec64 {
        smooth_unit64(&self.y_embs[id]).0
    }

    pub fn y_of_word(&self, word: &str) -> Option<Vec64> {
        self.tok_to_id.get(word).map(|&id| self.y_unit(id))
    }

    pub fn x_raw_of_word(&self, word: &str) -> Option<Vec64> {
        self.tok_to_id.get(word).map(|&id| self.x_raw[id])
    }

    pub fn freq_of_word(&self, word: &str) -> usize {
        self.tok_to_id.get(word).map(|&id| self.freq[id]).unwrap_or(0)
    }

    /// Build a read-only identity-anchored view `unit(y_role + alpha * x_raw)` from this converter
    /// without mutating the original role converter (Arm 4 dual-view law: pure `y_role` generalizes
    /// across phrasings while `y_role + alpha * x_raw` preserves crisp antonym/polarity separation).
    pub fn build_identity_anchored_view(&self, alpha: f64) -> Self {
        let mut out = self.clone();
        out.frozen_checksum = None;
        for id in 0..out.vocab_size() {
            let yr = out.y_unit(id);
            let xr = out.x_raw[id];
            let mut mix = [0.0; D];
            for d in 0..D {
                mix[d] = yr[d] + alpha * xr[d];
            }
            out.y_embs[id] = normalize64(&mix);
        }
        out.freeze();
        out
    }

    /// Stationary raw-word signature for observable next-clause self-supervision (zero moving target!).
    pub fn raw_clause_signature(&self, words: &[&str]) -> Vec64 {
        let mut s = [0.0; D];
        for w in words {
            if let Some(&id) = self.tok_to_id.get(*w) {
                for i in 0..D {
                    s[i] += self.x_raw[id][i];
                }
            }
        }
        normalize64(&s)
    }

    pub fn checksum(&self) -> u64 {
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

    pub fn freeze(&mut self) {
        self.frozen_checksum = Some(self.checksum());
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen_checksum.is_some()
    }

    pub fn verify_frozen_0bit(&self) -> bool {
        self.frozen_checksum == Some(self.checksum())
    }

    pub fn frozen_checksum(&self) -> Option<u64> {
        self.frozen_checksum
    }

    /// Reconstruct a converter bit-for-bit from persisted fields (verifying `0-bit` checksum if frozen).
    pub fn from_persisted(
        id_to_tok: Vec<String>,
        y_embs: Vec<Vec64>,
        x_raw: Vec<Vec64>,
        freq: Vec<usize>,
        w_dir: Vec<[[f64; D]; D]>,
        frozen_checksum: Option<u64>,
        seed: u64,
    ) -> Result<Self, String> {
        if id_to_tok.len() != y_embs.len()
            || id_to_tok.len() != x_raw.len()
            || id_to_tok.len() != freq.len()
            || w_dir.len() != NUM_DIRS
        {
            return Err("Persisted WholeSentenceConverter length mismatch".to_string());
        }
        let mut tok_to_id = FxHashMap::default();
        for (i, t) in id_to_tok.iter().enumerate() {
            tok_to_id.insert(t.clone(), i);
        }
        let mut conv = Self {
            tok_to_id,
            id_to_tok,
            y_embs,
            x_raw,
            freq,
            neg_cdf: Vec::new(),
            w_dir,
            rng: Rng64::new(seed),
            frozen_checksum,
        };
        conv.build_neg_cdf();
        if let Some(expected) = frozen_checksum {
            let actual = conv.checksum();
            if actual != expected {
                return Err(format!(
                    "WholeSentenceConverter 0-bit checksum mismatch: expected {:#x}, got {:#x}",
                    expected, actual
                ));
            }
        }
        Ok(conv)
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

    /// 1-Shot OOV role prediction at position `pos` strictly from surrounding known converted words
    /// in the same whole clause (Leave-One-Out — ZERO access to `toks[pos]`!).
    pub fn predict_slot_from_context(&self, toks: &[Option<usize>], pos: usize) -> Vec64 {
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

    /// Convert ANY whole clause (including unseen OOV words!) into converted role vectors `y`.
    /// Known words return `y_unit(id)`; unseen OOV words receive instant 1-shot context assimilation!
    pub fn convert_clause_strs(&self, words: &[&str]) -> Vec<Vec64> {
        let toks = self.encode_clause_ro(words);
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

    pub fn convert_clause_strings(&self, words: &[String]) -> Vec<Vec64> {
        let refs: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
        self.convert_clause_strs(&refs)
    }

    /// Convert a clause using raw unconverted `x_raw` identities (for ablation / control baselines).
    pub fn raw_clause_vecs(&self, words: &[&str]) -> Vec<Vec64> {
        words
            .iter()
            .map(|w| self.tok_to_id.get(*w).map(|&id| self.x_raw[id]).unwrap_or([0.0; D]))
            .collect()
    }

    /// Exact whole-sentence leave-one-out loss and analytic gradients for finite-difference verification
    /// and SGD training (ZERO Softmax, pure sparse `ReLU²` hinge repulsion!).
    pub fn whole_sentence_loss_and_grad(
        &self,
        sent: &[usize],
        negs_per_pos_dir: &[Vec<Vec<usize>>],
        neg_margin: f64,
        neg_weight: f64,
    ) -> (f64, Vec<[[f64; D]; D]>, FxHashMap<usize, Vec64>) {
        let n = sent.len();
        let mut y_u = Vec::with_capacity(n);
        let mut y_den = Vec::with_capacity(n);
        for &id in sent {
            let (u, den) = smooth_unit64(&self.y_embs[id]);
            y_u.push(u);
            y_den.push(den);
        }

        let mut total_loss = 0.0;
        let mut gw_dir = vec![[[0.0; D]; D]; NUM_DIRS];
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

                let dot_pos = dot64(&y_hat, &y_u[t]);
                let diff_pos = 1.0 - dot_pos;
                total_loss += 0.5 * wd * diff_pos * diff_pos;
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

                for &nid in &negs_per_pos_dir[t][d] {
                    if nid == tid {
                        continue;
                    }
                    let (yn, den_n) = smooth_unit64(&self.y_embs[nid]);
                    let d_neg = dot64(&y_hat, &yn) - neg_margin;
                    if d_neg > 0.0 {
                        total_loss += 0.5 * wd * neg_weight * d_neg * d_neg;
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

        (total_loss, gw_dir, gy_embs)
    }

    /// Unsupervised whole-sentence training over deduplicated clauses (panics if already `0-bit` frozen!).
    pub fn train_corpus(
        &mut self,
        clauses: &[Vec<usize>],
        epochs: usize,
        lr_w: f64,
        lr_y: f64,
        k_neg: usize,
        neg_margin: f64,
        neg_weight: f64,
    ) {
        assert!(
            self.frozen_checksum.is_none(),
            "Refusing to modify a 0-bit frozen WholeSentenceConverter!"
        );
        for s in clauses {
            for &id in s {
                self.freq[id] += 1;
            }
        }
        self.build_neg_cdf();

        let mut order: Vec<usize> = (0..clauses.len()).collect();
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
                if sent.len() < 2 {
                    continue;
                }
                let mut negs = Vec::with_capacity(sent.len());
                for &tid in sent {
                    let mut per_dir = Vec::with_capacity(NUM_DIRS);
                    for _ in 0..NUM_DIRS {
                        let mut row = Vec::with_capacity(k_neg);
                        for _ in 0..k_neg {
                            row.push(self.sample_neg(tid));
                        }
                        per_dir.push(row);
                    }
                    negs.push(per_dir);
                }
                let (_, gwd, gy) =
                    self.whole_sentence_loss_and_grad(sent, &negs, neg_margin, neg_weight);

                for d in 0..NUM_DIRS {
                    for i in 0..D {
                        for j in 0..D {
                            self.w_dir[d][i][j] -= lw * clip(gwd[d][i][j]);
                        }
                    }
                }
                for (id, gv) in gy {
                    let scale = ly / (1.0 + 0.05 * (self.freq[id] as f64)).sqrt();
                    for j in 0..D {
                        self.y_embs[id][j] -= scale * clip(gv[j]);
                    }
                    self.y_embs[id] = normalize64(&self.y_embs[id]);
                }
            }
        }
    }

    /// Centered directed-transition whole-sentence structural resonance vector (`O(L)` linear pass).
    pub fn whole_sentence_structure_vec(&self, words: &[&str]) -> Vec64 {
        let ys = self.convert_clause_strs(words);
        let n = ys.len();
        if n == 0 {
            return [0.0; D];
        }
        let mut acc = [0.0; D];
        for t in 0..n {
            if t > 0 {
                let mut p = [0.0; D];
                for i in 0..D {
                    let mut s = 0.0;
                    for j in 0..D {
                        s += self.w_dir[0][i][j] * ys[t - 1][j];
                    }
                    p[i] = s;
                }
                let pu = smooth_unit64(&p).0;
                for i in 0..D {
                    acc[i] += pu[i] * ys[t][i];
                }
            }
            if t + 1 < n {
                let mut p = [0.0; D];
                for i in 0..D {
                    let mut s = 0.0;
                    for j in 0..D {
                        s += self.w_dir[1][i][j] * ys[t + 1][j];
                    }
                    p[i] = s;
                }
                let pu = smooth_unit64(&p).0;
                for i in 0..D {
                    acc[i] += pu[i] * ys[t][i];
                }
            }
        }
        let mut dc = 0.0;
        for v in &acc {
            dc += *v;
        }
        dc /= D as f64;
        for v in &mut acc {
            *v -= dc;
        }
        normalize64(&acc)
    }

    pub fn nearest_words(&self, word: &str, top_k: usize, min_freq: usize) -> Vec<(String, f64)> {
        let Some(&id) = self.tok_to_id.get(word) else {
            return Vec::new();
        };
        let target = self.y_unit(id);
        let mut scored: Vec<(String, f64)> = Vec::new();
        for other in 0..self.id_to_tok.len() {
            if other == id || self.freq[other] < min_freq {
                continue;
            }
            scored.push((self.id_to_tok[other].clone(), cos64(&target, &self.y_unit(other))));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scored.truncate(top_k);
        scored
    }
}
