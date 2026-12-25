//! HermitCrab V2 · Real Natural Chinese NLI Trainer + Shortcut Audit (`cn_nli_train`, 60k!)
//! ==========================================================================================
//! ZERO synthetic fables! ZERO hardcoded words! ZERO Softmax! `0-bit = true`!
//! Trains a compact, zero-overwrite 3-way semantic relation head (`neutral=0, entail=1, contradict=2`)
//! on top of frozen `v5_bal_reasoner` (`BridgeQK64` + `WholeSentenceConverter` + `char_converter`)
//! using **real human-labeled Chinese `(premise, hypothesis, label)` triples** from
//! `checkpoints/real_chinese_reasoning_v6/real_nli_triples.jsonl` (mined from `cn_nli_train.jsonl`).
//!
//! Anti-shortcut discipline (directly honoring "记住一种关系吃遍天下"):
//!   - Holds out **6,000 unseen real pairs** for validation (`train=54k / val=6k`).
//!   - Trains and reports an explicit **`hypothesis-only` shortcut baseline** side-by-side!
//!   - Evaluates **zero-shot blind** on:
//!       1. New Three Kingdoms「曹仁弃城」(`t1 vs t3` contradict? `t0 vs t3` entail?)
//!       2. Held-out `委托背叛 vs 守信` & `功臣被诛 vs 保全` & `气压升高 vs 沸点降低`!
//!
//! Uses sparse centered `ReLU²` / sigmoid binary margins (ZERO Softmax!).

use hermitcrab_rs::v2::math64::{cos64, smooth_unit64, Vec64, D};
use hermitcrab_rs::v2::{convert_clause_hybrid_v2, HermitCrabV2, V2FormalCheckpoint};
use rayon::prelude::*;
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct NliRow {
    p: String,
    h: String,
    label: usize, // 0=neutral, 1=entail, 2=contradict
}

struct EncItem {
    p: Vec64,
    h: Vec64,
    label: usize,
}

fn encode_sent(eng: &HermitCrabV2, text: &str) -> Vec64 {
    let toks = eng.segment_open_words(text);
    if toks.is_empty() { return [0.0; D]; }
    let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
    let br = &eng.bridge_pool.frozen_shells[0];
    let p1 = br.forward_qk_pass(&ys);
    let p2 = br.forward_qk_pass(&p1.h);
    let mut acc = [0.0f64; D];
    for i in 0..toks.len() {
        for d in 0..D { acc[d] += ys[i][d] + 0.6 * p2.h[i][d]; }
    }
    smooth_unit64(&acc).0
}

#[inline]
fn build_pair_feat(p: &Vec64, h: &Vec64, h_only: bool) -> Vec<f64> {
    if h_only {
        return h.to_vec();
    }
    // 257D relational feature: [p, h, p - h, p * h, cos(p, h)] (NO Softmax, pure elementwise contrast!)
    let mut f = Vec::with_capacity(4 * D + 1);
    f.extend_from_slice(p);
    f.extend_from_slice(h);
    for d in 0..D { f.push(p[d] - h[d]); }
    for d in 0..D { f.push(p[d] * h[d]); }
    f.push(cos64(p, h));
    f
}

struct OvRLinear {
    dim: usize,
    w: [[f64; 257]; 3],
    b: [f64; 3],
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

impl OvRLinear {
    fn new(dim: usize) -> Self {
        Self { dim, w: [[0.0; 257]; 3], b: [0.0; 3] }
    }
    fn score(&self, f: &[f64]) -> [f64; 3] {
        let mut s = [0.0; 3];
        for c in 0..3 {
            let mut acc = self.b[c];
            for d in 0..self.dim { acc += self.w[c][d] * f[d]; }
            s[c] = acc;
        }
        s
    }
    fn pred(&self, f: &[f64]) -> usize {
        let s = self.score(f);
        let mut bi = 0;
        if s[1] > s[bi] { bi = 1; }
        if s[2] > s[bi] { bi = 2; }
        bi
    }
    fn eval(&self, items: &[EncItem], h_only: bool) -> (f64, [usize; 3], [usize; 3]) {
        let mut ok = 0usize;
        let mut per_ok = [0usize; 3];
        let mut per_tot = [0usize; 3];
        for it in items {
            let f = build_pair_feat(&it.p, &it.h, h_only);
            let p = self.pred(&f);
            per_tot[it.label] += 1;
            if p == it.label {
                ok += 1;
                per_ok[it.label] += 1;
            }
        }
        (ok as f64 / items.len().max(1) as f64, per_ok, per_tot)
    }
    fn fit(&mut self, train: &[EncItem], val: &[EncItem], h_only: bool, epochs: usize, lr: f64, wd: f64, tag: &str) {
        let t0 = Instant::now();
        // Precompute features for fast multi-epoch SGD (no Softmax — pure 3-way OvR binary cross-entropy!).
        let feats: Vec<(Vec<f64>, usize)> = train
            .iter()
            .map(|it| (build_pair_feat(&it.p, &it.h, h_only), it.label))
            .collect();
        let mut state: u64 = 20261230;
        let mut idx: Vec<usize> = (0..feats.len()).collect();
        for ep in 1..=epochs {
            for i in (1..idx.len()).rev() {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                idx.swap(i, (state as usize) % (i + 1));
            }
            let cur_lr = lr * (1.0 - 0.7 * (ep as f64 - 1.0) / epochs as f64);
            let mut loss = 0.0;
            for &ii in &idx {
                let (ref f, lbl) = feats[ii];
                for c in 0..3 {
                    let y = if c == lbl { 1.0 } else { 0.0 };
                    let mut z = self.b[c];
                    for d in 0..self.dim { z += self.w[c][d] * f[d]; }
                    let p = sigmoid(z);
                    loss += -(y * p.max(1e-7).ln() + (1.0 - y) * (1.0 - p).max(1e-7).ln());
                    let g = p - y;
                    for d in 0..self.dim {
                        self.w[c][d] -= cur_lr * (g * f[d] + wd * self.w[c][d]);
                    }
                    self.b[c] -= cur_lr * g;
                }
            }
            if ep == 1 || ep == epochs / 2 || ep == epochs {
                let (va, pok, ptot) = self.eval(val, h_only);
                println!(
                    "  [{}] ep={:2}/{} | loss={:.3} | val={:.1}% (N={}/{} E={}/{} C={}/{}) | {:.1}s",
                    tag, ep, epochs, loss / (feats.len() as f64 * 3.0), 100.0 * va,
                    pok[0], ptot[0], pok[1], ptot[1], pok[2], ptot[2], t0.elapsed().as_secs_f64()
                );
            }
        }
    }
}

fn lbl_name(l: usize) -> &'static str {
    match l { 0 => "中性", 1 => "蕴含", 2 => "矛盾", _ => "?" }
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 真实自然中文 NLI 60k 训练 + 捷径对照审计 (0% 假寓言, 0-bit=true)");
    println!("================================================================================");
    let ckpt_path = std::env::var("HCV2_CKPT").unwrap_or_else(|_| {
        "checkpoints/v2_ab_exp/run_v2_40k_v5_bal_reasoner/v2_formal_full.hcv2".to_string()
    });
    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(&ckpt_path)).expect("load ckpt");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")).expect("load hcb5");

    let t0 = Instant::now();
    let rows: Vec<NliRow> = BufReader::new(File::open("checkpoints/real_chinese_reasoning_v6/real_nli_triples.jsonl").expect("open v6 nli"))
        .lines().filter_map(|l| l.ok()).filter_map(|l| serde_json::from_str(&l).ok()).collect();
    let encoded: Vec<EncItem> = rows.par_iter().map(|r| EncItem {
        p: encode_sent(&eng, &r.p),
        h: encode_sent(&eng, &r.h),
        label: r.label,
    }).collect();
    let n_val = 6000usize.min(encoded.len() / 10);
    let (train, val) = encoded.split_at(encoded.len() - n_val);
    println!("  编码完成: train={} | val={} ({:.1}s) | 基座 0-bit={}", train.len(), val.len(), t0.elapsed().as_secs_f64(), eng.audit_0bit_integrity().0);

    // 1. Hypothesis-only shortcut baseline (MUST be beaten decisively!)
    println!("\n[对照 A · 仅看假设 h (捷径基线，测数据里有没有“记住一边吃遍天下”)]");
    let mut m_honly = OvRLinear::new(D);
    m_honly.fit(train, val, true, 12, 0.04, 1e-4, "h-only");

    // 2. Full relational `(p, h, p-h, p*h, cos)` head (ZERO Softmax!)
    println!("\n[实验 B · 关系对比 (p, h, p-h, p⊙h, cos) 三分类 OvR (ZERO Softmax)]");
    let mut m_full = OvRLinear::new(4 * D + 1);
    m_full.fit(train, val, false, 16, 0.03, 1e-4, "full  ");

    let (ha, _, _) = m_honly.eval(val, true);
    let (fa, _, _) = m_full.eval(val, false);
    println!("\n  ==> 真实留出 val 净提升: full={:.1}% - h_only={:.1}% = {:+.1}%", 100.0 * fa, 100.0 * ha, 100.0 * (fa - ha));

    // 3. Zero-shot blind tests: New Three Kingdoms「曹仁弃城」+ held-out domain flips!
    println!("\n[零泄漏盲测 · 新三国「曹仁弃城」+ 跨领域反转]");
    let blind = [
        ("曹仁 t0→t3", "彝陵失守后无法据守南郡，弃城撤退。", "弃城。", 1),
        ("曹仁 t1→t3", "我宁死不弃南郡。", "弃城。", 2),
        ("曹仁 t2→t3", "守是守不住了，丞相也发不出救兵来。", "我们只能守城。", 2),
        ("功臣(同向)", "业绩突出会引发老板忌惮，老板忌惮会导致骨干被裁。", "有核心骨干被裁减了。", 1),
        ("功臣(矛盾)", "皇帝重视功臣，不会导致大臣受罚。", "大臣被皇帝处死了。", 2),
        ("气压(同向)", "密封加压会导致气压升高，气压升高会导致沸点升高。", "水的沸点上升了。", 1),
        ("气压(矛盾)", "密封加压会导致气压升高，气压升高会导致沸点升高。", "水的沸点变低了。", 2),
        ("委托(矛盾)", "大副偷走罗盘独自逃离。", "大副守信完成了返航。", 2),
        ("无关(中性)", "今天天气晴朗，小明在操场上练习跳绳。", "食堂今天中午供应米饭。", 0),
    ];
    let mut ok = 0usize;
    for (lbl, p, h, exp) in blind {
        let pv = encode_sent(&eng, p);
        let hv = encode_sent(&eng, h);
        let f = build_pair_feat(&pv, &hv, false);
        let s = m_full.score(&f);
        let pred = m_full.pred(&f);
        let pass = pred == exp;
        if pass { ok += 1; }
        println!(
            "  [{}] {:12} | 预测={} (期望={}) | scores=[N={:+.2} E={:+.2} C={:+.2}] | cos={:+.2}",
            if pass { "PASS" } else { "FAIL" }, lbl, lbl_name(pred), lbl_name(exp), s[0], s[1], s[2], cos64(&pv, &hv)
        );
    }
    println!("  ==> 零泄漏盲测得分: {}/{} ({:.1}%)", ok, blind.len(), 100.0 * ok as f64 / blind.len() as f64);
    println!("  基座 0-bit 完整性: {}", eng.audit_0bit_integrity().0);
    println!("================================================================================");
}
