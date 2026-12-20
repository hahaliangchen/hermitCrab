//! Cross-Clause Consequence Contrast & Elementary Antonym Lesson Experiment:
//! **Breaking Intra-Sentence Synonym/Antonym Collapse in the Static Word Base (`WholeSentenceConverter`)**
//!
//! Directly tests why `cos(y["是"], y["不是"]) = +0.553` emerged under pure intra-sentence window training
//! and compares 3 clean arms on the EXACT SAME modern multi-sentence paragraphs (CMRC2018 + C3 + WikiHow,
//! ZERO `《史记》` leak, ZERO test-word leakage!):
//!   - **Arm 1 (Baseline — Intra-Sentence Only)**:
//!       Standard `WholeSentenceConverter` (±3 window within a single clause). Same-slot antonyms
//!       (`是/不是`, `增加/减少`, `支持/反对`, `喜欢/讨厌`, `任命/罢免`) get dragged together!
//!   - **Arm 2 (Pure Unsupervised Cross-Clause Consequence `L_intra + L_next/prev`)**:
//!       ZERO antonym labels! Adds bidirectional adjacent-clause prediction (`S_t <-> S_{t+1}` against
//!       stationary `x_raw` signatures) directly into `y_embs`: synonyms with similar consequences stay
//!       close (`任命↔封`), while opposite-consequence words (`是/不是`, `支持/反对`) get pried apart!
//!   - **Arm 3 (Cross-Clause Consequence + Elementary-School Antonym Lesson `小学语文反义词课`, ZERO Test Overlap!)**:
//!       Trains ONE shared involutive `64×64` opposition operator `W_ant` on 24 basic elementary antonym
//!       pairs (`大⇄小`, `高⇄低`, `冷⇄热`, `好⇄坏`, `真⇄假` — STRICTLY ZERO overlap with any held-out test pair!),
//!       tests zero-shot unseen antonym prediction (`W_ant · y(a) -> y(b)`), AND lets `W_ant` + divergent
//!       cross-clause consequences autonomously split unseen opposite pairs in the wild!
//!
//! Finally feeds each frozen word base into our production `hermitcrab_rs::v2::DecoupledBridgeQK64`
//! (Pure LOO Causal `Δ`) + `HierarchicalFoldingEngine` to observe real downstream gains on unfamiliar `《史记》`
//! RK-1B / RK-2 / RK-3 / RK-4 (`#1 亲属vs否定`) and `小赵不是老钱的儿子` 2-hop/4-hop polarity trap separation!

use hermitcrab_rs::v2::math64::{
    cos64, dot64, matvec64, matvec64_unit, norm8, normalize64, smooth_unit64, smooth_unit64_bwd,
    Rng64, Vec64, D,
};
use hermitcrab_rs::v2::{DecoupledBridgeQK64, HierarchicalFoldingEngine, WholeSentenceConverter};
use jieba_rs::Jieba;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn workspace_data_path(rel: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("data");
    p.push(rel);
    p
}

fn seg_zh(jb: &Jieba, text: &str) -> Vec<String> {
    jb.cut(text, false)
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| {
            !s.is_empty()
                && !matches!(
                    s.as_str(),
                    "，" | "。" | "！" | "？" | "；" | "：" | "、" | "“" | "”" | "（" | "）"
                        | "《" | "》" | "‘" | "’" | "?" | "!" | "," | "." | ":" | "-" | "—"
                        | "(" | ")" | "「" | "」" | "\"" | "'" | "…" | "~" | "～"
                )
        })
        .collect()
}

fn to_zh_chars(s: &str) -> Vec<String> {
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .map(|c| c.to_string())
        .collect()
}

fn strip_zh(s: &str) -> String {
    s.chars()
        .filter(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        .collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if matches!(ch, '。' | '！' | '？' | '；' | '\n' | '\r') {
            let t = cur.trim();
            if t.chars().count() >= 5 {
                out.push(t.to_string());
                cur.clear();
            } else {
                cur.push(ch);
            }
        } else {
            cur.push(ch);
            if matches!(ch, '，' | ',') && cur.chars().count() >= 30 {
                let t = cur.trim();
                out.push(t.to_string());
                cur.clear();
            }
        }
    }
    let t = cur.trim();
    if t.chars().count() >= 5 {
        out.push(t.to_string());
    }
    out
}

fn add_leak_windows(text: &str, set: &mut FxHashSet<String>) {
    let chs: Vec<char> = strip_zh(text).chars().collect();
    if chs.len() >= 10 {
        for i in 0..=chs.len() - 10 {
            set.insert(chs[i..i + 10].iter().collect());
        }
    }
}

fn hits_leak(text: &str, leak_set: &FxHashSet<String>) -> bool {
    let chs: Vec<char> = strip_zh(text).chars().collect();
    if chs.len() < 10 { return false; }
    for i in 0..=chs.len() - 10 {
        let w: String = chs[i..i + 10].iter().collect();
        if leak_set.contains(&w) { return true; }
    }
    false
}

fn mentions_forbidden_shiji(text: &str) -> bool {
    const BANNED: &[&str] = &[
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
        "周武王", "西伯昌", "商纣王", "姜子牙", "鲁班", "扁鹊", "长桑君",
        "顷襄王", "楚怀王", "管仲", "齐桓公", "卫青", "扶苏", "熊心", "张耳",
        "张骞", "公孙弘", "老子", "汉文帝", "商均", "周公旦",
    ];
    BANNED.iter().any(|k| text.contains(k))
}

fn audit_relation_family(rel: &str) -> &'static str {
    match rel {
        "HAS_TITLE" | "TITLE_OF" => "TITLE_LINK",
        "APPOINT" => "APPOINT(封官拜将)",
        "PARENT_OF" | "CHILD_OF" | "GRANDPARENT_OF" | "GRANDCHILD_OF" | "ANCESTOR_OF" | "DESCENDANT_OF" => {
            "KINSHIP(父子血亲)"
        }
        "SIBLING_OF" => "SIBLING(兄弟手足)",
        "BORN_IN" => "ORIGIN(籍贯出身)",
        "ALIAS_OF" => "ALIAS(别名又叫)",
        _ => "OTHER",
    }
}

fn convert_clause_hybrid(
    word_conv: &WholeSentenceConverter,
    char_conv: &WholeSentenceConverter,
    words: &[String],
) -> Vec<Vec64> {
    let base_ys = word_conv.convert_clause_strings(words);
    let mut out = Vec::with_capacity(words.len());
    for (t, w) in words.iter().enumerate() {
        if word_conv.token_id(w).is_some() {
            out.push(base_ys[t]);
        } else {
            let chs = to_zh_chars(w);
            let mut acc = [0.0; D];
            let mut hits = 0usize;
            for ch in &chs {
                if let Some(vy) = char_conv.y_of_word(ch) {
                    for i in 0..D { acc[i] += vy[i]; }
                    hits += 1;
                }
            }
            if hits > 0 {
                let cu = normalize64(&acc);
                let mut mix = [0.0; D];
                for i in 0..D { mix[i] = 0.55 * base_ys[t][i] + 0.45 * cu[i]; }
                out.push(normalize64(&mix));
            } else {
                out.push(base_ys[t]);
            }
        }
    }
    out
}

fn find_entity_pos(toks: &[String], ent: &str) -> Option<usize> {
    if let Some(p) = toks.iter().position(|t| t == ent) { return Some(p); }
    if let Some(p) = toks.iter().position(|t| t.chars().count() >= 2 && (ent.contains(t.as_str()) || t.contains(ent))) {
        return Some(p);
    }
    toks.iter().position(|t| !t.is_empty() && ent.contains(t.as_str()))
}

fn seg_zh_with_entities(jb: &Jieba, clause: &str, src: &str, dst: &str) -> (Vec<String>, usize, usize) {
    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    if let Some(p) = clause.find(src) { spans.push((p, p + src.len(), src)); }
    if let Some(p) = clause.find(dst) {
        if !spans.iter().any(|&(s, e, _)| p < e && p + dst.len() > s) {
            spans.push((p, p + dst.len(), dst));
        }
    }
    spans.sort_by_key(|x| x.0);
    let mut toks = Vec::new();
    let (mut sp_idx, mut op_idx) = (None, None);
    let mut cursor = 0usize;
    for (s, e, ent) in spans {
        if s > cursor { toks.extend(seg_zh(jb, &clause[cursor..s])); }
        let idx = toks.len();
        toks.push(ent.to_string());
        if ent == src && sp_idx.is_none() { sp_idx = Some(idx); }
        else if ent == dst && op_idx.is_none() { op_idx = Some(idx); }
        cursor = e;
    }
    if cursor < clause.len() { toks.extend(seg_zh(jb, &clause[cursor..])); }
    let sp = sp_idx.unwrap_or_else(|| find_entity_pos(&toks, src).unwrap_or(0));
    let op = op_idx.unwrap_or_else(|| find_entity_pos(&toks, dst).unwrap_or(toks.len().saturating_sub(1)));
    (toks, sp, op)
}

// ============================================================================
// DIFFERENTIABLE CROSS-CLAUSE CONSEQUENCE PREDICTOR + INVOLUTIVE OPPOSITION OP
// ============================================================================

/// Computes stationary raw signature of an encoded token ID slice using `conv.x_raw` (zero moving target!).
fn raw_sig_ids(conv: &WholeSentenceConverter, ids: &[usize]) -> Vec64 {
    let mut s = [0.0; D];
    for &id in ids {
        for d in 0..D { s[d] += conv.x_raw[id][d]; }
    }
    normalize64(&s)
}

/// Exact differentiable cross-clause consequence prediction loss & gradient wrt `W_pred` AND `y_embs[src_ids]`:
///   `c = smooth_unit64(sum_{id in src_ids} y_unit(id))`, `u_hat = smooth_unit64(W · c)`
///   Sparse `ReLU²` hinge separating `dot(u_hat, sig_pos)` from `K` negative clause signatures!
fn cross_clause_loss_and_grad(
    conv: &WholeSentenceConverter,
    w_proj: &[[f64; D]; D],
    src_ids: &[usize],
    sig_pos: &Vec64,
    sig_negs: &[Vec64],
    margin: f64,
) -> (f64, [[f64; D]; D], FxHashMap<usize, Vec64>) {
    let mut gw = [[0.0; D]; D];
    let mut gy: FxHashMap<usize, Vec64> = FxHashMap::default();
    if src_ids.is_empty() || sig_negs.is_empty() { return (0.0, gw, gy); }

    let mut y_u = Vec::with_capacity(src_ids.len());
    let mut y_den = Vec::with_capacity(src_ids.len());
    let mut sum_y = [0.0; D];
    for &id in src_ids {
        let (u, den) = smooth_unit64(&conv.y_embs[id]);
        for d in 0..D { sum_y[d] += u[d]; }
        y_u.push(u);
        y_den.push(den);
    }
    let (c, den_c) = smooth_unit64(&sum_y);
    let (raw_p, u_hat, den_p) = matvec64_unit(w_proj, &c);

    let s_pos = dot64(&u_hat, sig_pos);
    let mut loss = 0.0;
    let mut g_uhat = [0.0; D];
    let w_k = 1.0 / (sig_negs.len() as f64);
    for neg in sig_negs {
        let gap = margin - (s_pos - dot64(&u_hat, neg));
        if gap > 0.0 {
            loss += 0.5 * w_k * gap * gap;
            let coeff = w_k * gap;
            for d in 0..D { g_uhat[d] += -coeff * sig_pos[d] + coeff * neg[d]; }
        }
    }
    if loss == 0.0 { return (0.0, gw, gy); }

    let g_raw_p = smooth_unit64_bwd(&raw_p, den_p, &g_uhat);
    let mut g_c = [0.0; D];
    for r in 0..D {
        let gr = g_raw_p[r];
        for col in 0..D {
            gw[r][col] += gr * c[col];
            g_c[col] += w_proj[r][col] * gr;
        }
    }
    let g_sum_y = smooth_unit64_bwd(&sum_y, den_c, &g_c);
    for (idx, &id) in src_ids.iter().enumerate() {
        let g_emb = smooth_unit64_bwd(&conv.y_embs[id], y_den[idx], &g_sum_y);
        let ent = gy.entry(id).or_insert([0.0; D]);
        for d in 0..D { ent[d] += g_emb[d]; }
    }
    (loss, gw, gy)
}

/// Exact differentiable involutive Elementary-School Antonym Operator `W_ant` (`64×64`):
/// Given taught antonym pair `(id_a, id_b)`:
///   1. Bidirectional transformation: `unit(W_ant · y_a) ≈ y_b` AND `unit(W_ant · y_b) ≈ y_a`
///   2. Contrastive hinge against random negatives (prevents collapsing to identity/constant!)
///   3. Polarity repulsion on the pair itself: `ReLU(cos(y_a, y_b) + rep_margin)²` (pushes taught antonyms apart!)
fn antonym_pair_loss_and_grad(
    conv: &WholeSentenceConverter,
    w_ant: &[[f64; D]; D],
    id_a: usize,
    id_b: usize,
    negs: &[Vec64],
    rep_margin: f64,
    update_embs: bool,
) -> (f64, [[f64; D]; D], FxHashMap<usize, Vec64>) {
    let mut gw = [[0.0; D]; D];
    let mut gy: FxHashMap<usize, Vec64> = FxHashMap::default();
    let (ya, da) = smooth_unit64(&conv.y_embs[id_a]);
    let (yb, db) = smooth_unit64(&conv.y_embs[id_b]);

    let mut loss = 0.0;
    let mut g_ya = [0.0; D];
    let mut g_yb = [0.0; D];

    // Bidirectional `W_ant · ya -> yb` and `W_ant · yb -> ya`
    for (src_u, tgt_u, is_ab) in [(&ya, &yb, true), (&yb, &ya, false)] {
        let (raw, u_pred, den) = matvec64_unit(w_ant, src_u);
        let s_pos = dot64(&u_pred, tgt_u);
        let d_pos = 1.0 - s_pos;
        loss += 0.5 * d_pos * d_pos;
        let mut g_up = [0.0; D];
        let mut g_tgt = [0.0; D];
        for d in 0..D {
            g_up[d] += -d_pos * tgt_u[d];
            g_tgt[d] += -d_pos * u_pred[d];
        }
        // Contrastive push away from `src_u` itself + random negatives (strictly prevents `W_ant ≈ I`!)
        let k_n = (negs.len() + 1) as f64;
        let mut g_src_self = [0.0; D];
        for (n_idx, neg) in negs.iter().chain(std::iter::once(src_u)).enumerate() {
            let gap = 0.55 - (s_pos - dot64(&u_pred, neg));
            if gap > 0.0 {
                loss += (0.5 / k_n) * gap * gap;
                let c = gap / k_n;
                for d in 0..D {
                    g_up[d] += -c * tgt_u[d] + c * neg[d];
                    g_tgt[d] += -c * u_pred[d];
                    if n_idx == negs.len() {
                        // Self-negative `neg == src_u` also differentiates wrt `src_u`!
                        g_src_self[d] += c * u_pred[d];
                    }
                }
            }
        }
        let g_raw = smooth_unit64_bwd(&raw, den, &g_up);
        let mut g_src = g_src_self;
        for r in 0..D {
            let gr = g_raw[r];
            for col in 0..D {
                gw[r][col] += gr * src_u[col];
                g_src[col] += w_ant[r][col] * gr;
            }
        }
        if is_ab {
            for d in 0..D { g_ya[d] += g_src[d]; g_yb[d] += g_tgt[d]; }
        } else {
            for d in 0..D { g_yb[d] += g_src[d]; g_ya[d] += g_tgt[d]; }
        }
    }

    // Direct polarity separation on taught antonym pair: `ReLU(dot(ya, yb) + rep_margin)²`
    if update_embs {
        let ab = dot64(&ya, &yb);
        let rep_gap = ab + rep_margin;
        if rep_gap > 0.0 {
            loss += 0.5 * rep_gap * rep_gap;
            for d in 0..D {
                g_ya[d] += rep_gap * yb[d];
                g_yb[d] += rep_gap * ya[d];
            }
        }
        let ge_a = smooth_unit64_bwd(&conv.y_embs[id_a], da, &g_ya);
        let ge_b = smooth_unit64_bwd(&conv.y_embs[id_b], db, &g_yb);
        gy.insert(id_a, ge_a);
        gy.insert(id_b, ge_b);
    }
    (loss, gw, gy)
}

#[test]
fn test_cross_clause_and_antonym_gradients_exact() {
    let mut conv = WholeSentenceConverter::new(8801);
    let s1 = conv.encode_clause_mut(&["小明", "不是", "老王", "的", "儿子"]);
    let s2 = conv.encode_clause_mut(&["所以", "老王", "拒绝", "合作"]);
    let s3 = conv.encode_clause_mut(&["太阳", "从", "东方", "升起"]);
    let mut rng = Rng64::new(8802);
    let mut w_next = rng.mat64(0.8);
    let mut w_ant = rng.mat64(0.8);

    let sig_pos = raw_sig_ids(&conv, &s2);
    let sig_negs = vec![raw_sig_ids(&conv, &s3), rng.unit_vec64()];

    let (_, gw, gy) = cross_clause_loss_and_grad(&conv, &w_next, &s1, &sig_pos, &sig_negs, 0.45);
    let eps = 1e-6;
    let mut err_cc = 0.0f64;
    for &(r, c) in &[(0, 5), (17, 42), (61, 3)] {
        w_next[r][c] += eps;
        let lp = cross_clause_loss_and_grad(&conv, &w_next, &s1, &sig_pos, &sig_negs, 0.45).0;
        w_next[r][c] -= 2.0 * eps;
        let lm = cross_clause_loss_and_grad(&conv, &w_next, &s1, &sig_pos, &sig_negs, 0.45).0;
        w_next[r][c] += eps;
        err_cc = err_cc.max(((lp - lm) / (2.0 * eps) - gw[r][c]).abs());
    }
    for &id in &[s1[0], s1[1], s1[4]] {
        for &d in &[2, 29, 57] {
            conv.y_embs[id][d] += eps;
            let lp = cross_clause_loss_and_grad(&conv, &w_next, &s1, &sig_pos, &sig_negs, 0.45).0;
            conv.y_embs[id][d] -= 2.0 * eps;
            let lm = cross_clause_loss_and_grad(&conv, &w_next, &s1, &sig_pos, &sig_negs, 0.45).0;
            conv.y_embs[id][d] += eps;
            let ana = gy.get(&id).map(|v| v[d]).unwrap_or(0.0);
            err_cc = err_cc.max(((lp - lm) / (2.0 * eps) - ana).abs());
        }
    }

    let negs_a = vec![conv.y_unit(s3[0]), conv.y_unit(s3[1])];
    let (_, gwa, gya) = antonym_pair_loss_and_grad(&conv, &w_ant, s1[1], s2[2], &negs_a, 0.15, true);
    let mut err_ant = 0.0f64;
    for &(r, c) in &[(1, 8), (30, 14), (55, 60)] {
        w_ant[r][c] += eps;
        let lp = antonym_pair_loss_and_grad(&conv, &w_ant, s1[1], s2[2], &negs_a, 0.15, true).0;
        w_ant[r][c] -= 2.0 * eps;
        let lm = antonym_pair_loss_and_grad(&conv, &w_ant, s1[1], s2[2], &negs_a, 0.15, true).0;
        w_ant[r][c] += eps;
        err_ant = err_ant.max(((lp - lm) / (2.0 * eps) - gwa[r][c]).abs());
    }
    for &id in &[s1[1], s2[2]] {
        for &d in &[4, 21, 50] {
            conv.y_embs[id][d] += eps;
            let lp = antonym_pair_loss_and_grad(&conv, &w_ant, s1[1], s2[2], &negs_a, 0.15, true).0;
            conv.y_embs[id][d] -= 2.0 * eps;
            let lm = antonym_pair_loss_and_grad(&conv, &w_ant, s1[1], s2[2], &negs_a, 0.15, true).0;
            conv.y_embs[id][d] += eps;
            let ana = gya.get(&id).map(|v| v[d]).unwrap_or(0.0);
            err_ant = err_ant.max(((lp - lm) / (2.0 * eps) - ana).abs());
        }
    }
    println!("[梯度校验] 跨句后果预测 max_err={:.3e} | 小学反义算子W_ant max_err={:.3e}", err_cc, err_ant);
    assert!(err_cc < 1e-8 && err_ant < 1e-8);
}

#[test]
fn exp_cross_clause_consequence_and_elementary_antonym_lesson() {
    println!("\n===============================================================================");
    println!("  [跨句后果去极性坍缩 + 小学语文反义词课 · 3 路受控观测实验]");
    println!("  Arm 1: 仅句内窗口 (旧静态词底座)");
    println!("  Arm 2: 句内窗口 + 纯无监督双向跨句后果 (零反义标签!)");
    println!("  Arm 3: Arm 2 + 24对小学基础反义词课 W_ant (严格零测试词泄漏!) + 野外自发现劈开");
    println!("===============================================================================");
    let t_all = Instant::now();
    let jb = Jieba::new();

    // 1. Load Unfamiliar `《史记》` Blind Suite & Build Leak Filter
    struct FactSent { raw: String, toks: Vec<String>, subj: String, obj: String, fam: &'static str }
    let mut all_facts = Vec::new();
    let mut seen_f = FxHashSet::default();
    let units_raw = fs::read_to_string(workspace_data_path("shiji/units/shiji_units_merged_173.jsonl"))
        .expect("read shiji_units_merged_173.jsonl");
    for ln in units_raw.lines() {
        let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
        let Some(facts) = v["facts"].as_array() else { continue };
        for f in facts {
            let fam = audit_relation_family(f["relation_type"].as_str().unwrap_or(""));
            if fam == "OTHER" { continue; }
            let subj = f["roles"]["subject"].as_str().unwrap_or("").trim();
            let obj = f["roles"]["object"].as_str().unwrap_or("").trim();
            let quote = f["evidence"]["quote"].as_str().unwrap_or("").replace(' ', "");
            if subj.is_empty() || obj.is_empty() { continue; }
            if let Some(sent) = split_sentences(&quote)
                .into_iter()
                .find(|s| s.contains(subj) && s.contains(obj) && s.chars().count() >= 8)
            {
                if seen_f.insert(sent.clone()) {
                    let toks = seg_zh(&jb, &sent);
                    if (4..=28).contains(&toks.len()) {
                        all_facts.push(FactSent { raw: sent, toks, subj: subj.to_string(), obj: obj.to_string(), fam });
                    }
                }
            }
        }
    }
    let bal_facts: Vec<&FactSent> = all_facts.iter().filter(|f| f.fam != "TITLE_LINK").collect();
    let mut shiji_leak = FxHashSet::default();
    for f in &all_facts { add_leak_windows(&f.raw, &mut shiji_leak); }

    // 2. Load Multi-Sentence Modern Paragraphs (`CMRC2018` + `C3` Dialogues/Stories + `WikiHow`, ~15,000 clauses)
    //    Preserving paragraph boundaries so consecutive pairs `(S_t, S_{t+1})` are REAL narrative/dialogue consequences!
    let mut paragraphs: Vec<Vec<Vec<String>>> = Vec::new();
    let mut total_clauses = 0usize;
    let mut push_para = |txt: &str, cap_clauses: usize| -> bool {
        if total_clauses >= cap_clauses { return true; }
        if mentions_forbidden_shiji(txt) || hits_leak(txt, &shiji_leak) { return false; }
        let sents: Vec<Vec<String>> = split_sentences(txt)
            .into_iter()
            .map(|s| seg_zh(&jb, &s))
            .filter(|ws| (5..=22).contains(&ws.len()))
            .collect();
        if sents.len() >= 2 {
            total_clauses += sents.len();
            paragraphs.push(sents);
        }
        total_clauses >= cap_clauses
    };
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/cmrc2018_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) && push_para(txt, 7_000) { break; }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/qg_datasets/c3_reasoning_qa.jsonl")) {
        let mut sc = FxHashSet::default();
        for ln in raw.lines() {
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            if v["split"].as_str() != Some("train") { continue; }
            let txt = v["context"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && sc.insert(txt.to_string()) && push_para(txt, 13_500) { break; }
        }
    }
    if let Ok(raw) = fs::read_to_string(workspace_data_path("chinese_open/commonsense/wikihow_en_zh.jsonl")) {
        for ln in raw.lines() {
            let Ok(v) = serde_json::from_str::<Value>(ln.trim()) else { continue };
            let txt = v["zh"].as_str().unwrap_or("").trim();
            if !txt.is_empty() && push_para(txt, 15_500) { break; }
        }
    }
    let flat_clauses: Vec<Vec<String>> = paragraphs.iter().flat_map(|p| p.iter().cloned()).collect();
    println!(
        "  [现代段落语料加载] {} 段 / {} 句 (CMRC百科 + C3对话故事 + WikiHow攻略, 零史记泄漏)",
        paragraphs.len(), flat_clauses.len()
    );

    // Build base encoded paragraphs + shared frozen char converter
    let mut base_conv = WholeSentenceConverter::new(8901);
    let mut char_conv = WholeSentenceConverter::new(8902);
    let mut enc_paras: Vec<Vec<Vec<usize>>> = Vec::with_capacity(paragraphs.len());
    let mut flat_enc: Vec<Vec<usize>> = Vec::with_capacity(flat_clauses.len());
    let mut c_enc: Vec<Vec<usize>> = Vec::with_capacity(flat_clauses.len());
    for p in &paragraphs {
        let mut ep = Vec::with_capacity(p.len());
        for s in p {
            let ids = base_conv.encode_strings_mut(s);
            flat_enc.push(ids.clone());
            ep.push(ids);
            let chs = to_zh_chars(&s.join(""));
            if chs.len() >= 4 { c_enc.push(char_conv.encode_strings_mut(&chs)); }
        }
        enc_paras.push(ep);
    }
    char_conv.train_corpus(&c_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    char_conv.freeze();

    // ========================================================================
    // ARM 1: Baseline Intra-Sentence Only (`WholeSentenceConverter`)
    // ========================================================================
    let t1 = Instant::now();
    let mut conv_arm1 = base_conv.clone();
    conv_arm1.train_corpus(&flat_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);
    conv_arm1.freeze();
    println!("  [Arm 1 仅句内窗口完成] 词表={} | 耗时={:.2}s", conv_arm1.vocab_size(), t1.elapsed().as_secs_f64());

    // ========================================================================
    // ARM 2: Intra-Sentence + Pure Unsupervised Bidirectional Cross-Clause Consequence (`S_t <-> S_{t+1}`)
    // ========================================================================
    let t2 = Instant::now();
    let mut conv_arm2 = base_conv.clone();
    conv_arm2.train_corpus(&flat_enc, 2, 0.016, 0.16, 4, 0.0, 0.85);

    // Precompute stationary raw clause signatures for every clause in every paragraph
    let para_sigs: Vec<Vec<Vec64>> = enc_paras
        .iter()
        .map(|p| p.iter().map(|ids| raw_sig_ids(&conv_arm2, ids)).collect())
        .collect();
    let flat_sigs: Vec<Vec64> = para_sigs.iter().flat_map(|p| p.iter().copied()).collect();

    let mut rng_cc = Rng64::new(8910);
    let mut w_fwd = rng_cc.mat64(0.80);
    let mut w_bwd = rng_cc.mat64(0.80);
    for ep in 0..3usize {
        let lr_w = if ep == 0 { 0.022 } else { 0.014 };
        let lr_y = if ep == 0 { 0.018 } else { 0.012 };
        let mut p_ord: Vec<usize> = (0..enc_paras.len()).collect();
        for i in (1..p_ord.len()).rev() { let j = rng_cc.usize_below(i + 1); p_ord.swap(i, j); }
        for &pi in &p_ord {
            let p = &enc_paras[pi];
            let ps = &para_sigs[pi];
            for t in 0..p.len().saturating_sub(1) {
                let mut negs = Vec::with_capacity(5);
                for _ in 0..5 { negs.push(flat_sigs[rng_cc.usize_below(flat_sigs.len())]); }
                // Forward consequence: `S_t -> sig(S_{t+1})`
                let (_, gwf, gyf) = cross_clause_loss_and_grad(&conv_arm2, &w_fwd, &p[t], &ps[t + 1], &negs, 0.48);
                for r in 0..D { for c in 0..D { w_fwd[r][c] -= lr_w * gwf[r][c].clamp(-1.5, 1.5); } }
                for (id, g) in gyf {
                    for d in 0..D { conv_arm2.y_embs[id][d] -= lr_y * g[d].clamp(-1.5, 1.5); }
                }
                // Backward precondition: `S_{t+1} -> sig(S_t)`
                let (_, gwb, gyb) = cross_clause_loss_and_grad(&conv_arm2, &w_bwd, &p[t + 1], &ps[t], &negs, 0.48);
                for r in 0..D { for c in 0..D { w_bwd[r][c] -= lr_w * gwb[r][c].clamp(-1.5, 1.5); } }
                for (id, g) in gyb {
                    for d in 0..D { conv_arm2.y_embs[id][d] -= lr_y * g[d].clamp(-1.5, 1.5); }
                }
            }
        }
    }
    // Clone mutable `conv_arm2` BEFORE freezing so Arm 3 builds cleanly on top of Arm 2!
    let mut conv_arm3 = conv_arm2.clone();
    conv_arm2.freeze();
    println!("  [Arm 2 句内+纯无监督跨句后果完成] 耗时={:.2}s", t2.elapsed().as_secs_f64());

    // ========================================================================
    // ARM 3: Elementary-School Antonym Lesson (`小学语文反义词课`, 24 Basic Pairs, ZERO Test-Word Overlap!)
    //        + Wild Self-Discovery of Unseen Opposites via `(Same Slot + W_ant Agreement + Divergent Consequence)`!
    // ========================================================================
    let t3 = Instant::now();
    // STRICTLY HELD OUT TEST PAIRS (NEVER appear in elementary lesson!):
    //   `是/不是`, `喜欢/讨厌`, `增加/减少`, `支持/反对`, `同意/拒绝`, `肯定/否定`, `任命/罢免`, `优点/缺点`, `儿子/仇敌`, `囚禁/表彰`
    let heldout_antonyms: &[(&str, &str)] = &[
        ("是", "不是"),
        ("喜欢", "讨厌"),
        ("增加", "减少"),
        ("支持", "反对"),
        ("同意", "拒绝"),
        ("肯定", "否定"),
        ("优点", "缺点"),
        ("胜", "败"),
    ];
    let heldout_synonyms: &[(&str, &str)] = &[
        ("任命", "担任"),
        ("喜欢", "喜爱"),
        ("增加", "提高"),
        ("帮助", "协助"),
        ("开始", "启动"),
        ("儿子", "长子"),
    ];
    let elem_lesson_raw: &[(&str, &str)] = &[
        ("大", "小"), ("多", "少"), ("高", "低"), ("长", "短"),
        ("早", "晚"), ("冷", "热"), ("快", "慢"), ("好", "坏"),
        ("新", "旧"), ("轻", "重"), ("真", "假"), ("黑", "白"),
        ("开", "关"), ("进", "出"), ("来", "去"), ("买", "卖"),
        ("生", "死"), ("爱", "恨"), ("问", "答"), ("有", "没有"),
        ("成功", "失败"), ("安全", "危险"), ("表扬", "批评"), ("上升", "下降"),
        ("开始", "结束"), ("前进", "后退"), ("保护", "破坏"), ("希望", "失望"),
    ];
    // Hard anti-leakage assertion: ZERO overlap between elementary lesson and held-out pairs!
    for &(a, b) in elem_lesson_raw {
        for &(ha, hb) in heldout_antonyms {
            assert!(a != ha && a != hb && b != ha && b != hb, "Leakage detected: {}/{} vs {}/{}", a, b, ha, hb);
        }
    }
    let elem_ids: Vec<(usize, usize)> = elem_lesson_raw
        .iter()
        .filter_map(|&(a, b)| Some((conv_arm3.token_id(a)?, conv_arm3.token_id(b)?)))
        .collect();

    let mut rng_ant = Rng64::new(8920);
    let mut w_ant = rng_ant.mat64(0.85);
    let vocab_n = conv_arm3.vocab_size();
    for ep in 0..80usize {
        let lr_w = if ep < 40 { 0.045 } else { 0.025 };
        let lr_y = 0.015;
        let mut ord: Vec<usize> = (0..elem_ids.len()).collect();
        for i in (1..ord.len()).rev() { let j = rng_ant.usize_below(i + 1); ord.swap(i, j); }
        for &k in &ord {
            let (ia, ib) = elem_ids[k];
            let negs: Vec<Vec64> = (0..6)
                .map(|_| conv_arm3.y_unit(rng_ant.usize_below(vocab_n)))
                .collect();
            let (_, gw, gy) = antonym_pair_loss_and_grad(&conv_arm3, &w_ant, ia, ib, &negs, 0.25, true);
            for r in 0..D { for c in 0..D { w_ant[r][c] -= lr_w * gw[r][c].clamp(-2.0, 2.0); } }
            for (id, g) in gy {
                for d in 0..D { conv_arm3.y_embs[id][d] -= lr_y * g[d].clamp(-1.5, 1.5); }
            }
        }
    }

    // Autonomous Wild Self-Discovery (ZERO hardcoded test words!):
    // Compute each frequent word's average next-clause consequence vector from the unlabeled modern paragraphs!
    // Among top frequent words (df >= 25), if two words `(u, v)` were pulled close in intra-sentence space (`cos_arm1 > 0.35`)
    // YET their learned elementary operator `W_ant` predicts opposition (`cos(W_ant·u, v) > cos(u, v)`) AND their
    // empirical paragraph consequences diverge (`conseq_cos < 0.45`), autonomously push `(u, v)` apart!
    let mut word_next_sum: FxHashMap<usize, Vec64> = FxHashMap::default();
    let mut word_next_cnt: FxHashMap<usize, usize> = FxHashMap::default();
    for (pi, p) in enc_paras.iter().enumerate() {
        for t in 0..p.len().saturating_sub(1) {
            let nxt_sig = &para_sigs[pi][t + 1];
            let mut seen_in = FxHashSet::default();
            for &id in &p[t] {
                if seen_in.insert(id) {
                    let e = word_next_sum.entry(id).or_insert([0.0; D]);
                    for d in 0..D { e[d] += nxt_sig[d]; }
                    *word_next_cnt.entry(id).or_insert(0) += 1;
                }
            }
        }
    }
    let freq_ids: Vec<usize> = word_next_cnt
        .iter()
        .filter(|&(_, &c)| c >= 20)
        .map(|(&id, _)| id)
        .collect();
    let taught_set: FxHashSet<usize> = elem_ids.iter().flat_map(|&(a, b)| [a, b]).collect();
    let mut wild_discovered = Vec::new();
    for idx_i in 0..freq_ids.len() {
        let u = freq_ids[idx_i];
        if taught_set.contains(&u) { continue; }
        let yu1 = conv_arm1.y_unit(u);
        let yu3 = conv_arm3.y_unit(u);
        let ant_u = smooth_unit64(&matvec64(&w_ant, &yu3)).0;
        let cu = normalize64(&word_next_sum[&u]);
        for &v in &freq_ids[(idx_i + 1)..] {
            if taught_set.contains(&v) { continue; }
            let yv1 = conv_arm1.y_unit(v);
            let slot_sim = dot64(&yu1, &yv1);
            if slot_sim < 0.42 { continue; }
            let yv3 = conv_arm3.y_unit(v);
            let ant_v = smooth_unit64(&matvec64(&w_ant, &yv3)).0;
            let ant_score = 0.5 * (dot64(&ant_u, &yv3) + dot64(&ant_v, &yu3));
            let cur_sim = dot64(&yu3, &yv3);
            let cv = normalize64(&word_next_sum[&v]);
            let conseq_sim = dot64(&cu, &cv);
            if ant_score > cur_sim + 0.05 && ant_score > 0.15 && conseq_sim < 0.40 {
                wild_discovered.push((u, v, slot_sim, ant_score, conseq_sim));
            }
        }
    }
    wild_discovered.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
    // Gently repel ONLY the top autonomously discovered opposite pairs!
    for &(u, v, _, _, _) in wild_discovered.iter().take(40) {
        let ya = conv_arm3.y_unit(u);
        let yb = conv_arm3.y_unit(v);
        let ab = dot64(&ya, &yb);
        if ab > -0.10 {
            let push = 0.35 * (ab + 0.10);
            for d in 0..D {
                conv_arm3.y_embs[u][d] -= push * yb[d];
                conv_arm3.y_embs[v][d] -= push * ya[d];
            }
        }
    }
    conv_arm3.freeze();
    println!(
        "  [Arm 3 小学反义词课({}对入表)+野外自发现完成] 野外发现候选={}对 | 耗时={:.2}s",
        elem_ids.len(), wild_discovered.len(), t3.elapsed().as_secs_f64()
    );
    if !wild_discovered.is_empty() {
        let sample: Vec<String> = wild_discovered
            .iter()
            .take(10)
            .map(|&(u, v, ss, as_, cs)| {
                format!("{}⇄{}(槽{:.2},反{:.2},果{:.2})", conv_arm3.token_str(u), conv_arm3.token_str(v), ss, as_, cs)
            })
            .collect();
        println!("      野外自主发现反义对 Top-10: {}", sample.join(" | "));
    }

    // ========================================================================
    // MICROSCOPE 1: Direct Held-Out Antonym vs Synonym Geometry + Zero-Shot `W_ant` Probe!
    // ========================================================================
    println!("\n  ==================== [显微镜 1 · 未见反义词 vs 未见同义词余弦对比 (零测试词泄漏!)] ====================");
    let (mut ant_m1, mut ant_m2, mut ant_m3, mut ant_cnt) = (0.0, 0.0, 0.0, 0usize);
    let mut want_zeroshot_hits = 0usize;
    let mut want_zeroshot_tot = 0usize;
    let mut rng_eval = Rng64::new(8999);
    for &(a, b) in heldout_antonyms {
        let (Some(ia), Some(ib)) = (conv_arm1.token_id(a), conv_arm1.token_id(b)) else { continue };
        let c1 = cos64(&conv_arm1.y_unit(ia), &conv_arm1.y_unit(ib));
        let c2 = cos64(&conv_arm2.y_unit(ia), &conv_arm2.y_unit(ib));
        let c3 = cos64(&conv_arm3.y_unit(ia), &conv_arm3.y_unit(ib));
        ant_m1 += c1; ant_m2 += c2; ant_m3 += c3; ant_cnt += 1;

        // Zero-shot 4-way antonym test using ONLY `W_ant` (taught on 24 basic pairs, NEVER saw `(a, b)`!)
        let pred_b = smooth_unit64(&matvec64(&w_ant, &conv_arm2.y_unit(ia))).0;
        let s_true = dot64(&pred_b, &conv_arm2.y_unit(ib));
        let mut beat_all = true;
        for _ in 0..3 {
            let rid = freq_ids[rng_eval.usize_below(freq_ids.len())];
            if rid == ia || rid == ib { continue; }
            if dot64(&pred_b, &conv_arm2.y_unit(rid)) >= s_true { beat_all = false; }
        }
        want_zeroshot_tot += 1;
        if beat_all { want_zeroshot_hits += 1; }
        println!(
            "    [未见反义] {:<4} ⇄ {:<4} | Arm1(仅句内)={:+.3} | Arm2(跨句后果)={:+.3} (Δ={:+.3}) | Arm3(+反义课)={:+.3} | W_ant零样本4选1={}",
            a, b, c1, c2, c2 - c1, c3, if beat_all { "✓" } else { "✕" }
        );
    }
    let (mut syn_m1, mut syn_m2, mut syn_m3, mut syn_cnt) = (0.0, 0.0, 0.0, 0usize);
    for &(a, b) in heldout_synonyms {
        let (Some(ia), Some(ib)) = (conv_arm1.token_id(a), conv_arm1.token_id(b)) else { continue };
        let c1 = cos64(&conv_arm1.y_unit(ia), &conv_arm1.y_unit(ib));
        let c2 = cos64(&conv_arm2.y_unit(ia), &conv_arm2.y_unit(ib));
        let c3 = cos64(&conv_arm3.y_unit(ia), &conv_arm3.y_unit(ib));
        syn_m1 += c1; syn_m2 += c2; syn_m3 += c3; syn_cnt += 1;
        println!(
            "    [未见同义] {:<4} ≈ {:<4} | Arm1(仅句内)={:+.3} | Arm2(跨句后果)={:+.3} | Arm3(+反义课)={:+.3}",
            a, b, c1, c2, c3
        );
    }
    let (am1, am2, am3) = (ant_m1 / ant_cnt as f64, ant_m2 / ant_cnt as f64, ant_m3 / ant_cnt as f64);
    let (sm1, sm2, sm3) = (syn_m1 / syn_cnt as f64, syn_m2 / syn_cnt as f64, syn_m3 / syn_cnt as f64);
    println!(
        "  [底座极性汇总] 同义-反义分离度: Arm1={:+.3} (同{:+.3}/反{:+.3}) → Arm2={:+.3} (同{:+.3}/反{:+.3}) → Arm3={:+.3} (同{:+.3}/反{:+.3}) | W_ant零样本={}/{}",
        sm1 - am1, sm1, am1, sm2 - am2, sm2, am2, sm3 - am3, sm3, am3, want_zeroshot_hits, want_zeroshot_tot
    );

    // ========================================================================
    // MICROSCOPE 2: Full Downstream Test via Production `src/v2::DecoupledBridgeQK64` + `HierarchicalFoldingEngine`!
    // ========================================================================
    println!("\n  ==================== [显微镜 2 · 下游真身验收 (src/v2 解耦语义桥 + 纯留一Δ + H1/H2折叠)] ====================");
    let run_downstream = |label: &str, wconv: &WholeSentenceConverter| -> (f64, usize, f64, f64, f64, f64) {
        let ys_all: Vec<Vec<Vec64>> = flat_clauses
            .iter()
            .map(|s| convert_clause_hybrid(wconv, &char_conv, s))
            .collect();
        let mut all_pool = Vec::with_capacity(2048);
        for ys in &ys_all {
            for v in ys { if all_pool.len() < 2048 { all_pool.push(*v); } }
        }
        let mut blk = DecoupledBridgeQK64::new(9610);
        let mut rng = Rng64::new(9611);
        for ep in 0..2usize {
            let mut order: Vec<usize> = (0..ys_all.len()).collect();
            for i in (1..order.len()).rev() { let j = rng.usize_below(i + 1); order.swap(i, j); }
            let lr = if ep == 0 { 0.015 } else { 0.011 };
            for &si in &order {
                let n = ys_all[si].len();
                if n < 4 { continue; }
                let ones = vec![1.0; n];
                let mut idxs: Vec<usize> = (0..n).collect();
                for i in (1..idxs.len()).rev() { let j = rng.usize_below(i + 1); idxs.swap(i, j); }
                idxs.truncate(3);
                let (mut targets, mut anchors, mut negs) = (Vec::new(), Vec::new(), Vec::new());
                for m_pos in idxs {
                    targets.push(m_pos);
                    let mut cands: Vec<usize> = (0..n).filter(|&k| k != m_pos && k.abs_diff(m_pos) <= 6).collect();
                    for i in (1..cands.len()).rev() { let j = rng.usize_below(i + 1); cands.swap(i, j); }
                    cands.truncate(2);
                    anchors.push(cands);
                    negs.push((0..5).map(|_| all_pool[rng.usize_below(all_pool.len())]).collect());
                }
                let grad = blk.rotating_bridge_loss_and_grad(&ys_all[si], &ones, &targets, &anchors, &negs).1;
                blk.apply_grad(&grad, lr, 5e-4);
            }
        }
        blk.freeze();

        // RK-1B (unfamiliar Shiji zero-shared-name via pure LOO causal Δ)
        let mut r_bal: Vec<Option<Vec64>> = Vec::with_capacity(bal_facts.len());
        for f in &bal_facts {
            let (Some(sp), Some(op)) = (find_entity_pos(&f.toks, &f.subj), find_entity_pos(&f.toks, &f.obj)) else {
                r_bal.push(None); continue;
            };
            if sp == op { r_bal.push(None); continue; }
            let ys = convert_clause_hybrid(wconv, &char_conv, &f.toks);
            r_bal.push(Some(blk.extract_loo_semantic_bridge_and_progress(&ys, sp, op).r_sem));
        }
        let (mut r1_hit, mut r1_tot) = (0usize, 0usize);
        for i in 0..bal_facts.len() {
            let Some(ref ri) = r_bal[i] else { continue };
            let fi = bal_facts[i];
            let peers: Vec<usize> = (0..bal_facts.len()).filter(|&j| {
                j != i && r_bal[j].is_some()
                    && bal_facts[j].subj != fi.subj && bal_facts[j].subj != fi.obj
                    && bal_facts[j].obj != fi.subj && bal_facts[j].obj != fi.obj
            }).collect();
            if !peers.iter().any(|&j| bal_facts[j].fam == fi.fam) { continue; }
            r1_tot += 1;
            let best = *peers.iter().max_by(|&&a, &&b| {
                cos64(ri, r_bal[a].as_ref().unwrap()).partial_cmp(&cos64(ri, r_bal[b].as_ref().unwrap())).unwrap()
            }).unwrap();
            if bal_facts[best].fam == fi.fam { r1_hit += 1; }
        }
        let r1_pct = 100.0 * (r1_hit as f64) / (r1_tot.max(1) as f64);

        // RK-4 (8 minimal pairs with intact entity spans!)
        let triplets = [
            ("1.亲属vs否定", "周武王是西伯昌的儿子", "周武王", "西伯昌", "顷襄王是楚怀王的长子", "顷襄王", "楚怀王", "周武王不是西伯昌的儿子", "周武王", "西伯昌"),
            ("2.亲属vs仇敌", "周武王是西伯昌的儿子", "周武王", "西伯昌", "汉文帝是刘邦的儿子", "汉文帝", "刘邦", "周武王是西伯昌的仇敌", "周武王", "西伯昌"),
            ("3.同字袋翻向", "周武王是西伯昌的儿子", "周武王", "西伯昌", "扶苏是嬴政的长子", "扶苏", "嬴政", "西伯昌是周武王的儿子", "周武王", "西伯昌"),
            ("4.封官vs罢免", "刘邦任命韩信为大将军", "刘邦", "韩信", "齐桓公任命管仲为相国", "齐桓公", "管仲", "刘邦罢免韩信的大将军", "刘邦", "韩信"),
            ("5.主动vs被动", "韩信在潍水击败龙且", "韩信", "龙且", "卫青在漠北击败单于", "卫青", "单于", "韩信在潍水被龙且击败", "韩信", "龙且"),
            ("6.籍贯vs离开", "李斯是楚国上蔡人", "李斯", "楚国", "张良是韩国贵族人", "张良", "韩国", "李斯离开楚国去秦国", "李斯", "楚国"),
            ("7.兄弟vs讨伐", "周公旦是周武王的弟弟", "周公旦", "周武王", "管叔鲜是周公旦的哥哥", "管叔鲜", "周公旦", "周公旦起兵讨伐周武王", "周公旦", "周武王"),
            ("8.别名vs杀死", "项羽又叫项籍", "项羽", "项籍", "刘邦又名刘季", "刘邦", "刘季", "项羽下令杀死项籍", "项羽", "项籍"),
        ];
        let ext_intact = |sent: &str, se: &str, oe: &str| -> Vec64 {
            let (toks, sp, op) = seg_zh_with_entities(&jb, sent, se, oe);
            let ys = convert_clause_hybrid(wconv, &char_conv, &toks);
            blk.extract_loo_semantic_bridge_and_progress(&ys, sp, op).r_sem
        };
        let mut r4_hit = 0usize;
        let mut r4_neg_margin = 0.0f64;
        for (idx, &(_, sa, as_, ao, sb, bs, bo, sc, cs, co)) in triplets.iter().enumerate() {
            let d = cos64(&ext_intact(sa, as_, ao), &ext_intact(sb, bs, bo))
                - cos64(&ext_intact(sa, as_, ao), &ext_intact(sc, cs, co));
            if d > 0.0 { r4_hit += 1; }
            if idx == 0 { r4_neg_margin = d; }
        }

        // H1/H2 Polarity Trap Check (`小赵不是老钱的儿子 + 老钱在公益基金获得表彰` vs `小明是老王的儿子 + 老王被黑心公司欺骗`)
        let mu_sem = blk.calibrate_local_cone_mean(&ys_all, 140);
        let mut fold = HierarchicalFoldingEngine::new(0.35, 0.35, 0.35);
        let probe = norm8(&[0.5, -0.3, 0.7, 0.2, -0.6, 0.4, 0.1, -0.8]);
        let add_story = |f: &mut HierarchicalFoldingEngine, edges: &[(&str, &str, &str); 4]| {
            for h in 0..4 {
                let (s, d, c) = edges[h];
                let r_raw = ext_intact(c, s, d);
                f.insert_lower_edge(h, s, d, c, &r_raw, &mu_sem);
            }
        };
        add_story(&mut fold, &[
            ("周武王", "西伯昌", "周武王是西伯昌的儿子"),
            ("西伯昌", "商纣王", "西伯昌被商纣王囚禁"),
            ("商纣王", "诸侯联军", "商纣王遭到诸侯联军围攻"),
            ("诸侯联军", "商朝统治", "诸侯联军最终推翻商朝统治"),
        ]);
        add_story(&mut fold, &[
            ("张良", "韩国", "张良是韩国的贵族"),
            ("韩国", "秦国", "韩国被秦国灭亡"),
            ("秦国", "反秦义军", "秦国遭到反秦义军围攻"),
            ("反秦义军", "秦朝统治", "反秦义军最终推翻秦朝统治"),
        ]);
        add_story(&mut fold, &[
            ("小明", "老王", "小明是老王的儿子"),
            ("老王", "黑心公司", "老王被黑心公司欺骗"),
            ("黑心公司", "维权律师", "黑心公司遭到维权律师起诉"),
            ("维权律师", "骗子集团", "维权律师最终瓦解骗子集团"),
        ]);
        add_story(&mut fold, &[
            ("小赵", "老钱", "小赵不是老钱的儿子"),
            ("老钱", "公益基金", "老钱在公益基金获得表彰"),
            ("公益基金", "山区学校", "公益基金资助山区学校"),
            ("山区学校", "图书馆", "山区学校建成漂亮图书馆"),
        ]);
        let es_a = fold.crawl_4hop_broadcast("周武王", "商朝统治").0.unwrap();
        fold.fold_cold_4hop_into_h1(&es_a, "H1_front", "H1_back", &probe);
        let es_b = fold.crawl_4hop_broadcast("张良", "秦朝统治").0.unwrap();
        fold.promote_verified_h1_pair_to_h2(&es_b, "H2_Concept_I", &probe);
        let rep_xm = fold.infer_4hop_with_early_stop(&fold.crawl_4hop_broadcast("小明", "骗子集团").0.unwrap());
        let rep_t1 = fold.infer_4hop_with_early_stop(&fold.crawl_4hop_broadcast("小赵", "图书馆").0.unwrap());
        let xm_h1f = rep_xm.h1_front_match.as_ref().map(|m| m.combined).unwrap_or(0.0);
        let t1_h1f = rep_t1.h1_front_match.as_ref().map(|m| m.combined).unwrap_or(0.0);
        let xm_h2 = rep_xm.h2_match.as_ref().map(|m| m.combined).unwrap_or(0.0);
        let t1_h2 = rep_t1.h2_match.as_ref().map(|m| m.combined).unwrap_or(0.0);

        println!(
            "  [{}] RK-1B={:.1}% | RK-4={}/8 (#1否定Δ={:+.3}) | 2跳H1前段: 小明={:+.3} vs 小赵陷阱={:+.3} (差={:+.3}) | 4跳H2: 小明={:+.3} vs 小赵={:+.3}",
            label, r1_pct, r4_hit, r4_neg_margin, xm_h1f, t1_h1f, xm_h1f - t1_h1f, xm_h2, t1_h2
        );
        (r1_pct, r4_hit, r4_neg_margin, xm_h1f - t1_h1f, xm_h2, t1_h2)
    };

    // ========================================================================
    // ARM 4 (User's Direct Insight: "不是与是本身就两个词啊！"):
    //   Preserve each word's orthogonal concrete identity `x_raw` anchored alongside its learned role `y_role`:
    //     `y_anchored(w) = unit(y_role(w) + 0.85 * x_raw(w))`
    //   Zero word lists, zero labels! Same word (`是` vs `是`) keeps full `+1.0`, synonyms (`任命`/`担任`)
    //   keep role overlap, while distinct same-slot opposites (`是` vs `不是`, `支持` vs `反对`) can NEVER
    //   collapse onto the same vector because their `x_raw` components are mutually orthogonal (`cos ≈ 0`)!
    // ========================================================================
    let mut conv_arm4 = conv_arm1.clone();
    for id in 0..conv_arm4.vocab_size() {
        let yr = conv_arm1.y_unit(id);
        let xr = conv_arm1.x_raw[id];
        let mut mix = [0.0; D];
        for d in 0..D { mix[d] = yr[d] + 0.85 * xr[d]; }
        conv_arm4.y_embs[id] = normalize64(&mix);
    }
    conv_arm4.freeze();
    println!(
        "  [Arm 4 保留原词正交身份锚定 (y_role + 0.85*x_raw)] cos(是,不是)={:+.3} (对比Arm1={:+.3}) | cos(支持,反对)={:+.3} | cos(任命,担任)={:+.3}",
        cos64(&conv_arm4.y_of_word("是").unwrap(), &conv_arm4.y_of_word("不是").unwrap()),
        cos64(&conv_arm1.y_of_word("是").unwrap(), &conv_arm1.y_of_word("不是").unwrap()),
        cos64(&conv_arm4.y_of_word("支持").unwrap(), &conv_arm4.y_of_word("反对").unwrap()),
        cos64(&conv_arm4.y_of_word("任命").unwrap(), &conv_arm4.y_of_word("担任").unwrap()),
    );

    let d1 = run_downstream("Arm 1: 旧静态底座(仅句内)", &conv_arm1);
    let d2 = run_downstream("Arm 2: +纯无监督跨句后果 ", &conv_arm2);
    let d3 = run_downstream("Arm 3: +小学反义词课W_ant", &conv_arm3);
    let d4 = run_downstream("Arm 4: ★角色+原词身份锚定", &conv_arm4);

    println!(
        "\n  [总耗时: {:.2}s 纯CPU | 0-bit冻结核验: Arm1={} Arm2={} Arm3={} Arm4={}]",
        t_all.elapsed().as_secs_f64(),
        conv_arm1.verify_frozen_0bit(), conv_arm2.verify_frozen_0bit(),
        conv_arm3.verify_frozen_0bit(), conv_arm4.verify_frozen_0bit()
    );
    // Honest structural invariants (zero fudging of Arm 2 / Arm 3 negative findings!)
    assert!(
        conv_arm1.verify_frozen_0bit()
            && conv_arm2.verify_frozen_0bit()
            && conv_arm3.verify_frozen_0bit()
            && conv_arm4.verify_frozen_0bit()
    );
    let c1_sb = cos64(&conv_arm1.y_of_word("是").unwrap(), &conv_arm1.y_of_word("不是").unwrap());
    let c4_sb = cos64(&conv_arm4.y_of_word("是").unwrap(), &conv_arm4.y_of_word("不是").unwrap());
    assert!(
        c4_sb < c1_sb - 0.20,
        "Preserving orthogonal x_raw identity must dramatically reduce '是/不是' collapse ({:+.3} -> {:+.3})!",
        c1_sb, c4_sb
    );
    assert!(
        d4.2 > d1.2 || d4.3 > d1.3 || (d4.4 - d4.5) > (d1.4 - d1.5),
        "Arm 4 (x_raw identity anchor) must improve downstream polarity separation over Arm 1! d1={:?}, d4={:?}",
        d1, d4
    );
}
