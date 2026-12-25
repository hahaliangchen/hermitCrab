//! Read-only diagnostic for `UnsupervisedCausalExtractor` segmentation & false-edge hallucination.
use hermitcrab_rs::v2::projector_logic::UnsupervisedCausalExtractor;
use hermitcrab_rs::v2::{convert_clause_hybrid_v2, HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;

fn inspect(name: &str, ckpt_path: &str, sents: &[(&str, &str)]) {
    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(ckpt_path)).expect("load ckpt");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");
    let ext = UnsupervisedCausalExtractor {
        word_conv_role: &eng.converter,
        char_conv: &eng.char_converter,
        bridge_role: &eng.bridge_pool.frozen_shells[0],
        mu_sem: eng.role_shell_mu[0],
        r_imp_proto: eng.r_imp_proto,
        r_bg_proto: eng.r_bg_proto,
    };
    let total_toks: usize = eng.converter.freq.iter().sum();
    let glue_cap = ((total_toks as f64) * 0.00018).round().max(24.0) as usize;
    let mod_cap = glue_cap * 10;
    println!("\n=== {} (total_toks={} glue_cap={} mod_cap={}) ===", name, total_toks, glue_cap, mod_cap);
    for &(lbl, s) in sents {
        let toks = eng.segment_open_words(s);
        let ys = convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
        let p1 = ext.bridge_role.forward_qk_pass(&ys);
        let p2 = ext.bridge_role.forward_qk_pass(&p1.h);
        let tok_info: Vec<String> = toks.iter().enumerate().map(|(i, t)| {
            let bf = eng.converter.freq_of_word(t);
            let (si, sb) = ext.token_bridge_affinity(&p2.h, i);
            let nop = if si > 0.28 && si > sb + 0.15 { "OP" } else { "" };
            let g = if bf >= mod_cap { "M" } else if bf >= glue_cap { "G" } else { "" };
            format!("{}(bf={}{}{} si={:+.2}/sb={:+.2})", t, bf, g, nop, si, sb)
        }).collect();
        let (rec, rare) = ext.discover_concepts_from_raw_sentences(&[s], |t| eng.segment_open_words(t));
        let (_, edges) = ext.extract_edges_from_raw_sentences(&[s], |t| eng.segment_open_words(t));
        println!("\n[{}] {}", lbl, s);
        println!("  toks: {}", tok_info.join(" | "));
        println!("  rec={:?} rare={:?}", rec, rare);
        let mut pool = rec.clone();
        for r in &rare { if !pool.contains(r) { pool.push(r.clone()); } }
        for i in 0..pool.len() {
            for j in (i+1)..pool.len() {
                let (a, b) = (&pool[i], &pool[j]);
                let (Some(pa), Some(pb)) = (s.find(a.as_str()), s.find(b.as_str())) else { continue };
                let (l, r) = if pa < pb { (a, b) } else { (b, a) };
                let (si_ab, si_ba, sb_ab, sb_ba, asym_ab, asym_ba) =
                    ext.score_directional_pair(s, l, r, &mut |t| eng.segment_open_words(t));
                println!("    pair ({} , {}): L->R imp={:+.2}/bg={:+.2}/asym={:+.2} | R->L imp={:+.2}/bg={:+.2}/asym={:+.2}",
                    l, r, si_ab, sb_ab, asym_ab, si_ba, sb_ba, asym_ba);
            }
        }
        if let Some(e) = edges.first() {
            println!("  ==> PICKED acc={} {} -> {} (s_imp={:+.3} rev={:+.3} bg={:+.3} asym={:+.3})",
                e.accepted, e.src, e.dst, e.s_imp, e.s_rev, e.s_bg, e.asym_score);
        } else {
            println!("  ==> NO EDGE");
        }
    }
}

fn main() {
    let sents = [
        ("功臣+", "业绩突出会引发老板忌惮，老板忌惮会导致骨干被裁。"),
        ("功臣+-c1", "业绩突出会引发老板忌惮"),
        ("功臣+-c2", "老板忌惮会导致骨干被裁"),
        ("功臣-", "功劳很大引发皇帝信赖，皇帝信赖不会导致大臣受罚。"),
        ("功臣(遮开关)", "战功赫赫，皇帝和将领在大殿议事。"),
        ("功臣(遮)-c2", "皇帝和将领在大殿议事"),
        ("1B-反因为", "乙事件是因为甲事件"),
        ("1B-正", "中南美原产必然引发成本等原因"),
        ("1B-如果就", "如果发生了甲事件，乙事件随之出现"),
    ];
    inspect("v5_bal_reasoner", "checkpoints/v2_ab_exp/run_v2_40k_v5_bal_reasoner/v2_formal_full.hcv2", &sents);
}
