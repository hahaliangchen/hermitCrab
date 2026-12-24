//! Read-only diagnostic for `.hrag` retrieval rankings (C1/C3) and `1B` causal token affinities.
use hermitcrab_rs::v2::projector_logic::UnsupervisedCausalExtractor;
use hermitcrab_rs::v2::{HermitCrabV2, V2FormalCheckpoint};
use std::path::Path;

fn main() {
    let ckpt = V2FormalCheckpoint::load_from_file(Path::new(
        "checkpoints/v2_ab_exp/run_v2_40k_deep_reasoner/v2_formal_full.hcv2",
    ))
    .expect("load ckpt");
    let mut eng = HermitCrabV2::from_checkpoint(ckpt);
    eng.load_hippo_512(Path::new("checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb"))
        .expect("load hcb5");
    eng.load_rag_knowledge_file(
        Path::new("checkpoints/commonsense_rag/commonsense_512d.hrag"),
        10000,
    )
    .expect("load hrag");

    let h5 = eng.hippo_512.as_ref().unwrap();
    let qs = [
        ("C1-原话", "高原地区水不到100摄氏度就会沸腾吗？"),
        ("C1-反向", "如果某地纯水在90摄氏度就沸腾了，它比海平面高还是低？"),
        ("C1-高压锅", "如果在高原用密封高压锅把气压加到高于标准大气压，水的沸点还低于100摄氏度吗？"),
        ("C3-玻璃瓶", "为什么装满水拧紧盖的玻璃瓶放进冷冻室可能会破裂？"),
    ];
    println!("=== HRAG RECALL RANKINGS (top 6) ===");
    for (lbl, q) in qs {
        println!("\n[{}] {}", lbl, q);
        let rd = h5.read_sentence(q);
        println!("  query tokens: {:?}", rd.tokens.iter().zip(rd.token_roles.iter()).collect::<Vec<_>>());
        let hits = h5.recall_materials(q, 6);
        for (i, h) in hits.iter().enumerate() {
            println!(
                "  #{i} id={:<4} src={:?} idf={:.3} cues={} surf={:.3} | {}",
                h.entry_id,
                h.recall_source,
                h.verbatim_idf,
                h.matched_cues,
                h.surface_sim,
                h.raw_text.chars().take(75).collect::<String>()
            );
        }
    }

    println!("\n=== 1B TOKEN BRIDGE AFFINITIES ===");
    let ext = UnsupervisedCausalExtractor {
        word_conv_role: &eng.converter,
        char_conv: &eng.char_converter,
        bridge_role: &eng.bridge_pool.frozen_shells[0],
        mu_sem: eng.role_shell_mu[0],
        r_imp_proto: eng.r_imp_proto,
        r_bg_proto: eng.r_bg_proto,
    };
    let sents = [
        "没有甲事件，就不会出现乙事件",
        "先有甲事件，接着才有了乙事件",
        "甲事件一发生，乙事件就跟着来了",
        "如果发生了甲事件，乙事件随之出现",
        "乙事件源于甲事件",
        "乙事件是因为甲事件",
    ];
    for s in sents {
        let toks = eng.segment_open_words(s);
        let ys = hermitcrab_rs::v2::convert_clause_hybrid_v2(&eng.converter, &eng.char_converter, &toks);
        let p1 = ext.bridge_role.forward_qk_pass(&ys);
        let p2 = ext.bridge_role.forward_qk_pass(&p1.h);
        println!("\n  sent: {} | toks={:?}", s, toks);
        for (t, w) in toks.iter().enumerate() {
            let bf = eng.converter.freq_of_word(w);
            // replicate affinity readout via score_directional_pair? Just check token vec norm / freq!
            let _ = &p2.h[t];
            print!("    {} (bf={})", w, bf);
        }
        println!();
        let (sc_a, sc_b, bg_a, bg_b, asym_a, asym_b) = ext.score_directional_pair(s, "甲事件", "乙事件", &mut |t| eng.segment_open_words(t));
        println!("    oracle(甲事件,乙事件): imp={:+.3}/{:+.3} bg={:+.3}/{:+.3} asym={:+.3}/{:+.3}", sc_a, sc_b, bg_a, bg_b, asym_a, asym_b);
    }
}
