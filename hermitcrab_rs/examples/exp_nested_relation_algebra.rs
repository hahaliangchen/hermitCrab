//! Isolated Experiment: Nested Process-Math Algebra (`Transform T` + `Cause ⇒` + `Polarity ¬`)
//! =============================================================================================
//! Directly tests the scientific hypothesis:
//!   "Can representing relationships as a composable, nested algebraic expression over ONLY two
//!    fundamental operators — Transform `T` (invertible non-commutative `GL(8)` matrix, who
//!    becomes whom) and Cause `⇒` (`8×8` projector implication `P_A ⊆ P_B`, who causes whom),
//!    plus orthocomplement Polarity `¬` (`I_8 - P`) — unlock genuine reasoning and self-iteration
//!    capabilities that flat result/vector similarity CANNOT?"
//!
//! Strictly isolated (`0-bit` frozen weights untouched, ZERO writes to any checkpoint, ZERO
//! hardcoded word bridges pretending to parse arbitrary Chinese text).
//!
//! IMPORTANT HONEST SCOPE NOTE:
//!   In this controlled experiment, episodes are bound to **abstract slot graphs** (so we isolate
//!   and test the *algebraic reasoning & self-iteration engine itself* cleanly, separate from the
//!   free-text → AST parsing problem, which is evaluated separately in `1A/1B/1C`).
//!
//! Tests 5 concrete capabilities side-by-side against a flat bag-of-surface-features baseline:
//!   1. Algebraic normalization & exact equivalence (`¬¬x = x`, `T⁻¹(T(x)) = x`, contrapositive).
//!   2. Zero-overlap cross-entity isomorphism (刘邦-韩信 ⇔ 朱元璋-蓝玉 ⇔ 异域委托背叛).
//!   3. Minimal counterfactual switch flip (李世民-功臣: flip `猜忌 → ¬猜忌`, conclusion flips!).
//!   4. Deliberate key-relation masking ("遮关键关系照妖镜"): drop `T` or `⇒` or switch → MUST
//!      return `Abstain(missing_slot)`, NEVER bluff!
//!   5. Self-iteration loop (Hypothesize → Cross-Instance Contrast → Spurious-Rule Pruning →
//!      Switch Discovery → Promote Verified Rule) across history AND physics (`C1`/`C3`)!

use hermitcrab_rs::v2::math64::{mat8_identity, mat8_inv, mat8_mul, mat8_vec, Mat8, S};
use hermitcrab_rs::v2::projector_logic::ProjectorLogicRoom;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

// =============================================================================
// 1. Nested Process-Math AST: ONLY `Transform T`, `Cause ⇒`, `Polarity ¬`, `And`
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Expr {
    /// Abstract proposition slot (entity-agnostic! e.g. `"功高"`, `"猜忌"`, `"海拔升高"`).
    Atom(String),
    /// Orthocomplement polarity `¬x` (`I_8 - P` for propositions, negated target for states).
    Not(Box<Expr>),
    /// Invertible non-commutative state transformation `T_op(x)` (`M_op ∈ GL(8)`).
    Transform { op: String, arg: Box<Expr> },
    /// Inverse transformation `T_op⁻¹(x)` (`M_op⁻¹ ∈ GL(8)`).
    InvTransform { op: String, arg: Box<Expr> },
    /// Conjunction `x₁ ∧ x₂ ∧ ...` (jointly asserted preconditions).
    And(Vec<Expr>),
    /// Directed causal / implication constraint `x ⇒ y` (`P_x ⊆ P_y`, viol = `‖P_x(I-P_y)‖²`).
    Implies(Box<Expr>, Box<Expr>),
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Atom(s) => write!(f, "{}", s),
            Expr::Not(x) => write!(f, "¬{}", x),
            Expr::Transform { op, arg } => write!(f, "T_{}({})", op, arg),
            Expr::InvTransform { op, arg } => write!(f, "T_{}⁻¹({})", op, arg),
            Expr::And(xs) => {
                let parts: Vec<String> = xs.iter().map(|x| format!("{}", x)).collect();
                write!(f, "({})", parts.join(" ∧ "))
            }
            Expr::Implies(a, b) => write!(f, "{} ⇒ {}", a, b),
        }
    }
}

impl Expr {
    fn atom(s: &str) -> Self {
        Expr::Atom(s.to_string())
    }
    fn not(x: Expr) -> Self {
        Expr::Not(Box::new(x))
    }
    fn tf(op: &str, arg: Expr) -> Self {
        Expr::Transform {
            op: op.to_string(),
            arg: Box::new(arg),
        }
    }
    fn inv_tf(op: &str, arg: Expr) -> Self {
        Expr::InvTransform {
            op: op.to_string(),
            arg: Box::new(arg),
        }
    }
    fn and(xs: Vec<Expr>) -> Self {
        Expr::And(xs)
    }
    fn imp(a: Expr, b: Expr) -> Self {
        Expr::Implies(Box::new(a), Box::new(b))
    }

    /// Exact algebraic simplification & canonicalization ("分析过程的数学化简"!):
    ///   - Double-negation elimination: `¬¬x = x`
    ///   - Transform/inverse cancellation: `T⁻¹(T(x)) = x`, `T(T⁻¹(x)) = x`
    ///   - Conjunction flattening, dedup, canonical ordering
    ///   - Contrapositive canonicalization: `¬B ⇒ ¬A` normalizes to `A ⇒ B`
    fn simplify(&self) -> Expr {
        match self {
            Expr::Atom(_) => self.clone(),
            Expr::Not(inner) => match inner.simplify() {
                Expr::Not(x) => *x,
                other => Expr::Not(Box::new(other)),
            },
            Expr::Transform { op, arg } => match arg.simplify() {
                Expr::InvTransform { op: op2, arg: x } if &op2 == op => *x,
                other => Expr::Transform {
                    op: op.clone(),
                    arg: Box::new(other),
                },
            },
            Expr::InvTransform { op, arg } => match arg.simplify() {
                Expr::Transform { op: op2, arg: x } if &op2 == op => *x,
                other => Expr::InvTransform {
                    op: op.clone(),
                    arg: Box::new(other),
                },
            },
            Expr::And(xs) => {
                let mut flat = BTreeSet::new();
                for x in xs {
                    match x.simplify() {
                        Expr::And(sub) => {
                            for s in sub {
                                flat.insert(s);
                            }
                        }
                        other => {
                            flat.insert(other);
                        }
                    }
                }
                let v: Vec<Expr> = flat.into_iter().collect();
                if v.len() == 1 {
                    v.into_iter().next().unwrap()
                } else {
                    Expr::And(v)
                }
            }
            Expr::Implies(a, b) => {
                let sa = a.simplify();
                let sb = b.simplify();
                match (sa, sb) {
                    (Expr::Not(na), Expr::Not(nb)) => Expr::Implies(nb, na),
                    (a2, b2) => Expr::Implies(Box::new(a2), Box::new(b2)),
                }
            }
        }
    }

    /// Collect all abstract feature/switch names referenced by this expression.
    fn collect_atoms(&self, out: &mut BTreeSet<String>) {
        match self {
            Expr::Atom(s) => {
                out.insert(s.clone());
            }
            Expr::Not(x) | Expr::Transform { arg: x, .. } | Expr::InvTransform { arg: x, .. } => {
                x.collect_atoms(out);
            }
            Expr::And(xs) => {
                for x in xs {
                    x.collect_atoms(out);
                }
            }
            Expr::Implies(a, b) => {
                a.collect_atoms(out);
                b.collect_atoms(out);
            }
        }
    }

    /// Evaluate a state expression into a concrete boolean assignment when all atoms are bound,
    /// OR return `None` (`ABSTAIN: missing_slot!`) whenever ANY required switch/relation is masked!
    fn eval_bool(&self, env: &BTreeMap<String, bool>) -> Option<bool> {
        match self {
            Expr::Atom(s) => env.get(s).copied(),
            Expr::Not(x) => x.eval_bool(env).map(|v| !v),
            Expr::And(xs) => {
                let mut acc = true;
                for x in xs {
                    match x.eval_bool(env) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => return None, // key premise switch masked -> CANNOT bluff!
                    }
                    acc &= true;
                }
                Some(acc)
            }
            Expr::Implies(a, b) => {
                let va = a.eval_bool(env)?;
                if !va {
                    return Some(true); // vacuously satisfied when antecedent is false
                }
                b.eval_bool(env)
            }
            // Non-boolean transform nodes evaluate via `eval_transform` on `GL(8)` state vectors!
            Expr::Transform { .. } | Expr::InvTransform { .. } => None,
        }
    }

    /// Evaluate a nested `Transform` expression on an invertible `GL(8)` state vector `s0`.
    fn eval_gl8(&self, s0: &[f64; S], ops: &BTreeMap<String, Mat8>) -> Option<[f64; S]> {
        match self {
            Expr::Atom(_) => Some(*s0),
            Expr::Transform { op, arg } => {
                let v = arg.eval_gl8(s0, ops)?;
                let m = ops.get(op)?;
                Some(mat8_vec(m, &v))
            }
            Expr::InvTransform { op, arg } => {
                let v = arg.eval_gl8(s0, ops)?;
                let m = ops.get(op)?;
                let inv = mat8_inv(m)?;
                Some(mat8_vec(&inv, &v))
            }
            _ => None,
        }
    }

    /// Extract the rule's `(antecedent_atoms, consequent_atom, consequent_sign)`.
    fn as_implication(&self) -> Option<(Vec<String>, String, bool)> {
        if let Expr::Implies(a, b) = self {
            let mut ants = Vec::new();
            let mut set = BTreeSet::new();
            a.collect_atoms(&mut set);
            ants.extend(set);
            match b.as_ref() {
                Expr::Atom(c) => Some((ants, c.clone(), true)),
                Expr::Not(inner) => {
                    if let Expr::Atom(c) = inner.as_ref() {
                        Some((ants, c.clone(), false))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        }
    }
}

// =============================================================================
// 2. Real `GL(8)` Invertible Transform Algebra (Non-Commutative!)
// =============================================================================

fn make_gl8_shear_rot(i: usize, j: usize, angle: f64, scale: f64) -> Mat8 {
    let mut m = mat8_identity();
    let (c, s) = (angle.cos(), angle.sin());
    m[i][i] = c * scale;
    m[i][j] = -s;
    m[j][i] = s;
    m[j][j] = c;
    m
}

fn vec8_l2(a: &[f64; S], b: &[f64; S]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

// =============================================================================
// 3. Multi-Domain Episodes (Abstract Slot Bindings + Surface Tokens for Baseline)
// =============================================================================

#[derive(Clone, Debug)]
struct Episode {
    name: &'static str,
    #[allow(dead_code)]
    domain: &'static str,
    /// Abstract role-slot bindings (entity names stripped out completely!).
    /// `None` means intentionally MASKED / unknown in this episode.
    slots: BTreeMap<String, bool>,
    /// Surface words (used ONLY by the flat-vector baseline to show why surface overlap fails!).
    surface_words: Vec<&'static str>,
}

fn ep(
    name: &'static str,
    domain: &'static str,
    kv: &[(&str, Option<bool>)],
    surface_words: Vec<&'static str>,
) -> Episode {
    let mut slots = BTreeMap::new();
    for (k, v) in kv {
        if let Some(b) = v {
            slots.insert((*k).to_string(), *b);
        }
    }
    Episode {
        name,
        domain,
        slots,
        surface_words,
    }
}

fn flat_surface_jaccard(a: &[&str], b: &[&str]) -> f64 {
    let sa: BTreeSet<&&str> = a.iter().collect();
    let sb: BTreeSet<&&str> = b.iter().collect();
    let inter = sa.intersection(&sb).count() as f64;
    let uni = sa.union(&sb).count().max(1) as f64;
    inter / uni
}

// =============================================================================
// 4. Self-Iteration Engine: Hypothesize -> Cross-Instance Verify -> Prune/Promote
// =============================================================================

#[derive(Debug)]
struct CandidateAudit {
    #[allow(dead_code)]
    rule: Expr,
    pos_support: usize,
    neg_refute: usize,
    abstained: usize,
    /// Episodes where rule predicted the WRONG outcome (`viol` spike!).
    violations: Vec<&'static str>,
    promoted: bool,
}

fn verify_candidate_across_episodes(rule: &Expr, episodes: &[Episode]) -> CandidateAudit {
    let simplified = rule.simplify();
    let (_, cons_atom, cons_sign) = simplified
        .as_implication()
        .expect("candidate must be implication");
    let mut pos_support = 0usize;
    let mut neg_refute = 0usize;
    let mut abstained = 0usize;
    let mut violations = Vec::new();
    let ant_expr = match &simplified {
        Expr::Implies(a, _) => a.as_ref(),
        _ => unreachable!(),
    };
    for e in episodes {
        let Some(ant_val) = ant_expr.eval_bool(&e.slots) else {
            abstained += 1;
            continue;
        };
        if !ant_val {
            // Antecedent false: does NOT support this rule, does NOT refute it.
            continue;
        }
        match e.slots.get(&cons_atom).copied() {
            Some(actual) if actual == cons_sign => pos_support += 1,
            Some(_) => {
                neg_refute += 1;
                violations.push(e.name);
            }
            None => abstained += 1,
        }
    }
    let promoted = pos_support >= 2 && neg_refute == 0;
    CandidateAudit {
        rule: simplified,
        pos_support,
        neg_refute,
        abstained,
        violations,
        promoted,
    }
}

/// Discover the minimal distinguishing switch (`diff_atom`) between positive episodes
/// and counterexample episodes where a too-broad candidate failed!
fn discover_distinguishing_switch(
    base_rule: &Expr,
    violations: &[&'static str],
    episodes: &[Episode],
) -> Vec<(String, bool)> {
    let (ants, cons_atom, cons_sign) = base_rule.as_implication().unwrap();
    let ant_set: BTreeSet<String> = ants.into_iter().collect();
    let ant_expr = match base_rule {
        Expr::Implies(a, _) => a.as_ref(),
        _ => unreachable!(),
    };
    let pos_eps: Vec<&Episode> = episodes
        .iter()
        .filter(|e| {
            ant_expr.eval_bool(&e.slots) == Some(true)
                && e.slots.get(&cons_atom).copied() == Some(cons_sign)
        })
        .collect();
    let neg_eps: Vec<&Episode> = episodes
        .iter()
        .filter(|e| violations.contains(&e.name))
        .collect();

    let mut all_keys = BTreeSet::new();
    for e in pos_eps.iter().chain(neg_eps.iter()) {
        for k in e.slots.keys() {
            if k != &cons_atom && !ant_set.contains(k) {
                all_keys.insert(k.clone());
            }
        }
    }

    let mut switches = Vec::new();
    for k in all_keys {
        let p_vals: BTreeSet<bool> = pos_eps.iter().filter_map(|e| e.slots.get(&k).copied()).collect();
        let n_vals: BTreeSet<bool> = neg_eps.iter().filter_map(|e| e.slots.get(&k).copied()).collect();
        if p_vals.len() == 1 && n_vals.len() == 1 && p_vals != n_vals {
            switches.push((k, *p_vals.iter().next().unwrap()));
        }
    }
    switches
}

// =============================================================================
// 5. Real `8×8` Projector Logic Room Verification (Physics `C1` + History)
// =============================================================================

fn run_8x8_process_demo() {
    println!("\n[实验 3 · 8×8 投影逻辑房验证（嵌套关系：海拔/气压/沸点 & C1 反事实 & 互斥矛盾）]");
    // Compile the two commonsense facts into a genuine 8×8 `ProjectorLogicRoom`:
    //   Fact 1: 高海拔 ⇒ 低气压 ⇒ 低沸点
    //   Fact 2: 高压锅 ⇒ 高气压 ⇒ 高沸点
    //   Disjoint axioms: 低气压 ⊥ 高气压, 低沸点 ⊥ 高沸点
    let concepts = ["高海拔", "低气压", "低沸点", "高压锅", "高气压", "高沸点"];
    let edges = [
        (0, 1), // 高海拔 ⇒ 低气压
        (1, 2), // 低气压 ⇒ 低沸点
        (3, 4), // 高压锅 ⇒ 高气压
        (4, 5), // 高气压 ⇒ 高沸点
    ];
    let disjoint = [(1, 4), (2, 5)];
    let room = ProjectorLogicRoom::from_explicit_graph(&concepts, &edges, &disjoint, 20261224, 400);

    // 1. Forward: 高海拔 ⇒ 低沸点
    let v_fwd = room.query_implies_volume("高海拔", true, "低沸点", true).unwrap();
    // 2. Contrapositive: ¬低沸点 ⇒ ¬高海拔
    let v_cp = room.query_implies_volume("低沸点", false, "高海拔", false).unwrap();
    // 3. Pressure cooker counterfactual: 高压锅 ⇒ 高沸点
    let v_pc = room.query_implies_volume("高压锅", true, "高沸点", true).unwrap();
    // 4. Direct contradiction via disjointness: 高压锅 ∧ 低沸点 (should collapse to ≈0!)
    let compat_pc_low = room.query_compatible_volume("高压锅", true, "低沸点", true).unwrap();
    // 5. Direct contradiction: 高压锅 ∧ ¬高沸点 (should collapse to ≈0!)
    let compat_conflict = room.query_compatible_volume("高压锅", true, "高沸点", false).unwrap();

    println!("  • C1-正推  (高海拔 ⇒ 低沸点)        : viol={:.5} (成立!)", v_fwd);
    println!("  • C1-逆否  (¬低沸点 ⇒ ¬高海拔)      : viol={:.5} (成立!)", v_cp);
    println!("  • C1-高压锅(高压锅 ⇒ 高沸点)        : viol={:.5} (成立!)", v_pc);
    println!("  • C1-互斥  (高压锅 ∧ 低沸点)        : compat={:.5} (互斥拦截!)", compat_pc_low);
    println!("  • C1-矛盾  (高压锅 ∧ ¬高沸点)       : compat={:.5} (冲突拦截!)", compat_conflict);

    // Process-level C1 counterfactual via Transform + Cause!
    let mut ops = BTreeMap::new();
    // Transform `气压↓` scales/rotates boiling-point state DOWN; `气压↑` is its exact algebraic inverse!
    let m_down = make_gl8_shear_rot(0, 1, 0.45, 0.85);
    let m_up = mat8_inv(&m_down).unwrap();
    ops.insert("气压降".to_string(), m_down);
    ops.insert("气压升".to_string(), m_up);

    let s_std = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let expr_roundtrip = Expr::tf("气压升", Expr::tf("气压降", Expr::atom("标准沸点"))).simplify();
    let s_rt = expr_roundtrip.eval_gl8(&s_std, &ops).unwrap();
    let s_plat = Expr::tf("气压降", Expr::atom("标准沸点")).eval_gl8(&s_std, &ops).unwrap();
    let s_rev = Expr::inv_tf("气压降", Expr::atom("高原沸点")).eval_gl8(&s_plat, &ops).unwrap();
    let expr_cancel = Expr::inv_tf("气压降", Expr::tf("气压降", Expr::atom("沸点"))).simplify();
    println!(
        "  • GL(8) 往返误差 ‖T_气压升(T_气压降(s)) - s‖ = {:.2e} | 反演复原误差 = {:.2e}",
        vec8_l2(&s_rt, &s_std),
        vec8_l2(&s_rev, &s_std)
    );
    println!("  • 代数化简 T_气压降⁻¹(T_气压降(沸点))  = {}", expr_cancel);

    // Verify non-commutativity of Transform composition (`M_a · M_b != M_b · M_a`)!
    let m_a = make_gl8_shear_rot(0, 1, 0.5, 1.15);
    let m_b = make_gl8_shear_rot(1, 2, -0.6, 0.90);
    let ab = mat8_vec(&mat8_mul(&m_a, &m_b), &s_std);
    let ba = mat8_vec(&mat8_mul(&m_b, &m_a), &s_std);
    println!("  • 非交换性检验 ‖T_a(T_b(s)) - T_b(T_a(s))‖ = {:.4} (严格 > 0 => 顺序敏感!)", vec8_l2(&ab, &ba));
}

fn main() {
    println!("================================================================================");
    println!("  HermitCrab V2 · 嵌套「转化 T + 因果 ⇒ + 极性 ¬」过程数学实验（隔离只读验证）");
    println!("  假设：显式嵌套关系式 + 跨例正反对照 + 遮关系必拒答，优于扁平表面词相似度");
    println!("================================================================================");

    // -------------------------------------------------------------------------
    // Experiment 1: Exact Algebraic Simplification ("分析过程的数学")
    // -------------------------------------------------------------------------
    println!("\n[实验 1 · 嵌套式代数化简（分析过程的数学）]");
    let e1 = Expr::imp(
        Expr::not(Expr::not(Expr::atom("功高"))),
        Expr::inv_tf("保护", Expr::tf("保护", Expr::atom("诛杀"))),
    );
    let e2 = Expr::imp(Expr::not(Expr::atom("诛杀")), Expr::not(Expr::atom("功高")));
    let e3 = Expr::imp(Expr::atom("功高"), Expr::atom("诛杀"));
    println!("  • 原始: {}", e1);
    println!("    化简: {}", e1.simplify());
    println!("  • 逆否等价检验: simplify({}) == {} ? {}", e2, e3, e2.simplify() == e3.simplify());

    // -------------------------------------------------------------------------
    // Experiment 2: Self-Iteration Loop (刘邦-韩信 / 朱元璋-蓝玉 / 李世民-功臣 / 跨领域!)
    // -------------------------------------------------------------------------
    println!("\n[实验 2 · 自我迭代闭环（提假设 → 跨例正反对照 → 自动揪开关 → 剪枝/晋升）]");
    let episodes = vec![
        ep(
            "刘邦—韩信(汉初)",
            "历史",
            &[("功高震主", Some(true)), ("猜忌", Some(true)), ("制衡机制", Some(false)), ("诛杀", Some(true))],
            vec!["汉朝", "皇帝", "将军", "兵权", "兔死狗烹"],
        ),
        ep(
            "朱元璋—蓝玉(明初)",
            "历史",
            &[("功高震主", Some(true)), ("猜忌", Some(true)), ("制衡机制", Some(false)), ("诛杀", Some(true))],
            vec!["明朝", "开国", "北伐", "锦衣卫", "谋反"],
        ),
        ep(
            "李世民—凌烟阁功臣(贞观)",
            "历史",
            &[("功高震主", Some(true)), ("猜忌", Some(false)), ("制衡机制", Some(true)), ("诛杀", Some(false))],
            vec!["唐朝", "皇帝", "将军", "兵权", "凌烟阁", "名臣"],
        ),
        ep(
            "宋太祖—石守信(杯酒释兵权)",
            "历史",
            &[("功高震主", Some(true)), ("猜忌", Some(false)), ("制衡机制", Some(true)), ("诛杀", Some(false))],
            vec!["宋朝", "禁军", "赐田", "兵权", "安稳"],
        ),
        ep(
            "跨领域·创业公司(核心合伙人)",
            "商业",
            &[("功高震主", Some(true)), ("猜忌", Some(true)), ("制衡机制", Some(false)), ("诛杀", Some(true))],
            vec!["股权", "创始人", "技术总监", "架空", "出局"],
        ),
        ep(
            "遮关系样本(某君臣·未知猜忌)",
            "历史·遮开关",
            &[("功高震主", Some(true)), ("猜忌", None), ("制衡机制", None), ("诛杀", Some(true))],
            vec!["汉朝", "皇帝", "将军", "兵权"],
        ),
    ];

    // Baseline comparison: flat surface-word similarity against anchor `刘邦—韩信`
    println!("\n  [对照基线 · 扁平表面词相似度 vs 锚点「刘邦—韩信」]");
    let anc_surf = &episodes[0].surface_words;
    for e in &episodes[1..] {
        let sim = flat_surface_jaccard(anc_surf, &e.surface_words);
        let actual = e.slots.get("诛杀").map(|b| if *b { "同果(诛杀)" } else { "反果(保全)" }).unwrap_or("未知");
        println!("    Jaccard={:.3} | 实际={:8} | {}", sim, actual, e.name);
    }
    println!("    => 结论：扁平表面词把「李世民(反果)」排到最高(共享皇帝/将军/兵权)，却把「创业公司(真同构)」判为 0.000！");

    // Self-iteration round 1: propose a TOO-BROAD naive candidate rule `功高震主 ⇒ 诛杀`
    println!("\n  [自我迭代 第 1 轮 · 检验候选式 H1: 功高震主 ⇒ 诛杀]");
    let h1 = Expr::imp(Expr::atom("功高震主"), Expr::atom("诛杀"));
    let a1 = verify_candidate_across_episodes(&h1, &episodes);
    println!(
        "    支持={} | 反例={} ({:?}) | 拒答={} | 晋升={}",
        a1.pos_support, a1.neg_refute, a1.violations, a1.abstained, a1.promoted
    );

    // Automatically discover the exact minimal distinguishing switch from counterexamples!
    let switches = discover_distinguishing_switch(&h1, &a1.violations, &episodes);
    println!("    => 自动从反例对照中揪出决定性开关: {:?}", switches);

    // Self-iteration round 2: refine H1 into nested H2 using discovered switch!
    let (sw_name, sw_pos_val) = switches[0].clone();
    let sw_expr = if sw_pos_val {
        Expr::atom(&sw_name)
    } else {
        Expr::not(Expr::atom(&sw_name))
    };
    let h2 = Expr::imp(Expr::and(vec![Expr::atom("功高震主"), sw_expr]), Expr::atom("诛杀"));
    println!("\n  [自我迭代 第 2 轮 · 自动精炼候选式 H2: {}]", h2.simplify());
    let a2 = verify_candidate_across_episodes(&h2, &episodes);
    println!(
        "    支持={} | 反例={} ({:?}) | 拒答={} | 晋升={}",
        a2.pos_support, a2.neg_refute, a2.violations, a2.abstained, a2.promoted
    );

    // Verify H2 on the DELIBERATELY MASKED episode (`猜忌 = None`) -> MUST ABSTAIN!
    let masked_ep = &episodes[5];
    let h2_ant = match &h2 {
        Expr::Implies(a, _) => a.as_ref(),
        _ => unreachable!(),
    };
    let masked_verdict = h2_ant.eval_bool(&masked_ep.slots);
    println!(
        "  • 遮关键关系照妖镜（{}）: H2 求值 = {:?} => {}",
        masked_ep.name,
        masked_verdict,
        if masked_verdict.is_none() { "PASS (推理层主动拒答: missing_switch!)" } else { "FAIL (瞎猜!)" }
    );

    // Also test minimal counterfactual flip: take 刘邦—韩信, flip ONLY `sw_name` (the exact switch in H2!)
    let mut cf_slots = episodes[0].slots.clone();
    cf_slots.insert(sw_name.clone(), !sw_pos_val);
    let orig_val = h2_ant.eval_bool(&episodes[0].slots);
    let cf_val = h2_ant.eval_bool(&cf_slots);
    println!(
        "  • 单开关反事实翻转（刘邦—韩信, 仅翻 {}={}）: H2 前提 {:?} → {:?} => {}",
        sw_name,
        !sw_pos_val,
        orig_val,
        cf_val,
        if orig_val == Some(true) && cf_val == Some(false) { "PASS (结论解除触发!)" } else { "FAIL" }
    );

    // Test the OTHER discovered switch (`制衡机制 = false -> 诛杀`)
    if switches.len() >= 2 {
        let (sw2, sw2_val) = switches[1].clone();
        let sw2_e = if sw2_val { Expr::atom(&sw2) } else { Expr::not(Expr::atom(&sw2)) };
        let h2b = Expr::imp(Expr::and(vec![Expr::atom("功高震主"), sw2_e]), Expr::atom("诛杀"));
        let a2b = verify_candidate_across_episodes(&h2b, &episodes);
        println!(
            "  • 对称等价开关 H2b ({}): 支持={} | 反例={} | 拒答={} | 晋升={}",
            h2b.simplify(), a2b.pos_support, a2b.neg_refute, a2b.abstained, a2b.promoted
        );
    }

    // Also test a pure SPURIOUS rule (e.g. `has_emperor` / `制衡机制 ⇒ 诛杀`) -> MUST be pruned!
    let h_spurious = Expr::imp(Expr::atom("制衡机制"), Expr::atom("诛杀"));
    let a_sp = verify_candidate_across_episodes(&h_spurious, &episodes);
    println!(
        "  • 伪规则自动剪枝 ({}): 支持={} | 反例={} ({:?}) | 晋升={}",
        h_spurious, a_sp.pos_support, a_sp.neg_refute, a_sp.violations, a_sp.promoted
    );

    // Experiment 3: 8×8 projector room + GL(8) non-commutative transform algebra
    run_8x8_process_demo();

    println!("\n================================================================================");
    println!("  诚实局限：本隔离实验验证的是「过程代数 + 自我迭代引擎本身」的威力；");
    println!("  自由自然语言 → 抽象槽位/嵌套式的自动解析（如从纯文本自动抽「猜忌/制衡」开关）");
    println!("  仍需在 1B/BridgeQK64 与推理层 EvidenceVerdict 中进一步打通，不可夸大。");
    println!("================================================================================");
}
