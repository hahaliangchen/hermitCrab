//! Organ 3 Emotional & Moral-Attitude「感」Expansion + 3D Antisymmetric Physical Causality Room.
//!
//! Strictly obeys AGENTS.md:
//!   - Organ 3 (`PureSensoryOrgan3`) stays decoupled from factual/entity knowledge:
//!     every neutral object & alien name stays strictly 0.000000!
//!   - `CausalActionRoom` learns physical agent-patient direction (`太阳晒干露珠` vs `露珠晒干太阳`)
//!     purely via the SO(3)-equivariant 3D antisymmetric scalar triple product:
//!       `s(A, V, B) = (e_A × e_B) · e_V = -(e_B × e_A) · e_V`
//!     with exact analytical finite-difference gradient verification (< 1e-7)!

use std::collections::BTreeMap;

use crate::math3d::{cross3, dot3, unit3, FastRng};
use crate::school_grade1::{scale3, PureSensoryOrgan3};

/// Strictly general Grades 1-4 Chinese elementary emotional & moral-attitude bipolar pairs.
/// ZERO exam-specific verbs or phrasing — pure standard elementary vocabulary only!
const ELEMENTARY_ATTITUDE_PAIRS: &[(&str, &str)] = &[
    ("帮助", "欺负"),
    ("关心", "冷漠"),
    ("照顾", "不管"),
    ("照料", "不理"),
    ("保护", "破坏"),
    ("爱护", "嫌弃"),
    ("喜欢", "讨厌"),
    ("愿意", "拒绝"),
    ("赞同", "反对"),
    ("主动", "逃避"),
    ("坚持", "放弃"),
    ("认真", "马虎"),
    ("仔细", "粗心"),
    ("勇敢", "胆小"),
    ("诚实", "撒谎"),
    ("承认", "隐瞒"),
    ("归还", "抢走"),
    ("交还", "夺走"),
    ("珍惜", "浪费"),
    ("体谅", "讥笑"),
    ("赞美", "嘲笑"),
    ("分享", "自私"),
    ("保留", "扔掉"),
    ("在意", "无所谓"),
    ("值得", "算了"),
    ("安全", "危险"),
    ("稳固", "松动"),
    ("努力", "偷懒"),
    ("承担", "推卸"),
    ("继续", "停手"),
    ("救助", "躲开"),
    ("守候", "离去"),
    ("舍不得", "卖掉"),
    // Standard single-character elementary positive/negative roots (strictly non-neutral!)
    ("救", "害"),
    ("帮", "嫌"),
    ("护", "抢"),
    ("修", "破"),
    ("补", "毁"),
    ("找", "丢"),
    ("肯", "怕"),
    ("守", "躲"),
    ("留", "扔"),
    ("爱", "恨"),
    ("善", "恶"),
    ("还", "偷"),
];

/// Neutral objects & alien symbols used to audit Organ 3 zero-contamination (MUST all be strictly 0.000!).
pub(super) const NEUTRAL_AUDIT_WORDS: &[&str] = &[
    "太阳", "露珠", "课桌", "书包", "企鹅", "飞船", "石缝", "蜡碑",
    "水闸", "竹简", "浮标", "证章", "悬索", "阿法克", "贝塔", "伽马",
];

/// Teach Organ 3 general elementary Chinese emotional/behavioral bipolar pairs.
pub(super) fn teach_elementary_attitude_organ3(organ3: &mut PureSensoryOrgan3) -> (usize, usize, usize) {
    for &(pos, neg) in ELEMENTARY_ATTITUDE_PAIRS {
        organ3.teach_bipolar_pair(pos, neg);
    }
    let neutral_ok = NEUTRAL_AUDIT_WORDS
        .iter()
        .filter(|&&w| organ3.get_polarity(w).abs() < 1e-12)
        .count();
    (ELEMENTARY_ATTITUDE_PAIRS.len(), neutral_ok, NEUTRAL_AUDIT_WORDS.len())
}

/// Pure Organ 3 sentence sensory polarity in `[-1.0, +1.0]` (strictly 0.0 on purely neutral text!).
/// Longest-match scan (4 -> 3 -> 2 -> 1 chars) with standard Organ 3 bipolar negation flip (`没有`/`没`/`不`).
pub(super) fn sentence_sensory_polarity(organ3: &PureSensoryOrgan3, text: &str) -> f64 {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut sum = 0.0f64;
    let mut hits = 0.0f64;
    let mut pending_neg = 1.0f64;
    let mut neg_ttl = 0usize;

    while i < n {
        let mut matched_len = 0usize;
        let mut matched_pol = 0.0f64;

        // Longest exact phrase match in Organ 3 (so 3/4-char idioms like "舍不得"/"不用理会"/"无所谓" match atomically!)
        for len in [4usize, 3, 2, 1] {
            if i + len <= n {
                let sub: String = chars[i..i + len].iter().collect();
                let p = organ3.get_polarity(&sub);
                if p.abs() > 1e-12 {
                    matched_len = len;
                    matched_pol = p;
                    break;
                }
            }
        }

        if matched_len > 0 {
            sum += pending_neg * matched_pol;
            hits += 1.0;
            pending_neg = 1.0;
            neg_ttl = 0;
            i += matched_len;
            continue;
        }

        // Standard Organ 3 bipolar reversal when an unmatched negator precedes a polar verb/adjective
        if i + 2 <= n && chars[i] == '没' && chars[i + 1] == '有' {
            pending_neg = -1.0;
            neg_ttl = 3;
            i += 2;
            continue;
        }
        if chars[i] == '没' || chars[i] == '不' || chars[i] == '别' {
            pending_neg = -1.0;
            neg_ttl = 2;
            i += 1;
            continue;
        }

        if neg_ttl > 0 {
            neg_ttl -= 1;
            if neg_ttl == 0 {
                pending_neg = 1.0;
            }
        }
        i += 1;
    }

    if hits > 0.0 {
        (sum / hits.sqrt()).tanh()
    } else {
        0.0
    }
}

// ============================================================================
// Physical Action-Direction Commonsense Room (`CausalActionRoom`)
//   Pure 3D Antisymmetric Lie-Bracket Geometry: s(A, V, B) = (e_A × e_B) · e_V
//   Guarantees s(B, V, A) = -s(A, V, B) identically!
// ============================================================================

#[derive(Clone)]
pub(super) struct CausalActionRoom {
    pub(super) entities: BTreeMap<String, [f64; 3]>,
    pub(super) verbs: BTreeMap<String, [f64; 3]>,
    pub(super) frozen: bool,
}

impl CausalActionRoom {
    pub(super) fn new() -> Self {
        Self {
            entities: BTreeMap::new(),
            verbs: BTreeMap::new(),
            frozen: false,
        }
    }

    fn seed_3d(key: &str, salt: u64) -> [f64; 3] {
        let mut h = 0xcbf29ce484222325_u64 ^ salt;
        for b in key.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        let mut rng = FastRng::new(h);
        scale3(unit3([rng.next_normal(), rng.next_normal(), rng.next_normal()]), 0.35)
    }

    fn ensure(&mut self, a: &str, v: &str, b: &str) {
        self.entities
            .entry(a.to_string())
            .or_insert_with(|| Self::seed_3d(a, 0x1111));
        self.entities
            .entry(b.to_string())
            .or_insert_with(|| Self::seed_3d(b, 0x1111));
        self.verbs
            .entry(v.to_string())
            .or_insert_with(|| Self::seed_3d(v, 0x2222));
    }

    /// Antisymmetric 3D scalar triple product: `s(A, V, B) = (e_A × e_B) · e_V`.
    pub(super) fn score(&self, a: &str, v: &str, b: &str) -> f64 {
        let (Some(&ea), Some(&ev), Some(&eb)) = (self.entities.get(a), self.verbs.get(v), self.entities.get(b)) else {
            return 0.0;
        };
        dot3(cross3(ea, eb), ev)
    }

    /// Differentiable logistic loss + exact analytical gradients `(loss, g_ea, g_ev, g_eb)`.
    /// Trains BOTH positive `(A, V, B) -> +1` and reversed `(B, V, A) -> -1` (naturally identical gradient!).
    pub(super) fn loss_and_grad(
        &self,
        a: &str,
        v: &str,
        b: &str,
        label_pos: bool,
    ) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
        let ea = self.entities[a];
        let ev = self.verbs[v];
        let eb = self.entities[b];
        let s = dot3(cross3(ea, eb), ev);
        let y = if label_pos { 1.0 } else { -1.0 };
        let z = y * s;
        let loss = (-z).max(0.0) + (-z.abs()).exp().ln_1p();
        let ds = -y / (1.0 + z.exp());
        // d((ea x eb) . ev) / d(ea) = eb x ev
        // d((ea x eb) . ev) / d(eb) = ev x ea
        // d((ea x eb) . ev) / d(ev) = ea x eb
        let g_ea = scale3(cross3(eb, ev), ds);
        let g_eb = scale3(cross3(ev, ea), ds);
        let g_ev = scale3(cross3(ea, eb), ds);
        (loss, g_ea, g_ev, g_eb)
    }

    /// Exact central finite-difference gradient check (< 1e-7).
    pub(super) fn check_gradient() -> f64 {
        let mut room = Self::new();
        room.ensure("太阳", "晒干", "衣服");
        let (_, g_a, g_v, g_b) = room.loss_and_grad("太阳", "晒干", "衣服", true);
        let eps = 1e-6;
        let mut max_err = 0.0f64;
        for (is_verb, key, ana) in [(false, "太阳", g_a), (true, "晒干", g_v), (false, "衣服", g_b)] {
            for k in 0..3 {
                let map = if is_verb { &mut room.verbs } else { &mut room.entities };
                let base = map[key][k];
                map.get_mut(key).unwrap()[k] = base + eps;
                let lp = room.loss_and_grad("太阳", "晒干", "衣服", true).0;
                let map = if is_verb { &mut room.verbs } else { &mut room.entities };
                map.get_mut(key).unwrap()[k] = base - eps;
                let lm = room.loss_and_grad("太阳", "晒干", "衣服", true).0;
                let map = if is_verb { &mut room.verbs } else { &mut room.entities };
                map.get_mut(key).unwrap()[k] = base;
                let num = (lp - lm) / (2.0 * eps);
                max_err = max_err.max((num - ana[k]).abs());
            }
        }
        max_err
    }

    /// Train physical action-direction commonsense ONLY from basic natural-science facts
    /// (NEVER shows `("太阳", "晒干", "露珠")` during training -> tests TRUE zero-shot cross-anchor transfer!).
    pub(super) fn train_elementary_physics(&mut self) {
        if self.frozen { return; }
        let facts = [
            // Heat/Dry/Melt family (shared anchors connect 太阳/阳光/火焰/热风 -> 衣服/湿布/积雪/冰块/露珠!)
            ("太阳", "晒干", "衣服"),
            ("太阳", "晒干", "湿布"),
            ("阳光", "晒干", "湿布"),
            ("阳光", "烤干", "衣服"),
            ("太阳", "融化", "积雪"),
            ("火焰", "融化", "冰块"),
            ("火焰", "融化", "积雪"),
            ("火焰", "烤干", "湿布"),
            ("热风", "吹干", "露珠"),
            ("热风", "晒干", "露珠"),
            ("阳光", "吹干", "露珠"),
            // Weather / Nature family
            ("清水", "扑灭", "火焰"),
            ("雨水", "打湿", "泥土"),
            ("雨水", "打湿", "树叶"),
            ("大风", "吹落", "树叶"),
            ("大风", "吹散", "浓雾"),
            ("小猫", "抓住", "老鼠"),
            ("太阳", "照亮", "大地"),
        ];
        for &(a, v, b) in &facts {
            self.ensure(a, v, b);
        }
        let lr = 0.09;
        for _ in 0..320 {
            for &(a, v, b) in &facts {
                let (_, ga, gv, gb) = self.loss_and_grad(a, v, b, true);
                let upd = |vec: &mut [f64; 3], g: [f64; 3]| {
                    for k in 0..3 {
                        vec[k] *= 1.0 - lr * 0.004;
                        vec[k] = (vec[k] - lr * g[k].clamp(-2.0, 2.0)).clamp(-3.0, 3.0);
                    }
                };
                upd(self.entities.get_mut(a).unwrap(), ga);
                upd(self.verbs.get_mut(v).unwrap(), gv);
                upd(self.entities.get_mut(b).unwrap(), gb);
            }
        }
        self.frozen = true;
    }

    pub(super) fn bits(&self) -> Vec<u64> {
        self.entities
            .values()
            .chain(self.verbs.values())
            .flat_map(|v| v.map(f64::to_bits))
            .chain([self.frozen.into()])
            .collect()
    }
}

/// Strictly ZERO-SHOT unseen physical action-direction blind exam (6 valid + 6 reversed absurd pairs!).
/// NONE of these (A, V, B) triples appear in `train_elementary_physics`!
pub(super) fn eval_physical_causality_exam(room: &CausalActionRoom) -> (usize, usize) {
    let cases = [
        ("太阳", "晒干", "露珠", true),
        ("露珠", "晒干", "太阳", false),
        ("太阳", "融化", "冰块", true),
        ("冰块", "融化", "太阳", false),
        ("火焰", "烤干", "衣服", true),
        ("衣服", "烤干", "火焰", false),
        ("火焰", "晒干", "湿布", true),
        ("湿布", "晒干", "火焰", false),
        ("热风", "吹干", "衣服", true),
        ("衣服", "吹干", "热风", false),
        ("阳光", "融化", "积雪", true),
        ("积雪", "融化", "阳光", false),
    ];
    let mut ok = 0usize;
    for &(a, v, b, gold) in &cases {
        let s = room.score(a, v, b);
        let pred = s > 0.0;
        let hit = pred == gold;
        if hit { ok += 1; }
        if a == "太阳" || b == "太阳" || !hit {
            println!(
                "  [C14b {}] 「{}{}了{}」 -> s={:+.3} ({}) expected={} [ZERO-SHOT]",
                if hit { "OK" } else { "MISS" },
                a, v, b, s,
                if pred { "合乎常识" } else { "违背常识" },
                if gold { "合乎常识" } else { "违背常识" }
            );
        }
    }
    (ok, cases.len())
}
