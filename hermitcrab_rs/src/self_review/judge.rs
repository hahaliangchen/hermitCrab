use super::{
    homework::{reverse, voice, CrossTask, HomeworkGenerator, Replacement, Triple},
    oriented_causal::OrientedRooms,
    role_projection::Roles,
    split::VConflictSplitRoom,
};
use crate::domain_mining::{
    controller::Outcome,
    cross_domain::{self, Classification},
};
use crate::school_grade4::{
    room_rotation::{orthogonality, Mat3},
    Grade4Frozen,
};

pub enum Verdict {
    True,
    False(ErrorReason),
    Unknown(UnknownReason),
}
pub enum UnknownReason {
    NoIndependentAnchors,
    NoVerifiedClosure,
    NoScopedEvidence,
}
pub enum ErrorReason {
    CausalReversal {
        score: f64,
        reversed_score: f64,
        patient_delta: Option<f64>,
        bridge_err: Option<f64>,
    },
    CrossDomainAttributeLeak {
        delta_inter: f64,
        anchors: Vec<String>,
        attr_gate: f64,
    },
    SameTemplateVConflict {
        shared_frame: String,
        conflict_room_id: usize,
        score_gap: f64,
    },
}

pub struct Judgment {
    pub verdict: Verdict,
    pub explanation: String,
    pub bits: Vec<u64>,
    pub rotation: Option<Mat3>,
    pub score: f64,
    pub projected: bool,
}

impl Judgment {
    fn new(verdict: Verdict, explanation: String, values: &[f64]) -> Self {
        let tag = match &verdict {
            Verdict::True => 1,
            Verdict::False(ErrorReason::CausalReversal { .. }) => 2,
            Verdict::False(ErrorReason::CrossDomainAttributeLeak { .. }) => 3,
            Verdict::False(ErrorReason::SameTemplateVConflict { .. }) => 4,
            Verdict::Unknown(UnknownReason::NoIndependentAnchors) => 5,
            Verdict::Unknown(UnknownReason::NoVerifiedClosure) => 6,
            Verdict::Unknown(UnknownReason::NoScopedEvidence) => 7,
        };
        Self {
            verdict,
            explanation,
            bits: std::iter::once(tag)
                .chain(values.iter().map(|v| v.to_bits()))
                .collect(),
            rotation: None,
            score: 0.0,
            projected: false,
        }
    }
    pub fn unknown(&self) -> bool {
        matches!(self.verdict, Verdict::Unknown(_))
    }
    pub fn print(&self, text: &str) {
        match &self.verdict {
            Verdict::True => println!("[SR Epistemic Judge] ✔ 对 「{text}」 {}", self.explanation),
            Verdict::False(reason) => {
                let evidence = match reason {
                    ErrorReason::CausalReversal {score,reversed_score,patient_delta,bridge_err} =>
                        format!("施受方向颠倒 s={score:+.6} reverse={reversed_score:+.6} 受事Δ={patient_delta:?} SO(3)={bridge_err:?}"),
                    ErrorReason::CrossDomainAttributeLeak {delta_inter,anchors,attr_gate} =>
                        format!("跨域属性串味 Δ={delta_inter:.6} P={anchors:?} gate={attr_gate:+.1}"),
                    ErrorReason::SameTemplateVConflict {shared_frame,conflict_room_id,score_gap} =>
                        format!("同模板 V 型冲突 {shared_frame} 子房#{conflict_room_id} gap={score_gap:.6}"),
                };
                println!(
                    "[SR Epistemic Judge] ✘ 错 「{text}」 {evidence}；{}",
                    self.explanation
                );
            }
            Verdict::Unknown(reason) => {
                let why = match reason {
                    UnknownReason::NoIndependentAnchors => "没有足够的独立施受证据",
                    UnknownReason::NoVerifiedClosure => "没有通过几何闭环的桥",
                    UnknownReason::NoScopedEvidence => "还没有覆盖当前原句框架的批改证据",
                };
                println!(
                    "[SR Epistemic Judge] ? 未知 「{text}」 {why}；{}",
                    self.explanation
                );
            }
        }
    }
}

pub struct EpistemicJudge<'a> {
    pub frozen: &'a Grade4Frozen,
    pub physics: &'a OrientedRooms,
    pub sensory: Option<&'a super::physical_sensory::PhysicalSensoryOrgan>,
    pub domains: &'a HomeworkGenerator<'a>,
    pub roles: &'a Roles<'a>,
}
impl EpistemicJudge<'_> {
    pub fn causal(&self, t: &Triple) -> Judgment {
        let (a, v, b) = t;
        let direct = self.physics.evidence(a, v, b);
        if direct.is_err() {
            return Judgment::new(
                Verdict::Unknown(UnknownReason::NoIndependentAnchors),
                "多个右手系房给出互逆方向；拒答，不启动 Tier 2。".into(),
                &[0.0, 0.0],
            );
        }
        let direct = direct.ok().flatten();
        let (mut s, mut rev, bridge, mut trace) =
            direct.map_or((0.0, 0.0, None, String::new()), |e| {
                (
                    e.score,
                    -e.score,
                    e.bridge_error,
                    format!(
                        "Tier 1 右手系{}：{}",
                        if e.bridge_error.is_some() {
                            "SO(3)桥"
                        } else {
                            "直接"
                        },
                        e.trace
                    ),
                )
            });
        let rev_bridge = bridge;
        let mut projected = false;
        if s == 0.0 {
            if let Some(proof) = self.sensory.and_then(|organ| organ.evidence(a, v, b)) {
                s = proof.score;
                rev = -s;
                trace = format!(
                    "物理势差：{}；φ({a})={:+.6}, φ({b})={:+.6}；s={s:+.6}",
                    proof.axis, proof.left, proof.right
                );
            }
        }
        if s == 0.0 && rev == 0.0 {
            match self.roles.infer(
                self.domains.graph,
                self.domains.controller,
                self.physics.role_frames(),
                a,
                v,
                b,
            ) {
                Ok(proof) => {
                    projected = true;
                    s = proof.score;
                    rev = -s;
                    trace = format!("Tier 2 积木角色投影：{}", proof.trace);
                }
                Err(rejected) => {
                    trace = format!("Tier 1 与物理势差拒答；Tier 2 未通过：{rejected}")
                }
            }
        }
        let (verdict, note, patient) = if s >= 0.1 && rev <= -0.1 {
            (Verdict::True,format!("施事「{a}」对受事「{b}」执行「{v}」；s={s:+.6}、反向={rev:+.6}；SO(3)={bridge:?}"),None)
        } else if s <= -0.1 && rev >= 0.1 {
            let state = self.frozen.review_patient(b, v, a);
            (Verdict::False(ErrorReason::CausalReversal {score:s,reversed_score:rev,patient_delta:state.map(|x|x.0),bridge_err:rev_bridge}),
                format!("「{b}」才是动作「{v}」的施事，「{a}」是受事；改为「{}」；施事状态逐位不变={:?}",voice(&reverse(t)),state.map(|x|x.1)),state)
        } else {
            (
                Verdict::Unknown(UnknownReason::NoIndependentAnchors),
                format!("s={s:+.6}、反向={rev:+.6}，请老师另举例。"),
                None,
            )
        };
        let mut answer = Judgment::new(verdict, format!("{trace}；{note}"), &[s, rev]);
        answer.score = s;
        answer.projected = projected;
        answer
            .bits
            .extend(answer.explanation.bytes().map(u64::from));
        for item in [
            bridge,
            rev_bridge,
            patient.map(|x| x.0),
            patient.map(|x| f64::from(x.1 as u8)),
        ] {
            answer.bits.push(item.is_some() as u64);
            answer.bits.extend(item.map(f64::to_bits));
        }
        answer
    }

    pub fn cross(domains: &HomeworkGenerator<'_>, t: &CrossTask) -> Judgment {
        let probe = domains.controller.probe(domains.graph, t.from, t.to);
        if !matches!(probe.outcome, Outcome::Closed) {
            return Judgment::new(
                Verdict::Unknown(UnknownReason::NoVerifiedClosure),
                String::new(),
                &[probe.attention],
            );
        }
        let (Some(d), Some(r)) = (probe.distance, probe.rotation) else {
            return Judgment::new(
                Verdict::Unknown(UnknownReason::NoVerifiedClosure),
                String::new(),
                &[],
            );
        };
        let class = cross_domain::classify(&d);
        let numerical = [
            probe.attention,
            probe.return_error,
            orthogonality(&r),
            d.delta,
        ];
        if class != Classification::CrossDomainBridge {
            return Judgment::new(
                Verdict::Unknown(UnknownReason::NoVerifiedClosure),
                "未建立独立的跨界证据。".into(),
                &numerical,
            );
        }
        let anchors: Vec<_> = probe
            .anchors
            .iter()
            .map(|&id| domains.graph.name(id).to_owned())
            .collect();
        if let Some(attr) = t.attr {
            let source_evidence = domains.graph.affinity(t.from, attr);
            let gate = cross_domain::share_attribute(&class, source_evidence);
            if source_evidence > 0.0 && gate.to_bits() == 0 {
                let word = domains.graph.name(attr);
                let target = domains.graph.name(t.to);
                let mut answer = Judgment::new(Verdict::False(ErrorReason::CrossDomainAttributeLeak {delta_inter:d.delta,anchors,attr_gate:gate}),
                    format!("扣除桥词后仅可类比组织关系，不能据此把「{word}」迁移到「{target}」。改为「{}」",domains.cross_sentence(&CrossTask {attr:None,..t.clone()})),&numerical);
                answer.bits.push(gate.to_bits());
                return answer;
            }
        } else {
            let mut answer = Judgment::new(
                Verdict::True,
                format!(
                    "双向闭环；锚点={anchors:?}，去桥 Δ={:.6}，仅迁移结构。",
                    d.delta
                ),
                &numerical,
            );
            answer.rotation = Some(r);
            answer.bits.extend(r.iter().flatten().map(|x| x.to_bits()));
            return answer;
        }
        Judgment::new(
            Verdict::Unknown(UnknownReason::NoScopedEvidence),
            "未验证源域具体属性。".into(),
            &numerical,
        )
    }

    pub fn replacement(
        domains: &HomeworkGenerator<'_>,
        rooms: &[VConflictSplitRoom],
        t: &Replacement,
    ) -> Judgment {
        for (id, room) in rooms
            .iter()
            .enumerate()
            .filter(|(_, room)| room.frame == t.frame)
        {
            if let (Some(score), Some(original)) = (
                room.score(domains, &t.frame, &t.candidate),
                room.score(domains, &t.frame, &t.original),
            ) {
                if score <= -VConflictSplitRoom::margin()
                    && original >= VConflictSplitRoom::margin()
                {
                    let alternative = room
                        .peers
                        .iter()
                        .find(|p| **p != t.original)
                        .map_or(t.original.as_str(), String::as_str);
                    return Judgment::new(
                        Verdict::False(ErrorReason::SameTemplateVConflict {
                            shared_frame: t.frame.display(),
                            conflict_room_id: id,
                            score_gap: original - score,
                        }),
                        format!(
                            "在「{}／{}」条件下局部子房互斥；兼容词={:?}。改为「{}」",
                            room.context.0,
                            room.context.1,
                            room.peers,
                            t.frame.fill(alternative)
                        ),
                        &[score, original],
                    );
                }
                if [score, original]
                    .into_iter()
                    .all(|s| s >= VConflictSplitRoom::margin())
                {
                    return Judgment::new(
                        Verdict::True,
                        format!("受同一批改情境约束；局部兼容方向得分 {score:+.6}。"),
                        &[score, original],
                    );
                }
            }
        }
        Judgment::new(
            Verdict::Unknown(UnknownReason::NoScopedEvidence),
            format!(
                "原句「{}」，宏观房 #{} 同房并不证明替换合法。",
                t.frame.fill(&t.original),
                t.domain
            ),
            &[],
        )
    }
}
