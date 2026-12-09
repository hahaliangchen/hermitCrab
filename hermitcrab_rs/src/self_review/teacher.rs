use super::homework::{Replacement, Triple};

pub enum Feedback {
    Approve,
    RejectVConflict {
        reason: &'static str,
        negative_context: (String, String),
        valid_peers: Vec<String>,
    },
    DemonstrateIndependentCausal(Vec<Vec<Triple>>),
    Defer,
}

pub trait Teacher {
    fn replacement(&self, work: &Replacement) -> Feedback;
    fn directions(&self) -> Feedback;
    fn attested(&self, independent_clauses: usize) -> Feedback;
    fn closed_analogy(&self, verified: bool) -> Feedback;
}

pub struct AutomatedTeacher;

// Explicit supervision for one constrained activity, not a word bridge or a decision rule
// in the student's judge. The exercise is about inventory changes, not growing produce.
const INVENTORY: (&str, &str) = ("食堂", "苹果");
const VALID: &[&str] = &["买了", "运来", "购入"];
const INVALID: &[&str] = &["浇了"];

const DEMOS: &[&[(&str, &str, &str)]] = &[
    &[
        ("火炉", "烘干", "毛巾"),
        ("火炉", "烘干", "手套"),
        ("热风", "烘干", "手套"),
    ],
    &[
        ("热风", "烘干", "纸张"),
        ("火炉", "烘干", "纸张"),
        ("暖气", "烘干", "毛巾"),
    ],
    &[
        ("阵风", "吹散", "薄雾"),
        ("阵风", "吹散", "烟尘"),
        ("气流", "吹散", "烟尘"),
    ],
    &[
        ("水花", "打湿", "鞋袜"),
        ("水花", "打湿", "围裙"),
        ("水滴", "打湿", "围裙"),
    ],
    &[
        ("台灯", "照亮", "书页"),
        ("台灯", "照亮", "桌面"),
        ("烛光", "照亮", "桌面"),
    ],
];

impl Teacher for AutomatedTeacher {
    fn replacement(&self, work: &Replacement) -> Feedback {
        if !work.frame.left.contains(INVENTORY.0)
            || !work.frame.right.contains(INVENTORY.1)
            || !VALID.contains(&work.original.as_str())
        {
            return Feedback::Defer;
        }
        if VALID.contains(&work.candidate.as_str()) {
            return Feedback::Approve;
        }
        if !INVALID.contains(&work.candidate.as_str()) {
            return Feedback::Defer;
        }
        Feedback::RejectVConflict {
            reason: "在食堂盘点进货数量的题目里，应描述进货而不是种植照料。",
            negative_context: (INVENTORY.0.into(), INVENTORY.1.into()),
            valid_peers: VALID.iter().map(|&w| w.into()).collect(),
        }
    }

    fn directions(&self) -> Feedback {
        Feedback::DemonstrateIndependentCausal(
            DEMOS
                .iter()
                .map(|set| {
                    set.iter()
                        .map(|&(a, v, b)| (a.into(), v.into(), b.into()))
                        .collect()
                })
                .collect(),
        )
    }

    fn attested(&self, independent_clauses: usize) -> Feedback {
        if independent_clauses >= 2 {
            Feedback::Approve
        } else {
            Feedback::Defer
        }
    }

    fn closed_analogy(&self, verified: bool) -> Feedback {
        if verified {
            Feedback::Approve
        } else {
            Feedback::Defer
        }
    }
}
