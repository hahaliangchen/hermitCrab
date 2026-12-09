//! Exercise fixture only: never consulted during causal training or corpus extraction.
use super::sensory_commonsense::CausalActionRoom;

const POSITIVE: &[(&str, &str, &str)] = &[
    ("太阳", "晒干", "露珠"),
    ("太阳", "融化", "冰块"),
    ("火焰", "烤干", "衣服"),
    ("火焰", "晒干", "湿布"),
    ("热风", "吹干", "衣服"),
    ("阳光", "融化", "积雪"),
    ("热风", "吹干", "湿布"),
    ("阳光", "照亮", "大地"),
    ("大风", "吹落", "花瓣"),
    ("雨水", "打湿", "衣服"),
];

pub(super) fn evaluate(room: &CausalActionRoom) -> Result<(usize, usize), String> {
    // Reject overlap before scoring a single question; do not edit or filter training.
    for &(a, v, b) in POSITIVE {
        for (left, right) in [(a, b), (b, a)] {
            if room.saw(left, v, right) {
                return Err(format!("causal blind overlap: ({left}, {v}, {right})"));
            }
        }
    }
    let mut correct = 0;
    let mut abstentions = 0;
    let mut legacy = 0;
    for (i, &(a, v, b)) in POSITIVE.iter().enumerate() {
        for (left, right, positive) in [(a, b, true), (b, a, false)] {
            let s = room.score(left, v, right);
            let pred = if s > 0.0 {
                Some(true)
            } else if s < 0.0 {
                Some(false)
            } else {
                None
            };
            let hit = pred == Some(positive);
            abstentions += usize::from(pred.is_none());
            legacy += usize::from(i < 6 && hit);
            correct += usize::from(hit);
            println!(
                "  [C14b {}] {left}{v}{right}: s={s:+.3}, expected={positive}",
                if hit {
                    "OK"
                } else if pred.is_none() {
                    "ABSTAIN"
                } else {
                    "MISS"
                }
            );
        }
    }
    println!(
        "[C14b] legacy={legacy}/12; overlap=0; abstentions={abstentions}; total={correct}/{}",
        2 * POSITIVE.len()
    );
    Ok((correct, 2 * POSITIVE.len()))
}
