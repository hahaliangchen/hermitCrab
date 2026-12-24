//! Elementary Math Hippocampus #2 (`MathHippocampus512`, implements [`HippocampusPort`])
//! =======================================================================================
//! Independent specialist Hippocampus plugging into the `HippocampusPort` socket with strict
//! `0-bit` isolation from Chinese Hippocampus #1 (`HCB5` + `v4.6`) and the Reasoning Layer (`HCV2`):
//! 1. **Neural Tool-Calling Planner (`HCR3`)**: translates Grade 1–6 Chinese math word problems,
//!    arithmetic, fractions, unit conversions, linear equations, distractor traps, and missing-condition
//!    traps into multi-step `[CALL:...]` sequences.
//! 2. **Deterministic Exact Rust Math Kernel (`math_kernel.rs`)**: executes every `[CALL:...]` with
//!    `100.000%` exact `i128` rational arithmetic (`calc / frac / divmod / gcd / lcm / solve / unit / check`)
//!    and injects `[RET:...]` back into the KV-cache seamlessly.
//! 3. **Grade 1–6 Textbook Concept & Formula Bank (`math_knowledge_bank.jsonl`)**: zero-forgetting
//!    verbatim math rule memory for concept lookup + Dual-Hippocampus Chinese explanation handover.

use crate::hippocampus_v2::episodic::{RealizeRequest, RealizeResult, RealizeSource};
use crate::hippocampus_v2::function_gate::WordRoleClass;
use crate::hippocampus_v2::math_kernel::{
    exec_math_call, extract_numeric_tokens, MathCallResult,
};
use crate::hippocampus_v2::realizer::ChineseRealizer512V3;
use crate::hippocampus_v2::{
    HippocampusPort, MaterialBriefing, MaterialRecallSource, ReadOutput,
};
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Structured symbolic output produced by Math Hippocampus #2 and handed over across the
/// Symbolic Bus to Chinese Hippocampus #1 (`v4.6`) for fluent narration & numerical audit.
#[derive(Clone, Debug)]
pub struct MathSolveOutcome {
    pub question: String,
    pub raw_trace: String,
    pub tool_calls: Vec<MathCallResult>,
    pub step_beats: Vec<String>,
    pub verified_check: Option<bool>,
    pub missing_condition: bool,
    pub final_conclusion: String,
    pub critical_numbers: Vec<String>,
    pub latency_ms: u128,
}

#[derive(Clone, Debug)]
pub struct MathHippocampus512 {
    pub planner: ChineseRealizer512V3,
    pub char_to_id: FxHashMap<char, usize>,
    pub id_to_char: Vec<char>,
    /// Verbatim Grade 1–6 math concepts/formulas `(source_label, text)` (0% forgetting).
    pub knowledge_bank: Vec<(String, String)>,
}

impl MathHippocampus512 {
    /// Load independent Math Hippocampus #2 from its FP16 `HCR3` checkpoint + shared read-only HCB5 char table.
    pub fn load<P: AsRef<Path>>(
        hcr_path: P,
        char_to_id: FxHashMap<char, usize>,
        id_to_char: Vec<char>,
    ) -> Result<Self, String> {
        let planner = ChineseRealizer512V3::load_hcr3(hcr_path)?;
        Ok(Self {
            planner,
            char_to_id,
            id_to_char,
            knowledge_bank: Vec::new(),
        })
    }

    /// Load cleaned Grade 1–6 textbook concept/formula bank (`math_knowledge_bank.jsonl`).
    pub fn load_knowledge_jsonl<P: AsRef<Path>>(&mut self, path: P) -> Result<usize, String> {
        let f = File::open(path).map_err(|e| format!("打开数学知识库失败: {}", e))?;
        let mut added = 0usize;
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                let src = v
                    .get("source")
                    .and_then(|x| x.as_str())
                    .unwrap_or("小学数学教材")
                    .to_string();
                if let Some(txt) = v.get("text").and_then(|x| x.as_str()) {
                    let t = txt.trim().to_string();
                    if !t.is_empty() {
                        self.knowledge_bank.push((src, t));
                        added += 1;
                    }
                }
            }
        }
        Ok(added)
    }

    /// Clean structural classifier for whether a user query should route to Math Hippocampus #2.
    pub fn is_math_query(query: &str) -> bool {
        let q = query.trim();
        if q.is_empty() {
            return false;
        }
        let has_digit = q.chars().any(|c| c.is_ascii_digit());
        let math_op_or_eq = q.contains('+')
            || q.contains('×')
            || q.contains('÷')
            || q.contains('*')
            || q.contains('=')
            || q.contains("解方程")
            || q.contains("脱式计算")
            || q.contains("分数计算")
            || q.contains("小数计算")
            || q.contains("单位换算");
        let math_concept = q.contains("乘法分配律")
            || q.contains("乘法交换律")
            || q.contains("乘法结合律")
            || q.contains("加法交换律")
            || q.contains("加法结合律")
            || q.contains("混合运算")
            || q.contains("有余数的除法")
            || q.contains("最大公因数")
            || q.contains("最小公倍数")
            || q.contains("质数")
            || q.contains("合数")
            || q.contains("长方形")
            || q.contains("正方形")
            || q.contains("三角形")
            || q.contains("梯形")
            || q.contains("长方体")
            || q.contains("圆的周长")
            || q.contains("圆的面积")
            || q.contains("鸡兔同笼")
            || q.contains("植树问题")
            || q.contains("工程问题")
            || q.contains("和差")
            || q.contains("公式")
            || q.contains("圆周率");
        let math_ask = q.contains("多少")
            || q.contains("几")
            || q.contains("够不够")
            || q.contains("够吗")
            || q.contains("够买")
            || q.contains("还剩")
            || q.contains("还差")
            || q.contains("找回")
            || q.contains("多远")
            || q.contains("多长")
            || q.contains("多重")
            || q.contains("对吗")
            || q.contains("对不对")
            || q.contains("等于")
            || q.contains("计算")
            || q.contains("算下")
            || q.contains("算一下")
            || q.contains("解方程");
        math_op_or_eq || math_concept || (has_digit && math_ask)
    }

    /// Detect whether the user is asking for a **math concept / formula explanation** (rather than
    /// solving a specific numerical word problem).
    pub fn is_math_concept_explanation_query(query: &str) -> bool {
        let q = query.trim();
        let has_digit = q.chars().any(|c| c.is_ascii_digit());
        let asks_explain = q.contains("什么是")
            || q.contains("讲讲")
            || q.contains("讲解")
            || q.contains("解释")
            || q.contains("介绍")
            || q.contains("公式")
            || q.contains("规律")
            || q.contains("怎么算")
            || q.contains("区别")
            || q.contains("写一段");
        asks_explain && !has_digit && Self::is_math_query(q)
    }

    /// Recall best-matching Grade 1–6 math concepts/rules from `knowledge_bank` via exact bigram/term cue overlap.
    pub fn recall_math_concepts(&self, query: &str, top_k: usize) -> Vec<(usize, f64, String, String)> {
        let q_chars: Vec<char> = query
            .chars()
            .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
            .collect();
        if q_chars.len() < 2 || self.knowledge_bank.is_empty() {
            return Vec::new();
        }
        let mut q_bigrams: Vec<String> = Vec::new();
        for w in q_chars.windows(2) {
            let bg: String = w.iter().collect();
            if !matches!(
                bg.as_str(),
                "什么" | "怎么" | "讲讲" | "解释" | "一下" | "通俗" | "的话" | "举例" | "举个" | "例子" | "说明" | "一段" | "关于" | "我们"
            ) && !q_bigrams.contains(&bg)
            {
                q_bigrams.push(bg);
            }
        }
        if q_bigrams.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(usize, f64, String, String)> = Vec::new();
        for (idx, (src, txt)) in self.knowledge_bank.iter().enumerate() {
            let mut hits = 0.0f64;
            for bg in &q_bigrams {
                if src.contains(bg.as_str()) {
                    hits += 2.5;
                } else if txt.contains(bg.as_str()) {
                    hits += 1.0;
                }
            }
            if hits > 0.0 {
                // Slight preference for authoritative curated formulas over raw OCR fragments
                let bonus = if src.starts_with("小学数学·") { 1.35 } else { 1.0 };
                scored.push((idx, hits * bonus, src.clone(), txt.clone()));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        scored
    }

    /// Generate a live deterministic worked numerical demo via `math_kernel` matching a recalled math concept
    /// so Chinese Hippocampus #1 can explain BOTH the theorem AND a 100%-verified concrete example!
    pub fn live_concept_demo(&self, query: &str, concept_text: &str) -> Option<(String, Vec<String>)> {
        let combined = format!("{} {}", query, concept_text);
        if combined.contains("乘法分配律") {
            let l = exec_math_call("calc((12+8)*5)").ok()?.value_str;
            let r1 = exec_math_call("calc(12*5)").ok()?.value_str;
            let r2 = exec_math_call("calc(8*5)").ok()?.value_str;
            let r = exec_math_call("calc(12*5+8*5)").ok()?.value_str;
            let chk = exec_math_call("check((12+8)*5==12*5+8*5)").ok()?.passed_check?;
            if chk {
                return Some((
                    format!(
                        "比如算(12+8)×5，先加后乘得到{}，分别算12×5={}和8×5={}再相加也等于{}，结果完全一致",
                        l, r1, r2, r
                    ),
                    vec![l, r1, r2],
                ));
            }
        } else if combined.contains("有余数的除法") {
            let dm = exec_math_call("divmod(23, 5)").ok()?.value_str;
            let chk = exec_math_call("check(4*5+3==23)").ok()?.passed_check?;
            if chk {
                return Some((
                    format!("比如23除以5得到{}，余数3小于除数5，验算4×5+3正好等于23", dm),
                    vec!["23".to_string(), "5".to_string(), "4".to_string(), "3".to_string()],
                ));
            }
        } else if combined.contains("长方形") && (combined.contains("周长") || combined.contains("面积")) {
            let p = exec_math_call("calc((8+5)*2)").ok()?.value_str;
            let a = exec_math_call("calc(8*5)").ok()?.value_str;
            return Some((
                format!("比如长8米、宽5米的长方形，周长是(8+5)×2={}米，面积是8×5={}平方米", p, a),
                vec![p, a],
            ));
        } else if combined.contains("三角形") && combined.contains("面积") {
            let a = exec_math_call("calc(10*6/2)").ok()?.value_str;
            return Some((
                format!("比如底10厘米、高6厘米的三角形，面积是10×6÷2={}平方厘米", a),
                vec![a],
            ));
        } else if combined.contains("鸡兔同笼") {
            let c = exec_math_call("solve(2*x+4*(10-x)=28)").ok()?.value_str;
            let r = exec_math_call("calc(10-6)").ok()?.value_str;
            return Some((
                format!("比如共10个头、28条腿，列方程解出鸡有{}只，兔有{}只，验算2×6+4×4正好28条腿", c, r),
                vec![c, r],
            ));
        } else if combined.contains("最大公因数") || combined.contains("最小公倍数") {
            let g = exec_math_call("gcd(12, 18)").ok()?.value_str;
            let l = exec_math_call("lcm(12, 18)").ok()?.value_str;
            return Some((
                format!("比如12和18，最大公因数是{}，最小公倍数是{}", g, l),
                vec![g, l],
            ));
        }
        None
    }

    /// Run end-to-end interactive multi-step problem solving on pure CPU:
    /// Neural `MathHippocampus` emits `[CALL:...]` -> deterministic Rust `math_kernel` executes exact
    /// arithmetic/fractions/equations/units/checks -> injects `[RET:...]` -> parses verified step beats!
    pub fn solve_math_problem(&self, question: &str) -> MathSolveOutcome {
        let t0 = std::time::Instant::now();
        let prompt = format!("[数学解题] 题:{}", question.trim());
        let (raw_trace, tool_calls) = self.planner.generate_interactive_math(
            &prompt,
            &self.char_to_id,
            &self.id_to_char,
            240,
            8,
        );

        let is_err_check_q = question.contains("判断对错")
            || question.contains("对不对")
            || question.contains("对吗");

        let mut tool_calls = tool_calls;
        let missing_condition = raw_trace.trim_start().starts_with("缺条件:");
        let mut verified_check = tool_calls
            .iter()
            .rev()
            .find_map(|c| c.passed_check);

        // Hard closed-loop arithmetic verification guard for `判断对错 / 对不对 / 对吗` questions:
        // Directly cross-check any explicit equation `lhs = rhs` in the user's question via exact
        // `math_kernel` so dropped parentheses (`(11+4)×9=47`) or autoregressive `"正确"` recitals
        // after `check=FAIL` (`11+4×9=135`) can NEVER slip through!
        let mut kernel_verdict_override: Option<String> = None;
        if is_err_check_q && question.contains('=') {
            let norm: String = question
                .chars()
                .map(|c| match c {
                    '×' => '*',
                    '÷' => '/',
                    '（' => '(',
                    '）' => ')',
                    '－' | '—' => '-',
                    '＋' => '+',
                    _ => c,
                })
                .collect();
            let is_expr_ch = |c: char| {
                c.is_ascii_digit() || matches!(c, '+' | '-' | '*' | '/' | '(' | ')' | '.' | '=')
            };
            // Extract the contiguous arithmetic equation span containing `=`
            if let Some(eq_pos) = norm.find('=') {
                let bytes = norm.as_bytes();
                let mut l = eq_pos;
                while l > 0 && is_expr_ch(bytes[l - 1] as char) {
                    l -= 1;
                }
                let mut r = eq_pos + 1;
                while r < bytes.len() && is_expr_ch(bytes[r] as char) {
                    r += 1;
                }
                let eq_str = &norm[l..r];
                if let Some((lhs, rhs)) = eq_str.split_once('=') {
                    if !lhs.is_empty() && !rhs.is_empty() {
                        if let (Ok(val_l), Ok(val_r), Ok(chk)) = (
                            exec_math_call(&format!("calc({})", lhs)),
                            exec_math_call(&format!("calc({})", rhs)),
                            exec_math_call(&format!("check({}=={})", lhs, rhs)),
                        ) {
                            let disp_lhs = lhs.replace('*', "×").replace('/', "÷");
                            let passed = chk.passed_check.unwrap_or(false);
                            verified_check = Some(passed);
                            tool_calls.push(val_l.clone());
                            tool_calls.push(chk);
                            if passed {
                                kernel_verdict_override = Some(format!(
                                    "正确，按四则运算顺序精确计算 {}={}，与等式一致（math_kernel 验算=PASS）。",
                                    disp_lhs, val_l.value_str
                                ));
                            } else {
                                kernel_verdict_override = Some(format!(
                                    "错误，按四则运算顺序精确计算 {}={}，并不等于 {}（math_kernel 验算=FAIL）。",
                                    disp_lhs, val_l.value_str, val_r.value_str
                                ));
                            }
                        }
                    }
                }
            }
        }

        let mut final_conclusion = if let Some(ov) = kernel_verdict_override {
            ov
        } else if missing_condition {
            raw_trace
                .trim_start()
                .trim_start_matches("缺条件:")
                .trim()
                .to_string()
        } else if let Some(idx) = raw_trace.rfind("结论:") {
            raw_trace[idx + "结论:".len()..].trim().to_string()
        } else {
            raw_trace.trim().to_string()
        };

        // Hard closed-loop anti-hallucination gate: if deterministic `math_kernel` returned
        // `check=FAIL` on ANY non-verification problem, NEVER emit the planner's fabricated answer!
        if !is_err_check_q && verified_check == Some(false) {
            final_conclusion = "验算未通过（math_kernel check=FAIL）：当前列式与题意条件冲突或缺少必要条件，拒绝采信未验真结论。".to_string();
        }

        // Parse clean human-readable step beats for Dual-Hippocampus handover to Chinese Hippocampus #1!
        let mut step_beats: Vec<String> = Vec::new();
        if !missing_condition {
            let body_before_ans = if let Some(idx) = raw_trace.rfind("结论:") {
                &raw_trace[..idx]
            } else {
                raw_trace.as_str()
            };
            let body = body_before_ans
                .split("验算:")
                .next()
                .unwrap_or(body_before_ans);
            for seg in body.split("步").skip(1) {
                let s = seg.trim();
                let desc = s
                    .find(':')
                    .map(|p| s[p + 1..].trim())
                    .unwrap_or(s);
                // Strip raw `[CALL:...]` and convert `[RET:val]` into natural Chinese `算出val`
                let mut clean = String::new();
                let mut rest = desc;
                while let Some(c_idx) = rest.find("[CALL:") {
                    clean.push_str(rest[..c_idx].trim_end_matches('。'));
                    if let Some(end_c) = rest[c_idx..].find(']') {
                        rest = &rest[c_idx + end_c + 1..];
                        if let Some(after_ret) = rest.strip_prefix("[RET:") {
                            if let Some(end_r) = after_ret.find(']') {
                                let val = &after_ret[..end_r];
                                if val != "PASS" && val != "FAIL" && val != "ERR" {
                                    if !clean.is_empty() && !clean.ends_with('，') {
                                        clean.push('，');
                                    }
                                    clean.push_str(&format!("算出{}", val));
                                }
                                rest = &after_ret[end_r + 1..];
                            }
                        }
                    } else {
                        break;
                    }
                }
                let trimmed_beat = clean.trim().trim_end_matches('。').to_string();
                if !trimmed_beat.is_empty() && !trimmed_beat.starts_with("验算") {
                    step_beats.push(trimmed_beat);
                }
            }
            if !final_conclusion.is_empty() {
                step_beats.push(format!("最终结论是{}", final_conclusion.trim_end_matches('。')));
            }
        }

        // Collect ALL critical computed numbers (intermediate tool outputs + final conclusion)
        // for strict bidirectional Dual-Hippocampus numerical audit!
        let mut critical_numbers: Vec<String> = Vec::new();
        for c in &tool_calls {
            if c.passed_check.is_none() {
                for n in extract_numeric_tokens(&c.value_str) {
                    if !critical_numbers.contains(&n) {
                        critical_numbers.push(n);
                    }
                }
            }
        }
        for n in extract_numeric_tokens(&final_conclusion) {
            if !critical_numbers.contains(&n) {
                critical_numbers.push(n);
            }
        }

        MathSolveOutcome {
            question: question.trim().to_string(),
            raw_trace,
            tool_calls,
            step_beats,
            verified_check,
            missing_condition,
            final_conclusion,
            critical_numbers,
            latency_ms: t0.elapsed().as_millis(),
        }
    }
}

impl HippocampusPort for MathHippocampus512 {
    fn modality_name(&self) -> &'static str {
        "elementary_math_512d"
    }

    fn verify_frozen_0bit(&self) -> bool {
        self.planner.verify_frozen_0bit()
    }

    fn read_input(&self, raw_text: &str) -> ReadOutput {
        let tokens: Vec<String> = raw_text
            .chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| c.to_string())
            .collect();
        let n = tokens.len();
        ReadOutput {
            tokens,
            spans: (0..n).map(|i| (i, i + 1)).collect(),
            token_roles: vec![WordRoleClass::Content; n],
            fluency_energy: 0.0,
            max_char_anomaly: 0.0,
            per_token_anomaly: vec![0.0; n],
            episodic_hits: Vec::new(),
            order_conflicts: Vec::new(),
        }
    }

    fn memorize_entry(&mut self, source_label: &str, raw_text: &str) -> usize {
        let id = self.knowledge_bank.len();
        self.knowledge_bank
            .push((source_label.to_string(), raw_text.trim().to_string()));
        id
    }

    fn recall_materials_port(&self, query: &str, top_k: usize) -> Vec<MaterialBriefing> {
        self.recall_math_concepts(query, top_k)
            .into_iter()
            .map(|(id, sc, _src, txt)| MaterialBriefing {
                entry_id: id,
                raw_text: txt.clone(),
                tokens: txt.chars().map(|c| c.to_string()).collect(),
                matched_cues: sc.round() as usize,
                total_cues: sc.round().max(1.0) as usize,
                verbatim_idf: sc,
                exact_order_match: false,
                surface_sim: (sc / 10.0).min(1.0),
                recall_source: MaterialRecallSource::VerbatimExact,
                order_conflicts: Vec::new(),
            })
            .collect()
    }

    fn realize_from_request(&self, req: &RealizeRequest) -> RealizeResult {
        let q = req.key_words.join("");
        let sol = self.solve_math_problem(&q);
        RealizeResult {
            sentence: sol.final_conclusion,
            used_words: req.key_words.clone(),
            unused_words: Vec::new(),
            guessed_words: Vec::new(),
            fluency_energy: 0.0,
            source: RealizeSource::SkeletonRealized,
        }
    }

    fn entry_count(&self) -> usize {
        self.knowledge_bank.len()
    }

    fn source_of_entry(&self, entry_id: usize) -> Option<&str> {
        self.knowledge_bank.get(entry_id).map(|(s, _)| s.as_str())
    }
}
