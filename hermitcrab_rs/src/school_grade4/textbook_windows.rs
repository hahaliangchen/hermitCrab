//! Reassemble PDF text lines on the original page, without touching inherited memory rooms.
use crate::school_grade1::is_cjk;

const MAX_WINDOW: usize = 112;
const WRAPPED_LINE: usize = 16;

fn normalize(line: &str) -> String {
    let chars: Vec<_> = line.trim().chars().collect();
    let mut out = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c.is_whitespace() {
            let cjk_boundary =
                i > 0 && is_cjk(chars[i - 1]) && chars.get(i + 1).is_some_and(|&c| is_cjk(c));
            if !cjk_boundary && !out.ends_with(' ') {
                out.push(' ');
            }
        } else if !c.is_control() {
            out.push(c);
        }
    }
    out
}

fn ends_sentence(s: &str) -> bool {
    s.trim_end_matches(['”', '’', '」', '』', '）', '"'])
        .ends_with(['。', '？', '！', '；', '?', '!', ';'])
}

pub(super) fn read(path: &str) -> std::io::Result<Vec<String>> {
    Ok(windows(&std::fs::read_to_string(path)?))
}

pub(crate) fn windows(raw: &str) -> Vec<String> {
    let mut rooms = Vec::new();
    let flush = |pending: &mut String, rooms: &mut Vec<String>| {
        if !pending.is_empty() {
            rooms.push(std::mem::take(pending));
        }
    };
    for page in raw.split('\x0c') {
        let mut pending = String::new();
        let mut blank = false;
        let mut annotation = false;
        for raw_line in page.lines() {
            let raw_line = raw_line.trim();
            if raw_line.is_empty() {
                blank = true;
                continue;
            }
            if !raw_line.chars().any(is_cjk) {
                if raw_line
                    .split_whitespace()
                    .all(|s| s.chars().all(char::is_alphabetic))
                {
                    annotation = true;
                } else {
                    flush(&mut pending, &mut rooms);
                    blank = false;
                    annotation = false;
                }
                continue;
            }
            let line = normalize(raw_line);
            if line.is_empty() {
                continue;
            }
            if (blank && !annotation) || pending.chars().count() + line.chars().count() > MAX_WINDOW
            {
                flush(&mut pending, &mut rooms);
            }
            blank = false;
            annotation = false;
            if pending.ends_with(|c: char| c.is_ascii_alphanumeric())
                && line.starts_with(|c: char| c.is_ascii_alphanumeric())
            {
                pending.push(' ');
            }
            pending.push_str(&line);
            if ends_sentence(&line)
                || (line.chars().filter(|&c| is_cjk(c)).count() < WRAPPED_LINE
                    && !line.ends_with(['，', '、', '：', ',']))
            {
                flush(&mut pending, &mut rooms);
            }
        }
        flush(&mut pending, &mut rooms);
    }
    rooms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_wrap_with_inline_annotation_but_not_pages_or_paragraphs() {
        let source = "章末练习\n傍晚时游客们一起走到村口旁边的山坡上观\nguan\n\n察近处森林的鸟群。\n到站后大家绕着这座山谷步行了整整两圈\n\n另一段文字在此。\n这里的水面在每天清晨总是映出一座小山\x0c下一页从这里开始。\n";
        let got = windows(source);
        assert_eq!(
            got,
            [
                "章末练习",
                "傍晚时游客们一起走到村口旁边的山坡上观察近处森林的鸟群。",
                "到站后大家绕着这座山谷步行了整整两圈",
                "另一段文字在此。",
                "这里的水面在每天清晨总是映出一座小山",
                "下一页从这里开始。"
            ]
        );
    }
}
