//! Self-Encoded SQLite RAG Closed Loop in Pure Rust.
//! Exact schema parity with Python `bert_simple/sqlite_rag_loop.py` so Python & Rust share `.sqlite` seamlessly!

use crate::bezier::ElasticBezierFrameBank;
use crate::engine::{Dynamic3x6Engine, SpaceCoord};
use crate::math3d::{dot3, norm3};
use crate::sensory::{DynamicSensoryOrgan, SensorySignal};
use jieba_rs::Jieba;
use rusqlite::{params, Connection, Result as SqlResult};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const FUNC_STOP: &[&str] = &[
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也",
    "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那",
    "里", "为", "之", "与", "而", "以", "及", "其", "或", "但", "但是", "因为", "所以", "如果",
    "虽然", "可以", "这个", "那个", "什么", "怎么", "如何", "为什么", "哪些", "不是", "已经",
    "还是", "只是", "就是", "以及", "并且", "然后", "或者", "一般", "通常", "需要", "进行",
    "通过", "关于", "对于", "由于", "因此", "从而", "于是", "其中", "目前", "现在", "时候",
    "问题", "情况", "方法", "方面", "作用", "影响", "内容", "主要", "比较", "非常", "可能",
    "应该", "能够", "不能", "不会", "这里", "那里", "这样", "那样", "这些", "那些", "我们",
    "他们", "她们", "它们", "大家", "觉得", "知道", "认为", "表示", "指出", "认为",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "not", "but", "can", "you", "your", "use", "using", "into", "will", "how", "what", "when",
];

#[inline]
fn is_content_char(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c) || c.is_ascii_alphanumeric() || c == '_'
}

pub fn split_clauses(text: &str) -> Vec<&str> {
    let mut out = Vec::with_capacity(8);
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(
            ch,
            '。' | '！' | '？' | '；' | '，' | '\n' | ';' | '!' | '?' | ','
        ) {
            let seg = text[start..idx].trim();
            if !seg.is_empty() {
                out.push(seg);
            }
            start = idx + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Extract coined words wrapped in quotes like 「星穹快充器」 or “...” for zero-lag open-vocab admission!
pub fn extract_quoted_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let open = chars[i];
        let close = match open {
            '「' => Some('」'),
            '『' => Some('』'),
            '“' => Some('”'),
            '"' => Some('"'),
            _ => None,
        };
        if let Some(cl) = close {
            let mut j = i + 1;
            let mut valid = true;
            while j < chars.len() && chars[j] != cl {
                if !is_content_char(chars[j]) || (j - i) > 13 {
                    valid = false;
                    break;
                }
                j += 1;
            }
            if valid && j < chars.len() && j >= i + 3 && j <= i + 13 {
                let word: String = chars[i + 1..j].iter().collect();
                out.push(word);
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

pub struct SQLiteVectorStore {
    pub conn: Connection,
}

#[derive(Debug, Clone)]
pub struct RetrievedDoc {
    pub doc_id: i64,
    pub source: String,
    pub title: String,
    pub content: String,
    pub score: f64,
    pub geo_score: f64,
    pub sense_bonus: f64,
    pub mood_label: String,
    pub matched_spaces: Vec<(u32, f64, &'static str)>,
}

impl SQLiteVectorStore {
    pub fn open<P: AsRef<Path>>(db_path: P) -> SqlResult<Self> {
        if let Some(parent) = db_path.as_ref().parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            PRAGMA temp_store=MEMORY;
            PRAGMA cache_size=-131072;
            PRAGMA foreign_keys=ON;

            CREATE TABLE IF NOT EXISTS documents (
                doc_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                source       TEXT NOT NULL DEFAULT '',
                title        TEXT NOT NULL DEFAULT '',
                content      TEXT NOT NULL,
                tokens_json  TEXT NOT NULL,
                emo_v        REAL NOT NULL DEFAULT 0.0,
                emo_a        REAL NOT NULL DEFAULT 0.0,
                emo_d        REAL NOT NULL DEFAULT 0.0,
                sp_x         REAL NOT NULL DEFAULT 0.0,
                sp_y         REAL NOT NULL DEFAULT 0.0,
                sp_z         REAL NOT NULL DEFAULT 0.0,
                time_1d      REAL NOT NULL DEFAULT 0.0,
                mood_label   TEXT NOT NULL DEFAULT '',
                coord_count  INTEGER NOT NULL DEFAULT 0,
                enc_version  INTEGER NOT NULL DEFAULT 1,
                created_at   REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS doc_space_vectors (
                doc_id   INTEGER NOT NULL,
                space_id INTEGER NOT NULL,
                weight   REAL NOT NULL,
                qk_share REAL NOT NULL,
                y0       REAL NOT NULL,
                y1       REAL NOT NULL,
                y2       REAL NOT NULL,
                PRIMARY KEY (doc_id, space_id),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_dsv_space_w ON doc_space_vectors(space_id, weight DESC);
            CREATE INDEX IF NOT EXISTS idx_doc_source ON documents(source);
            CREATE INDEX IF NOT EXISTS idx_doc_ver ON documents(enc_version);
            CREATE TABLE IF NOT EXISTS rag_meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            ",
        )?;
        Ok(Self { conn })
    }

    pub fn begin(&self) -> SqlResult<()> {
        self.conn.execute_batch("BEGIN IMMEDIATE;")
    }

    pub fn commit(&self) -> SqlResult<()> {
        self.conn.execute_batch("COMMIT;")
    }

    pub fn set_meta(&self, key: &str, val_json: &str) -> SqlResult<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO rag_meta(key, value) VALUES (?1, ?2)",
            params![key, val_json],
        )?;
        Ok(())
    }

    pub fn insert_document(
        &self,
        source: &str,
        title: &str,
        content: &str,
        tokens: &[String],
        coords: &[SpaceCoord],
        sense: &SensorySignal,
        enc_version: i32,
    ) -> SqlResult<i64> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let tok_json = serde_json::to_string(tokens).unwrap_or_else(|_| "[]".to_string());
        {
            let mut stmt = self.conn.prepare_cached(
                "INSERT INTO documents (
                    source, title, content, tokens_json,
                    emo_v, emo_a, emo_d, sp_x, sp_y, sp_z, time_1d, mood_label,
                    coord_count, enc_version, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            )?;
            stmt.execute(params![
                source,
                title,
                content,
                tok_json,
                sense.emo_3d[0],
                sense.emo_3d[1],
                sense.emo_3d[2],
                sense.space_3d[0],
                sense.space_3d[1],
                sense.space_3d[2],
                sense.time_1d,
                sense.mood_label,
                coords.len() as i64,
                enc_version,
                now,
            ])?;
        }
        let doc_id = self.conn.last_insert_rowid();
        if !coords.is_empty() {
            let mut stmt = self.conn.prepare_cached(
                "INSERT OR REPLACE INTO doc_space_vectors
                 (doc_id, space_id, weight, qk_share, y0, y1, y2)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for c in coords {
                stmt.execute(params![
                    doc_id,
                    c.space_id as i64,
                    c.weight,
                    c.qk_share,
                    c.y3d[0],
                    c.y3d[1],
                    c.y3d[2],
                ])?;
            }
        }
        Ok(doc_id)
    }

    pub fn search_by_coords(
        &self,
        coords: &[SpaceCoord],
        query_sense: Option<&SensorySignal>,
        top_k: usize,
        per_space_cap: i64,
        sense_weight: f64,
    ) -> SqlResult<Vec<RetrievedDoc>> {
        if coords.is_empty() {
            return Ok(Vec::new());
        }
        let mut doc_geo: FxHashMap<i64, f64> = FxHashMap::default();
        let mut doc_matches: FxHashMap<i64, Vec<(u32, f64, &'static str)>> = FxHashMap::default();

        let mut stmt = self.conn.prepare_cached(
            "SELECT doc_id, weight, y0, y1, y2
               FROM doc_space_vectors
              WHERE space_id = ?1
              ORDER BY weight DESC
              LIMIT ?2",
        )?;

        for c in coords {
            let mut rows = stmt.query(params![c.space_id as i64, per_space_cap])?;
            while let Some(r) = rows.next()? {
                let did: i64 = r.get(0)?;
                let dw: f64 = r.get(1)?;
                let y0: f64 = r.get(2)?;
                let y1: f64 = r.get(3)?;
                let y2: f64 = r.get(4)?;
                let cos3 = (c.y3d[0] * y0 + c.y3d[1] * y1 + c.y3d[2] * y2).max(0.0);
                let contrib = c.weight * dw * (0.25 + 0.75 * cos3);
                *doc_geo.entry(did).or_insert(0.0) += contrib;
                doc_matches.entry(did).or_default().push((c.space_id, cos3, c.source));
            }
        }
        if doc_geo.is_empty() {
            return Ok(Vec::new());
        }

        let mut cands: Vec<(i64, f64)> = doc_geo.into_iter().collect();
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        cands.truncate((top_k * 5).max(25));

        let q_emo = query_sense.map(|s| s.emo_3d);
        let q_emo_norm = q_emo.map(norm3).unwrap_or(0.0);

        let mut doc_stmt = self.conn.prepare_cached(
            "SELECT doc_id, source, title, content, emo_v, emo_a, emo_d, mood_label
               FROM documents WHERE doc_id = ?1",
        )?;

        let mut out = Vec::with_capacity(cands.len());
        for (did, geo) in cands {
            if let Ok(row) = doc_stmt.query_row(params![did], |r| {
                Ok((
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    [r.get::<_, f64>(4)?, r.get::<_, f64>(5)?, r.get::<_, f64>(6)?],
                    r.get::<_, String>(7)?,
                ))
            }) {
                let mut s_bonus = 0.0;
                if let Some(qe) = q_emo {
                    let dn = norm3(row.3);
                    if q_emo_norm > 0.15 && dn > 0.10 && sense_weight > 0.0 {
                        let scos = dot3(qe, row.3) / (q_emo_norm * dn);
                        s_bonus = sense_weight * scos.max(0.0);
                    }
                }
                out.push(RetrievedDoc {
                    doc_id: did,
                    source: row.0,
                    title: row.1,
                    content: row.2,
                    score: geo + s_bonus,
                    geo_score: geo,
                    sense_bonus: s_bonus,
                    mood_label: row.4,
                    matched_spaces: doc_matches.remove(&did).unwrap_or_default(),
                });
            }
        }
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        out.truncate(top_k);
        Ok(out)
    }

    pub fn counts(&self) -> SqlResult<(i64, i64)> {
        let n_docs: i64 = self.conn.query_row("SELECT COUNT(*) FROM documents", [], |r| r.get(0))?;
        let n_vecs: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM doc_space_vectors", [], |r| r.get(0))?;
        Ok((n_docs, n_vecs))
    }
}

#[derive(Serialize)]
struct BrainCheckpointRef<'a> {
    engine: &'a Dynamic3x6Engine,
    sensory: &'a DynamicSensoryOrgan,
    bezier_bank: &'a ElasticBezierFrameBank,
    space_sense_map: &'a FxHashMap<u32, [f64; 3]>,
    dynamic_vocab: Vec<&'a String>,
    total_ingested: u64,
    sculpted_count: u64,
    sqlite_only_count: u64,
    sensory_veto_splits: u64,
}

#[derive(Serialize, Deserialize)]
pub struct BrainCheckpoint {
    pub engine: Dynamic3x6Engine,
    pub sensory: DynamicSensoryOrgan,
    pub bezier_bank: ElasticBezierFrameBank,
    pub space_sense_map: FxHashMap<u32, [f64; 3]>,
    pub dynamic_vocab: Vec<String>,
    pub total_ingested: u64,
    pub sculpted_count: u64,
    pub sqlite_only_count: u64,
    pub sensory_veto_splits: u64,
}

pub struct HermitCrabSystem {
    pub engine: Dynamic3x6Engine,
    pub sensory: DynamicSensoryOrgan,
    pub bezier_bank: ElasticBezierFrameBank,
    pub store: SQLiteVectorStore,
    pub jieba: Jieba,
    stop_set: FxHashSet<&'static str>,
    pub dynamic_vocab: FxHashSet<String>,
    pub space_sense_map: FxHashMap<u32, [f64; 3]>,
    pub total_ingested: u64,
    pub sculpted_count: u64,
    pub sqlite_only_count: u64,
    pub sensory_veto_splits: u64,
}

impl HermitCrabSystem {
    pub fn new<P: AsRef<Path>>(db_path: P, seed: u64, target_plasticity_rate: f64) -> SqlResult<Self> {
        let store = SQLiteVectorStore::open(db_path)?;
        let stop_set: FxHashSet<&'static str> = FUNC_STOP.iter().copied().collect();
        Ok(Self {
            engine: Dynamic3x6Engine::new(seed),
            sensory: DynamicSensoryOrgan::new(target_plasticity_rate, seed + 17),
            bezier_bank: ElasticBezierFrameBank::new(192),
            store,
            jieba: Jieba::new(),
            stop_set,
            dynamic_vocab: FxHashSet::default(),
            space_sense_map: FxHashMap::default(),
            total_ingested: 0,
            sculpted_count: 0,
            sqlite_only_count: 0,
            sensory_veto_splits: 0,
        })
    }

    pub fn register_vocab_word(&mut self, w: &str) {
        let wt = w.trim();
        let n_chars = wt.chars().count();
        if n_chars < 2 || n_chars > 14 || self.stop_set.contains(wt) {
            return;
        }
        if self.dynamic_vocab.insert(wt.to_string()) {
            self.jieba.add_word(wt, Some(100_000), None);
        }
    }

    pub fn tokenize_content(&mut self, text: &str, max_terms: usize) -> Vec<String> {
        for coined in extract_quoted_words(text) {
            self.register_vocab_word(&coined);
        }
        self.tokenize_readonly(text, max_terms)
    }

    pub fn tokenize_readonly(&self, text: &str, max_terms: usize) -> Vec<String> {
        let mut seen: FxHashSet<String> = FxHashSet::default();
        let mut out = Vec::with_capacity(max_terms);
        for raw in self.jieba.cut(text, false) {
            let t = raw.trim();
            if t.is_empty() {
                continue;
            }
            let lower;
            let tok = if t.is_ascii() {
                lower = t.to_ascii_lowercase();
                lower.as_str()
            } else {
                t
            };
            let n_ch = tok.chars().count();
            if n_ch < 2 || n_ch > 18 {
                continue;
            }
            if !tok.chars().all(is_content_char) {
                continue;
            }
            if tok.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if self.stop_set.contains(tok) {
                continue;
            }
            if seen.insert(tok.to_string()) {
                out.push(tok.to_string());
                if out.len() >= max_terms {
                    break;
                }
            }
        }
        out
    }

    /// Stream-ingest 1 real document through Organ 3 (trainable「感」+ plasticity gate + V-conflict veto)
    /// -> Organ 1 (3x6->3x9->3x15 dynamic weights) -> External SQLite RAG!
    pub fn ingest_document(
        &mut self,
        source: &str,
        title: &str,
        content: &str,
        sensory_gated: bool,
        merge_threshold: f64,
        crowding_ratio: usize,
        max_in_dim: usize,
        top_k_coords: usize,
    ) -> SqlResult<bool> {
        let toks = self.tokenize_content(content, 14);
        if toks.len() < 2 {
            return Ok(false);
        }

        // Dynamic open-vocab admission into jieba + engine ID table
        let mut token_ids = Vec::with_capacity(toks.len());
        let mut known_ids = Vec::with_capacity(toks.len());
        let mut oov_ids = Vec::new();
        for w in &toks {
            let (wid, is_new) = self.engine.get_or_intern_word(w);
            token_ids.push(wid);
            if is_new {
                oov_ids.push(wid);
                self.register_vocab_word(w);
            } else if !self.engine.word_neurons[wid as usize].is_empty() {
                known_ids.push(wid);
            } else {
                oov_ids.push(wid);
            }
        }

        // 1) Train standalone Organ 3 matrices on clause trajectory + feed System-2 Spherical Bézier Law Bank!
        let raw_clauses = split_clauses(content);
        let mut clause_pairs: Vec<(&str, Vec<String>)> = Vec::with_capacity(raw_clauses.len().min(8));
        for c in raw_clauses.into_iter().take(8) {
            let ct = self.tokenize_readonly(c, 8);
            clause_pairs.push((c, ct));
        }
        let (sense, mapped_traj) = self.sensory.train_step_clauses(&clause_pairs);
        if mapped_traj.len() >= 3 {
            self.bezier_bank.observe_trajectory(&mapped_traj, title, &toks);
        }

        // 2) Sensory-gated core-weight sculpting decision
        let pre_coords = if sensory_gated && self.engine.spaces.len() >= 12 {
            self.engine.encode_concept_signature(&token_ids, top_k_coords, 0.022)
        } else {
            Vec::new()
        };

        let mut eff_merge = merge_threshold;
        let sculpted: bool;
        let primary_sid: u32;

        if sensory_gated && !sense.should_sculpt && !pre_coords.is_empty() {
            // Routine/expected doc -> archive directly into SQLite RAG, ZERO new spaces spawned!
            sculpted = false;
            self.sqlite_only_count += 1;
            primary_sid = pre_coords[0].space_id;
            // Lightly admit up to 2 OOV words into top matching space via closed-form M^+ (0.0000000000 drift!)
            if !oov_ids.is_empty() && known_ids.len() >= 2 {
                for &nw in oov_ids.iter().take(2) {
                    self.engine.admit_oov_word_into_space(
                        nw,
                        &known_ids,
                        primary_sid,
                        crowding_ratio,
                        max_in_dim,
                    );
                }
            }
        } else {
            // High-「感」or high-surprise event (or cold start) -> sculpt core intelligence weights!
            if sensory_gated && !pre_coords.is_empty() && eff_merge > 0.0 {
                let top_sid = pre_coords[0].space_id;
                if let Some(&sp_emo) = self.space_sense_map.get(&top_sid) {
                    let sn = norm3(sp_emo);
                    let dn = norm3(sense.emo_3d);
                    if sn > 0.15 && dn > 0.15 {
                        let cos_e = dot3(sp_emo, sense.emo_3d) / (sn * dn);
                        if cos_e < -0.25 {
                            eff_merge = 0.0; // Sensory V-Conflict veto -> force independent 3x6 space!
                            self.sensory_veto_splits += 1;
                        }
                    }
                }
            }
            let name_prefix = toks.iter().take(3).cloned().collect::<Vec<_>>().join("/");
            let res = self.engine.learn_stream_item(
                &token_ids,
                format!("概念({})", name_prefix),
                source.to_string(),
                eff_merge,
                crowding_ratio,
                max_in_dim,
            );
            sculpted = true;
            self.sculpted_count += 1;
            primary_sid = res.space_id;
            let entry = self.space_sense_map.entry(primary_sid).or_insert(sense.emo_3d);
            entry[0] = 0.75 * entry[0] + 0.25 * sense.emo_3d[0];
            entry[1] = 0.75 * entry[1] + 0.25 * sense.emo_3d[1];
            entry[2] = 0.75 * entry[2] + 0.25 * sense.emo_3d[2];
        }

        // 3) Model self-encodes the document into sparse multi-space 3D + 7D「感」vectors -> SQLite!
        let mut coords = if !sculpted && !pre_coords.is_empty() {
            pre_coords
        } else {
            self.engine.encode_concept_signature(&token_ids, top_k_coords, 0.022)
        };
        if coords.is_empty() && (primary_sid as usize) < self.engine.spaces.len() {
            coords.push(SpaceCoord {
                space_id: primary_sid,
                weight: 1.0,
                qk_share: 1.0,
                y3d: self.engine.spaces[primary_sid as usize].center,
                source: "direct",
            });
        }

        self.store.insert_document(source, title, content, &toks, &coords, &sense, 1)?;
        self.total_ingested += 1;
        Ok(true)
    }

    pub fn query(
        &self,
        question: &str,
        top_k: usize,
        use_so3: bool,
    ) -> SqlResult<(Vec<RetrievedDoc>, Vec<String>, SensorySignal)> {
        let toks = self.tokenize_readonly(question, 14);
        let token_ids: Vec<u32> = toks
            .iter()
            .filter_map(|w| self.engine.word_id(w))
            .collect();
        let mut coords = self.engine.encode_concept_signature(&token_ids, 6, 0.015);
        let mut bridge_descs = Vec::new();

        if use_so3 {
            let bridges = self.engine.infer_cross_space_so3(&token_ids);
            for b in bridges {
                bridge_descs.push(format!("{} (score={:.3})", b.bridge_desc, b.joint_score));
                if !coords.iter().any(|c| c.space_id == b.target_space_id) {
                    coords.push(SpaceCoord {
                        space_id: b.target_space_id,
                        weight: (0.75 * b.joint_score).min(1.0),
                        qk_share: b.joint_score,
                        y3d: b.projected_3d,
                        source: "so3_bridge",
                    });
                }
            }
        }

        let raw_clauses = split_clauses(question);
        let mut c_pairs: Vec<(&str, Vec<String>)> = Vec::new();
        for c in raw_clauses.into_iter().take(6) {
            c_pairs.push((c, self.tokenize_readonly(c, 8)));
        }
        let (sense, _) = self.sensory.sense_clauses_readonly(&c_pairs);
        let hits = self.store.search_by_coords(&coords, Some(&sense), top_k, 160, 0.14)?;
        Ok((hits, bridge_descs, sense))
    }

    pub fn save_weights<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)?;
        }
        let ckpt = BrainCheckpointRef {
            engine: &self.engine,
            sensory: &self.sensory,
            bezier_bank: &self.bezier_bank,
            space_sense_map: &self.space_sense_map,
            dynamic_vocab: self.dynamic_vocab.iter().collect(),
            total_ingested: self.total_ingested,
            sculpted_count: self.sculpted_count,
            sqlite_only_count: self.sqlite_only_count,
            sensory_veto_splits: self.sensory_veto_splits,
        };
        let f = File::create(path)?;
        let w = BufWriter::new(f);
        serde_json::to_writer(w, &ckpt)?;
        Ok(())
    }

    pub fn load<P: AsRef<Path>, Q: AsRef<Path>>(weights_path: P, db_path: Q) -> Result<Self, Box<dyn std::error::Error>> {
        let f = File::open(weights_path)?;
        let r = BufReader::new(f);
        let ckpt: BrainCheckpoint = serde_json::from_reader(r)?;
        let store = SQLiteVectorStore::open(db_path)?;
        let mut jieba = Jieba::new();
        let mut dynamic_vocab = FxHashSet::default();
        for w in ckpt.dynamic_vocab {
            jieba.add_word(&w, Some(100_000), None);
            dynamic_vocab.insert(w);
        }
        let stop_set: FxHashSet<&'static str> = FUNC_STOP.iter().copied().collect();
        Ok(Self {
            engine: ckpt.engine,
            sensory: ckpt.sensory,
            bezier_bank: ckpt.bezier_bank,
            store,
            jieba,
            stop_set,
            dynamic_vocab,
            space_sense_map: ckpt.space_sense_map,
            total_ingested: ckpt.total_ingested,
            sculpted_count: ckpt.sculpted_count,
            sqlite_only_count: ckpt.sqlite_only_count,
            sensory_veto_splits: ckpt.sensory_veto_splits,
        })
    }
}
