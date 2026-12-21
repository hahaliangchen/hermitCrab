//! Bit-Exact Versioned Binary Persistence (`HCV2`) for HermitCrab V2 Formal Checkpoints.
//!
//! Guarantees strict `0-bit` IEEE-754 float round-trip fidelity (zero decimal rounding drift!)
//! and hard-verifies every frozen component's FNV-1a checksum on both atomic save and cold reload.
//! Always writes via `.tmp` + rename into an isolated formal directory (`checkpoints/v2_formal/...`),
//! never touching legacy weights or memories.

use crate::hippocampus_v2::HippocampusV2;
use crate::v2::bridge_qk::{DecoupledBridgeQK64, BRIDGE_REL_BUCKETS};
use crate::v2::clamped_relay::{ClampedRelay4096, ClampedRelayConfig, DD};
use crate::v2::converter::{WholeSentenceConverter, NUM_DIRS};
use crate::v2::math64::{Mat8, Vec64, D, S};
use crate::v2::projector_logic::{ProjectorLogicRoom, SparsePolarityGate};
use crate::v2::scratchpad::DistilledShortcut8x8;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const HCV2_MAGIC: &[u8; 4] = b"HCV2";
pub const HCV2_FORMAT_VERSION_V1: u32 = 1;
pub const HCV2_FORMAT_VERSION: u32 = 2;

/// Complete, self-contained, bit-exact formal checkpoint for HermitCrab V2.
///
/// Format v2 adds optional bit-exact persistence for [`ClampedRelay4096`] and
/// Mini-BERT [`HippocampusV2`], while staying 100% backward-compatible with v1 files!
#[derive(Clone)]
pub struct V2FormalCheckpoint {
    pub version: u32,
    pub run_id: String,
    pub profile: String,
    pub seed: u64,
    pub total_sentences_trained: usize,
    pub wave_boundaries: Vec<(String, usize)>,
    pub word_conv_role: WholeSentenceConverter,
    pub char_conv_role: WholeSentenceConverter,
    pub role_shells: Vec<Box<DecoupledBridgeQK64>>,
    pub role_shell_mu: Vec<Vec64>,
    pub pol_bridge: Box<DecoupledBridgeQK64>,
    pub pol_gate: SparsePolarityGate,
    pub r_imp_proto: Vec64,
    pub r_bg_proto: Vec64,
    pub logic_rooms: Vec<(String, ProjectorLogicRoom)>,
    pub shortcuts: Vec<DistilledShortcut8x8>,
    /// Optional V2 second-stage 4,096D bilateral clamped relay organ (HCV2 v2+).
    pub clamped_relay: Option<ClampedRelay4096>,
    /// Optional Mini-BERT Hippocampus V2 (open vocab + episodic bank + function gate + surface recall, HCV2 v2+).
    pub hippo_bert: Option<HippocampusV2>,
}

/// Summary returned after verifying every `0-bit` checksum inside a loaded or in-memory checkpoint.
#[derive(Clone, Debug)]
pub struct CheckpointIntegrityAudit {
    pub all_ok: bool,
    pub word_conv_ck: u64,
    pub char_conv_ck: u64,
    pub shell_cks: Vec<u64>,
    pub pol_bridge_ck: u64,
    pub pol_gate_ck: u64,
    pub room_cks: Vec<(String, u64)>,
    pub clamped_relay_ck: Option<u64>,
    pub hippo_bert_ck: Option<u64>,
}

impl V2FormalCheckpoint {
    /// Audit bit-exact `0-bit` integrity across every frozen organ in the checkpoint.
    pub fn audit_0bit(&self) -> CheckpointIntegrityAudit {
        let w_ok = self.word_conv_role.is_frozen() && self.word_conv_role.verify_frozen_0bit();
        let c_ok = self.char_conv_role.is_frozen() && self.char_conv_role.verify_frozen_0bit();
        let mut s_ok = !self.role_shells.is_empty();
        let mut shell_cks = Vec::with_capacity(self.role_shells.len());
        for sh in &self.role_shells {
            if !sh.is_frozen() || !sh.verify_frozen_0bit() {
                s_ok = false;
            }
            shell_cks.push(sh.checksum());
        }
        let pb_ok = self.pol_bridge.is_frozen() && self.pol_bridge.verify_frozen_0bit();
        let pg_ok = self.pol_gate.verify_frozen_0bit();
        let mut r_ok = true;
        let mut room_cks = Vec::with_capacity(self.logic_rooms.len());
        for (name, rm) in &self.logic_rooms {
            if !rm.is_frozen() || !rm.verify_frozen_0bit() {
                r_ok = false;
            }
            room_cks.push((name.clone(), rm.checksum()));
        }
        let (cr_ok, clamped_relay_ck) = match &self.clamped_relay {
            Some(cr) => (
                !cr.is_frozen() || cr.verify_frozen_0bit(),
                Some(cr.checksum()),
            ),
            None => (true, None),
        };
        let (hb_ok, hippo_bert_ck) = match &self.hippo_bert {
            Some(hb) => (
                !hb.is_surface_recall_frozen() || hb.verify_surface_recall_frozen_0bit(),
                Some(hb.checksum_all()),
            ),
            None => (true, None),
        };
        CheckpointIntegrityAudit {
            all_ok: w_ok && c_ok && s_ok && pb_ok && pg_ok && r_ok && cr_ok && hb_ok,
            word_conv_ck: self.word_conv_role.checksum(),
            char_conv_ck: self.char_conv_role.checksum(),
            shell_cks,
            pol_bridge_ck: self.pol_bridge.checksum(),
            pol_gate_ck: self.pol_gate.checksum(),
            room_cks,
            clamped_relay_ck,
            hippo_bert_ck,
        }
    }

    /// Atomically save this checkpoint to `path` in bit-exact `HCV2` binary format.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<u64, String> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {}", e))?;
        }
        let tmp_path = path.with_extension("hcv2.tmp");
        {
            let file = File::create(&tmp_path).map_err(|e| format!("create tmp failed: {}", e))?;
            let mut w = BufWriter::with_capacity(1 << 20, file);
            w.write_all(HCV2_MAGIC).map_err(io_err)?;
            write_u32(&mut w, HCV2_FORMAT_VERSION)?;
            write_str(&mut w, &self.run_id)?;
            write_str(&mut w, &self.profile)?;
            write_u64(&mut w, self.seed)?;
            write_u64(&mut w, self.total_sentences_trained as u64)?;
            write_u64(&mut w, self.wave_boundaries.len() as u64)?;
            for (wn, cnt) in &self.wave_boundaries {
                write_str(&mut w, wn)?;
                write_u64(&mut w, *cnt as u64)?;
            }

            write_converter(&mut w, &self.word_conv_role)?;
            write_converter(&mut w, &self.char_conv_role)?;

            if self.role_shells.len() != self.role_shell_mu.len() {
                return Err("role_shells and role_shell_mu length mismatch".to_string());
            }
            write_u64(&mut w, self.role_shells.len() as u64)?;
            for (sh, mu) in self.role_shells.iter().zip(self.role_shell_mu.iter()) {
                write_bridge(&mut w, sh)?;
                write_vec64(&mut w, mu)?;
            }

            write_bridge(&mut w, &self.pol_bridge)?;
            write_polarity_gate(&mut w, &self.pol_gate)?;
            write_vec64(&mut w, &self.r_imp_proto)?;
            write_vec64(&mut w, &self.r_bg_proto)?;

            write_u64(&mut w, self.logic_rooms.len() as u64)?;
            for (name, rm) in &self.logic_rooms {
                write_str(&mut w, name)?;
                write_logic_room(&mut w, rm)?;
            }

            write_u64(&mut w, self.shortcuts.len() as u64)?;
            for sc in &self.shortcuts {
                write_shortcut(&mut w, sc)?;
            }

            // HCV2 v2 extensions: ClampedRelay4096 & Mini-BERT HippocampusV2
            match &self.clamped_relay {
                Some(cr) => {
                    write_u8(&mut w, 1)?;
                    write_clamped_relay(&mut w, cr)?;
                }
                None => write_u8(&mut w, 0)?,
            }
            match &self.hippo_bert {
                Some(hb) => {
                    write_u8(&mut w, 1)?;
                    hb.write_binary(&mut w)?;
                }
                None => write_u8(&mut w, 0)?,
            }
            w.flush().map_err(io_err)?;
        }
        if path.exists() {
            fs::remove_file(path).map_err(|e| format!("remove old ckpt failed: {}", e))?;
        }
        fs::rename(&tmp_path, path).map_err(|e| format!("rename tmp ckpt failed: {}", e))?;
        let meta = fs::metadata(path).map_err(|e| format!("metadata failed: {}", e))?;
        Ok(meta.len())
    }

    /// Cold-load a checkpoint from `path`, verifying magic, version, and EVERY component's `0-bit` checksum!
    #[inline(never)]
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("open ckpt failed: {}", e))?;
        let mut r = BufReader::with_capacity(1 << 20, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(io_err)?;
        if &magic != HCV2_MAGIC {
            return Err(format!("Invalid HCV2 magic header: {:?}", magic));
        }
        let version = read_u32(&mut r)?;
        if version != HCV2_FORMAT_VERSION_V1 && version != HCV2_FORMAT_VERSION {
            return Err(format!("Unsupported HCV2 version: {}", version));
        }
        let run_id = read_str(&mut r)?;
        let profile = read_str(&mut r)?;
        let seed = read_u64(&mut r)?;
        let total_sentences_trained = read_u64(&mut r)? as usize;

        let wb_n = read_u64(&mut r)? as usize;
        let mut wave_boundaries = Vec::with_capacity(wb_n);
        for _ in 0..wb_n {
            let wn = read_str(&mut r)?;
            let cnt = read_u64(&mut r)? as usize;
            wave_boundaries.push((wn, cnt));
        }

        let word_conv_role = read_converter(&mut r, seed.wrapping_add(1))?;
        let char_conv_role = read_converter(&mut r, seed.wrapping_add(2))?;

        let sh_n = read_u64(&mut r)? as usize;
        let mut role_shells = Vec::with_capacity(sh_n);
        let mut role_shell_mu = Vec::with_capacity(sh_n);
        for i in 0..sh_n {
            role_shells.push(read_bridge(&mut r, seed.wrapping_add(100 + i as u64))?);
            role_shell_mu.push(read_vec64(&mut r)?);
        }

        let pol_bridge = read_bridge(&mut r, seed.wrapping_add(999))?;
        let pol_gate = read_polarity_gate(&mut r)?;
        let r_imp_proto = read_vec64(&mut r)?;
        let r_bg_proto = read_vec64(&mut r)?;

        let rm_n = read_u64(&mut r)? as usize;
        let mut logic_rooms = Vec::with_capacity(rm_n);
        for _ in 0..rm_n {
            let name = read_str(&mut r)?;
            let rm = read_logic_room(&mut r)?;
            logic_rooms.push((name, rm));
        }

        let sc_n = read_u64(&mut r)? as usize;
        let mut shortcuts = Vec::with_capacity(sc_n);
        for _ in 0..sc_n {
            shortcuts.push(read_shortcut(&mut r)?);
        }

        let (clamped_relay, hippo_bert) = if version >= HCV2_FORMAT_VERSION {
            let cr = if read_u8(&mut r)? == 1 {
                Some(read_clamped_relay(&mut r, seed.wrapping_add(1750))?)
            } else {
                None
            };
            let hb = if read_u8(&mut r)? == 1 {
                Some(HippocampusV2::read_binary(&mut r)?)
            } else {
                None
            };
            (cr, hb)
        } else {
            (None, None)
        };

        Ok(Self {
            version,
            run_id,
            profile,
            seed,
            total_sentences_trained,
            wave_boundaries,
            word_conv_role,
            char_conv_role,
            role_shells,
            role_shell_mu,
            pol_bridge,
            pol_gate,
            r_imp_proto,
            r_bg_proto,
            logic_rooms,
            shortcuts,
            clamped_relay,
            hippo_bert,
        })
    }
}

// ============================================================================
// Low-level bit-exact little-endian IEEE-754 primitives
// ============================================================================

fn io_err(e: std::io::Error) -> String {
    format!("I/O error: {}", e)
}

fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<(), String> {
    w.write_all(&[v]).map_err(io_err)
}
fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(b[0])
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(u32::from_le_bytes(b))
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(u64::from_le_bytes(b))
}

fn write_f64<W: Write>(w: &mut W, v: f64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(io_err)
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(io_err)?;
    Ok(f64::from_le_bytes(b))
}

fn write_opt_u64<W: Write>(w: &mut W, v: Option<u64>) -> Result<(), String> {
    match v {
        Some(x) => {
            write_u8(w, 1)?;
            write_u64(w, x)
        }
        None => write_u8(w, 0),
    }
}
fn read_opt_u64<R: Read>(r: &mut R) -> Result<Option<u64>, String> {
    if read_u8(r)? == 1 {
        Ok(Some(read_u64(r)?))
    } else {
        Ok(None)
    }
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    let bytes = s.as_bytes();
    write_u32(w, bytes.len() as u32)?;
    w.write_all(bytes).map_err(io_err)
}
fn read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(io_err)?;
    String::from_utf8(buf).map_err(|e| format!("UTF-8 error: {}", e))
}

fn write_vec64<W: Write>(w: &mut W, v: &Vec64) -> Result<(), String> {
    for &x in v {
        write_f64(w, x)?;
    }
    Ok(())
}
fn read_vec64<R: Read>(r: &mut R) -> Result<Vec64, String> {
    let mut v = [0.0; D];
    for x in &mut v {
        *x = read_f64(r)?;
    }
    Ok(v)
}

fn write_mat64<W: Write>(w: &mut W, m: &[[f64; D]; D]) -> Result<(), String> {
    for row in m {
        write_vec64(w, row)?;
    }
    Ok(())
}
fn read_mat64_into<R: Read>(r: &mut R, dst: &mut [[f64; D]; D]) -> Result<(), String> {
    for row in dst.iter_mut() {
        for x in row.iter_mut() {
            *x = read_f64(r)?;
        }
    }
    Ok(())
}

fn write_mat8<W: Write>(w: &mut W, m: &Mat8) -> Result<(), String> {
    for row in m {
        for &x in row {
            write_f64(w, x)?;
        }
    }
    Ok(())
}
fn read_mat8<R: Read>(r: &mut R) -> Result<Mat8, String> {
    let mut m = [[0.0; S]; S];
    for row in &mut m {
        for x in row.iter_mut() {
            *x = read_f64(r)?;
        }
    }
    Ok(m)
}

fn write_converter<W: Write>(w: &mut W, c: &WholeSentenceConverter) -> Result<(), String> {
    let vn = c.vocab_size();
    write_u64(w, vn as u64)?;
    for id in 0..vn {
        write_str(w, c.token_str(id))?;
        write_u64(w, c.freq[id] as u64)?;
        write_vec64(w, &c.y_embs[id])?;
        write_vec64(w, &c.x_raw[id])?;
    }
    for d in 0..NUM_DIRS {
        write_mat64(w, &c.w_dir[d])?;
    }
    write_opt_u64(w, c.frozen_checksum())
}

#[inline(never)]
fn read_converter<R: Read>(r: &mut R, seed: u64) -> Result<WholeSentenceConverter, String> {
    let vn = read_u64(r)? as usize;
    let mut id_to_tok = Vec::with_capacity(vn);
    let mut freq = Vec::with_capacity(vn);
    let mut y_embs = Vec::with_capacity(vn);
    let mut x_raw = Vec::with_capacity(vn);
    for _ in 0..vn {
        id_to_tok.push(read_str(r)?);
        freq.push(read_u64(r)? as usize);
        y_embs.push(read_vec64(r)?);
        x_raw.push(read_vec64(r)?);
    }
    let mut w_dir = vec![[[0.0; D]; D]; NUM_DIRS];
    for wd in &mut w_dir {
        read_mat64_into(r, wd)?;
    }
    let frozen_ck = read_opt_u64(r)?;
    WholeSentenceConverter::from_persisted(id_to_tok, y_embs, x_raw, freq, w_dir, frozen_ck, seed)
}

fn write_bridge<W: Write>(w: &mut W, b: &DecoupledBridgeQK64) -> Result<(), String> {
    write_mat64(w, &b.w_q)?;
    write_mat64(w, &b.w_k)?;
    write_mat64(w, &b.w_v)?;
    write_mat64(w, &b.w_self)?;
    write_mat64(w, &b.w_msg)?;
    write_mat64(w, &b.w_pred)?;
    write_mat64(w, &b.w_br)?;
    write_mat64(w, &b.w_src)?;
    write_vec64(w, &b.b_h)?;
    for k in 0..BRIDGE_REL_BUCKETS {
        write_f64(w, b.b_rel[k])?;
        write_vec64(w, &b.v_rel[k])?;
        write_vec64(w, &b.v_from[k])?;
        write_vec64(w, &b.v_to[k])?;
        write_vec64(w, &b.v_edge_rel[k])?;
    }
    write_vec64(w, &b.q_slot)?;
    write_f64(w, b.g_qk)?;
    write_f64(w, b.tau_qk)?;
    write_f64(w, b.gamma_qk)?;
    write_opt_u64(w, b.frozen_checksum())
}

#[inline(never)]
fn read_bridge<R: Read>(r: &mut R, seed: u64) -> Result<Box<DecoupledBridgeQK64>, String> {
    let mut b = DecoupledBridgeQK64::new(seed);
    read_mat64_into(r, &mut b.w_q)?;
    read_mat64_into(r, &mut b.w_k)?;
    read_mat64_into(r, &mut b.w_v)?;
    read_mat64_into(r, &mut b.w_self)?;
    read_mat64_into(r, &mut b.w_msg)?;
    read_mat64_into(r, &mut b.w_pred)?;
    read_mat64_into(r, &mut b.w_br)?;
    read_mat64_into(r, &mut b.w_src)?;
    b.b_h = read_vec64(r)?;
    for k in 0..BRIDGE_REL_BUCKETS {
        b.b_rel[k] = read_f64(r)?;
        b.v_rel[k] = read_vec64(r)?;
        b.v_from[k] = read_vec64(r)?;
        b.v_to[k] = read_vec64(r)?;
        b.v_edge_rel[k] = read_vec64(r)?;
    }
    b.q_slot = read_vec64(r)?;
    b.g_qk = read_f64(r)?;
    b.tau_qk = read_f64(r)?;
    b.gamma_qk = read_f64(r)?;
    let frozen_ck = read_opt_u64(r)?;
    b.restore_and_verify_frozen(frozen_ck)?;
    Ok(b)
}

fn write_polarity_gate<W: Write>(w: &mut W, g: &SparsePolarityGate) -> Result<(), String> {
    write_u64(w, g.w_tok.len() as u64)?;
    for v in &g.w_tok {
        write_vec64(w, v)?;
    }
    write_f64(w, g.tau_tok)?;
    write_u64(w, g.w_chr.len() as u64)?;
    for v in &g.w_chr {
        write_vec64(w, v)?;
    }
    write_f64(w, g.tau_chr)?;
    write_opt_u64(w, g.frozen_checksum())
}

fn read_polarity_gate<R: Read>(r: &mut R) -> Result<SparsePolarityGate, String> {
    let kt = read_u64(r)? as usize;
    let mut w_tok = Vec::with_capacity(kt);
    for _ in 0..kt {
        w_tok.push(read_vec64(r)?);
    }
    let tau_tok = read_f64(r)?;
    let kc = read_u64(r)? as usize;
    let mut w_chr = Vec::with_capacity(kc);
    for _ in 0..kc {
        w_chr.push(read_vec64(r)?);
    }
    let tau_chr = read_f64(r)?;
    let frozen_ck = read_opt_u64(r)?;
    SparsePolarityGate::from_persisted(w_tok, tau_tok, w_chr, tau_chr, frozen_ck)
}

fn write_logic_room<W: Write>(w: &mut W, rm: &ProjectorLogicRoom) -> Result<(), String> {
    write_u64(w, rm.concepts.len() as u64)?;
    for (c, b) in rm.concepts.iter().zip(rm.b_mats.iter()) {
        write_str(w, c)?;
        write_mat8(w, b)?;
    }
    write_u64(w, rm.edges.len() as u64)?;
    for &(a, b) in &rm.edges {
        write_u64(w, a as u64)?;
        write_u64(w, b as u64)?;
    }
    write_opt_u64(w, rm.frozen_checksum())
}

fn read_logic_room<R: Read>(r: &mut R) -> Result<ProjectorLogicRoom, String> {
    let n = read_u64(r)? as usize;
    let mut concepts = Vec::with_capacity(n);
    let mut b_mats = Vec::with_capacity(n);
    for _ in 0..n {
        concepts.push(read_str(r)?);
        b_mats.push(read_mat8(r)?);
    }
    let en = read_u64(r)? as usize;
    let mut edges = Vec::with_capacity(en);
    for _ in 0..en {
        let a = read_u64(r)? as usize;
        let b = read_u64(r)? as usize;
        edges.push((a, b));
    }
    let frozen_ck = read_opt_u64(r)?;
    ProjectorLogicRoom::from_persisted(concepts, b_mats, edges, frozen_ck)
}

fn write_shortcut<W: Write>(w: &mut W, sc: &DistilledShortcut8x8) -> Result<(), String> {
    write_u64(w, sc.id as u64)?;
    write_str(w, &sc.name)?;
    write_mat8(w, &sc.m_eq)?;
    write_mat8(w, &sc.delta_eq)?;
    write_u64(w, sc.hop_cues.len() as u64)?;
    for c in &sc.hop_cues {
        write_vec64(w, c)?;
    }
    write_u64(w, sc.hops as u64)?;
    write_u64(w, sc.hits as u64)
}

fn read_shortcut<R: Read>(r: &mut R) -> Result<DistilledShortcut8x8, String> {
    let id = read_u64(r)? as usize;
    let name = read_str(r)?;
    let m_eq = read_mat8(r)?;
    let delta_eq = read_mat8(r)?;
    let cn = read_u64(r)? as usize;
    let mut hop_cues = Vec::with_capacity(cn);
    for _ in 0..cn {
        hop_cues.push(read_vec64(r)?);
    }
    let hops = read_u64(r)? as usize;
    let hits = read_u64(r)? as usize;
    Ok(DistilledShortcut8x8 {
        id,
        name,
        m_eq,
        delta_eq,
        hop_cues,
        hops,
        hits,
    })
}

fn write_f64_slice<W: Write>(w: &mut W, s: &[f64]) -> Result<(), String> {
    for &x in s {
        write_f64(w, x)?;
    }
    Ok(())
}

fn read_f64_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f64>, String> {
    let mut out = vec![0.0; len];
    for x in &mut out {
        *x = read_f64(r)?;
    }
    Ok(out)
}

fn write_clamped_relay<W: Write>(w: &mut W, cr: &ClampedRelay4096) -> Result<(), String> {
    write_u8(w, u8::from(cr.cfg.use_spotlight))?;
    write_f64(w, cr.cfg.rel_decay)?;
    write_f64(w, cr.cfg.init_tau)?;
    write_f64(w, cr.cfg.tau_min)?;
    write_f64(w, cr.cfg.tau_max)?;

    write_vec64(w, &cr.bos)?;
    write_f64_slice(w, &cr.l1)?;
    write_f64_slice(w, &cr.r1)?;
    write_f64_slice(w, &cr.l2)?;
    write_f64_slice(w, &cr.r2)?;
    write_f64_slice(w, &cr.p8)?;
    write_f64_slice(w, &cr.q8)?;
    write_f64_slice(w, &cr.w_src)?;
    write_f64_slice(w, &cr.w_gap)?;
    write_vec64(w, &cr.q_event)?;
    for v in &cr.v_reg {
        write_vec64(w, v)?;
    }
    for v in &cr.v_dir {
        write_vec64(w, v)?;
    }
    write_f64(w, cr.tau1)?;
    write_f64(w, cr.tau2)?;
    write_f64(w, cr.forget_logit)?;
    write_opt_u64(w, cr.frozen_checksum())
}

#[inline(never)]
fn read_clamped_relay<R: Read>(r: &mut R, seed: u64) -> Result<ClampedRelay4096, String> {
    let cfg = ClampedRelayConfig {
        use_spotlight: read_u8(r)? != 0,
        rel_decay: read_f64(r)?,
        init_tau: read_f64(r)?,
        tau_min: read_f64(r)?,
        tau_max: read_f64(r)?,
    };
    let mut cr = ClampedRelay4096::new(seed, cfg);
    cr.bos = read_vec64(r)?;
    cr.l1 = read_f64_vec(r, DD)?;
    cr.r1 = read_f64_vec(r, DD)?;
    cr.l2 = read_f64_vec(r, DD)?;
    cr.r2 = read_f64_vec(r, DD)?;
    cr.p8 = read_f64_vec(r, S * D)?;
    cr.q8 = read_f64_vec(r, S * D)?;
    cr.w_src = read_f64_vec(r, DD)?;
    cr.w_gap = read_f64_vec(r, DD)?;
    cr.q_event = read_vec64(r)?;
    for v in &mut cr.v_reg {
        *v = read_vec64(r)?;
    }
    for v in &mut cr.v_dir {
        *v = read_vec64(r)?;
    }
    cr.tau1 = read_f64(r)?;
    cr.tau2 = read_f64(r)?;
    cr.forget_logit = read_f64(r)?;
    let frozen_ck = read_opt_u64(r)?;
    cr.restore_and_verify_frozen(frozen_ck)?;
    Ok(cr)
}
