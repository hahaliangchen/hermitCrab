//! `SE(3)` 刚体空间拼装（点/边/面）、显式 3D 下潜连线轨迹（`DescentTrace`）与相对方程组守卫（`EquationGuardPhi`）。
//!
//! 对齐 `docs/HERMITCRAB_MODEL_DESIGN.md` 第零、七节：
//! 1. **空间拼装（点/边/面）**：
//!    - 只共享 1 颗星（`Point`）：只做跨星系唤醒，绝不硬拼；
//!    - 共享 2 颗一致星（`Edge`）或 `>= 3` 颗非共线一致星（`Face`）：解出严格刚体平移+旋转 `SE(3)` 变换，
//!      把两个局部 3D 星座对齐到同一个临时相对空间里统一推理（绝不改写原房坐标）；
//!    - 共享星相对距离失配：判为 `Drifted` 并拒拼。
//! 2. **显式 3D 下潜连线轨迹 `DescentTrace`**：
//!    - 完整记录每一步「从哪颗星 → 跳向哪颗星、相对 3D 位移 `delta_3d`、局部激活度与步骤类型」，
//!      既便于直观观测和未来从连线族抽取几何方程，又为闭环验证后的精确局部反哺提供精确坐标清单。
//! 3. **相对方程组前提守卫 `EquationGuardPhi`**：
//!    - 显式检查每项前提守卫（轨迹连贯、顺序自洽、海马体核验通过），任意前提破损立刻报出具体破损项并拒写记忆。

use crate::hermitcrab_model::galaxy_room::{dist3, dot3, norm3, normalize3, sub3, GalaxyRoom3D};
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssemblyGrade {
    Isolated,
    Point,
    Edge,
    Face,
    Drifted,
}

#[derive(Debug, Clone, Copy)]
pub struct Se3Transform {
    pub rot: [[f64; 3]; 3],
    pub trans: [f64; 3],
}

#[allow(dead_code)]
impl Se3Transform {
    pub fn identity() -> Self {
        Self {
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            trans: [0.0, 0.0, 0.0],
        }
    }

    #[inline]
    pub fn apply_point(&self, p: &[f64; 3]) -> [f64; 3] {
        [
            self.rot[0][0] * p[0] + self.rot[0][1] * p[1] + self.rot[0][2] * p[2] + self.trans[0],
            self.rot[1][0] * p[0] + self.rot[1][1] * p[1] + self.rot[1][2] * p[2] + self.trans[1],
            self.rot[2][0] * p[0] + self.rot[2][1] * p[1] + self.rot[2][2] * p[2] + self.trans[2],
        ]
    }

    #[inline]
    #[allow(dead_code)]
    pub fn rotate_vec(&self, v: &[f64; 3]) -> [f64; 3] {
        [
            self.rot[0][0] * v[0] + self.rot[0][1] * v[1] + self.rot[0][2] * v[2],
            self.rot[1][0] * v[0] + self.rot[1][1] * v[1] + self.rot[1][2] * v[2],
            self.rot[2][0] * v[0] + self.rot[2][1] * v[1] + self.rot[2][2] * v[2],
        ]
    }

    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        let mut rot = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rot[i][j] = self.rot[i][0] * rhs.rot[0][j]
                    + self.rot[i][1] * rhs.rot[1][j]
                    + self.rot[i][2] * rhs.rot[2][j];
            }
        }
        let r_t = self.rotate_vec(&rhs.trans);
        Self {
            rot,
            trans: [
                r_t[0] + self.trans[0],
                r_t[1] + self.trans[1],
                r_t[2] + self.trans[2],
            ],
        }
    }

    #[inline]
    pub fn inverse(&self) -> Self {
        let rt = [
            [self.rot[0][0], self.rot[1][0], self.rot[2][0]],
            [self.rot[0][1], self.rot[1][1], self.rot[2][1]],
            [self.rot[0][2], self.rot[1][2], self.rot[2][2]],
        ];
        let inv_t = [
            -(rt[0][0] * self.trans[0] + rt[0][1] * self.trans[1] + rt[0][2] * self.trans[2]),
            -(rt[1][0] * self.trans[0] + rt[1][1] * self.trans[1] + rt[1][2] * self.trans[2]),
            -(rt[2][0] * self.trans[0] + rt[2][1] * self.trans[1] + rt[2][2] * self.trans[2]),
        ];
        Self {
            rot: rt,
            trans: inv_t,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Se3AssemblyReport {
    pub room_a: usize,
    pub room_b: usize,
    pub shared_stars: Vec<String>,
    pub grade: AssemblyGrade,
    pub max_residual: f64,
    pub transform_b_to_a: Option<Se3Transform>,
}

#[inline]
fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// 由两个正交右手局部标架 `(e1, e2, e3)` 构造严格 `SO(3)` 旋转矩阵 `R = [a1 a2 a3] * [b1 b2 b3]^T`。
fn rot_from_frames(fa: &[[f64; 3]; 3], fb: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = fa[0][i] * fb[0][j] + fa[1][i] * fb[1][j] + fa[2][i] * fb[2][j];
        }
    }
    r
}

fn build_frame_from_two_dirs(u_raw: [f64; 3], v_raw: [f64; 3]) -> [[f64; 3]; 3] {
    let e1 = normalize3(u_raw);
    let proj = dot3(&v_raw, &e1);
    let v_orth = [
        v_raw[0] - proj * e1[0],
        v_raw[1] - proj * e1[1],
        v_raw[2] - proj * e1[2],
    ];
    let e2 = if norm3(&v_orth) > 1e-6 {
        normalize3(v_orth)
    } else {
        // 退化共线时确定性选一条与 e1 正交的辅助轴
        let aux = if e1[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize3(cross3(&e1, &aux))
    };
    let e3 = cross3(&e1, &e2);
    [e1, e2, e3]
}

/// 评估两间 3D 星座房的 `SE(3)` 刚体拼装等级（零修改原房坐标）：
/// - `0` 共享星：`Isolated`
/// - `1` 共享星：`Point`（只唤醒不硬拼！）
/// - `2` 共享星：验证间距一致后求刚体 `SE(3)` 对齐（`Edge`），失配报 `Drifted`
/// - `>= 3` 共享星：选最宽非共线三元组构造刚体 `SE(3)` 变换并检验全部共享星残差（`Face` / `Drifted`）
pub fn assess_se3_assembly(
    room_a: &GalaxyRoom3D,
    room_b: &GalaxyRoom3D,
    tol: f64,
) -> Se3AssemblyReport {
    let mut shared: Vec<String> = room_a
        .names
        .iter()
        .filter(|w| room_b.contains_word(w))
        .cloned()
        .collect();
    shared.sort();

    if shared.is_empty() {
        return Se3AssemblyReport {
            room_a: room_a.id,
            room_b: room_b.id,
            shared_stars: shared,
            grade: AssemblyGrade::Isolated,
            max_residual: f64::INFINITY,
            transform_b_to_a: None,
        };
    }
    if shared.len() == 1 {
        return Se3AssemblyReport {
            room_a: room_a.id,
            room_b: room_b.id,
            shared_stars: shared,
            grade: AssemblyGrade::Point,
            max_residual: 0.0,
            transform_b_to_a: None,
        };
    }

    let pts_a: Vec<[f64; 3]> = shared.iter().map(|w| room_a.coord_of(w).unwrap()).collect();
    let pts_b: Vec<[f64; 3]> = shared.iter().map(|w| room_b.coord_of(w).unwrap()).collect();

    if shared.len() == 2 {
        let da = dist3(&pts_a[0], &pts_a[1]);
        let db = dist3(&pts_b[0], &pts_b[1]);
        let diff = (da - db).abs();
        if diff > tol || da < 1e-6 || db < 1e-6 {
            return Se3AssemblyReport {
                room_a: room_a.id,
                room_b: room_b.id,
                shared_stars: shared,
                grade: AssemblyGrade::Drifted,
                max_residual: diff,
                transform_b_to_a: None,
            };
        }
        let va = room_a.vel_of(&shared[0]).unwrap_or([0.0, 1.0, 0.0]);
        let vb = room_b.vel_of(&shared[0]).unwrap_or([0.0, 1.0, 0.0]);
        let fa = build_frame_from_two_dirs(sub3(&pts_a[1], &pts_a[0]), va);
        let fb = build_frame_from_two_dirs(sub3(&pts_b[1], &pts_b[0]), vb);
        let rot = rot_from_frames(&fa, &fb);
        let mut tf = Se3Transform {
            rot,
            trans: [0.0; 3],
        };
        let rb0 = tf.apply_point(&pts_b[0]);
        tf.trans = sub3(&pts_a[0], &rb0);
        let res = dist3(&tf.apply_point(&pts_b[0]), &pts_a[0])
            .max(dist3(&tf.apply_point(&pts_b[1]), &pts_a[1]));
        return Se3AssemblyReport {
            room_a: room_a.id,
            room_b: room_b.id,
            shared_stars: shared,
            grade: if res <= tol {
                AssemblyGrade::Edge
            } else {
                AssemblyGrade::Drifted
            },
            max_residual: res,
            transform_b_to_a: if res <= tol { Some(tf) } else { None },
        };
    }

    // >= 3 共享星：选面积最大的非共线三元组定刚体标架，验证全部共享星最大欧氏残差
    let m = shared.len();
    let mut best_tri = (0usize, 1usize, 2usize);
    let mut best_area = -1.0f64;
    for i in 0..m {
        for j in (i + 1)..m {
            for k in (j + 1)..m {
                let c = cross3(&sub3(&pts_a[j], &pts_a[i]), &sub3(&pts_a[k], &pts_a[i]));
                let area = norm3(&c);
                if area > best_area {
                    best_area = area;
                    best_tri = (i, j, k);
                }
            }
        }
    }
    let (i0, i1, i2) = best_tri;
    let fa = build_frame_from_two_dirs(sub3(&pts_a[i1], &pts_a[i0]), sub3(&pts_a[i2], &pts_a[i0]));
    let fb = build_frame_from_two_dirs(sub3(&pts_b[i1], &pts_b[i0]), sub3(&pts_b[i2], &pts_b[i0]));
    let rot = rot_from_frames(&fa, &fb);
    let mut tf = Se3Transform {
        rot,
        trans: [0.0; 3],
    };
    let rb0 = tf.apply_point(&pts_b[i0]);
    tf.trans = sub3(&pts_a[i0], &rb0);

    let mut max_res = 0.0f64;
    for k in 0..m {
        let r = dist3(&tf.apply_point(&pts_b[k]), &pts_a[k]);
        if r > max_res {
            max_res = r;
        }
    }
    let grade = if max_res <= tol {
        if best_area > 1e-4 {
            AssemblyGrade::Face
        } else {
            AssemblyGrade::Edge
        }
    } else {
        AssemblyGrade::Drifted
    };
    Se3AssemblyReport {
        room_a: room_a.id,
        room_b: room_b.id,
        shared_stars: shared,
        grade,
        max_residual: max_res,
        transform_b_to_a: if matches!(grade, AssemblyGrade::Face | AssemblyGrade::Edge) {
            Some(tf)
        } else {
            None
        },
    }
}

/// 在已通过 `SE(3)` 边/面刚体拼装的两间房构成的临时联合 3D 空间里，经联合力学拉扯主动发现的全新跨房关系。
/// （原两间房均保持 0-bit 冻结不动，严格排除单锚点 `Point` 拼装与单房已有旧共现！）
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AssembledJointRelation {
    pub room_a: usize,
    pub room_b: usize,
    /// 按有向接力顺序展开的刚体拼装房链（2 房为 `[A, B]`，3 房以上为 `[A, B, C, ...]`）。
    pub room_path: Vec<usize>,
    pub from_star: String,
    pub to_star: String,
    pub via_anchors: Vec<String>,
    pub initial_dist: f64,
    pub pulled_dist: f64,
    pub dipole_align: f64,
    pub delta_3d: [f64; 3],
}

/// 主动找关系（通道 1：拼装空间联合拉扯）：
/// 将已通过 `Edge/Face` 刚体 `SE(3)` 校验的两间房 `(room_a, room_b)` 展开到同一临时 3D 相对空间，
/// 钉住共享接口锚点并沿跨锚传递流做 40 步联合 3D 力学拉扯与偶极对齐，
/// 自动发现原本从未在任何单房共现过的潜伏跨房关系 `u (∈ A\B) → v (∈ B\A)`（或反向 `B\A → A\B`）。
pub fn discover_joint_space_relations(
    room_a: &GalaxyRoom3D,
    room_b: &GalaxyRoom3D,
    report: &Se3AssemblyReport,
    r0_vocab: &FxHashSet<String>,
) -> Vec<AssembledJointRelation> {
    if !matches!(report.grade, AssemblyGrade::Edge | AssemblyGrade::Face) {
        return Vec::new();
    }
    let Some(tf) = report.transform_b_to_a else {
        return Vec::new();
    };
    let anchor_set: FxHashSet<&str> = report.shared_stars.iter().map(|s| s.as_str()).collect();
    if anchor_set.len() < 2 {
        return Vec::new();
    }

    // 1. 将 room_a 与经 SE(3) 变换后的 room_b 放入同一临时 3D 空间（绝不修改原房 1 比特！）
    let mut joint_pos: FxHashMap<String, [f64; 3]> = FxHashMap::default();
    let mut joint_vel: FxHashMap<String, [f64; 3]> = FxHashMap::default();
    for (w, &id) in &room_a.id_of {
        joint_pos.insert(w.clone(), room_a.pos[id]);
        joint_vel.insert(w.clone(), room_a.vel[id]);
    }
    for (w, &id) in &room_b.id_of {
        if !joint_pos.contains_key(w) {
            joint_pos.insert(w.clone(), tf.apply_point(&room_b.pos[id]));
            joint_vel.insert(w.clone(), tf.rotate_vec(&room_b.vel[id]));
        }
    }
    let init_pos = joint_pos.clone();

    // 2. 在两个方向上分别收集经由共享锚点连通的有向传递对 `(u -> v)`（u 与 v 均不在 R_0 且从未同房共现！）
    let collect_dir = |src_rm: &GalaxyRoom3D,
                           dst_rm: &GalaxyRoom3D,
                           src_id: usize,
                           dst_id: usize|
     -> Vec<(String, String, Vec<String>, usize, usize)> {
        let mut upstream_to_anchors: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
        for s in &src_rm.sents {
            for i in 0..s.len() {
                let u = &s[i];
                if r0_vocab.contains(u)
                    || anchor_set.contains(u.as_str())
                    || dst_rm.contains_word(u)
                {
                    continue;
                }
                for j in (i + 1)..s.len() {
                    if anchor_set.contains(s[j].as_str()) {
                        upstream_to_anchors
                            .entry(u.clone())
                            .or_default()
                            .insert(s[j].clone());
                    }
                }
            }
        }
        let mut anchor_to_downstream: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
        for s in &dst_rm.sents {
            for i in 0..s.len() {
                if !anchor_set.contains(s[i].as_str()) {
                    continue;
                }
                for j in (i + 1)..s.len() {
                    let v = &s[j];
                    if r0_vocab.contains(v)
                        || anchor_set.contains(v.as_str())
                        || src_rm.contains_word(v)
                    {
                        continue;
                    }
                    anchor_to_downstream
                        .entry(s[i].clone())
                        .or_default()
                        .insert(v.clone());
                }
            }
        }
        let mut pairs: Vec<(String, String, Vec<String>, usize, usize)> = Vec::new();
        for (u, u_ancs) in &upstream_to_anchors {
            let mut v_map: FxHashMap<String, Vec<String>> = FxHashMap::default();
            for anc in u_ancs {
                if let Some(vs) = anchor_to_downstream.get(anc) {
                    for v in vs {
                        let e = v_map.entry(v.clone()).or_default();
                        if !e.contains(anc) {
                            e.push(anc.clone());
                        }
                    }
                }
            }
            for (v, mut via) in v_map {
                via.sort();
                // 至少经由 2 颗一致 SE(3) 锚点支撑（或整套 Edge/Face 刚体接口连通），严防单锚点假传递！
                if via.len() >= 2 {
                    pairs.push((u.clone(), v, via, src_id, dst_id));
                }
            }
        }
        pairs
    };

    let mut cand_pairs = collect_dir(room_a, room_b, room_a.id, room_b.id);
    cand_pairs.extend(collect_dir(room_b, room_a, room_b.id, room_a.id));
    if cand_pairs.is_empty() {
        return Vec::new();
    }

    // 3. 在临时联合 3D 空间里钉住共享锚点，对有向跨房传递对做 40 步联合 3D 力学拉扯 + 偶极流向对齐！
    for _ in 0..40 {
        let mut dp: FxHashMap<String, [f64; 3]> = FxHashMap::default();
        let mut dv: FxHashMap<String, [f64; 3]> = FxHashMap::default();
        for (u, v, via, _, _) in &cand_pairs {
            let (Some(&pu), Some(&pv), Some(&vu)) =
                (joint_pos.get(u), joint_pos.get(v), joint_vel.get(u))
            else {
                continue;
            };
            // 拉扯力：沿共享锚点桥将下游星与上游星拉近至作用半径内（同时把上游偶极顺向对齐到下游星）
            let diff = sub3(&pv, &pu);
            let d = norm3(&diff).max(1e-8);
            let dir = [diff[0] / d, diff[1] / d, diff[2] / d];
            let strength = (0.045 * (via.len() as f64).min(3.0)).min(0.12);
            if d > 0.85 {
                let pull = strength * (d - 0.85);
                let eu = dp.entry(u.clone()).or_insert([0.0; 3]);
                eu[0] += pull * dir[0];
                eu[1] += pull * dir[1];
                eu[2] += pull * dir[2];
                let ev = dp.entry(v.clone()).or_insert([0.0; 3]);
                ev[0] -= pull * dir[0];
                ev[1] -= pull * dir[1];
                ev[2] -= pull * dir[2];
            }
            let align_err = [dir[0] - vu[0], dir[1] - vu[1], dir[2] - vu[2]];
            let evu = dv.entry(u.clone()).or_insert([0.0; 3]);
            evu[0] += 0.08 * align_err[0];
            evu[1] += 0.08 * align_err[1];
            evu[2] += 0.08 * align_err[2];
        }
        for (w, g) in dp {
            if anchor_set.contains(w.as_str()) {
                continue;
            }
            if let Some(p) = joint_pos.get_mut(&w) {
                p[0] += g[0];
                p[1] += g[1];
                p[2] += g[2];
            }
        }
        for (w, g) in dv {
            if let Some(v) = joint_vel.get_mut(&w) {
                v[0] += g[0];
                v[1] += g[1];
                v[2] += g[2];
                *v = normalize3(*v);
            }
        }
    }

    // 4. 筛选真正被联合空间拉近且偶极方向自洽的新跨房关系！
    let mut out = Vec::new();
    for (u, v, via, ra_id, rb_id) in cand_pairs {
        let (Some(&p0u), Some(&p0v), Some(&pu), Some(&pv), Some(&vu)) = (
            init_pos.get(&u),
            init_pos.get(&v),
            joint_pos.get(&u),
            joint_pos.get(&v),
            joint_vel.get(&u),
        ) else {
            continue;
        };
        let d0 = dist3(&p0u, &p0v);
        let d1 = dist3(&pu, &pv);
        let delta = sub3(&pv, &pu);
        let dir = normalize3(delta);
        let align = dot3(&normalize3(vu), &dir);
        if d1 < d0 && d1 <= 2.25 && align >= 0.25 {
            out.push(AssembledJointRelation {
                room_a: ra_id,
                room_b: rb_id,
                room_path: vec![ra_id, rb_id],
                from_star: u,
                to_star: v,
                via_anchors: via,
                initial_dist: d0,
                pulled_dist: d1,
                dipole_align: align,
                delta_3d: delta,
            });
        }
    }
    out.sort_by(|a, b| {
        b.via_anchors
            .len()
            .cmp(&a.via_anchors.len())
            .then_with(|| a.pulled_dist.total_cmp(&b.pulled_dist))
    });
    out
}

/// 主动找关系（通道 1 升级：3 房及以上 `SE(3)` 链式连通块统一展开 + 多房联合 3D 力学拉扯，“三生万物”）：
/// - 仅沿已过 `Edge/Face` 刚体 `SE(3)` 校验的边（严禁单锚点 `Point` 或 `Drifted` 入图！）按连通块展开；
/// - 复合刚体群变换 `T_{r -> root} = T_{parent -> root} ∘ T_{r -> parent}` 将 `>= 3` 间房投影进同一临时 3D 相对空间（原冻结房严格 `0-bit` 不动！）；
/// - 内置闭环刚体一致性守卫（若存在环路且非树边共享锚点落点偏差 `> max_loop_tol`，直接拦截扭曲边，绝不污染统一坐标系）；
/// - 沿无环多房链（每跳均须 `>= 2` 颗共享刚体锚点支撑）收集从未同房共现的跨 `3..=max_room_hops+1` 房传递对，钉住全部接口锚点做 40 步联合 3D 力学拉扯与偶极对齐！
pub fn discover_multihop_joint_space_relations(
    rooms: &[GalaxyRoom3D],
    assemblies: &[Se3AssemblyReport],
    r0_vocab: &FxHashSet<String>,
    max_room_hops: usize,
    max_loop_tol: f64,
) -> Vec<AssembledJointRelation> {
    if max_room_hops < 2 || assemblies.is_empty() {
        return Vec::new();
    }

    // 1. 构建仅含刚体 Edge/Face 边的邻接表（先逐边自检共享锚点真实存在且刚体残差 <= max_loop_tol，再按精度优先排序防劣质边污染 BFS 树！）
    let mut adj: FxHashMap<usize, Vec<(usize, Se3Transform, Vec<String>, f64)>> =
        FxHashMap::default();
    for rep in assemblies {
        if !matches!(rep.grade, AssemblyGrade::Edge | AssemblyGrade::Face) {
            continue;
        }
        let Some(tf_b_to_a) = rep.transform_b_to_a else {
            continue;
        };
        if rep.shared_stars.len() < 2
            || rep.room_a >= rooms.len()
            || rep.room_b >= rooms.len()
        {
            continue;
        }
        let edge_consistent = rep.shared_stars.iter().all(|a| {
            match (rooms[rep.room_a].coord_of(a), rooms[rep.room_b].coord_of(a)) {
                (Some(pa), Some(pb)) => dist3(&pa, &tf_b_to_a.apply_point(&pb)) <= max_loop_tol,
                _ => false,
            }
        });
        if !edge_consistent {
            continue;
        }
        adj.entry(rep.room_a).or_default().push((
            rep.room_b,
            tf_b_to_a,
            rep.shared_stars.clone(),
            rep.max_residual,
        ));
        adj.entry(rep.room_b).or_default().push((
            rep.room_a,
            tf_b_to_a.inverse(),
            rep.shared_stars.clone(),
            rep.max_residual,
        ));
    }
    if adj.len() < 3 {
        return Vec::new();
    }
    for list in adj.values_mut() {
        list.sort_by(|a, b| a.3.total_cmp(&b.3).then_with(|| a.0.cmp(&b.0)));
    }

    let mut all_nodes: Vec<usize> = adj.keys().copied().collect();
    all_nodes.sort_unstable();
    let mut visited_comp: FxHashSet<usize> = FxHashSet::default();
    let mut all_out: Vec<AssembledJointRelation> = Vec::new();
    let max_comp_rooms = 16usize;

    // 2. 逐连通块展开统一临时 3D 相对空间（仅处理规模 >= 3 的刚体拼装块）
    for &seed_root in &all_nodes {
        if visited_comp.contains(&seed_root) {
            continue;
        }
        // BFS 展开局部刚体树并记录每间房到 `seed_root` 的复合 `SE(3)` 变换
        let mut tf_to_root: FxHashMap<usize, Se3Transform> = FxHashMap::default();
        let mut depth_of: FxHashMap<usize, usize> = FxHashMap::default();
        let mut comp_rooms: Vec<usize> = Vec::new();
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        tf_to_root.insert(seed_root, Se3Transform::identity());
        depth_of.insert(seed_root, 0);
        visited_comp.insert(seed_root);
        queue.push_back(seed_root);

        while let Some(u) = queue.pop_front() {
            comp_rooms.push(u);
            let du = depth_of[&u];
            if du >= max_room_hops || comp_rooms.len() >= max_comp_rooms {
                continue;
            }
            if let Some(nbs) = adj.get(&u) {
                for (v, tf_v_to_u, _, _) in nbs {
                    if !tf_to_root.contains_key(v) && !visited_comp.contains(v) {
                        if comp_rooms.len() + queue.len() >= max_comp_rooms {
                            break;
                        }
                        let tf_v_to_root = tf_to_root[&u].compose(tf_v_to_u);
                        tf_to_root.insert(*v, tf_v_to_root);
                        depth_of.insert(*v, du + 1);
                        visited_comp.insert(*v);
                        queue.push_back(*v);
                    }
                }
            }
        }
        if comp_rooms.len() < 3 {
            continue;
        }

        // 3. 闭环刚体一致性守卫：只保留在统一 3D 空间内共享锚点严格对齐（<= max_loop_tol）的无扭曲边！
        let mut consistent_adj: FxHashMap<usize, Vec<(usize, Vec<String>)>> = FxHashMap::default();
        let mut interface_anchors: FxHashSet<String> = FxHashSet::default();
        for &u in &comp_rooms {
            let tf_u = tf_to_root[&u];
            if let Some(nbs) = adj.get(&u) {
                for (v, _, shared, _) in nbs {
                    let Some(&tf_v) = tf_to_root.get(v) else {
                        continue;
                    };
                    let mut loop_ok = true;
                    for a in shared {
                        match (rooms[u].coord_of(a), rooms[*v].coord_of(a)) {
                            (Some(pu), Some(pv)) => {
                                let gu = tf_u.apply_point(&pu);
                                let gv = tf_v.apply_point(&pv);
                                if dist3(&gu, &gv) > max_loop_tol {
                                    loop_ok = false;
                                    break;
                                }
                            }
                            _ => {
                                loop_ok = false;
                                break;
                            }
                        }
                    }
                    if loop_ok {
                        consistent_adj
                            .entry(u)
                            .or_default()
                            .push((*v, shared.clone()));
                        for a in shared {
                            interface_anchors.insert(a.clone());
                        }
                    }
                }
            }
        }

        // 4. 将全部一致房展开到同一临时 3D 空间（零修改原房 1 比特！）
        let mut joint_pos: FxHashMap<String, [f64; 3]> = FxHashMap::default();
        let mut joint_vel: FxHashMap<String, [f64; 3]> = FxHashMap::default();
        for &rid in &comp_rooms {
            let tf = tf_to_root[&rid];
            let rm = &rooms[rid];
            for (w, &id) in &rm.id_of {
                if !joint_pos.contains_key(w) {
                    joint_pos.insert(w.clone(), tf.apply_point(&rm.pos[id]));
                    joint_vel.insert(w.clone(), tf.rotate_vec(&rm.vel[id]));
                }
            }
        }
        let init_pos = joint_pos.clone();

        // 5. 预计算每间房内的严格有向词序可达表 `intra_out[rid][x] -> Set<y>`
        let mut intra_out: FxHashMap<usize, FxHashMap<String, FxHashSet<String>>> =
            FxHashMap::default();
        for &rid in &comp_rooms {
            let mut m: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
            for s in &rooms[rid].sents {
                for i in 0..s.len() {
                    if r0_vocab.contains(&s[i]) {
                        continue;
                    }
                    for j in (i + 1)..s.len() {
                        if r0_vocab.contains(&s[j]) || s[i] == s[j] {
                            continue;
                        }
                        m.entry(s[i].clone()).or_default().insert(s[j].clone());
                    }
                }
            }
            intra_out.insert(rid, m);
        }

        // 6. 沿无环多房链（>= 3 间房，且每一跳均须 >= 2 颗一致刚体锚点支撑）收集全新多跳传递对 `(u -> v)`
        type MultiCand = (String, String, Vec<String>, Vec<usize>);
        let mut best_cand: FxHashMap<(String, String), MultiCand> = FxHashMap::default();
        let max_cands_per_comp = 256usize;

        for &r_start in &comp_rooms {
            let rm_start = &rooms[r_start];
            let Some(start_out) = intra_out.get(&r_start) else {
                continue;
            };
            let mut start_words: Vec<String> = start_out.keys().cloned().collect();
            start_words.sort();

            for u in start_words {
                if r0_vocab.contains(&u) {
                    continue;
                }
                // DFS 状态：(当前房路径, 进入当前房的活跃星集合, 累计桥接锚点列表)
                let mut stack: Vec<(Vec<usize>, Vec<String>, Vec<String>)> =
                    vec![(vec![r_start], vec![u.clone()], Vec::new())];
                let mut expansions = 0usize;

                while let Some((path, active_in_cur, via_so_far)) = stack.pop() {
                    expansions += 1;
                    if expansions > 96 || best_cand.len() >= max_cands_per_comp {
                        break;
                    }
                    let r_cur = *path.last().unwrap();
                    let cur_out = intra_out.get(&r_cur);
                    // 计算在当前房内从 `active_in_cur` 沿正向词序可达的全部星（含活跃星自身）
                    let mut reached_cur: FxHashSet<String> =
                        active_in_cur.iter().cloned().collect();
                    if let Some(co) = cur_out {
                        for a in &active_in_cur {
                            if let Some(ys) = co.get(a) {
                                for y in ys {
                                    reached_cur.insert(y.clone());
                                }
                            }
                        }
                    }

                    // 当已跨过 >= 3 间房时，记录落在当前终房且受 >= 2 颗入房锚点正向支撑的全新下游星 `v`
                    if path.len() >= 3 {
                        if let Some(co) = cur_out {
                            let mut support_cnt: FxHashMap<String, usize> = FxHashMap::default();
                            for a in &active_in_cur {
                                if let Some(ys) = co.get(a) {
                                    for y in ys {
                                        *support_cnt.entry(y.clone()).or_insert(0) += 1;
                                    }
                                }
                            }
                            for (v, scnt) in support_cnt {
                                if scnt < 2
                                    || v == u
                                    || r0_vocab.contains(&v)
                                    || rm_start.contains_word(&v)
                                {
                                    continue;
                                }
                                let key = (u.clone(), v.clone());
                                let replace = best_cand
                                    .get(&key)
                                    .map(|old| {
                                        path.len() < old.3.len()
                                            || (path.len() == old.3.len()
                                                && via_so_far.len() > old.2.len())
                                    })
                                    .unwrap_or(true);
                                if replace {
                                    best_cand.insert(
                                        key,
                                        (u.clone(), v, via_so_far.clone(), path.clone()),
                                    );
                                }
                            }
                        }
                    }

                    // 继续向下一间未访问的刚体邻居推进（严格要求 >= 2 颗共享接口锚点可达！）
                    if path.len() <= max_room_hops {
                        if let Some(nbs) = consistent_adj.get(&r_cur) {
                            for (r_next, shared) in nbs {
                                if path.contains(r_next) {
                                    continue;
                                }
                                // 源词 `u` 不应本身就躺在下一间房里（防绕远路把已有同房/2房关系拉成假3房！）
                                if rooms[*r_next].contains_word(&u) {
                                    continue;
                                }
                                let mut via_edge: Vec<String> = shared
                                    .iter()
                                    .filter(|a| reached_cur.contains(*a))
                                    .cloned()
                                    .collect();
                                via_edge.sort();
                                via_edge.dedup();
                                if via_edge.len() < 2 {
                                    continue;
                                }
                                let mut next_path = path.clone();
                                next_path.push(*r_next);
                                let mut next_via = via_so_far.clone();
                                for a in &via_edge {
                                    if !next_via.contains(a) {
                                        next_via.push(a.clone());
                                    }
                                }
                                stack.push((next_path, via_edge, next_via));
                            }
                        }
                    }
                }
            }
        }

        if best_cand.is_empty() {
            continue;
        }
        let mut cand_list: Vec<MultiCand> = best_cand.into_values().collect();
        cand_list.sort_by(|a, b| {
            a.3.len()
                .cmp(&b.3.len())
                .then_with(|| b.2.len().cmp(&a.2.len()))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });

        // 7. 在统一的 N 房临时 3D 空间里钉住全部共享接口锚点，做 40 步饱和短程多房联合力学拉扯！
        //    （饱和拉力 `(d - 0.85).min(1.25)` + 单步限幅 `0.12`，严防远端 4 跳星的巨大弹性力把源星弹射越过中间 3 跳星！）
        for _ in 0..40 {
            let mut dp: FxHashMap<String, [f64; 3]> = FxHashMap::default();
            for (u, v, via, path) in &cand_list {
                let (Some(&pu), Some(&pv)) = (joint_pos.get(u), joint_pos.get(v)) else {
                    continue;
                };
                let diff = sub3(&pv, &pu);
                let d = norm3(&diff).max(1e-8);
                let dir = [diff[0] / d, diff[1] / d, diff[2] / d];
                let hop_decay = 1.0 / ((path.len().saturating_sub(1).max(1)) as f64).sqrt();
                let strength = (0.045 * (via.len() as f64).min(4.0) * hop_decay).min(0.11);
                if d > 0.85 {
                    let pull = strength * (d - 0.85).min(1.25);
                    let eu = dp.entry(u.clone()).or_insert([0.0; 3]);
                    eu[0] += pull * dir[0];
                    eu[1] += pull * dir[1];
                    eu[2] += pull * dir[2];
                    let ev = dp.entry(v.clone()).or_insert([0.0; 3]);
                    ev[0] -= pull * dir[0];
                    ev[1] -= pull * dir[1];
                    ev[2] -= pull * dir[2];
                }
            }
            for (w, mut g) in dp {
                if interface_anchors.contains(&w) {
                    continue;
                }
                let gn = norm3(&g);
                if gn > 0.12 {
                    let s = 0.12 / gn;
                    g = [g[0] * s, g[1] * s, g[2] * s];
                }
                if let Some(p) = joint_pos.get_mut(&w) {
                    p[0] += g[0];
                    p[1] += g[1];
                    p[2] += g[2];
                }
            }
        }

        // 8. 收割真正被 N 房统一空间拉近且沿链偶极平行移动自洽的跨多房新关系！
        //    （允许 3~5 房刚体链在 3D 空间中自然弯折：核验首房偶极顺流射向首跳锚点、终房入房锚点偶极顺流射向终星 `v`，零平均稀释！）
        for (u, v, via, path) in cand_list {
            let (Some(&p0u), Some(&p0v), Some(&pu), Some(&pv)) = (
                init_pos.get(&u),
                init_pos.get(&v),
                joint_pos.get(&u),
                joint_pos.get(&v),
            ) else {
                continue;
            };
            let d0 = dist3(&p0u, &p0v);
            let d1 = dist3(&pu, &pv);
            let delta = sub3(&pv, &pu);
            let ra_id = path[0];
            let rb_id = *path.last().unwrap();
            let start_align = joint_vel
                .get(&u)
                .map(|vu| {
                    let nu = normalize3(*vu);
                    via.iter()
                        .filter(|a| rooms[ra_id].contains_word(a))
                        .filter_map(|a| init_pos.get(a))
                        .map(|pa| dot3(&nu, &normalize3(sub3(pa, &p0u))))
                        .fold(-1.0f64, f64::max)
                })
                .unwrap_or(0.0);
            let end_align = via
                .iter()
                .filter(|a| rooms[rb_id].contains_word(a))
                .filter_map(|a| Some((init_pos.get(a)?, joint_vel.get(a)?)))
                .map(|(pa, va)| dot3(&normalize3(*va), &normalize3(sub3(&p0v, pa))))
                .fold(-1.0f64, f64::max);
            let align = start_align.min(end_align);
            if d1 < d0 && d1 <= 2.60 && align >= 0.25 {
                all_out.push(AssembledJointRelation {
                    room_a: ra_id,
                    room_b: rb_id,
                    room_path: path,
                    from_star: u,
                    to_star: v,
                    via_anchors: via,
                    initial_dist: d0,
                    pulled_dist: d1,
                    dipole_align: align,
                    delta_3d: delta,
                });
            }
        }
    }

    all_out.sort_by(|a, b| {
        a.room_path
            .len()
            .cmp(&b.room_path.len())
            .then_with(|| b.via_anchors.len().cmp(&a.via_anchors.len()))
            .then_with(|| a.pulled_dist.total_cmp(&b.pulled_dist))
    });
    all_out
}

/// 单步 3D 连线下潜/推理记录（既可直观可视化，又便于闭环精确反哺与未来连线方程抽取）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HopKind {
    DirectTrajectory,
    AscentToMixed,
    DescentIntoChild,
    Se3CrossRoomBridge,
    AssembledJointDiscovery,
    B1RoleVectorBridge,
    B1LatentRoleBridge,
    LocalQkDynamicMove,
    CrossDomainAnalogy,
    GenericHubAxis,
    HippocampusDraftVerify,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct DescentHop {
    pub room_id: usize,
    pub from_star: String,
    pub to_star: String,
    pub delta_3d: [f64; 3],
    pub activation: f64,
    pub distance: f64,
    pub kind: HopKind,
}

#[derive(Debug, Clone, Default)]
pub struct DescentTrace {
    pub hops: Vec<DescentHop>,
}

impl DescentTrace {
    pub fn push(&mut self, hop: DescentHop) {
        self.hops.push(hop);
    }

    pub fn summary(&self) -> Vec<String> {
        self.hops
            .iter()
            .map(|h| {
                format!(
                    "{:?}@R{}({}->{} Δ=[{:.2},{:.2},{:.2}] act={:.2})",
                    h.kind,
                    h.room_id,
                    h.from_star,
                    h.to_star,
                    h.delta_3d[0],
                    h.delta_3d[1],
                    h.delta_3d[2],
                    h.activation
                )
            })
            .collect()
    }
}

/// 相对方程组前提守卫（可逐项查错、破损即拒写记忆）。
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct EquationGuardPhi {
    pub trajectory_coherent: bool,
    pub order_consistent: bool,
    pub closed_loop_verified: bool,
    pub violation_energy: f64,
    pub failed_guards: Vec<String>,
}

impl EquationGuardPhi {
    pub fn evaluate(
        trajectory_coherent: bool,
        order_consistent: bool,
        closed_loop_verified: bool,
    ) -> Self {
        let mut failed = Vec::new();
        let mut energy = 0.0f64;
        if !trajectory_coherent {
            failed.push("trajectory_coherent".to_string());
            energy += 1.0;
        }
        if !order_consistent {
            failed.push("order_consistent".to_string());
            energy += 1.0;
        }
        if !closed_loop_verified {
            failed.push("closed_loop_verified".to_string());
            energy += 1.0;
        }
        Self {
            trajectory_coherent,
            order_consistent,
            closed_loop_verified,
            violation_energy: energy,
            failed_guards: failed,
        }
    }

    pub fn passed(&self) -> bool {
        self.failed_guards.is_empty() && self.violation_energy == 0.0
    }
}
