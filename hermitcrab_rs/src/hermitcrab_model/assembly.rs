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

/// 单步 3D 连线下潜/推理记录（既可直观可视化，又便于闭环精确反哺与未来连线方程抽取）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HopKind {
    DirectTrajectory,
    AscentToMixed,
    DescentIntoChild,
    Se3CrossRoomBridge,
    B1RoleVectorBridge,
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
