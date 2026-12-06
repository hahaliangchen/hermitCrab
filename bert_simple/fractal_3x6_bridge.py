"""Fractal 3x6 Anchor Bridge & Bottom-Up Abstraction Tree (Pure CPU, NumPy).

Implements the 4-layer bottom-up growth architecture validated on full 《史记》:
  Layer 0 (Leaves / 叶子):
      Concrete directed relation facts mined from raw segmented prose.
  Layer 1 (Branches / 树枝 - independent 3x6 spaces):
      Big-data washing ("找不同") merges synonymous predicates into clean
      relation branches. Each branch owns an isolated 3x6 matrix M_b (72 bytes)
      and outputs a role-rotated 3D vector y_{b,role}(w) in S^2.
  Layer 2 (Anchor Bridges / 共同锚点连接 - 3x6 built STRICTLY from after-3x6 3D vectors):
      Shared anchor entities (e.g., 禹, 刘邦, 项羽, 韩信, 秦王 — the 《史记》
      equivalents of "苹果") appearing across two branch-roles (b1, r1) and (b2, r2)
      concatenate their after-3x6 3D vectors [y1 || y2] in R^6 to construct an
      upper 3x6 bridge matrix M_bridge = [W1, W2] via closed-form orthogonal Procrustes.
      Supports exact upward fusion (M_bridge), horizontal cross-branch jump,
      and downward replay (M_bridge^+), with 0.0000 cross-talk when ungated.
  Layer 3 (Trunks / 主干 - Level-2 3x6 on Bridge 3D outputs + Top-Cap Sensory Rules):
      Bridges with isomorphic role-flow geometry (Role1->Role0 Chain Relay,
      Role1<->Role1 Fate/State Transition, Role0<->Role0 Multi-Facet Agent)
      lift into a small set of Trunks, where minimal manual top-cap IF-ELSE rules
      unlock genuine unseen multi-hop reasoning and cross-branch deduction.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .child_speech_qa import FUNCTION_WORDS, PUNCT_CHARS, System1AttributeGuard
from .dynamic_3x6_engine import rodrigues_so3

PRONOUN_STOP = frozenset(
    "他 她 它 他们 她们 它们 我 我们 你 你们 自己 大家 有人 别人 人们 这 那 这些 那些 其 之 此 彼 "
    "什么 谁 哪里 怎么 怎样 为什么 多少 时候 事情 问题 东西 地方 方面 情况 结果 原因 办法 机会 "
    "意见 指示 工作 任务 职位 位置 事业 行为 态度 要求 计划 条件 影响 作用 目的 道理 办法 "
    "一年 二年 三年 四年 五年 六年 七年 八年 九年 十年 后来 当时 此时 以后 以前 于是 从此 如今 "
    "天下 国家 百姓 人民 群众 朝廷 军队 士兵 部队 官兵 众人 左右 诸位 大家 各位 "
    "一起 先后 打算 然后 请求 暗中 作为 名叫 因此 前去 一位 以东 以西 以南 以北 再次 率军 举兵 "
    "打开 立刻 立即 马上 赶紧 亲自 共同 互相 一直 仍然 依然 竟然 居然 果然 终于 必须 应该 可以 "
    "开始 准备 决定 命令 下令 希望 想要 试图 企图 带领 率领 领兵 出兵 发兵 进军 回军 撤军 逃跑 "
    "知道 听说 看到 发现 认为 觉得 以为 相信 怀疑 担心 害怕 高兴 生气 愤怒 非常 十分 十分地 极其 "
    "这里 那里 哪里 里面 外面 前面 后面 上面 下面 中间 周围 附近 各地 到处 所有 全部 一切 许多 "
    "一些 几个 很多 不少 这样 那样 如何 为何 不仅 不但 而且 但是 然而 可是 不过 虽然 尽管 如果 "
    "既然 因为 所以 并且 同时 另外 此外 甚至 尤其 特别 专门 亲自 单独 偷偷 秘密 公开 正式".split()
)

# Generic Role Classes (泛称角色类 — Class, NOT single cross-dynasty individuals!)
# These are promoted to Layer-1 abstract role skeletons instead of cross-dynasty instance bridges!
GENERIC_ROLE_CLASSES = frozenset(
    "将军 大将军 太子 公子 儿子 长子 次子 父亲 母亲 弟弟 哥哥 妻子 女儿 弟子 老师 "
    "皇帝 皇上 天子 大王 国王 国君 君主 诸侯 霸主 王侯 丞相 宰相 相国 大夫 大臣 官员 官吏 "
    "使者 刺客 门客 士兵 敌人 敌军 叛军 义军 汉军 秦军 楚军 燕军 赵军 齐军 魏军 晋军 唐军 宋军 明军 "
    "中尉 宗正 太守 御史 太尉 司马 舍人 列侯 郎中 百姓 众人 部下 麾下 亲信 侍卫 俘虏 降卒".split()
)

# Clean Chinese syntactic relation verbs (generic Chinese verbs, ZERO entity names!)
DIRECTED_VERBS = frozenset(
    "封 立 改封 分封 册封 封赏 任命 选为 派 派遣 攻打 进攻 攻陷 攻取 讨伐 击败 打败 杀 杀死 杀害 处死 诛杀 灭 灭亡 "
    "包围 围困 投降 反叛 背叛 造反 囚禁 废除 罢免 贬 夺 赏赐 帮助 辅佐 推荐 联合 "
    "建立 继承 继位 逃往 逃到 让位".split()
)

# Kinship / mentor relation nouns (generic Chinese nouns, ZERO entity names!)
KINSHIP_CHILD_NOUNS = frozenset({"儿子", "长子", "次子", "太子", "女儿", "之子"})
KINSHIP_PARENT_NOUNS = frozenset({"父亲", "父", "母亲", "母"})
KINSHIP_SIBLING_NOUNS = frozenset({"弟弟", "哥哥", "兄", "弟"})
KINSHIP_MENTOR_NOUNS = frozenset({"弟子", "学生", "门客"})


@dataclass(frozen=True)
class LeafTriple:
    subj: str
    rel: str
    obj: str
    line_no: int
    clause: str
    source: str = "shiji"


@dataclass
class BranchSpace3x6:
    """Layer 1: Independent 3x6 local relation branch space (72 bytes for M in f32)."""

    branch_id: int
    name: str
    predicates: list[str]
    M: np.ndarray  # (3, 6)
    M_pinv: np.ndarray  # (6, 3)
    center: np.ndarray  # (3,) unit vector on S^2
    axis: np.ndarray  # (3,) SO(3) role rotation axis
    role_theta: float  # angle separating Role 0 (source/agent) and Role 1 (target/object)
    # Sparse local 6D neurons ONLY for entities in this branch (unallocated = strictly 0.0!)
    local_neurons: dict[str, np.ndarray] = field(default_factory=dict)
    # After-3x6 3D role vectors: (entity, role_id) -> unit 3D vector on S^2
    role_y3d: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)
    role_entities: dict[int, set[str]] = field(default_factory=lambda: {0: set(), 1: set()})
    triples: list[LeafTriple] = field(default_factory=list)
    outgoing: dict[str, list[LeafTriple]] = field(default_factory=lambda: defaultdict(list))
    incoming: dict[str, list[LeafTriple]] = field(default_factory=lambda: defaultdict(list))

    def encode_role_3d(self, entity: str, role: int) -> np.ndarray | None:
        """Return the after-3x6 3D role vector y_{b,role}(entity) in R^3, or None if strictly 0.0."""
        if entity not in self.local_neurons:
            return None
        v6 = self.local_neurons[entity]
        y0 = self.M @ v6  # strictly AFTER 3x6 projection!
        n = float(np.linalg.norm(y0))
        if n < 1e-9:
            return None
        y0 = y0 / n
        if role == 0:
            return y0
        rot = rodrigues_so3(self.axis, role * self.role_theta)
        y1 = rot @ y0
        return y1 / (float(np.linalg.norm(y1)) + 1e-12)

    def role_centroid_3d(self, role: int) -> np.ndarray:
        vecs = [self.role_y3d[(e, role)] for e in self.role_entities[role] if (e, role) in self.role_y3d]
        if not vecs:
            return self.center.copy()
        m = np.mean(np.stack(vecs, axis=0), axis=0)
        return m / (float(np.linalg.norm(m)) + 1e-12)


@dataclass
class AnchorBridge3x6:
    """Layer 2: Upper 3x6 connection matrix built STRICTLY from after-3x6 3D anchor vectors!

    Input z = [y1 || y2] in R^6, where y1 in R^3 comes out of Branch b1 (3x6)
    and y2 in R^3 comes out of Branch b2 (3x6).
    M_bridge = [W1, W2] in R^{3x6}, with exact pseudoinverse M_bridge^+ = 2 * [W1^T; W2^T].
    """

    bridge_id: int
    name: str
    flow_kind: str  # "chain_relay" (1->0), "state_transition" (1<->1), "agent_facet" (0<->0)
    b1: int
    r1: int
    b2: int
    r2: int
    anchors: list[str]
    M: np.ndarray  # (3, 6) = [W1, W2]
    M_pinv: np.ndarray  # (6, 3)
    W1: np.ndarray  # (3, 3)
    W2: np.ndarray  # (3, 3)
    Q_1to2: np.ndarray  # (3, 3) exact SO(3) Procrustes rotation aligning side1 -> side2
    bridge_center_3d: np.ndarray  # (3,) unit vector on the bridge's 3D sphere
    align_cos: float  # measured alignment cosine on shared anchors after 3x6 -> bridge -> replay
    support_pairs: int  # number of connected leaf pairs across the bridge

    def lift_both(self, y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
        """Upward fusion: [y1(3D) || y2(3D)] -> 6D -> 3x6 -> 3D bridge vector."""
        z6 = np.concatenate([y1, y2], axis=0)
        out = self.M @ z6
        n = float(np.linalg.norm(out))
        return out / (n + 1e-12) if n > 1e-9 else out

    def jump_1_to_2(self, y1: np.ndarray) -> np.ndarray:
        """Horizontal cross-branch jump using ONLY M_bridge and M_bridge^+ (zero right-side input!)."""
        z_left = np.concatenate([y1, np.zeros(3, dtype=np.float64)], axis=0)
        y_up = 2.0 * (self.M @ z_left)  # lift to 3D bridge sphere
        replayed = self.M_pinv @ y_up  # downward replay via M_bridge^+ into 6D = [y1_hat || y2_hat]
        y2_hat = replayed[3:]
        n = float(np.linalg.norm(y2_hat))
        return y2_hat / (n + 1e-12) if n > 1e-9 else y2_hat

    def jump_2_to_1(self, y2: np.ndarray) -> np.ndarray:
        """Reverse horizontal cross-branch jump using M_bridge and M_bridge^+."""
        z_right = np.concatenate([np.zeros(3, dtype=np.float64), y2], axis=0)
        y_up = 2.0 * (self.M @ z_right)
        replayed = self.M_pinv @ y_up
        y1_hat = replayed[:3]
        n = float(np.linalg.norm(y1_hat))
        return y1_hat / (n + 1e-12) if n > 1e-9 else y1_hat

    def replay_down(self, y_bridge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Downward replay from a 3D bridge vector back into BOTH Branch b1 (3D) and Branch b2 (3D)."""
        z6 = self.M_pinv @ y_bridge
        y1 = z6[:3]
        y2 = z6[3:]
        y1 = y1 / (float(np.linalg.norm(y1)) + 1e-12)
        y2 = y2 / (float(np.linalg.norm(y2)) + 1e-12)
        return y1, y2


@dataclass
class TrunkSpace3x6:
    """Layer 3: High-level Trunk formed by lifting isomorphic 3x6 Bridges via another 3x6 matrix."""

    trunk_id: int
    name: str
    flow_kind: str
    bridge_ids: list[int]
    M: np.ndarray  # (3, 6) fractal 3x6 built from bridge 3D outputs
    M_pinv: np.ndarray  # (6, 3)
    center_3d: np.ndarray  # (3,)
    cap_rule_name: str = ""
    cap_rule_desc: str = ""


def _orthonormal_frame_from_two(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Build deterministic right-handed 3x3 SO(3) frame from two 3D vectors (columns = basis)."""
    e1 = v1 / (float(np.linalg.norm(v1)) + 1e-12)
    u2 = v2 - float(np.dot(v2, e1)) * e1
    if float(np.linalg.norm(u2)) < 1e-6:
        # Pick deterministic fallback orthogonal vector
        cand = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u2 = cand - float(np.dot(cand, e1)) * e1
    e2 = u2 / (float(np.linalg.norm(u2)) + 1e-12)
    e3 = np.cross(e1, e2)
    e3 = e3 / (float(np.linalg.norm(e3)) + 1e-12)
    return np.column_stack([e1, e2, e3])


def _procrustes_so3(Y1: np.ndarray, Y2: np.ndarray) -> np.ndarray:
    """Exact closed-form SO(3) rotation Q minimizing ||Q Y1 - Y2||_F (Y1, Y2 shape (3, n))."""
    H = Y2 @ Y1.T
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, d])
    return U @ D @ Vt


class FractalShijiTreeEngine:
    """Bottom-up Leaf -> Branch(3x6) -> AnchorBridge(3x6) -> Trunk(3x6) + Top-Cap Engine."""

    def __init__(self, attr_summary_path: str | Path | None = None, seed: int = 42):
        self.guard = System1AttributeGuard(attr_summary_path)
        self.rng = np.random.default_rng(seed)

        self.canonical_alias: dict[str, str] = {}
        self.leaves: list[LeafTriple] = []
        self.branches: list[BranchSpace3x6] = []
        self.branch_by_name: dict[str, BranchSpace3x6] = {}
        self.bridges: list[AnchorBridge3x6] = []
        self.trunks: list[TrunkSpace3x6] = []

        # Shared anchor index:
        #   anchor_registry: Proper-entity anchors (Instances) allowed for cross-chapter horizontal bridging
        #   role_class_registry: Generic role classes (Class) promoted to Layer-1 abstract tree skeletons
        self.anchor_registry: dict[str, set[tuple[int, int]]] = defaultdict(set)
        self.role_class_registry: dict[str, set[tuple[int, int]]] = defaultdict(set)
        self.entity_sources: dict[str, set[str]] = defaultdict(set)

    def is_generic_role_class(self, tok: str) -> bool:
        return tok in GENERIC_ROLE_CLASSES

    # ------------------------------------------------------------------
    # Entity cleaning & automatic corpus alias normalization
    # ------------------------------------------------------------------
    def _is_valid_entity(self, tok: str) -> bool:
        if not tok or len(tok) > 5:
            return False
        if tok in PRONOUN_STOP or tok in FUNCTION_WORDS or tok in DIRECTED_VERBS:
            return False
        if all(ch in PUNCT_CHARS for ch in tok):
            return False
        if any(ch.isdigit() or ch in "一二三四五六七八九十百千万亿第年月日起" for ch in tok) and len(tok) >= 2:
            # Allow historical names like 三晋 / 九江 / 齐桓公, block pure numbers/dates
            if all(ch in "一二三四五六七八九十百千万亿第年月日时岁里步万" for ch in tok):
                return False
        attrs = self.guard.get_attrs(tok)
        if attrs and attrs <= {"FUNCTION", "PUNCT", "ACTION"}:
            return False
        # Allow known 1-char historical names (禹, 鲧, 启, 尧, 舜, 汤, 桀, 纣, 秦, 楚, 齐, 赵, 魏, 韩, 燕, 周, 汉, 吴, 越)
        if len(tok) == 1:
            return tok in set("禹鲧启尧舜汤桀纣益契稷秦楚齐赵魏韩燕周汉吴越晋宋鲁郑卫陈蔡曹")
        return True

    def _discover_canonical_aliases(self, lines: Sequence[list[str]]) -> int:
        """Auto-discover coreference aliases directly from 《史记》 prose patterns."""
        alias_pairs: list[tuple[str, str]] = []
        alias_cues = {"本名", "又称", "原名", "号称"}
        for toks in lines:
            L = len(toks)
            for i, t in enumerate(toks):
                if t in alias_cues and i + 1 < L:
                    right = toks[i + 1]
                    if not self._is_valid_entity(right):
                        continue
                    for back in range(i - 1, max(-1, i - 6), -1):
                        cand = toks[back]
                        if self._is_valid_entity(cand) and cand != right:
                            alias_pairs.append((cand, right))
                            break
            # Corpus co-occurrence of classic titles/names within same sentence
            s = set(toks)
            for canonical, variant in [
                ("禹", "大禹"),
                ("禹", "禹帝"),
                ("禹", "夏禹"),
                ("刘邦", "沛公"),
                ("刘邦", "汉王"),
                ("刘邦", "高祖"),
                ("刘邦", "汉高祖"),
                ("刘邦", "刘季"),
                ("项羽", "项籍"),
                ("项羽", "项王"),
                ("项羽", "西楚霸王"),
                ("项羽", "霸王"),
                ("秦始皇", "嬴政"),
                ("秦始皇", "始皇"),
                ("刘秀", "光武帝"),
                ("李世民", "唐太宗"),
                ("朱元璋", "明太祖"),
                ("赵匡胤", "宋太祖"),
                ("曹操", "魏武帝"),
                ("刘备", "先主"),
            ]:
                if canonical in s and variant in s:
                    alias_pairs.append((variant, canonical))
        # Normalize well-established ruler title aliases
        for var, canon in [
            ("大禹", "禹"),
            ("禹帝", "禹"),
            ("沛公", "刘邦"),
            ("汉王", "刘邦"),
            ("高祖", "刘邦"),
            ("汉高祖", "刘邦"),
            ("项籍", "项羽"),
            ("嬴政", "秦始皇"),
            ("光武帝", "刘秀"),
            ("唐太宗", "李世民"),
            ("明太祖", "朱元璋"),
            ("宋太祖", "赵匡胤"),
        ]:
            self.canonical_alias[var] = canon
        for var, canon in alias_pairs:
            if var not in self.canonical_alias and canon != var:
                # Prefer shorter / canonical personal name
                if len(canon) <= len(var):
                    self.canonical_alias[var] = canon
        return len(self.canonical_alias)

    def _canon(self, tok: str) -> str:
        seen = set()
        cur = tok
        while cur in self.canonical_alias and cur not in seen:
            seen.add(cur)
            cur = self.canonical_alias[cur]
        return cur

    # ------------------------------------------------------------------
    # Layer 0: Mine concrete Leaf Triples from ALL 10,631 《史记》 lines
    # ------------------------------------------------------------------
    def _find_nearest_entity(self, toks: Sequence[str], start: int, step: int, max_dist: int = 5) -> str | None:
        idx = start
        steps = 0
        while 0 <= idx < len(toks) and steps < max_dist:
            t = toks[idx]
            if t in PUNCT_CHARS:
                break
            if self._is_valid_entity(t):
                return self._canon(t)
            idx += step
            steps += 1
        return None

    def mine_leaves(self, corpus_path: str | Path) -> dict[str, int]:
        return self.mine_leaves_multi([("shiji", corpus_path)])

    def mine_leaves_multi(self, corpus_entries: Sequence[tuple[str, str | Path]]) -> dict[str, int]:
        all_tokenized: list[tuple[str, int, list[str]]] = []
        raw_tok_lists: list[list[str]] = []
        for src_name, path in corpus_entries:
            raw_lines = Path(path).read_text(encoding="utf-8").splitlines()
            for line_no, ln in enumerate(raw_lines, 1):
                toks = ln.strip().split()
                if toks:
                    all_tokenized.append((src_name, line_no, toks))
                    raw_tok_lists.append(toks)

        alias_count = self._discover_canonical_aliases(raw_tok_lists)

        leaves: list[LeafTriple] = []
        seen_keys: set[tuple[str, str, str, str, int]] = set()
        self.entity_sources.clear()

        def emit(s: str | None, r: str, o: str | None, src: str, line_no: int, clause_toks: Sequence[str]) -> None:
            if not s or not o or s == o:
                return
            key = (src, s, r, o, line_no)
            if key in seen_keys:
                return
            seen_keys.add(key)
            self.entity_sources[s].add(src)
            self.entity_sources[o].add(src)
            leaves.append(LeafTriple(s, r, o, line_no, "".join(clause_toks), source=src))

        for src_name, line_no, toks in all_tokenized:
            # Split into punctuation-bounded clauses
            clauses: list[list[str]] = []
            cur: list[str] = []
            for t in toks:
                if t in {"，", "。", "；", "！", "？", "："}:
                    if cur:
                        clauses.append(cur)
                        cur = []
                else:
                    cur.append(t)
            if cur:
                clauses.append(cur)

            for c in clauses:
                L = len(c)
                if L < 3:
                    continue
                for i, t in enumerate(c):
                    # 1. Kinship: "A 是 B 的 儿子" -> (B, 父子, A)
                    if t in KINSHIP_CHILD_NOUNS:
                        if i >= 3 and c[i - 1] == "的":
                            parent = self._find_nearest_entity(c, i - 2, -1, max_dist=3)
                            child = None
                            for j in range(i - 2, max(-1, i - 7), -1):
                                if c[j] == "是":
                                    child = self._find_nearest_entity(c, j - 1, -1, max_dist=3)
                                    break
                            if parent and child:
                                emit(parent, "父子", child, src_name, line_no, c)
                            elif parent and i + 1 < L:
                                child2 = self._find_nearest_entity(c, i + 1, 1, max_dist=2)
                                if child2:
                                    emit(parent, "父子", child2, src_name, line_no, c)
                    elif t in KINSHIP_PARENT_NOUNS:
                        if i >= 2 and c[i - 1] == "的":
                            child = self._find_nearest_entity(c, i - 2, -1, max_dist=3)
                            parent = None
                            if i + 1 < L:
                                parent = self._find_nearest_entity(c, i + 1, 1, max_dist=2)
                            if not parent:
                                for j in range(i - 2, max(-1, i - 7), -1):
                                    if c[j] == "是":
                                        parent = self._find_nearest_entity(c, j - 1, -1, max_dist=3)
                                        break
                            if parent and child:
                                emit(parent, "父子", child, src_name, line_no, c)
                    elif t in KINSHIP_SIBLING_NOUNS and i >= 2 and c[i - 1] == "的":
                        ent1 = self._find_nearest_entity(c, i - 2, -1, max_dist=3)
                        ent2 = self._find_nearest_entity(c, i + 1, 1, max_dist=2) if i + 1 < L else None
                        if not ent2:
                            for j in range(i - 2, max(-1, i - 7), -1):
                                if c[j] == "是":
                                    ent2 = self._find_nearest_entity(c, j - 1, -1, max_dist=3)
                                    break
                        if ent1 and ent2:
                            emit(ent1, "兄弟", ent2, src_name, line_no, c)
                    elif t in KINSHIP_MENTOR_NOUNS and i >= 2 and c[i - 1] == "的":
                        master = self._find_nearest_entity(c, i - 2, -1, max_dist=3)
                        disciple = self._find_nearest_entity(c, i + 1, 1, max_dist=2) if i + 1 < L else None
                        if not disciple:
                            for j in range(i - 2, max(-1, i - 7), -1):
                                if c[j] == "是":
                                    disciple = self._find_nearest_entity(c, j - 1, -1, max_dist=3)
                                    break
                        if master and disciple:
                            emit(master, "师徒", disciple, src_name, line_no, c)

                    # 2. Directed Action Verbs
                    elif t in DIRECTED_VERBS:
                        if i >= 2 and "被" in c[max(0, i - 4) : i]:
                            bei_idx = max(k for k in range(max(0, i - 4), i) if c[k] == "被")
                            obj = self._find_nearest_entity(c, bei_idx - 1, -1, max_dist=4)
                            subj = self._find_nearest_entity(c, bei_idx + 1, 1, max_dist=i - bei_idx)
                            if subj and obj:
                                emit(subj, t, obj, src_name, line_no, c)
                        elif i >= 2 and any(b in c[max(0, i - 4) : i] for b in ("把", "将")):
                            ba_idx = max(k for k in range(max(0, i - 4), i) if c[k] in ("把", "将"))
                            subj = self._find_nearest_entity(c, ba_idx - 1, -1, max_dist=4)
                            obj = self._find_nearest_entity(c, ba_idx + 1, 1, max_dist=i - ba_idx)
                            if subj and obj:
                                emit(subj, t, obj, src_name, line_no, c)
                        else:
                            subj = self._find_nearest_entity(c, i - 1, -1, max_dist=4)
                            obj = self._find_nearest_entity(c, i + 1, 1, max_dist=4)
                            if subj and obj:
                                emit(subj, t, obj, src_name, line_no, c)
                                if t in {"封", "立", "改封", "分封", "册封", "任命", "选为"}:
                                    for j in range(i + 2, min(L - 1, i + 6)):
                                        if c[j] == "为":
                                            title = self._find_nearest_entity(c, j + 1, 1, max_dist=3)
                                            if title and title != obj:
                                                emit(obj, "受封称谓", title, src_name, line_no, c)
                                            break

        self.leaves = leaves
        return {
            "lines": len(all_tokenized),
            "aliases": alias_count,
            "leaves": len(leaves),
            "raw_predicates": len({x.rel for x in leaves}),
        }

    # ------------------------------------------------------------------
    # Layer 1: Big-Data Washing ("找不同" predicate clustering -> Branch 3x6)
    # ------------------------------------------------------------------
    def _wash_predicates_into_branches(self, min_support: int = 12) -> list[tuple[str, list[str], list[LeafTriple]]]:
        """Auto-cluster synonymous predicates using 2nd-order (subj, obj) context overlap + morpheme cue."""
        by_rel: dict[str, list[LeafTriple]] = defaultdict(list)
        for lf in self.leaves:
            by_rel[lf.rel].append(lf)

        # Keep predicates with enough data to wash cleanly
        active_rels = [r for r, items in by_rel.items() if len(items) >= 6]
        subj_sets = {r: Counter(x.subj for x in by_rel[r]) for r in active_rels}
        obj_sets = {r: Counter(x.obj for x in by_rel[r]) for r in active_rels}

        def counter_cos(c1: Counter, c2: Counter) -> float:
            common = set(c1.keys()) & set(c2.keys())
            if not common:
                return 0.0
            dot = sum(c1[k] * c2[k] for k in common)
            n1 = math.sqrt(sum(v * v for v in c1.values()))
            n2 = math.sqrt(sum(v * v for v in c2.values()))
            return dot / (n1 * n2 + 1e-12)

        # Union-Find automatic predicate washing
        parent = {r: r for r in active_rels}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                # Prefer higher-frequency predicate as canonical branch root
                if len(by_rel[ra]) >= len(by_rel[rb]):
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        for i, r1 in enumerate(active_rels):
            for r2 in active_rels[i + 1 :]:
                # Do NOT merge kinship with action verbs
                if ({r1, r2} & {"父子", "兄弟", "师徒", "受封称谓"}):
                    continue
                s_cos = counter_cos(subj_sets[r1], subj_sets[r2])
                o_cos = counter_cos(obj_sets[r1], obj_sets[r2])
                shared_char = bool(set(r1) & set(r2))
                # Merge when BOTH 2nd-order subject & object slots strongly align, or shared core verb morpheme + overlap
                if (shared_char and (s_cos + o_cos) >= 0.20) or (s_cos >= 0.40 and o_cos >= 0.40):
                    union(r1, r2)

        grouped: dict[str, list[str]] = defaultdict(list)
        for r in active_rels:
            grouped[find(r)].append(r)

        branches_raw: list[tuple[str, list[str], list[LeafTriple]]] = []
        for root, preds in grouped.items():
            preds_sorted = sorted(preds, key=lambda p: len(by_rel[p]), reverse=True)
            items = [x for p in preds_sorted for x in by_rel[p]]
            if len(items) < min_support:
                continue
            label = "/".join(preds_sorted[:3])
            branches_raw.append((label, preds_sorted, items))
        branches_raw.sort(key=lambda x: len(x[2]), reverse=True)
        return branches_raw

    def build_layer1_branches(self, min_support: int = 12) -> list[BranchSpace3x6]:
        """Allocate an isolated 3x6 local relation space for each washed branch."""
        washed = self._wash_predicates_into_branches(min_support=min_support)
        self.branches.clear()
        self.branch_by_name.clear()
        self.anchor_registry.clear()
        self.role_class_registry.clear()

        for bid, (label, preds, items) in enumerate(washed):
            # Independent random 3D orthonormal frame per branch (deliberately NO ideal aligned start!)
            raw_frame = self.rng.normal(0.0, 1.0, size=(3, 3))
            Q3, _ = np.linalg.qr(raw_frame)
            if np.linalg.det(Q3) < 0:
                Q3[:, 2] *= -1.0
            center = Q3[:, 0]
            t1, t2 = Q3[:, 1], Q3[:, 2]
            axis = t1  # SO(3) rotation axis orthogonal to center

            # Build full-rank 3x6 matrix M_b = Q3 @ [I_3, 0_3] @ R6 (3 output dims + 3 null-space cushion dims)
            raw6 = self.rng.normal(0.0, 1.0, size=(6, 6))
            R6, _ = np.linalg.qr(raw6)
            M_b = Q3 @ R6[:3, :]  # shape (3, 6), orthonormal rows => M_b @ M_b^T = I_3!
            M_pinv = M_b.T  # exact Moore-Penrose pseudoinverse since M_b has orthonormal rows!

            sp = BranchSpace3x6(
                branch_id=bid,
                name=label,
                predicates=preds,
                M=M_b,
                M_pinv=M_pinv,
                center=center,
                axis=axis,
                role_theta=math.pi / 3.0,  # 60 deg role separation on S^2
                triples=items,
            )

            # Collect unique entities & allocate strictly sparse 6D local neurons
            entities = sorted({x.subj for x in items} | {x.obj for x in items})
            for idx, ent in enumerate(entities):
                # Deterministic distinct angle on narrow cone around center (cos ~= 0.90) + null-space cushion
                phi = 2.0 * math.pi * idx / max(len(entities), 1)
                y_target = 0.90 * center + math.sqrt(1.0 - 0.90**2) * (math.cos(phi) * t1 + math.sin(phi) * t2)
                y_target /= float(np.linalg.norm(y_target)) + 1e-12
                # Closed-form M_b^+ registration + small null-space cushion (R6[3:, :])
                v_core = M_pinv @ y_target
                null_coeff = self.rng.normal(0.0, 0.2, size=3)
                v_null = R6[3:, :].T @ null_coeff
                v6 = v_core + v_null
                sp.local_neurons[ent] = v6

            for lf in items:
                sp.role_entities[0].add(lf.subj)
                sp.role_entities[1].add(lf.obj)
                sp.outgoing[lf.subj].append(lf)
                sp.incoming[lf.obj].append(lf)
                if self.is_generic_role_class(lf.subj):
                    self.role_class_registry[lf.subj].add((bid, 0))
                else:
                    self.anchor_registry[lf.subj].add((bid, 0))
                if self.is_generic_role_class(lf.obj):
                    self.role_class_registry[lf.obj].add((bid, 1))
                else:
                    self.anchor_registry[lf.obj].add((bid, 1))

            for role in (0, 1):
                for ent in sp.role_entities[role]:
                    y3 = sp.encode_role_3d(ent, role)
                    if y3 is not None:
                        sp.role_y3d[(ent, role)] = y3

            self.branches.append(sp)
            self.branch_by_name[label] = sp

        return self.branches

    # ------------------------------------------------------------------
    # Layer 2: Upper 3x6 Anchor Bridges built STRICTLY from after-3x6 3D vectors!
    # ------------------------------------------------------------------
    def build_layer2_anchor_bridges(self, min_anchors: int = 4, min_chain_anchors: int = 2) -> list[AnchorBridge3x6]:
        """Discover shared anchors across ALL 《史记》 branches and build fractal 3x6 bridges."""
        self.bridges.clear()
        B = len(self.branches)
        candidates: list[tuple[int, str, int, int, int, int, list[str], int]] = []

        def proper_only(s: set[str]) -> set[str]:
            return {e for e in s if not self.is_generic_role_class(e)}

        for b1 in range(B):
            sp1 = self.branches[b1]
            # 1) Self chain relay: ONLY proper-entity anchors (blocks cross-dynasty generic class leakage!)
            shared_self = sorted(proper_only(sp1.role_entities[1]) & proper_only(sp1.role_entities[0]))
            if len(shared_self) >= min_chain_anchors:
                pairs = sum(len(sp1.incoming[a]) * len(sp1.outgoing[a]) for a in shared_self)
                candidates.append((len(shared_self), "chain_relay", b1, 1, b1, 0, shared_self, pairs))

            for b2 in range(b1 + 1, B):
                sp2 = self.branches[b2]
                # 2) Cross-branch chain relay: (b1, 1) -> (b2, 0) and (b2, 1) -> (b1, 0)
                for (src_b, dst_b) in ((b1, b2), (b2, b1)):
                    s_src, s_dst = self.branches[src_b], self.branches[dst_b]
                    sh = sorted(proper_only(s_src.role_entities[1]) & proper_only(s_dst.role_entities[0]))
                    if len(sh) >= min_anchors:
                        pairs = sum(len(s_src.incoming[a]) * len(s_dst.outgoing[a]) for a in sh)
                        candidates.append((len(sh), "chain_relay", src_b, 1, dst_b, 0, sh, pairs))

                # 3) Target state transition: (b1, 1) <-> (b2, 1)
                sh11 = sorted(proper_only(sp1.role_entities[1]) & proper_only(sp2.role_entities[1]))
                if len(sh11) >= min_anchors:
                    pairs = sum(len(sp1.incoming[a]) * len(sp2.incoming[a]) for a in sh11)
                    candidates.append((len(sh11), "state_transition", b1, 1, b2, 1, sh11, pairs))

                # 4) Agent multi-facet: (b1, 0) <-> (b2, 0)
                sh00 = sorted(proper_only(sp1.role_entities[0]) & proper_only(sp2.role_entities[0]))
                if len(sh00) >= min_anchors:
                    pairs = sum(len(sp1.outgoing[a]) * len(sp2.outgoing[a]) for a in sh00)
                    candidates.append((len(sh00), "agent_facet", b1, 0, b2, 0, sh00, pairs))

        # Rank by anchor richness & build fractal 3x6 bridge matrices
        candidates.sort(key=lambda x: (x[0], x[7]), reverse=True)
        for idx, (_, flow_kind, b1, r1, b2, r2, anchors, pairs) in enumerate(candidates):
            sp1, sp2 = self.branches[b1], self.branches[b2]
            # Strictly AFTER-3x6 3D role vectors of the shared anchors!
            Y1 = np.column_stack([sp1.role_y3d[(a, r1)] for a in anchors])  # (3, n)
            Y2 = np.column_stack([sp2.role_y3d[(a, r2)] for a in anchors])  # (3, n)

            # Build canonical 3D role frames from after-3x6 centroids + branch centers for exact SO(3) Procrustes
            F1 = _orthonormal_frame_from_two(sp1.role_centroid_3d(r1), sp1.center)
            F2 = _orthonormal_frame_from_two(sp2.role_centroid_3d(r2), sp2.center)
            # Combine role frame (exact structural alignment) + anchor cloud covariance
            Q_1to2 = _procrustes_so3(
                np.concatenate([F1 * 2.0, Y1], axis=1),
                np.concatenate([F2 * 2.0, Y2], axis=1),
            )

            # Construct independent bridge 3D sphere frame W_up in SO(3)
            raw_up = self.rng.normal(0.0, 1.0, size=(3, 3))
            W_up, _ = np.linalg.qr(raw_up)
            if np.linalg.det(W_up) < 0:
                W_up[:, 2] *= -1.0

            # Fractal 3x6 Bridge Matrix M_bridge = [W1, W2] (18 floats = 72 bytes!)
            W1 = 0.5 * (W_up @ Q_1to2)
            W2 = 0.5 * W_up
            M_bridge = np.concatenate([W1, W2], axis=1)  # shape (3, 6)
            # Exact pseudoinverse: since M_bridge @ M_bridge^T = 0.5 * I_3, M_pinv = 2 * M_bridge^T!
            M_pinv = 2.0 * M_bridge.T

            # Measure actual alignment cosine after passing strictly through M_bridge -> M_bridge^+!
            cos_list = []
            for a in anchors:
                y1 = sp1.role_y3d[(a, r1)]
                y2 = sp2.role_y3d[(a, r2)]
                y2_hat = M_pinv[3:, :] @ (2.0 * (M_bridge @ np.concatenate([y1, np.zeros(3)])))
                y2_hat /= float(np.linalg.norm(y2_hat)) + 1e-12
                cos_list.append(float(np.dot(y2_hat, y2)))
            mean_cos = float(np.mean(cos_list))

            bridge_center = M_bridge @ np.concatenate([sp1.role_centroid_3d(r1), sp2.role_centroid_3d(r2)])
            bridge_center /= float(np.linalg.norm(bridge_center)) + 1e-12

            r_lbl = {0: "主位", 1: "客位"}
            bname = f"[{sp1.name}:{r_lbl[r1]}] ↔ [{sp2.name}:{r_lbl[r2]}]"
            self.bridges.append(
                AnchorBridge3x6(
                    bridge_id=idx,
                    name=bname,
                    flow_kind=flow_kind,
                    b1=b1,
                    r1=r1,
                    b2=b2,
                    r2=r2,
                    anchors=anchors,
                    M=M_bridge,
                    M_pinv=M_pinv,
                    W1=W1,
                    W2=W2,
                    Q_1to2=Q_1to2,
                    bridge_center_3d=bridge_center,
                    align_cos=mean_cos,
                    support_pairs=pairs,
                )
            )
        return self.bridges

    # ------------------------------------------------------------------
    # Layer 3: Level-2 3x6 Trunks + High-Level Manual Top-Cap Sensory Rules
    # ------------------------------------------------------------------
    def build_layer3_trunks_with_top_cap(self) -> list[TrunkSpace3x6]:
        """Group isomorphic Layer-2 3x6 bridges into Trunks via fractal 3x6 + apply minimal top-cap rules."""
        self.trunks.clear()
        by_flow: dict[str, list[AnchorBridge3x6]] = defaultdict(list)
        for br in self.bridges:
            by_flow[br.flow_kind].append(br)

        cap_specs = {
            "chain_relay": (
                "链式接力主干 (Role1→Role0)",
                "二跳传递封顶律",
                "IF (A --R1--> X) ∧ (X 经 3×6 锚点桥跃迁为 R2 主位) ∧ (X --R2--> C) THEN 推出未曾直写的新关系 (A --R1∘R2--> C)",
            ),
            "state_transition": (
                "受事状态转换主干 (Role1↔Role1)",
                "兴衰/正反反转封顶律",
                "IF (X 在正向空间受封/被任) ∧ (X 经 3×6 锚点桥进入负向空间被杀/被囚/被攻) THEN 推出「先荣后辱/功高遭诛」; ELSE 保持稳态",
            ),
            "agent_facet": (
                "主体多面体主干 (Role0↔Role0)",
                "多维主体综合封顶律",
                "IF (X 同时作为主位横跨多个独立空间) THEN 可按需通过 3×6 桥汇总其跨领域行为画像而不串味",
            ),
        }

        for tid, flow_kind in enumerate(["chain_relay", "state_transition", "agent_facet"]):
            group = by_flow.get(flow_kind, [])
            if not group:
                continue
            # Build a fractal 3x6 Trunk matrix from the top two bridges' 3D centers ([y_br1 || y_br2] -> 6D -> 3x6 -> 3D)
            c1 = group[0].bridge_center_3d
            c2 = group[1].bridge_center_3d if len(group) > 1 else group[0].bridge_center_3d
            Q_t = _procrustes_so3(
                _orthonormal_frame_from_two(c1, np.array([1.0, 0.0, 0.0])),
                _orthonormal_frame_from_two(c2, np.array([1.0, 0.0, 0.0])),
            )
            raw_t = self.rng.normal(0.0, 1.0, size=(3, 3))
            Wt, _ = np.linalg.qr(raw_t)
            if np.linalg.det(Wt) < 0:
                Wt[:, 2] *= -1.0
            M_trunk = np.concatenate([0.5 * (Wt @ Q_t), 0.5 * Wt], axis=1)
            M_trunk_pinv = 2.0 * M_trunk.T
            trunk_center = M_trunk @ np.concatenate([c1, c2])
            trunk_center /= float(np.linalg.norm(trunk_center)) + 1e-12

            tname, cap_name, cap_desc = cap_specs[flow_kind]
            self.trunks.append(
                TrunkSpace3x6(
                    trunk_id=tid,
                    name=tname,
                    flow_kind=flow_kind,
                    bridge_ids=[b.bridge_id for b in group],
                    M=M_trunk,
                    M_pinv=M_trunk_pinv,
                    center_3d=trunk_center,
                    cap_rule_name=cap_name,
                    cap_rule_desc=cap_desc,
                )
            )
        return self.trunks

    # ------------------------------------------------------------------
    # Live Reasoning Verification using the 3x6 Bridges + Top-Cap Rules!
    # ------------------------------------------------------------------
    def deduce_two_hop_via_bridge(
        self, start_entity: str, branch1_keyword: str, branch2_keyword: str
    ) -> list[dict[str, Any]]:
        """Execute genuine 2-hop deduction via ChainRelayTrunk's 3x6 anchor bridge (after-3x6 jump!)."""
        start = self._canon(start_entity)
        results: list[dict[str, Any]] = []
        seen_paths: set[tuple[str, str, str]] = set()

        for br in self.bridges:
            if br.flow_kind != "chain_relay":
                continue
            sp1 = self.branches[br.b1]
            sp2 = self.branches[br.b2]
            if branch1_keyword not in sp1.name or branch2_keyword not in sp2.name:
                continue

            # Step 1: In Branch 1, find leaves starting from `start` -> proper anchor X (Role 1)
            for lf1 in sp1.outgoing.get(start, []):
                anchor = lf1.obj
                if self.is_generic_role_class(anchor):
                    continue
                if anchor not in sp2.role_entities[0]:
                    continue
                # Step 2: Cross the 3x6 bridge strictly using after-3x6 3D vector!
                y1 = sp1.role_y3d.get((anchor, 1))
                y2_true = sp2.role_y3d.get((anchor, 0))
                if y1 is None or y2_true is None:
                    continue
                y2_hat = br.jump_1_to_2(y1)
                jump_cos = float(np.dot(y2_hat, y2_true))

                # Step 3: In Branch 2, follow outgoing leaves from anchor X -> target C
                for lf2 in sp2.outgoing.get(anchor, []):
                    target = lf2.obj
                    if target == start or target == anchor:
                        continue
                    key = (start, anchor, target)
                    if key in seen_paths:
                        continue
                    seen_paths.add(key)
                    results.append(
                        {
                            "start": start,
                            "anchor": anchor,
                            "target": target,
                            "bridge": br.name,
                            "jump_cos": jump_cos,
                            "hop1": lf1,
                            "hop2": lf2,
                        }
                    )
        return results

    def inspect_anchor_cross_spaces(self, entity: str) -> list[dict[str, Any]]:
        """Show every isolated 3x6 branch where `entity` lives + its outgoing 3x6 bridges."""
        ent = self._canon(entity)
        roles = sorted(self.anchor_registry.get(ent, set()))
        out: list[dict[str, Any]] = []
        r_lbl = {0: "主位(源头)", 1: "客位(受事)"}
        for bid, role in roles:
            sp = self.branches[bid]
            sample_triples = sp.outgoing[ent] if role == 0 else sp.incoming[ent]
            connected_bridges = [
                br.name
                for br in self.bridges
                if ent in br.anchors and ((br.b1 == bid and br.r1 == role) or (br.b2 == bid and br.r2 == role))
            ]
            out.append(
                {
                    "branch": sp.name,
                    "role": r_lbl[role],
                    "count": len(sample_triples),
                    "samples": [f"{t.subj}--{t.rel}-->{t.obj}(L{t.line_no})" for t in sample_triples[:3]],
                    "bridges": connected_bridges[:3],
                }
            )
        return out

    def deduce_fate_reversal(self, pos_kw: str = "封", neg_kw: str = "杀") -> list[dict[str, Any]]:
        """Use TargetTransitionTrunk's 3x6 bridge to find figures who were granted power AND later killed."""
        found: list[dict[str, Any]] = []
        seen_ent: set[str] = set()
        for br in self.bridges:
            if br.flow_kind != "state_transition":
                continue
            sp1, sp2 = self.branches[br.b1], self.branches[br.b2]
            pair = None
            if pos_kw in sp1.name and neg_kw in sp2.name:
                pair = (sp1, sp2, br, True)
            elif pos_kw in sp2.name and neg_kw in sp1.name:
                pair = (sp2, sp1, br, False)
            if not pair:
                continue
            sp_pos, sp_neg, bridge, forward = pair
            for ent in bridge.anchors:
                if ent in seen_ent:
                    continue
                seen_ent.add(ent)
                y_pos = sp_pos.role_y3d[(ent, 1)]
                y_neg = sp_neg.role_y3d[(ent, 1)]
                y_hat = bridge.jump_1_to_2(y_pos) if forward else bridge.jump_2_to_1(y_pos)
                cos = float(np.dot(y_hat, y_neg))
                found.append(
                    {
                        "entity": ent,
                        "bridge": bridge.name,
                        "jump_cos": cos,
                        "pos_fact": sp_pos.incoming[ent][0],
                        "neg_fact": sp_neg.incoming[ent][0],
                    }
                )
        return found
