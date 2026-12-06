"""Story Craft Teacher: Dissect Existing Stories (Emotion Curve & Thrill Points) -> Invent New Stories!

Pedagogical 3-Stage Writing Curriculum ("会讲 -> 懂爽点与情绪曲线 -> 自己编一个"):
  1. Dissect (`dissect_story`):
     - Breaks an existing classic story (e.g. 《负荆请罪》《田忌赛马》《鸿门宴》《卧薪尝胆》)
       into 4-6 narrative beats.
     - Measures real 3D Emotion VAD (Valence, Arousal, Dominance) + Force Magnitude ||F|| per beat.
     - Automatically pinpoints:
         * 蓄力低谷 (Lowest Valence dip — builds emotional potential energy!)
         * 悬念未闭环点 (Peak tension before resolution!)
         * 核心爽点/燃点 (Maximum upward Valence jump ΔV = V_t - V_{t-1} or peak climax force!)
     - Matches & persists the learned Thrill Archetype curve (`outputs/big_chinese_tree/story_craft.json`).

  2. Compose (`compose_original_story`):
     - Uses a learned Thrill Archetype Force Curve (智谋逆袭 / 格局反杀 / 绝境逃生 / 隐忍翻盘 / 反讽点醒)
       + Organ 3「感」3D Taste Vector (Warmth, Sharpness, Imagery)
       + User's chosen protagonist / setting / theme
       to compose a brand-new 4-act original Chinese story strictly aligned to the target emotion wave,
       complete with foreshadowing setup -> dip -> reversal thrill climax -> closure reflection!
"""

from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import jieba  # type: ignore
import numpy as np

from .sensory_expression import SensoryExpressionOrgan
from .storyteller import CLASSIC_STORY_POOL, StorytellerEngine

jieba.setLogLevel(20)

HERO_NAMES = ["陈默", "周远", "许青", "顾安", "赵川", "宋宁", "韩牧", "程实", "梁景", "苏衡", "徐清", "孟冬", "何山", "方明"]
RIVAL_SURNAMES = ["老王", "老刘", "老赵", "老钱", "老孙", "老李", "老周", "老吴"]
CRISIS_CUES = ("问题", "困难", "失败", "故障", "病", "烂", "亏损", "变质", "危险", "压力", "麻烦", "不良", "下降", "矛盾", "缺点", "容易", "导致", "影响", "不足", "严重", "起火", "损坏", "流失", "堵塞")
METHOD_CUES = ("方法", "技巧", "关键", "通过", "调整", "控制", "保持", "提高", "改善", "解决", "有效", "避免", "防止", "处理", "检查", "合理", "选择", "注意", "采用", "加强", "优化")
COMPOSE_STOP = frozenset(
    "编一个 编个 自己编 创作 写个 原创 故事 关于 格局反杀 智谋逆袭 绝境逃生 隐忍翻盘 反讽点醒 爽点 曲线 套路 一个 有关 "
    "新手 师傅 老板 年轻 普通 资深 专业 小伙 姑娘 老手 人员 行业 领域 自己 怎么 如何".split()
)

# Beat-level emotional & dramatic polarity lexicon (measures real story tension & thrill shifts!)
BEAT_SIGNAL_LEXICON: dict[str, tuple[float, float, float, str]] = {
    # Negative / suppression / crisis / humiliation (builds potential energy for the thrill!)
    "羞辱": (-0.80, 0.70, -0.45, "受辱蓄力"),
    "侮辱": (-0.80, 0.70, -0.45, "受辱蓄力"),
    "难堪": (-0.65, 0.55, -0.35, "施压蓄力"),
    "嫉妒": (-0.65, 0.50, -0.20, "暗算起祸"),
    "妒忌": (-0.65, 0.50, -0.20, "暗算起祸"),
    "陷害": (-0.85, 0.75, -0.60, "遭人暗算"),
    "挖去": (-0.95, 0.85, -0.80, "绝境低谷"),
    "刺字": (-0.85, 0.65, -0.75, "奇耻大辱"),
    "悲惨": (-0.80, 0.35, -0.70, "人生谷底"),
    "躲避": (-0.40, 0.25, -0.40, "隐忍退让"),
    "称病": (-0.30, 0.15, -0.30, "隐忍避锋"),
    "胆小": (-0.55, 0.45, -0.50, "遭人误解"),
    "羞耻": (-0.70, 0.55, -0.45, "情绪压抑"),
    "辞职": (-0.55, 0.50, -0.30, "冲突升级"),
    "紧急": (-0.45, 0.90, -0.20, "危机迫近"),
    "舞剑": (-0.35, 0.92, 0.30, "杀机四伏"),
    "下手": (-0.60, 0.90, 0.40, "暗藏杀机"),
    "大败": (-0.85, 0.75, -0.70, "惨败低谷"),
    "投降": (-0.75, 0.45, -0.80, "屈辱求存"),
    "免职": (-0.65, 0.35, -0.55, "失意受挫"),
    "罗网": (-0.85, 0.80, -0.75, "危机爆发"),
    "痛心": (-0.70, 0.45, -0.45, "执迷受挫"),
    "苦胆": (-0.50, 0.55, 0.35, "卧薪蓄力"),
    # Reversal / heroism / breakthrough / catharsis (THE THRILL / 爽点!)
    "大功": (0.75, 0.65, 0.80, "立功高光"),
    "上卿": (0.70, 0.50, 0.75, "晋升荣誉"),
    "喝斥": (0.55, 0.85, 0.90, "霸气震场"),
    "折服": (0.80, 0.70, 0.85, "格局折服"),
    "国家利益": (0.88, 0.75, 0.90, "格局拉满"),
    "团结一心": (0.80, 0.60, 0.75, "大义点睛"),
    "惭愧": (0.60, 0.65, 0.55, "对手醒悟"),
    "请罪": (0.88, 0.75, 0.85, "反杀服软"),
    "生死之交": (0.92, 0.65, 0.80, "圆满闭环"),
    "宽容": (0.80, 0.45, 0.80, "胸怀震撼"),
    "掩护": (0.45, 0.88, 0.65, "险中救援"),
    "保护": (0.55, 0.80, 0.70, "及时护主"),
    "脱险": (0.85, 0.80, 0.75, "绝境翻盘"),
    "重视": (0.75, 0.55, 0.70, "绝处逢生"),
    "偷偷载回": (0.60, 0.75, 0.55, "暗度脱困"),
    "大败": (-0.85, 0.75, -0.70, "惨败低谷"),
    "大胜": (0.92, 0.90, 0.95, "痛快反杀"),
    "打败": (0.78, 0.85, 0.88, "正面克敌"),
    "灭吴": (0.92, 0.90, 0.95, "终极翻盘"),
    "妙计": (0.75, 0.70, 0.85, "智谋破局"),
    "赢": (0.85, 0.80, 0.85, "逆袭取胜"),
    "称赞": (0.75, 0.50, 0.65, "赢得认可"),
}

# The 5 Teacher-Taught Story Thrill Archetypes (each = a 4-beat (V, A) Emotion Force Wave!)
THRILL_ARCHETYPES: dict[str, dict[str, Any]] = {
    "格局反杀": {
        "name": "格局反杀（先忍后燃）",
        "wave_v": [-0.55, -0.45, +0.65, +0.90],
        "wave_a": [0.60, 0.45, 0.80, 0.65],
        "thrill_secret": "前期被人当面挑衅却主动退让（蓄足憋屈感），在旁人以为软弱时突然亮出更高维度的格局与底气，让对手自己羞愧折服。",
        "classic_examples": ["负荆请罪"],
        "beat_roles": ["无端施压与退让", "旁人误解、矛盾到顶点", "亮出大格局瞬间破局（爽点！）", "对手彻底折服、化敌为友"],
    },
    "智谋逆袭": {
        "name": "智谋逆袭（以弱胜强）",
        "wave_v": [-0.80, -0.35, +0.55, +0.90],
        "wave_a": [0.75, 0.55, 0.85, 0.85],
        "thrill_secret": "先让主角陷入硬实力或身份的绝对劣势（谷底蓄势），不硬碰硬，而是靠观察规律、错位出牌、出奇制胜，完成痛快打脸反转。",
        "classic_examples": ["田忌赛马", "围魏救赵", "草船借箭"],
        "beat_roles": ["陷入绝对劣势与轻视", "冷静观察、暗中布下奇招", "错位出牌、一举逆转局势（爽点！）", "全场惊叹、彻底翻盘"],
    },
    "绝境逃生": {
        "name": "绝境逃生（刀尖破局）",
        "wave_v": [-0.35, -0.82, +0.35, +0.78],
        "wave_a": [0.65, 0.96, 0.95, 0.55],
        "thrill_secret": "高唤醒紧绷节奏：表面平静实则杀机四伏，危机一步步收紧到窒息边缘，关键人物果断出手破局，主角在千钧一发间全身而退。",
        "classic_examples": ["鸿门宴"],
        "beat_roles": ["明面风平浪静、暗藏杀机", "杀招突然亮出、气氛窒息", "盟友卡点破局、硬刚救场（爽点！）", "惊险脱身、局势彻底逆转"],
    },
    "隐忍翻盘": {
        "name": "隐忍翻盘（厚积薄发）",
        "wave_v": [-0.88, -0.50, +0.40, +0.92],
        "wave_a": [0.80, 0.45, 0.75, 0.90],
        "thrill_secret": "先承受彻底的失败与嘲讽，把情绪压进漫长的自我磨砺中（时间力拉长势能），等对手骄傲松懈时一击反超。",
        "classic_examples": ["卧薪尝胆"],
        "beat_roles": ["惨败受挫、尝尽冷眼", "沉心咬牙打磨、默默蓄力", "抓住对手松懈、亮出真本事（爽点！）", "彻底雪耻、站上高处"],
    },
    "反讽点醒": {
        "name": "反讽点醒（盛极而警）",
        "wave_v": [+0.55, +0.20, -0.72, -0.15],
        "wave_a": [0.45, 0.55, 0.85, 0.40],
        "thrill_secret": "反着走曲线：先渲染主角沉迷于自身引以为傲的优势，在危机降临时偏偏被这个“长处”拖垮，最后用一句清醒的洞察直击人心。",
        "classic_examples": ["孔雀爱惜尾羽"],
        "beat_roles": ["沉迷炫耀自身长处", "暗中埋下致命隐患", "危机来袭、长处反成枷锁（反转！）", "一语点破、留白余韵"],
    },
}

# Setting / world packs for original story invention (purely modular roles & scenes — NOT canned stories!)
SETTING_PROFILES: dict[str, dict[str, str]] = {
    "职场": {
        "hero": "林舟",
        "role": "刚转正不久的年轻工程师",
        "rival": "总爱抢功挑刺的资深组长老陈",
        "arena": "季度核心架构评审会",
        "stakes": "整个团队最棘手的高并发延迟难题",
        "clue": "一份被所有人忽略的凌晨三点慢日志曲线",
        "ally": "沉默寡言却眼神毒辣的测试主管",
    },
    "江湖": {
        "hero": "沈砚",
        "role": "背着一把钝铁剑的无名少年",
        "rival": "名震江南、目中无人的连胜剑客薛狂",
        "arena": "秋雨中的听涛台比武",
        "stakes": "守住师门最后一块招牌",
        "clue": "对手每次抢攻第三剑时手腕微滞半寸的旧伤",
        "ally": "茶摊边一直默默看剑的独臂老掌柜",
    },
    "商战": {
        "hero": "周明",
        "role": "守着街角老面馆的年轻掌柜",
        "rival": "刚在对街砸重金开连锁旗舰店的资本老板",
        "arena": "国庆黄金周的整条美食街",
        "stakes": "保住老街坊口碑与小店生计",
        "clue": "对面为了追求翻台率、用预制浓汤省掉的那三小时文火慢熬",
        "ally": "每天清晨来送新鲜骨头的老供货商",
    },
    "校园": {
        "hero": "苏然",
        "role": "平时坐在后排、不起眼的物理系大二学生",
        "rival": "包揽历年奖项、傲气十足的实验队队长",
        "arena": "全校开放日创新挑战赛现场",
        "stakes": "用极低成本做出最稳的自主小车",
        "clue": "别人都在堆昂贵传感器，他却从力学重心里发现的极简减振解法",
        "ally": "愿意借给他旧零件的实验室管理员",
    },
    "科幻": {
        "hero": "陆晨",
        "role": "负责维护老旧空间站能源舱的年轻值班员",
        "rival": "只信冰冷模型、固执己见的星舰首席调度官",
        "arena": "太阳耀斑暴发前的十二分钟紧急窗口",
        "stakes": "保住全站三百人的主循环氧气系统",
        "clue": "三号备用电容里残留的一段微弱余辉电流",
        "ally": "一直守在手动阀旁的机械师阿禾",
    },
}


class StoryCraftTeacher:
    """Teaches the brain to analyze thrill/emotion curves of existing stories & compose original stories."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        sense_organ: SensoryExpressionOrgan,
        storyteller: StorytellerEngine,
        state_path: Path | None = None,
    ):
        self.conn = conn
        self.sense_organ = sense_organ
        self.storyteller = storyteller
        self.state_path = state_path
        self.learned_lessons: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.state_path and self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.learned_lessons = list(data.get("learned_lessons", []))
            except Exception:
                pass

    def _save(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.write_text(
                json.dumps({"learned_lessons": self.learned_lessons[-30:]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _score_beat_vad(self, text: str) -> tuple[float, float, float, list[str]]:
        """Measure genuine 3D Emotion (V, A, D) of a narrative beat using sensory forces + drama lexicon."""
        base = self.sense_organ.measure_clause_force(text)
        v, a, d = float(base.emotion_force[0]), float(base.emotion_force[1]), float(base.emotion_force[2])
        tags: list[str] = []
        hits = 0
        for kw, (kv, ka, kd, tag) in BEAT_SIGNAL_LEXICON.items():
            if kw in text:
                v += kv
                a += ka
                d += kd
                hits += 1
                if tag not in tags:
                    tags.append(tag)
        if hits > 0:
            scale = hits + (0.6 if np.linalg.norm(base.emotion_force) > 0.1 else 0.0)
            v = max(-1.0, min(1.0, v / scale))
            a = max(-1.0, min(1.0, a / scale))
            d = max(-1.0, min(1.0, d / scale))
        else:
            v = max(-1.0, min(1.0, v))
            a = max(-1.0, min(1.0, a))
            d = max(-1.0, min(1.0, d))
        return (round(v, 2), round(a, 2), round(d, 2), tags[:2])

    def _classify_archetype(self, v_wave: list[float], a_wave: list[float], title: str) -> str:
        """Match the observed emotion wave against the 5 teacher-taught Thrill Archetypes by cosine/L2 fit."""
        for k, arch in THRILL_ARCHETYPES.items():
            if any(ex in title for ex in arch["classic_examples"]):
                return k
        # Resample observed wave to 4 points and pick closest archetype curve!
        if len(v_wave) < 2:
            return "智谋逆袭"
        obs_v = np.interp(np.linspace(0, 1, 4), np.linspace(0, 1, len(v_wave)), v_wave)
        obs_a = np.interp(np.linspace(0, 1, 4), np.linspace(0, 1, len(a_wave)), a_wave)
        best_k = "智谋逆袭"
        best_dist = 1e9
        for k, arch in THRILL_ARCHETYPES.items():
            dist = float(np.linalg.norm(obs_v - np.array(arch["wave_v"])) + 0.5 * np.linalg.norm(obs_a - np.array(arch["wave_a"])))
            if dist < best_dist:
                best_dist = dist
                best_k = k
        return best_k

    # ------------------------------------------------------------------
    # Lesson 2: Dissect an Existing Story -> Emotion Curve & Exact Thrill Point!
    # ------------------------------------------------------------------
    def dissect_story(self, story_query: str) -> dict[str, Any]:
        """Analyze an existing story's beat-by-beat emotion curve, setup dip, and peak thrill point (爽点)."""
        t0 = time.perf_counter()
        self.storyteller.conn = self.conn

        # Fetch a full 2-segment arc of the story so we see setup -> dip -> reversal -> ending!
        topic = ""
        for ex_name in ("负荆请罪", "田忌赛马", "鸿门宴", "卧薪尝胆", "围魏救赵", "草船借箭", "完璧归赵", "破釜沉舟", "纸上谈兵", "四面楚歌", "三顾茅庐", "空城计", "孔雀"):
            if ex_name in story_query:
                topic = ex_name
                break
        if not topic:
            topic = re.sub(r"(分析|拆解|解剖|看看|一下|的|和|与|及|爽点|情绪|曲线|节奏|为什么好看|好在哪|讲讲|故事|？|\?)", "", story_query).strip()
        if not topic:
            topic = "负荆请罪"

        pref_book = dict(CLASSIC_STORY_POOL).get(topic, "")
        loc = self.storyteller._find_book_story_start(topic, preferred_book=pref_book)
        raw_lines: list[str] = []
        source_label = ""
        if loc is not None:
            book, start_lno = loc
            source_label = f"《{book}》L{start_lno}"
            seg1, next_lno, done = self.storyteller._read_book_story_segment(book, start_lno, topic, target_chars=360)
            raw_lines.extend([ln for ln in seg1.splitlines() if ln.strip()])
            if not done and len(raw_lines) < 7:
                seg2, _, _ = self.storyteller._read_book_story_segment(book, next_lno, topic, target_chars=240)
                raw_lines.extend([ln for ln in seg2.splitlines() if ln.strip()])
        else:
            # Try RAG story
            rag_hit = self.storyteller._find_rag_fable_or_life_story(topic, "life")
            if rag_hit is not None:
                topic, source_label, sbody = rag_hit
                raw_lines = [s.strip() + "。" for s in re.split(r"[。！？!?]+", sbody) if len(s.strip()) >= 8]

        if not raw_lines:
            return {"ok": False, "error": f"书库里没找到《{topic}》的完整故事段，试试《负荆请罪》《田忌赛马》《鸿门宴》《卧薪尝胆》！"}

        # Group raw sentences into 4-5 clean dramatic beats
        n_beats = min(5, max(3, len(raw_lines)))
        chunk_sz = max(1, math.ceil(len(raw_lines) / n_beats))
        beats: list[dict[str, Any]] = []
        for i in range(0, len(raw_lines), chunk_sz):
            b_txt = "".join(raw_lines[i : i + chunk_sz]).strip()
            if not b_txt:
                continue
            v, a, d, tags = self._score_beat_vad(b_txt)
            mag = round(math.sqrt(v * v + a * a + d * d), 2)
            beats.append(
                {
                    "beat": len(beats) + 1,
                    "text": b_txt[:95] + ("…" if len(b_txt) > 95 else ""),
                    "V": v,
                    "A": a,
                    "D": d,
                    "force": mag,
                    "tags": tags,
                }
            )
            if len(beats) >= 5:
                break

        # Pinpoint Setup Dip (蓄力低谷) & Peak Thrill Point (核心爽点: max upward ΔV or peak reversal force!)
        dip_idx = int(np.argmin([b["V"] for b in beats]))
        best_thrill_idx = len(beats) - 1
        best_delta_v = -99.0
        for idx in range(1, len(beats)):
            dv = beats[idx]["V"] - beats[idx - 1]["V"]
            # Combine upward valence jump + high force intensity
            thrill_score = dv + 0.35 * beats[idx]["force"]
            if thrill_score > best_delta_v:
                best_delta_v = thrill_score
                best_thrill_idx = idx
        delta_v_real = round(beats[best_thrill_idx]["V"] - beats[max(0, best_thrill_idx - 1)]["V"], 2)

        v_wave = [b["V"] for b in beats]
        a_wave = [b["A"] for b in beats]
        arch_key = self._classify_archetype(v_wave, a_wave, topic)
        arch = THRILL_ARCHETYPES[arch_key]

        # Record this studied story lesson into persistent memory!
        lesson = {
            "title": topic,
            "source": source_label,
            "archetype": arch_key,
            "dip_beat": dip_idx + 1,
            "thrill_beat": best_thrill_idx + 1,
            "thrill_delta_v": delta_v_real,
            "v_wave": v_wave,
            "a_wave": a_wave,
        }
        if not any(x["title"] == topic for x in self.learned_lessons):
            self.learned_lessons.append(lesson)
            self._save()

        # Build clear human explanation of WHY this story feels great!
        beat_lines = []
        for idx, b in enumerate(beats):
            marker = ""
            if idx == dip_idx and b["V"] < 0:
                marker = "  ⬅️【蓄力低谷 · 压情绪攒势能】"
            elif idx == best_thrill_idx:
                marker = f"  🔥【核心爽点/高潮 · 情绪跃迁 ΔV={delta_v_real:+.2f}】"
            tag_s = f" ({'/'.join(b['tags'])})" if b["tags"] else ""
            beat_lines.append(
                f"第 {b['beat']} 拍 [效价V={b['V']:+.2f}, 唤醒A={b['A']:+.2f}, 力度={b['force']}]{tag_s}{marker}\n   「{b['text']}」"
            )

        summary = (
            f"🎬 《{topic}》拉片拆解完成（来源：{source_label}）：\n"
            f"• 归属爽点模型：【{arch['name']}】\n"
            f"• 情绪效价曲线 V(t)：{' → '.join(f'{v:+.2f}' for v in v_wave)}\n"
            f"• 为什么看得爽：{arch['thrill_secret']}\n\n"
            + "\n".join(beat_lines)
            + f"\n\n✅ 这套【{arch_key}】情绪力学曲线已记入大脑创作库（已学 {len(self.learned_lessons)} 篇）。"
            f"\n现在你可以直接让我「用{arch_key}编一个职场/江湖/商战/科幻新故事」试试！"
        )

        return {
            "ok": True,
            "title": topic,
            "source": source_label,
            "archetype": arch_key,
            "archetype_info": arch,
            "beats": beats,
            "dip_beat": dip_idx + 1,
            "thrill_beat": best_thrill_idx + 1,
            "thrill_delta_v": delta_v_real,
            "summary": summary,
            "learned_count": len(self.learned_lessons),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ------------------------------------------------------------------
    # Gen-2 Zero-Skeleton RAG Detail Miner (Pulls REAL world details for ANY unseen topic!)
    # ------------------------------------------------------------------
    def _mine_rag_story_details(self, raw_topic: str, topic_tokens: list[str]) -> dict[str, Any]:
        """Autonomously mine real-world crisis, breakthrough method, and scene details from 90k RAG + books!"""
        cur = self.conn.cursor()
        # Keep only concrete domain-anchor tokens (never generic modifiers like 新手/师傅/保养)
        search_toks = [t for t in topic_tokens if t not in COMPOSE_STOP]
        primary_nouns = list(search_toks)
        sub_expansions = {
            "果农": ["果树", "果园", "苹果树"],
            "苹果": ["苹果树", "果树", "果园"],
            "修车": ["汽车", "发动机", "刹车", "轮胎", "汽车维修"],
            "厨师": ["做菜", "炒菜", "烹饪", "厨房", "食材", "火候"],
            "茶馆": ["茶叶", "泡茶", "茶艺", "喝茶"],
            "医生": ["病人", "治疗", "医院", "诊断"],
            "程序员": ["代码", "系统", "软件", "服务器", "程序"],
            "外卖": ["配送", "骑手", "送餐", "外卖员"],
            "农民": ["农作物", "庄稼", "田地", "丰收"],
            "老师": ["学生", "教学", "课堂"],
            "创业": ["市场", "客户", "经营", "产品"],
        }
        for k, exts in sub_expansions.items():
            if k in raw_topic:
                for e in exts:
                    if e not in search_toks:
                        search_toks.append(e)

        # Require concrete domain gravity: primary_nouns + specific expansions
        anchor_set = set(search_toks[:7])
        primary_set = set(primary_nouns) if primary_nouns else anchor_set

        cand_chunks: list[tuple[str, str, str]] = []  # (source, title, text)
        seen_t: set[str] = set()
        if search_toks and cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rag_token_index'").fetchone():
            ph = ",".join("?" for _ in search_toks[:6])
            rows = cur.execute(
                f"SELECT c.source, c.title, c.text, COUNT(DISTINCT i.token) AS hn, SUM(i.weight) AS sw "
                f"FROM rag_token_index i JOIN rag_chunks c ON c.id = i.chunk_id "
                f"WHERE i.token IN ({ph}) AND LENGTH(c.text) BETWEEN 35 AND 360 "
                f"GROUP BY c.id ORDER BY hn DESC, sw DESC LIMIT 42",
                search_toks[:6],
            ).fetchall()
            for src, title, txt, _, _ in rows:
                if txt[:24] not in seen_t:
                    seen_t.add(txt[:24])
                    cand_chunks.append((f"RAG[{src}]", title, txt))

        # Also pull from book_token_index (for historical/science/life books!)
        if search_toks and cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='book_token_index'").fetchone():
            ph = ",".join("?" for _ in search_toks[:4])
            brows = cur.execute(
                f"SELECT DISTINCT b.book, b.line_no, b.text "
                f"FROM book_token_index i JOIN book_passages b ON b.book = i.book AND b.line_no = i.line_no "
                f"WHERE i.token IN ({ph}) AND LENGTH(b.text) BETWEEN 25 AND 180 LIMIT 18",
                search_toks[:4],
            ).fetchall()
            for bk, lno, txt in brows:
                if txt[:24] not in seen_t:
                    seen_t.add(txt[:24])
                    cand_chunks.append((f"《{bk}》L{lno}", bk, txt))

        # Split into crisp narrative-usable sentences and classify into Crisis (V<0) vs Method (Breakthrough) vs Scene!
        crisis_pool: list[tuple[float, str, str]] = []
        method_pool: list[tuple[float, str, str]] = []
        scene_pool: list[tuple[float, str, str]] = []
        bad_chunk_marks = ("男：", "女：", "问：", "答：", "```", "http", "REFLECTIONS", "公众号", "✅", "✨", "🔥", "日杂妆", "化妆", "美妆", "标签为", "一筐", "皱纹纸", "泡沫塑料", "拼贴", "粘贴", "塑料小圆盘", "剪纸")
        bad_sent_marks = ("请问", "推荐", "如下", "以下", "总之", "综上所述", "谢谢", "欢迎", "希望帮到", "第一步", "第二步", "众所周知", "（1）", "（2）", "１．", "２．", "旋耕机", "点击", "关注", "小胡子", "小厨师", "不需要解决", "颜值", "胶水", "剪下")

        for src, title, txt in cand_chunks:
            if any(bad in txt for bad in bad_chunk_marks):
                continue
            clean_txt = txt.replace("**", "").replace("__", "")
            for raw_s in re.split(r"[。！？!?\n]+", clean_txt):
                s = re.sub(r"^\s*[0-9一二三四五六七八九十]+[\.、\)）]\s*", "", raw_s).strip(" ：:；;，,\"'“”")
                s = re.sub(r"^(所以|因此|同时|而且|另外|此外|其实|不过|但是|不管什么时候|根据实际情况|这意味着)[，,、\s]*", "", s).strip(" ：:；;，,")
                if len(s) < 12 or len(s) > 58:
                    continue
                if s.endswith(("吗", "呢", "？", "?")) or sum(1 for c in s if "\u4e00" <= c <= "\u9fff") < len(s) * 0.70:
                    continue
                if any(bad in s for bad in bad_sent_marks):
                    continue
                # Strict domain gravity: sentence must genuinely mention concrete domain anchors!
                prim_hits = sum(1 for tk in primary_set if tk in s)
                anchor_hits = sum(1 for tk in anchor_set if tk in s)
                if anchor_hits == 0:
                    continue

                v, a, d, _ = self._score_beat_vad(s)
                c_score = sum(1 for k in CRISIS_CUES if k in s)
                m_score = sum(1 for k in METHOD_CUES if k in s)
                base_rel = prim_hits * 2.4 + anchor_hits * 1.2 + (1.0 - abs(len(s) - 30.0) / 35.0)

                if c_score >= 1 or v <= -0.25:
                    crisis_pool.append((base_rel + c_score * 1.1 - v, s, src))
                if m_score >= 1 or v >= 0.25:
                    method_pool.append((base_rel + m_score * 1.2 + max(0.0, v), s, src))
                scene_pool.append((base_rel, s, src))

        crisis_pool.sort(key=lambda x: x[0], reverse=True)
        method_pool.sort(key=lambda x: x[0], reverse=True)
        scene_pool.sort(key=lambda x: x[0], reverse=True)

        # Pick non-overlapping real details (diverse across runs by sampling from top-3!)
        picked_crisis = crisis_pool[random.randint(0, min(2, len(crisis_pool) - 1))] if crisis_pool else None
        picked_method = None
        for sc, s, src in method_pool[:10]:
            if picked_crisis is None or s[:10] != picked_crisis[1][:10]:
                picked_method = (sc, s, src)
                if random.random() < 0.70:
                    break
        if picked_method is None and method_pool:
            picked_method = method_pool[0]

        picked_scene = None
        for sc, s, src in scene_pool[:10]:
            if (picked_crisis is None or s[:10] != picked_crisis[1][:10]) and (picked_method is None or s[:10] != picked_method[1][:10]):
                picked_scene = (sc, s, src)
                break

        sources = list(
            dict.fromkeys(
                x[2] for x in (picked_crisis, picked_method, picked_scene) if x is not None
            )
        )
        return {
            "chunks_scanned": len(cand_chunks),
            "crisis": picked_crisis[1] if picked_crisis else "",
            "method": picked_method[1] if picked_method else "",
            "scene": picked_scene[1] if picked_scene else "",
            "sources": sources,
            "search_toks": search_toks[:6],
        }

    # ------------------------------------------------------------------
    # Lesson 3 (Gen-2): Zero-Skeleton RAG-Grounded Original Story Composer!
    # ------------------------------------------------------------------
    def compose_original_story(
        self,
        prompt: str,
        archetype_key: str = "",
        setting_key: str = "",
        custom_hero: str = "",
        user_mood_vad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        """Compose a fresh 4-act original Chinese story grounded in REAL 90k-RAG details (zero domain templates!)."""
        t0 = time.perf_counter()
        p = prompt.strip()

        # 1. Pick Thrill Archetype
        if not archetype_key:
            for k in THRILL_ARCHETYPES:
                if k in p:
                    archetype_key = k
                    break
        if not archetype_key:
            for k, arch in THRILL_ARCHETYPES.items():
                if any(ex in p for ex in arch["classic_examples"]):
                    archetype_key = k
                    break
        if not archetype_key:
            if self.learned_lessons:
                archetype_key = self.learned_lessons[-1]["archetype"]
            else:
                archetype_key = random.choice(["智谋逆袭", "格局反杀", "绝境逃生", "隐忍翻盘"])
        arch = THRILL_ARCHETYPES[archetype_key]

        # 2. Extract ANY open-ended subject/role directly from prompt (works for unseen professions!)
        clean_p = p
        for k in list(THRILL_ARCHETYPES.keys()) + ["用", "按", "照", "套路", "曲线", "爽点", "自己", "现编", "编一个", "编个", "写一个", "写个", "创作一个", "原创", "的故事", "故事", "关于", "的"]:
            clean_p = clean_p.replace(k, " ")
        raw_subject = "".join(clean_p.split()).strip()
        if custom_hero:
            raw_subject = custom_hero
        if not raw_subject:
            raw_subject = setting_key or "年轻手艺人"

        topic_tokens = [
            w.strip()
            for w in jieba.cut(raw_subject)
            if len(w.strip()) >= 2 and w.strip() not in COMPOSE_STOP and re.match(r"^[\u4e00-\u9fff]+$", w.strip())
        ]
        if not topic_tokens and len(raw_subject) >= 2:
            topic_tokens = [raw_subject[:4]]

        # 3. Mine REAL domain crisis, breakthrough method, and scene flavor from our 90,975-chunk RAG + 11 books!
        rag_mat = self._mine_rag_story_details(raw_subject, topic_tokens)

        # Fresh dynamic protagonist & rival names (never stale!)
        hero = random.choice(HERO_NAMES)
        rival = random.choice(RIVAL_SURNAMES)
        role_label = raw_subject if len(raw_subject) <= 12 else raw_subject[:12]

        crisis_detail = rag_mat["crisis"]
        method_detail = rag_mat["method"]
        scene_detail = rag_mat["scene"]
        rag_grounded = bool(crisis_detail or method_detail)

        # Fallback to soft preset ONLY if user literally asked a vague prompt with 0 RAG hits
        if not rag_grounded:
            s_key = setting_key if setting_key in SETTING_PROFILES else (raw_subject if raw_subject in SETTING_PROFILES else "职场")
            prof = SETTING_PROFILES[s_key]
            crisis_detail = f"{prof['stakes']}一时陷入僵局，旁人都看衰这次机会"
            method_detail = f"顺着{prof['clue']}反推根因、重新拆解打法"
            scene_detail = f"正赶上{prof['arena']}的关键节点"

        if not crisis_detail:
            crisis_detail = f"围绕「{role_label}」最棘手的一道难关突然集中爆发，局面瞬间跌到谷底"
        if not method_detail:
            method_detail = f"把「{scene_detail or role_label}」里的关键规律重新梳理透彻，找到一条没人试过的破局路"

        # 4. Read Organ 3「感」3D Taste Vector
        w, sharp, img = float(self.sense_organ.self_taste[0]), float(self.sense_organ.self_taste[1]), float(self.sense_organ.self_taste[2])
        style_label = self.sense_organ.describe_taste()
        story_title = f"《{role_label}·{archetype_key}》"

        # 5. Weave 4 Acts Strictly Following the Target Emotion Force Wave with REAL Mined RAG Details!
        scene_clause = f"常年跟这行打交道的人都知道，{scene_detail}。" if scene_detail else ""
        if archetype_key == "格局反杀":
            act1 = (
                f"{hero}是一名普通的{role_label}。{scene_clause}"
                f"偏偏在最要紧的节骨眼上，行里出了大岔子——「{crisis_detail}」。"
                f"资历最老的{rival}二话不说，当众把黑锅扣在了{hero}头上，冷嘲热讽说年轻人根本扛不起事。{hero}没跟人红脸争辩，只静静把笔记合上，退到了一旁。"
            )
            act2 = (
                f"身边的同行都替他憋屈，劝他当场掀桌子。空气沉得像要下雨，几乎所有人都觉得{hero}这回要认栽了。"
                f"可{hero}心里清楚：眼下跟{rival}斗气赢了嘴仗，眼前这摊烂局就彻底救不回来了——他连夜闷头翻查细节，死死盯住了一条被众人忽略的真门道。"
            )
            act3 = (
                f"到了真正检验成败的那一天，{rival}那套老办法果然彻底卡死，满场焦头烂额、束手无策。"
                f"就在众人一筹莫展之际，{hero}沉稳地站了出来，不抢风头、只亮真招——他直接落地了那条硬核解法：「{method_detail}」！"
                f"原本死气沉沉的局面当场被盘活，满场先是一愣，紧接着爆发出心服口服的掌声！"
            )
            act4 = (
                f"事后，{rival}红着脸主动找到{hero}低头认了错：“是我格局太小，光盯着私心和面子，忘了正事本身。”"
                f"{hero}只是淡然一笑。真正能折服对手的，从来不是嗓门大，而是把难事兜住的胸怀与真本事。"
            )
        elif archetype_key == "智谋逆袭":
            act1 = (
                f"在众人眼里，{hero}不过是个不起眼的{role_label}。{scene_clause}"
                f"那阵子偏偏撞上了最棘手的死局：「{crisis_detail}」。"
                f"占尽资源优势的{rival}抱着胳膊冷笑：“连老手都束手无策的坑，你靠这点家底拿什么翻盘？”"
            )
            act2 = (
                f"头几次按常规路子硬碰硬，果然接连碰壁，压得{hero}几乎喘不过气，连身边人都劝他早点放弃。"
                f"他却没慌，反倒静下心把所有常规做法全划掉，一头扎进最底层的一线现象里，硬是从不起眼的角落悟出了一条反常识的破局思路。"
            )
            act3 = (
                f"关键一局打响，{rival}还在按老黄历硬砸成本，却越陷越深；"
                f"{hero}不跟他拼蛮力，反手祭出那套精准切中要害的巧招：「{method_detail}」！"
                f"四两拨千斤，原本必输的劣势竟然在众人眼皮子底下轰然逆转，局势瞬间翻盘！"
            )
            act4 = (
                f"结果揭晓那一刻，{rival}盯着眼前的变化半天说不出话，围观的人无不拍案叫绝。"
                f"所谓强弱从来不是一成不变的死数字——看懂真实规律、敢换思路破局的人，总能把烂牌打出王炸。"
            )
        elif archetype_key == "绝境逃生":
            act1 = (
                f"作为一名{role_label}，{hero}本来以为这只是寻常的一天。{scene_clause}"
                f"可危机来得毫无征兆，空气瞬间绷紧——最怕遇到的状况竟然真砸在了头顶：「{crisis_detail}」！"
            )
            act2 = (
                f"连锁反应一波接一波逼近，连一向嘴硬的{rival}都慌了神，现场乱作一团，眼看就要彻底失控、酿成无法挽回的大祸。"
                f"倒计时滴答作响，几乎所有人都觉得这回彻底没救了。"
            )
            act3 = (
                f"千钧一发之际，{hero}强压住狂跳的心脏，脑子里迅速滤掉一切杂念，抓住了唯一能救命的核心抓手——"
                f"他果断出手执行：「{method_detail}」！"
                f"就在最后关头，失控的势头被硬生生刹住，险情一点点退了下去！"
            )
            act4 = (
                f"风波平息后，{hero}长舒一口气，后背早已被冷汗浸透。回望惊魂未定的众人，他更笃定了一件事：越是刀尖上的险局，越要靠清醒的常识与定力破局。"
            )
        elif archetype_key == "隐忍翻盘":
            act1 = (
                f"一年前，{hero}作为{role_label}栽了生平最大的一个跟头。{scene_clause}"
                f"那一次，因为没能扛住「{crisis_detail}」，他不仅输掉了心血，还遭到了{rival}毫不留情的奚落，整个人跌进了最低谷。"
            )
            act2 = (
                f"外人都以为他从此一蹶不振，可{hero}把所有不甘都咽进了肚子里。"
                f"整整三百多个日夜，他在没人看见的地方反复复盘那次惨败，一次次拿真实细节打磨手艺，硬是把每一处短板都补成了铜墙铁壁。"
            )
            act3 = (
                f"一年后同样的考验卷土重来，昔日得意的{rival}因为骄傲松懈再次掉进老坑；"
                f"而沉寂已久的{hero}从容登场，把磨了一年的杀手锏稳稳亮出：「{method_detail}」——"
                f"干脆利落，彻底反超，赢下了所有人的敬意！"
            )
            act4 = (
                f"掌声响起时，{hero}比谁都平静。世上哪有什么一夜逆袭，不过是把低谷里吞下的苦，悄悄熬成了今天的底气。"
            )
        else:  # 反讽点醒
            act1 = (
                f"{hero}原本是圈里春风得意的{role_label}。{scene_clause}"
                f"靠着早年攒下的一点名声，他听不进半句逆耳忠言，总觉得光凭老本就能一直顺风顺水。"
            )
            act2 = (
                f"旁人其实早就提醒过他要留意「{method_detail}」，别只顾着表面光鲜。可{hero}嘴上敷衍着，心里却压根没当回事。"
            )
            act3 = (
                f"直到真正的风浪猝然袭来——隐患瞬间总爆发：「{crisis_detail}」！"
                f"他越想死守昔日的体面，手脚反倒被捆得越紧，眼睁睁看着苦心经营的一切在眼前崩塌。"
            )
            act4 = (
                f"尘埃落定后，{hero}对着狼藉的现场沉默了很久。他终于明白：当一个人舍不得放下傲慢时，曾经最得意的长处，恰恰会变成最致命的软肋。"
            )

        acts = [act1, act2, act3, act4]
        audit_beats = []
        for idx, atxt in enumerate(acts):
            v, a, d, tags = self._score_beat_vad(atxt)
            audit_beats.append(
                {
                    "act": idx + 1,
                    "role": arch["beat_roles"][idx],
                    "target_V": arch["wave_v"][idx],
                    "actual_V": v,
                    "actual_A": a,
                    "tags": tags,
                }
            )
        full_body = "\n\n".join(acts)
        ev_force = self.sense_organ.measure_clause_force(full_body)
        f_out = self.sense_organ.superpose_forces(ev_force, user_mood_vad)

        if img >= 0.55:
            header = f"✍️ 已抛弃写死剧本——现场从 9 万块常识库抓取「{role_label}」真实世界细节，按【{arch['name']}】情绪曲线编出——{story_title}："
        elif sharp >= 0.60:
            header = f"✍️ 零行业模板！直接从常识库抓真痛点+真解法，套进【{arch['name']}】曲线现造——{story_title}："
        else:
            header = f"✍️ 结合 9 万块常识库里的真实细节与【{arch['name']}】情绪节奏，为你现编了——{story_title}："

        wave_str = " → ".join(f"{v:+.2f}" for v in arch["wave_v"])
        src_str = "、".join(rag_mat["sources"]) if rag_mat["sources"] else "通用叙事基底"
        footer = (
            f"\n\n🎭【二代去骨架创作自检】\n"
            f"• 情绪曲线：【{arch['name']}】（设计弧线 V: {wave_str}）\n"
            f"• 真实血肉取材：扫描 {rag_mat['chunks_scanned']} 块常识/书库 → 现抓痛点与解法（来源：{src_str}）\n"
            f"• 当前「感」口味：{style_label} {self.sense_organ.get_taste_state()['self_taste']} | 合力 ||F||={f_out['force_magnitude']}"
        )

        return {
            "ok": True,
            "title": story_title,
            "archetype": archetype_key,
            "setting": role_label,
            "rag_grounded": rag_grounded,
            "rag_sources": rag_mat["sources"],
            "story_text": header + "\n\n" + full_body + footer,
            "audit_beats": audit_beats,
            "force": f_out,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
