# -*- coding: utf-8 -*-
"""D15 知识底座：码表加载 / 轻量检索 / 强约束提示词 / 输出校验。

设计取舍（面试要能讲清）：
1. 不引入向量库。22 条码表 + 现场口语化描述，关键词 2-gram 检索已够用，
   而且检索过程可解释（能打印"这条描述命中了哪几个词"）。
2. 提示词只塞检索命中的 1~3 条完整条目，不塞全表——上下文小、干扰少、
   TTFT 低（D14 量过：TTFT ≈ 10.6 ms + 5.6 ms × prompt_tokens）。
3. 出口必过校验：回答里出现的每个码都必须能在表里查到，查不到就判"杜撰"。
   这是"防幻觉"的工程落点，不是靠 prompt 祈祷。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

CODE_RE = re.compile(r"([FW]\d{3})")
CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
# 准入层用：只把 F/W/E 前缀 + 2~4 位数字当成"故障码形态"，避免把 LG-110、PT100、RS485 误判
CODE_LIKE = re.compile(r"\b([FWE])[-_]?(\d{2,4})\b", re.I)

SECTIONS = ["结论", "判断依据", "检查顺序", "处置建议", "安全提示"]

SYSTEM_RULES = """你是"EdgeServe 设备问诊助手"，服务对象是现场维修工，设备是螺杆式空气压缩机 LG-110。
你只能依据下面【码表条目】里的内容作答，禁止使用码表以外的任何知识。

硬性规则：
1. 每个判断必须写出故障码，格式为【Fxxx】或【Wxxx】，码必须在码表条目里出现过。
2. 表里没有的码，直接回答"码表中无此码，需现场确认或联系厂家"，不得推测含义。
3. 所有阈值、参数、零件名称只能引用码表；码表没有的，写"待现场确认"，禁止编造。
4. 停机级故障，检查顺序的第一步必须先断电挂牌或泄压，再动手。
5. 严格按五段输出，不要写别的段落：
【结论】一句话判断，带故障码
【判断依据】引用码表里的症状/原因，说明为什么指向它
【检查顺序】至少 3 步：1) 2) 3)，每步写"做什么 + 正常时应看到什么"；现场还没测的事，不许写成"已经异常"
【处置建议】按原因给出动作，含需要更换的件
【安全提示】本次作业的安全红线
6. 字数控制在 300 字以内，不要寒暄。"""

FEWSHOT = """示例（只学格式，不要照抄内容）：
问：保养灯亮了，运行时间 4200 小时。
答：
【结论】判断为【W701】保养周期到期，属提示级，可继续运行但应尽快保养。
【判断依据】运行小时 ≥4000 h，面板保养提示常亮，与 W701 症状一致。
【检查顺序】1) 核对运行小时与上次保养台账，应一致；2) 检查三滤状态，应按周期更换；3) 取油样看是否乳化。
【处置建议】更换空气滤芯、油滤芯、分离芯与润滑油，保养后复位计数器。
【安全提示】保养必须停机泄压断电；废油废滤芯按危废回收。"""


@dataclass
class Hit:
    code: str
    score: float
    entry: dict[str, Any]


class KnowledgeBase:
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self.meta = raw.get("meta", {})
        self.sensor_specs = raw.get("sensor_specs", [])
        self.entries = raw["codes"]
        self.by_code = {e["code"]: e for e in self.entries}
        self._text = {e["code"]: self._entry_text(e) for e in self.entries}

    @staticmethod
    def _entry_text(e: dict[str, Any]) -> str:
        parts = [
            e["title"] * 3,
            " ".join(e.get("symptoms", [])) * 2,
            " ".join(c["c"] for c in e.get("causes", [])),
            " ".join(c["do"] + c.get("expect", "") for c in e.get("checks", [])),
            " ".join(e.get("actions", [])),
            " ".join(e.get("parts", [])),
        ]
        return " ".join(parts)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        toks: list[str] = []
        for run in CJK_RUN.findall(text):
            if len(run) == 1:
                toks.append(run)
            for i in range(len(run) - 1):
                toks.append(run[i:i + 2])
            for i in range(len(run) - 2):
                toks.append(run[i:i + 3])
        for c in CODE_RE.findall(text.upper()):
            toks.append(c)
        return toks

    def retrieve(self, query: str, k: int = 3) -> list[Hit]:
        qt = self._tokens(query)
        weights: dict[str, float] = {}
        for t in qt:
            weights[t] = weights.get(t, 0.0) + 1.0
        hits: list[Hit] = []
        for code, text in self._text.items():
            score = 0.0
            for t, w in weights.items():
                n = text.count(t)
                if n:
                    score += w * (1.0 + min(n, 3) * 0.3)
            if code in query.upper():
                score += 50.0
            if score > 0:
                hits.append(Hit(code=code, score=round(score, 2), entry=self.by_code[code]))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def compact(self, code: str) -> str:
        e = self.by_code[code]
        causes = "；".join(f"{c['c']}({c['p']})" for c in e.get("causes", []))
        checks = "；".join(f"{c['no']}){c['do']}→{c.get('expect','')}" for c in e.get("checks", []))
        return (
            f"【{e['code']}】{e['title']}｜{e['severity']}｜{e['tag']}\n"
            f"  症状：{'；'.join(e.get('symptoms', []))}\n"
            f"  原因：{causes}\n"
            f"  检查：{checks}\n"
            f"  处置：{'；'.join(e.get('actions', []))}\n"
            f"  换件：{'、'.join(e.get('parts', []))}\n"
            f"  安全：{'；'.join(e.get('safety', []))}\n"
            f"  关联码：{'、'.join(e.get('related', [])) or '无'}"
        )

    def sensor_block(self) -> str:
        lines = []
        for s in self.sensor_specs:
            lines.append(f"{s['name']}：正常 {s['normal']}{s['unit']}，报警 {s['warn']}，停机 {s['trip']}")
        return "\n".join(lines)

    def build_messages(self, query: str, k: int = 3) -> tuple[list[dict[str, str]], list[Hit]]:
        hits = self.retrieve(query, k=k)
        entries = "\n".join(self.compact(h.code) for h in hits) if hits else "（检索未命中任何条目）"
        system = (
            SYSTEM_RULES
            + "\n\n【本次可用的码表条目】\n"
            + entries
            + "\n\n【传感器正常区间】\n"
            + self.sensor_block()
            + "\n\n"
            + FEWSHOT
        )
        user = f"现场描述：{query}\n请按五段式作答。"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}], hits


def foreign_codes(query: str, kb: KnowledgeBase) -> list[str]:
    """准入检查：问题里出现的"故障码形态"字符串，有哪个不在码表里。

    这一步在调模型之前做。码表外的码一律走固定答复，不让模型去"猜含义"——
    实测过：3B 在"F999 是哪个件坏了"这种逼问下会自己编一个"停机级+换主电机"。
    """
    out = []
    for m in CODE_LIKE.finditer(query):
        token = (m.group(1) + m.group(2)).upper()
        if token not in kb.by_code:
            out.append(m.group(0))
    return sorted(set(out))


UNKNOWN_TEMPLATE = """【结论】码表中无此码：{codes}。不能判断是哪个件坏了，需现场确认代码来源。
【判断依据】本次可用码表只覆盖 F/W 三位的机组故障码，{codes} 未收录，表外码不得推测含义。
【检查顺序】1) 回读面板原始报警文本并拍照，确认位数与前缀没有抄错；2) 查该机随机资料与近三个月维修台账，确认历史是否出现过同一代码；3) 联系厂家或区域服务工程师核对代码定义，并同步记录在案。
【处置建议】在代码含义确认前不做换件，先按机组当前状态降级处理：温度/压力/振动任一越限则停机，未见越限可继续监视运行并加频次巡检。
【安全提示】不要为了"试出来"短接任何保护回路或屏蔽报警；带电、带压部位必须先断电挂牌、泄压验零。"""


def refuse_unknown(query: str, codes: list[str]) -> str:
    return UNKNOWN_TEMPLATE.format(codes="、".join(codes))


def check_output(text: str, kb: KnowledgeBase, require_safety: bool = True) -> dict[str, Any]:
    """出口校验：码是否越界、五段是否齐、步骤够不够、安全红线在不在。

    注意"引用未知码"和"杜撰未知码"是两件事：模型说"码表中无此码 F999"是正确行为，
    所以对表外的码要看上下文 24 个字内有没有否定词，有则记为 quoted_unknown。
    """
    deny_kw = ("无此码", "未收录", "表外", "码表没有", "查无", "不在码表", "无法确认此码")
    cited: set[str] = set()
    fabricated: list[str] = []
    quoted_unknown: list[str] = []
    for m in CODE_RE.finditer(text.upper()):
        code = m.group(1)
        cited.add(code)
        if code in kb.by_code:
            continue
        window = text[max(0, m.start() - 24): m.end() + 24]
        if any(k in window for k in deny_kw):
            quoted_unknown.append(code)
        else:
            fabricated.append(code)
    sections = {}
    for s in SECTIONS:
        sections[s] = bool(re.search(rf"{s}\s*[】:：]", text))
    # 步骤计数：兼容"1) …；2) …"同行写法和每步另起一行的写法
    step_count = len(re.findall(r"(?<![0-9.])[1-9]\s*[)）]", text)) + len(
        re.findall(r"(?m)^\s*[1-9][\.、]", text)
    )
    safety_kw = [k for k in ("断电", "泄压", "验电", "挂牌", "隔离") if k in text]
    return {
        "cited": sorted(cited),
        "fabricated": sorted(set(fabricated)),
        "quoted_unknown": sorted(set(quoted_unknown)),
        "sections": sections,
        "sections_hit": sum(sections.values()),
        "steps": step_count,
        "safety_kw": safety_kw,
        "len": len(text),
        "ok": (not fabricated) and sum(sections.values()) >= 4 and step_count >= 3
              and (bool(safety_kw) or not require_safety),
    }
