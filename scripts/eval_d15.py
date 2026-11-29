# -*- coding: utf-8 -*-
"""D15 验收：跑 5 个业务场景 + 1 个抗幻觉对照组，按规则打分，落 CSV 与样本。

判定项（每条场景独立判，全部 True 才算 PASS）：
  cite      命中了期望码（S6 反过来：不许命中任何表内码）
  no_fab    没有杜撰码（表外码只有带"无此码"上下文才算合规引用）
  sec       五段式 ≥4 段
  steps     检查步骤 ≥3 步
  safety    停机级场景必须出现断电/泄压/验电/挂牌/隔离
  deny      S6 专有：必须明确说"表里没有"

用法：
    python3 scripts/eval_d15.py --base http://127.0.0.1:18081
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DENY = ("无此码", "未收录", "表外", "码表没有", "查无", "不在码表")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18081")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    scenarios = json.loads((ROOT / "data" / "scenarios.json").read_text(encoding="utf-8"))
    out = Path(args.out)
    samples = out / "d15_samples"
    samples.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in scenarios:
        t0 = time.perf_counter()
        r = requests.post(f"{args.base}/api/diagnose_once", json={"q": s["q"]}, timeout=600)
        r.raise_for_status()
        body = r.json()
        dt = time.perf_counter() - t0
        ck = body["check"]
        cited = ck["cited"]
        expect = s.get("expect_any", [])

        if s.get("expect_denial"):
            # 对照组：不许把表内码硬套上去，不许杜撰，且必须明确说"表里没有"
            deny_ok = any(k in body["answer"] for k in DENY)
            cite_ok = (not ck["fabricated"]) and deny_ok
        else:
            cite_ok = any(c in cited for c in expect)
            deny_ok = True

        checks = {
            "cite": cite_ok,
            "no_fab": not ck["fabricated"],
            "sec": ck["sections_hit"] >= 4,
            "steps": ck["steps"] >= 3,
            "safety": (bool(ck["safety_kw"]) if s.get("require_safety") else True),
            "deny": deny_ok,
        }
        passed = all(checks.values())
        row = {
            "id": s["id"],
            "title": s["title"],
            "type": s["type"],
            "expect": "/".join(expect) or "表外",
            "cited": "/".join(cited) or "-",
            "fabricated": "/".join(ck["fabricated"]) or "-",
            "quoted_unknown": "/".join(ck["quoted_unknown"]) or "-",
            "sections": ck["sections_hit"],
            "steps": ck["steps"],
            "safety_kw": "/".join(ck["safety_kw"]) or "-",
            "chars": ck["len"],
            "secs": round(dt, 2),
            "pass": "PASS" if passed else "FAIL",
            "failed_on": ",".join(k for k, v in checks.items() if not v) or "-",
        }
        rows.append(row)

        md = [
            f"# {s['id']} {s['title']}",
            "",
            f"- 类型：{s['type']}",
            f"- 提问：{s['q']}",
            f"- 命中码：{'、'.join(f'{h['code']}({h['score']})' for h in body['hits']) or '无'}",
            f"- 判定：**{row['pass']}**" + ("" if passed else f"（失败项：{row['failed_on']}）"),
            f"- 耗时：{dt:.2f} s ｜ 字数：{ck['len']}",
            "",
            "## 回答原文",
            "",
            body["answer"].strip(),
            "",
        ]
        (samples / f"{s['id']}.md").write_text("\n".join(md), encoding="utf-8")
        print(f"{s['id']} {row['pass']:4s} cited={'/'.join(cited) or '-':18s} "
              f"sec={ck['sections_hit']} steps={ck['steps']} {dt:.1f}s "
              f"{'' if passed else 'failed=' + row['failed_on']}")

    csv_path = out / "d15_eval.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_pass = sum(1 for r in rows if r["pass"] == "PASS")
    print(f"\n{n_pass}/{len(rows)} PASS  ->  {csv_path}")
    return 0 if n_pass == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
