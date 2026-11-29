# -*- coding: utf-8 -*-
"""D15 命令行问诊客户端：走同一套 SSE 协议，逐字打印，末尾打印校验结果。

用法：
    python3 cli/demo_cli.py -q "1 号机报 F301 跳停了，温度 106℃"
    python3 cli/demo_cli.py          # 交互模式
"""
from __future__ import annotations

import argparse
import json

import requests

BASE = "http://127.0.0.1:18081"


def ask(q: str, base: str = BASE) -> None:
    with requests.post(f"{base}/api/diagnose", json={"q": q}, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            o = json.loads(chunk)
            if o["type"] == "hits":
                hits = "、".join(f"{c}({s})" for c, s in zip(o["codes"], o["scores"])) or "无"
                print(f"\n[检索] {hits}\n")
            elif o["type"] == "delta":
                print(o["t"], end="", flush=True)
            elif o["type"] == "error":
                print(f"\n[错误] {o['msg']}")
            elif o["type"] == "check":
                ck = o["result"]
                print("\n")
                print(f"[校验] 引用码={ck['cited'] or '无'} 越界码={ck['fabricated'] or '无'} "
                      f"五段={ck['sections_hit']}/5 步骤={ck['steps']} 安全={ck['safety_kw'] or '无'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", default=None)
    ap.add_argument("--base", default=BASE)
    a = ap.parse_args()
    if a.question:
        ask(a.question, a.base)
        return
    print("输入现场描述，空行退出。")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        ask(q, a.base)


if __name__ == "__main__":
    main()
