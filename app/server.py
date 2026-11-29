# -*- coding: utf-8 -*-
"""D15 业务演示服务：FastAPI 代理 llama-server，出口过校验。

启动顺序（两条命令）：
    llama-server -m models/qwen2.5-3b-instruct-q4_k_m.gguf -c 2048 -t 2 --port 18080
    uvicorn app.server:app --host 0.0.0.0 --port 18081

为什么中间加一层而不是页面直连 llama-server：
    ① 检索注入（把命中的码表条目塞进 system prompt）
    ② 出口校验（回答里的码必须能查到，越界就标红）
    ③ 前端只认我们自己的 SSE 协议，换后端（vLLM/TGI）时页面不用改
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.kb import KnowledgeBase, check_output, foreign_codes, refuse_unknown

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KB = KnowledgeBase(os.environ.get("KB_PATH", str(ROOT / "data" / "fault_codes.json")))
LLM_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:18080") + "/v1/chat/completions"
LLM_HEALTH = os.environ.get("LLAMA_URL", "http://127.0.0.1:18080") + "/health"
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen2.5-3b-instruct-q4_k_m")

app = FastAPI(title="EdgeServe 设备问诊 Demo", version="d15")


class Ask(BaseModel):
    q: str
    k: int = 3
    max_tokens: int = 400
    temperature: float = 0.2


def _payload(messages: list[dict], a: Ask, stream: bool) -> dict:
    return {
        "messages": messages,
        "max_tokens": a.max_tokens,
        "temperature": a.temperature,
        "top_p": 0.9,
        "stream": stream,
        "cache_prompt": True,
    }


@app.get("/")
def index():
    return FileResponse(str(HERE / "static" / "index.html"))


@app.get("/api/kb")
def kb_list():
    return [
        {"code": e["code"], "title": e["title"], "severity": e["severity"], "tag": e["tag"]}
        for e in KB.entries
    ]


@app.get("/api/kb/{code}")
def kb_one(code: str):
    e = KB.by_code.get(code.upper())
    if not e:
        return JSONResponse({"error": f"码表无 {code}"}, status_code=404)
    return e


@app.get("/api/scenarios")
def scenarios():
    p = ROOT / "data" / "scenarios.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@app.get("/api/health")
def health():
    try:
        r = httpx.get(LLM_HEALTH, timeout=3.0)
        return {"llama": r.status_code == 200, "upstream": LLM_URL, "model": MODEL_NAME,
                "entries": len(KB.entries)}
    except Exception as exc:  # noqa: BLE001
        return {"llama": False, "upstream": LLM_URL, "error": str(exc), "entries": len(KB.entries)}


@app.post("/api/diagnose")
async def diagnose(a: Ask):
    body = await run_diagnose(a)
    return StreamingResponse(stream_events(body), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def stream_events(state: dict):
    """把诊断过程压成统一的 SSE 协议；有 guard 命中时不走模型，只推固定答复。"""
    async def gen():
        yield "data: " + json.dumps(state["head"], ensure_ascii=False) + "\n\n"
        if state.get("guard"):
            yield "data: " + json.dumps({"type": "delta", "t": state["text"]}, ensure_ascii=False) + "\n\n"
        else:
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("POST", LLM_URL, json=state["payload"]) as r:
                        r.raise_for_status()
                        async for line in r.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            chunk = line[5:].strip()
                            if chunk == "[DONE]":
                                break
                            obj = json.loads(chunk)
                            delta = (obj["choices"][0].get("delta") or {}).get("content") or ""
                            if delta:
                                state["buf"].append(delta)
                                yield "data: " + json.dumps({"type": "delta", "t": delta}, ensure_ascii=False) + "\n\n"
            except Exception as exc:  # noqa: BLE001
                yield "data: " + json.dumps({"type": "error", "msg": f"上游不可用：{exc}"}, ensure_ascii=False) + "\n\n"
            state["text"] = "".join(state["buf"])
        yield "data: " + json.dumps(
            {"type": "check", "text": state["text"],
             "result": check_output(state["text"], KB, state["require_safety"])},
            ensure_ascii=False,
        ) + "\n\n"
        yield "data: [DONE]\n\n"
    return gen()


async def run_diagnose(a: Ask) -> dict:
    foreign = foreign_codes(a.q, KB)
    messages, hits = KB.build_messages(a.q, k=a.k)
    head = {
        "type": "hits",
        "guard": bool(foreign),
        "foreign": foreign,
        "codes": [h.code for h in hits],
        "scores": [h.score for h in hits],
        "entries": [
            {"code": h.code, "title": h.entry["title"], "severity": h.entry["severity"],
             "tag": h.entry["tag"], "symptoms": h.entry["symptoms"]}
            for h in hits
        ],
    }
    return {
        "head": head,
        "hits": hits,
        "guard": bool(foreign),
        "text": refuse_unknown(a.q, foreign) if foreign else "",
        "buf": [],
        "payload": _payload(messages, a, True),
        "require_safety": any(h.entry.get("severity") == "停机" for h in hits) or bool(foreign),
    }


@app.post("/api/diagnose_once")
async def diagnose_once(a: Ask):
    """非流式，给压测/验收脚本用。"""
    foreign = foreign_codes(a.q, KB)
    messages, hits = KB.build_messages(a.q, k=a.k)
    require_safety = any(h.entry.get("severity") == "停机" for h in hits) or bool(foreign)
    if foreign:
        text = refuse_unknown(a.q, foreign)
        guard = True
    else:
        guard = False
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                r = await client.post(LLM_URL, json=_payload(messages, a, False))
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": f"上游不可用：{exc}"}, status_code=502)
    return {
        "q": a.q,
        "guard": guard,
        "foreign": foreign,
        "hits": [{"code": h.code, "score": h.score, "title": h.entry["title"]} for h in hits],
        "answer": text,
        "check": check_output(text, KB, require_safety),
    }
