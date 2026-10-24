"""
第四步：问答后端 —— 检索召回 + DeepSeek 生成（答案带出处）。

一条 HTTP 服务，用 Python 标准库就够了，不引入 flask/fastapi/openai：
  - http.server  提供静态页 + /api/ask 接口
  - urllib       直连 DeepSeek 的 OpenAI 兼容接口
  - 复用第三步  index.search.HybridSearcher 做双路检索

为什么不用 openai SDK：DeepSeek 的 API 与 OpenAI 完全兼容，一个 POST
就能搞定，省掉一个依赖（这台机器装包有批量删除保护，能少装就少装）。

用法：
    python qa/server.py            # 默认 127.0.0.1:8787
    python qa/server.py --port 9000 --no-vector   # 只跑 BM25，加速调试

关键设计 —— 答案「带出处」是怎么做到的：
  1. 检索返回 top-k 块，每块带 company/year/section/pdf_page 出处
  2. 拼成上下文，每块标 [1] [2] ... 序号
  3. prompt 里硬性要求：只依据这些块回答，每句末尾标 [n] 引用对应块
  4. 前端把 [n] 角标渲染成可点击、悬浮显示原文、点击展开出处
  这样任何一句话都能点回它依据的原文块，杜绝「答案查无出处」。
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# 让 server.py 无论从哪个目录启动都能 import 到 index 包
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "index"))

# 索引/向量模型是重资源，进程启动时只加载一次，所有请求共享
from search import HybridSearcher, parse_query  # noqa: E402

# ------------------------------------------------------------------
# 配置
# ------------------------------------------------------------------
# 从 .env 读 DEEPSEEK_API_KEY。.env 已被 .gitignore 忽略，不会进仓库。
def _load_env():
    env = {}
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


ENV = _load_env()
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY") or ENV.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_URL = os.environ.get("DEEPSEEK_BASE_URL") or ENV.get(
    "DEEPSEEK_BASE_URL", "https://api.deepseek.com/chat/completions")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL") or ENV.get(
    "DEEPSEEK_MODEL", "deepseek-chat")   # deepseek-chat 指向 V3，deepseek-reasoner 指向 R1

TOP_K = int(os.environ.get("QA_TOP_K") or 8)      # 检索召回块数
MAX_CONTEXT_CHARS = int(os.environ.get("QA_MAX_CTX") or 12000)  # 拼给模型的上下文上限

# ------------------------------------------------------------------
# DeepSeek 调用
# ------------------------------------------------------------------
SYSTEM_PROMPT = """你是一名严谨的银行年报问答助手。你会收到「问题」和若干「资料片段」，
每个片段以 [序号] 开头，并标注了出处（公司、年份、章节、页码）。

回答必须遵守：
1. 只依据给出的资料片段回答，绝不使用片段之外的常识或记忆补充具体数字、结论。
2. 每一句有事实依据的话，句末都要用 [序号] 标注它来自哪个片段；一句话涉及多个片段就标多个。
3. 如果资料不足以回答，就直说「根据现有资料无法确定」，不要编造。
4. 涉及数字时照抄片段原文的数字，不要四舍五入、不要换算。
5. 用简洁的中文，先给结论，再给必要说明。"""


def build_context(hits):
    """把召回块拼成带 [序号] 和出处的上下文。"""
    parts = []
    refs = []   # 供前端渲染出处卡片
    for i, h in enumerate(hits, 1):
        src = f"{h['company']}{h['year']}年年报"
        loc = f"第{h['pdf_page']}页" if h['pdf_page'] == h['pdf_page_end'] \
            else f"第{h['pdf_page']}-{h['pdf_page_end']}页"
        if h["section"]:
            loc += f" · {h['section']}"
        if h["table_caption"]:
            loc += f" · {h['table_caption']}"
        parts.append(f"[{i}] 出处：{src} {loc}\n{h['text'].strip()}")
        refs.append({
            "no": i,
            "company": h["company"], "ticker": h["ticker"], "year": h["year"],
            "section": h["section"], "pdf_page": h["pdf_page"],
            "pdf_page_end": h["pdf_page_end"], "printed_page": h["printed_page"],
            "kind": h["kind"], "table_caption": h["table_caption"],
            "chunk_id": h["chunk_id"],
            "snippet": h["snippet"],
        })
    return "\n\n".join(parts), refs


def call_deepseek(user_prompt: str, context: str, timeout=120):
    """同步调用 DeepSeek，返回 (answer_text, error)。"""
    if not DEEPSEEK_API_KEY:
        return None, "未配置 DEEPSEEK_API_KEY（请在 .env 里填入）"

    body = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【问题】\n{user_prompt}\n\n【资料片段】\n{context}"},
        ],
        "temperature": 0.2,      # 事实问答，压低随机性
        "max_tokens": 1500,
        "stream": False,
    }
    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip(), None
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        return None, f"DeepSeek HTTP {e.code}: {detail[:300]}"
    except Exception as e:
        return None, f"DeepSeek 调用失败: {e}"


# ------------------------------------------------------------------
# 检索 + 生成 主流程
# ------------------------------------------------------------------
def answer_question(query: str, searcher: HybridSearcher):
    t0 = time.time()
    result = searcher.search(query, topk=TOP_K)
    hits = result["hits"]
    ctx = result["ctx"]

    if not hits:
        return {
            "query": query,
            "answer": "未检索到相关段落，无法回答。",
            "refs": [], "ctx": ctx,
            "elapsed": round(time.time() - t0, 2), "error": None,
        }

    # 控制上下文长度：超出上限就按 rank 截断
    context, refs = build_context(hits)
    while len(context) > MAX_CONTEXT_CHARS and len(hits) > 2:
        hits = hits[:-1]
        context, refs = build_context(hits)

    answer, err = call_deepseek(query, context)
    return {
        "query": query,
        "answer": answer if answer else "",
        "refs": refs,
        "ctx": ctx,
        "elapsed": round(time.time() - t0, 2),
        "error": err,
    }


# ------------------------------------------------------------------
# HTTP 服务
# ------------------------------------------------------------------
WEB_DIR = Path(__file__).resolve().parent / "web"

_CTYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
           ".js": "application/javascript; charset=utf-8", ".svg": "image/svg+xml",
           ".png": "image/png", ".ico": "image/x-icon", ".json": "application/json"}


class Handler(BaseHTTPRequestHandler):
    searcher: HybridSearcher = None   # 由 main 注入

    def log_message(self, *a):  # 静默默认日志
        pass

    def _send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path):
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _CTYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send_file(WEB_DIR / "index.html")
        # 只允许访问 web 目录内的静态文件，防路径穿越
        rel = path.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if str(target).startswith(str(WEB_DIR.resolve())) and target.is_file():
            return self._send_file(target)
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/ask":
            return self._send_json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            query = (payload.get("query") or "").strip()
        except Exception:
            return self._send_json({"error": "bad request"}, 400)
        if not query:
            return self._send_json({"error": "empty query"}, 400)
        if not DEEPSEEK_API_KEY:
            return self._send_json({"error": "服务器未配置 DEEPSEEK_API_KEY"}, 500)
        try:
            res = answer_question(query, self.searcher)
            return self._send_json(res)
        except Exception as e:
            return self._send_json({"error": str(e)}, 500)


def main():
    ap = argparse.ArgumentParser(description="银行年报 RAG 问答服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--no-vector", action="store_true", help="不加载向量，只跑 BM25（调试用）")
    args = ap.parse_args()

    if not DEEPSEEK_API_KEY:
        print("⚠️  未读取到 DEEPSEEK_API_KEY，请先在 assignment-A/.env 里配置后重启。")

    print("加载双路索引中（首次约 10~30 秒，含向量模型）…", flush=True)
    searcher = HybridSearcher(load_vec=not args.no_vector)
    Handler.searcher = searcher

    print(f"模型: {DEEPSEEK_MODEL}  检索块数: {TOP_K}")
    print(f"服务已启动 → http://{args.host}:{args.port}")
    print("在浏览器打开上面的地址即可提问；Ctrl+C 停止。", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
