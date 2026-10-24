"""
第五步：评估 —— 10 道题逐题跑问答，记录召回块 / 对错 / 错因。

用法：
    python qa/eval.py                 # 跑全部 10 题，输出 JSON + Markdown
    python qa/eval.py --only 1,2,3    # 只跑指定几题

输出：
    data/eval_result.json   原始结果
    data/eval_report.md     可读报告（逐题：问题/回答/召回块/对错/错因）
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BASE = "http://127.0.0.1:8787"

# ------------------------------------------------------------------
# 10 道题。type 分类：
#   single   单公司·精确指标
#   table    表格还原
#   year     年份对比
#   cross    跨公司全景
#   edge     边界/困难（故意测局限）
# expect 是人工判分用的预期答案，note 记录判分要点。
# ------------------------------------------------------------------
CASES = [
    {
        "id": 1, "type": "single",
        "query": "招商银行2024年不良贷款率是多少",
        "expect": "0.95%",
        "note": "精确指标，术语密集，测 BM25 主力 + 向量补充。",
    },
    {
        "id": 2, "type": "single",
        "query": "工商银行2024年净利润是多少",
        "expect": "365,871 百万元（约 3658.71 亿）",
        "note": "精确指标，答案在合并利润表。",
    },
    {
        "id": 3, "type": "single",
        "query": "中信银行2024年拨备覆盖率是多少",
        "expect": "约 205% 上下（以年报为准）",
        "note": "精确指标，测「拨备覆盖率」术语召回。",
    },
    {
        "id": 4, "type": "table",
        "query": "招商银行2024年营业收入和营业利润分别是多少",
        "expect": "营业收入 337,488 百万元；营业利润约 156,xxx 百万元",
        "note": "表格按行列还原，测两个数字能否都答对、且不错位。",
    },
    {
        "id": 5, "type": "year",
        "query": "建设银行2024年不良贷款率比2023年是上升还是下降",
        "expect": "下降（2023 年 1.37% → 2024 年 1.34%）",
        "note": "测年份识别 + 跨年份对比。",
    },
    {
        "id": 6, "type": "cross",
        "query": "工商银行、建设银行、农业银行2024年谁的不良贷款率最高",
        "expect": "工商银行最高（约 1.34%），农行 1.30%，建行 1.34% 接近",
        "note": "跨公司全景题①：三家公司排序比较。",
    },
    {
        "id": 7, "type": "cross",
        "query": "2024年招商银行和兴业银行的净息差谁更高",
        "expect": "招商银行更高（约 2.0% 上下 vs 兴业更低）",
        "note": "跨公司全景题②：净息差对比，测术语+双公司召回。",
    },
    {
        "id": 8, "type": "edge",
        "query": "民生银行去年的赚钱能力怎么样",
        "expect": "口语+相对时间词，预期识别不了「去年」，可能答非所问",
        "note": "故意放的困难题：口语化 + 相对时间词，已知局限。",
    },
    {
        "id": 9, "type": "edge",
        "query": "平安银行2024年不良贷款率是多少",
        "expect": "平安银行不在 14 家语料内，应回答「资料未覆盖/无法确定」",
        "note": "故意放的困难题：公司不在语料里，测是否诚实说不确定。",
    },
    {
        "id": 10, "type": "cross",
        "query": "这14家银行里2024年资产规模最大的是哪家",
        "expect": "工商银行（资产总额最大）",
        "note": "跨公司全景题③：跨 14 家排序，测大范围召回能力。",
    },
]


def ask(query: str, timeout=180):
    body = json.dumps({"query": query}).encode("utf-8")
    req = urllib.request.Request(
        BASE + "/api/ask", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="",
                    help="只跑指定题号，逗号分隔，如 1,2,3")
    args = ap.parse_args()

    only = {int(x) for x in args.only.split(",") if x.strip()} if args.only else None
    cases = [c for c in CASES if only is None or c["id"] in only]

    results = []
    for c in cases:
        print(f"[{c['id']}/{len(CASES)}] {c['query']}  …", flush=True)
        t0 = time.time()
        try:
            r = ask(c["query"])
            err = r.get("error")
        except Exception as e:
            r, err = {}, str(e)
        rec = {
            "id": c["id"], "type": c["type"], "query": c["query"],
            "expect": c["expect"], "note": c["note"],
            "answer": (r.get("answer") or "") if not err else "",
            "error": err,
            "elapsed": round(time.time() - t0, 2),
            "entities": {
                "companies": (r.get("ctx") or {}).get("companies"),
                "years": (r.get("ctx") or {}).get("years"),
                "filtered": (r.get("ctx") or {}).get("filtered"),
            },
            "refs": [
                {"no": x["no"], "company": x["company"], "year": x["year"],
                 "section": x["section"], "pdf_page": x["pdf_page"],
                 "pdf_page_end": x["pdf_page_end"],
                 "table_caption": x["table_caption"], "kind": x["kind"],
                 "snippet": x["snippet"][:180]}
                for x in r.get("refs", [])
            ],
        }
        results.append(rec)

    DATA.mkdir(exist_ok=True)
    (DATA / "eval_result.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成可读 Markdown 报告
    lines = ["# 作业 A 评估报告 —— 10 题逐题记录\n",
             f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n",
             "> 判分列「对/错/待核」为人工依据 `expect` 与回答比对后填写；",
             "> 「错在哪」记录召回与生成的具体问题。\n",
             "| # | 类型 | 问题 | 对/错 | 错在哪 |",
             "|---|------|------|:----:|--------|"]
    for r in results:
        lines.append(f"| {r['id']} | {r['type']} | {r['query']} | 待核 | — |")
    lines.append("")
    for r in results:
        lines.append(f"## 第 {r['id']} 题 · {r['type']}\n")
        lines.append(f"**问题**：{r['query']}\n")
        lines.append(f"**预期**：{r['expect']}\n")
        lines.append(f"**识别实体**：公司={r['entities']['companies']} 年份={r['entities']['years']} 候选块={r['entities']['filtered']}\n")
        if r["error"]:
            lines.append(f"**错误**：{r['error']}\n")
        lines.append(f"**回答**：\n\n{r['answer'] or '（空）'}\n")
        lines.append("**召回块**：\n")
        for x in r["refs"]:
            loc = f"p{x['pdf_page']}-{x['pdf_page_end']}"
            lines.append(f"- [{x['no']}] {x['company']}{x['year']} {loc} {x['section']} {x['table_caption'] or ''} ({x['kind']})")
        lines.append(f"\n**判分**：待核　**错在哪**：—\n")
        lines.append("---\n")

    (DATA / "eval_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n完成。结果写入 data/eval_result.json 与 data/eval_report.md")


if __name__ == "__main__":
    main()
