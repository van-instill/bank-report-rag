"""
第三步验收：检索质量

不看「索引建成了没有」，只看「问得对不对」。
每个用例给出：期望公司 / 期望年份 / 答案里必然出现的词，
自动判定 top-k 里有没有命中，并分别跑 BM25 路、向量路、融合路，
看两路各自捞回了什么、融合后有没有变好。

判定口径：
  hit@k   top-k 中存在「公司+年份都对、且正文含关键词」的块
  MRR     第一个命中块的倒数名次（越接近 1 越好）
  strict  命中的块必须同时满足 公司 / 年份 / 关键词 三个条件
  loose   只要求 关键词 命中（放宽公司，用来看「跨公司题」的召回）

用法：
    python verify_index.py
    python verify_index.py --verbose        # 打印每题的命中块
    python verify_index.py --topk 10
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from search import HybridSearcher

# ------------------------------------------------------------------
# 用例集：覆盖「单公司指标 / 财务数据 / 同义改写 / 跨年 / 跨公司全景」五类
# ------------------------------------------------------------------
CASES = [
    # --- 单公司 · 风险指标（答案通常在正文里） ---
    dict(q="招商银行2024年不良贷款率是多少", c="招商银行", y=2024,
         kw=["不良贷款率"], type="风险指标"),
    dict(q="兴业银行2024年的拨备覆盖率", c="兴业银行", y=2024,
         kw=["拨备覆盖率"], type="风险指标"),
    dict(q="中国银行2024年核心一级资本充足率", c="中国银行", y=2024,
         kw=["核心一级资本充足率"], type="资本充足"),

    # --- 单公司 · 财务数据（答案通常在表格里） ---
    dict(q="建设银行2024年营业收入是多少", c="建设银行", y=2024,
         kw=["营业收入"], type="财务数据"),
    dict(q="农业银行2024年吸收存款余额", c="农业银行", y=2024,
         kw=["吸收存款"], type="财务数据"),
    dict(q="中信银行2024年手续费及佣金净收入", c="中信银行", y=2024,
         kw=["手续费"], type="财务数据"),
    dict(q="工商银行2024年净息差", c="工商银行", y=2024,
         kw=["净息差"], type="财务数据"),

    # --- 同义改写：问法和年报措辞不一样，主要考向量路 ---
    dict(q="招行2024年不良率", c="招商银行", y=2024,
         kw=["不良"], type="同义改写"),
    dict(q="民生银行去年的赚钱能力怎么样", c="民生银行", y=2024,
         kw=["净利润", "营业收入"], type="同义改写"),

    # --- 跨年对比：同一家两个年份 ---
    dict(q="招商银行2023年和2024年净利润的变化", c="招商银行", y=None,
         kw=["净利润"], type="跨年对比"),

    # --- 跨公司全景：不给公司名，看能不能召回多家 ---
    dict(q="各家银行2024年不良贷款率对比", c=None, y=2024,
         kw=["不良贷款率"], type="跨公司全景"),
    dict(q="2024年哪家银行拨备覆盖率最高", c=None, y=2024,
         kw=["拨备覆盖率"], type="跨公司全景"),

    # --- 规模/总量：答案几乎只存在于主表 ---
    dict(q="招商银行2024年总资产规模", c="招商银行", y=2024,
         kw=["资产总额", "总资产"], type="规模总量"),
    dict(q="邮储银行2024年客户贷款总额", c="邮储银行", y=2024,
         kw=["贷款总额", "发放贷款"], type="规模总量"),

    # --- 多指标同问：一句话里两个需求，看能不能同时召回 ---
    dict(q="建设银行2024年净利润和不良贷款率", c="建设银行", y=2024,
         kw=["净利润"], type="多指标"),

    # --- 简称/代码：考别名归一 ---
    dict(q="工行的资本充足率", c="工商银行", y=None,
         kw=["资本充足率"], type="简称别名"),
    dict(q="601166 2024年的营业收入", c="兴业银行", y=2024,
         kw=["营业收入"], type="简称别名"),

    # --- 主题/概念：没有精确术语，主要考向量的语义能力 ---
    dict(q="招商银行在零售业务方面的优势", c="招商银行", y=None,
         kw=["零售"], type="主题概念"),

    # --- 边界：这家银行不在语料里，系统应退化为全库检索而不是瞎编 ---
    # 它必然「失败」，单独看，不计入汇总，用来验证兜底行为
    dict(q="平安银行2024年的经营情况", c="平安银行", y=2024,
         kw=["营业收入"], type="未收录公司", exclude=True),
]


def hit_at(hits, case, strict=True):
    """返回 (是否命中, 名次) —— 名次从 1 开始，0 表示未命中。"""
    for i, h in enumerate(hits, 1):
        if not any(k in h["text"] for k in case["kw"]):
            continue
        if strict:
            if case["c"] and h["company"] != case["c"]:
                continue
            if case["y"] and h["year"] != case["y"]:
                continue
        return True, i
    return False, 0


def dedup(hits, topk):
    """同一页只留最高分的那块——相邻块有 120 字重合，不去重会占满前几名。"""
    seen, out = set(), []
    for h in hits:
        key = (h["company"], h["year"], h["pdf_page"])
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
        if len(out) >= topk:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    s = HybridSearcher()
    modes = ["bm25", "vector", "hybrid"]
    scored = [c for c in CASES if not c.get("exclude")]
    summary = {m: {"hit5": 0, "hit10": 0, "mrr": 0.0, "n": 0} for m in modes}

    print(f"\n{'=' * 100}")
    print(f"检索质量验收：{len(scored)} 个用例 × {len(modes)} 种检索方式，"
          f"top-{args.topk}（另有 {len(CASES) - len(scored)} 个边界用例不计分）")
    print(f"{'=' * 100}\n")
    print(f"{'用例':<34} {'类型':<10} {'BM25':<14} {'向量':<14} {'融合':<14}")
    print("-" * 100)

    detail = []
    for case in CASES:
        row = {}
        for m in modes:
            r = s.search(case["q"], topk=args.topk, mode=m)
            hits = dedup(r["hits"], args.topk)
            ok5, rank5 = hit_at(hits[:5], case)
            ok10, rank10 = hit_at(hits[:10], case)

            row[m] = {"ok5": ok5, "rank": rank10, "hits": hits,
                      "companies": len({h["company"] for h in hits[:5]})}
            if case.get("exclude"):
                continue
            st = summary[m]
            st["n"] += 1
            st["hit5"] += int(ok5)
            st["hit10"] += int(ok10)
            if rank10:
                st["mrr"] += 1.0 / rank10

        q_short = case["q"] if len(case["q"]) <= 30 else case["q"][:28] + ".."
        if case.get("exclude"):
            q_short = "（边界）" + q_short
        cells = []
        for m in modes:
            v = row[m]
            mark = "✅" if v["ok5"] else ("△" if v["rank"] else "❌")
            cells.append(f"{mark} 第{v['rank'] or '-'}名" if v["rank"] else f"{mark}")
        print(f"{q_short:<34} {case['type']:<10} "
              f"{cells[0]:<14} {cells[1]:<14} {cells[2]:<14}")
        detail.append((case, row))

    print("-" * 100)
    print(f"\n{'汇总':<12} {'hit@5':>10} {'hit@10':>10} {'MRR':>8}")
    for m in modes:
        st = summary[m]
        n = st["n"]
        print(f"{m:<12} {st['hit5'] / n * 100:9.0f}% {st['hit10'] / n * 100:9.0f}% "
              f"{st['mrr'] / n:8.3f}")

    # ---- 跨公司全景题单独看：召回了几家公司 ----
    print("\n跨公司全景题（看前 5 名覆盖了几家公司）：")
    for case, row in detail:
        if case["type"] != "跨公司全景":
            continue
        n = row["hybrid"]["companies"]
        flag = "✅" if n >= 3 else "⚠️"
        print(f"  {flag} {case['q']}  → 前5名覆盖 {n} 家")

    # ---- 逐题详情 ----
    if args.verbose:
        print(f"\n{'=' * 100}\n逐题命中详情（融合路）\n{'=' * 100}")
        for case, row in detail:
            print(f"\n【{case['type']}】{case['q']}")
            print(f"  期望：{case['c'] or '任意公司'} / {case['y'] or '任意年份'} / 含「{case['kw']}」")
            for i, h in enumerate(row["hybrid"]["hits"][:5], 1):
                ok = any(k in h["text"] for k in case["kw"])
                c_ok = (not case["c"]) or h["company"] == case["c"]
                y_ok = (not case["y"]) or h["year"] == case["y"]
                mark = "✅" if (ok and c_ok and y_ok) else ("词✅" if ok else "  ")
                print(f"   {i}. {mark} {h['source']}")
                print(f"      {h['snippet'][:110].replace(chr(10), ' / ')}")

    # ---- 落盘，供写报告用 ----
    out = {
        "topk": args.topk,
        "n_cases": len(scored),
        "summary": {
            m: {
                "hit@5": round(summary[m]["hit5"] / summary[m]["n"], 4),
                "hit@10": round(summary[m]["hit10"] / summary[m]["n"], 4),
                "mrr": round(summary[m]["mrr"] / summary[m]["n"], 4),
                "n": summary[m]["n"],
            } for m in modes
        },
        "cases": [],
    }
    for case, row in detail:
        out["cases"].append({
            "query": case["q"], "type": case["type"],
            "expect": {"company": case["c"], "year": case["y"], "keywords": case["kw"]},
            "results": {
                m: [{"rank": i, "chunk_id": h["chunk_id"], "company": h["company"],
                     "year": h["year"], "pdf_page": h["pdf_page"],
                     "source": h["source"], "snippet": h["snippet"][:300]}
                    for i, h in enumerate(row[m]["hits"][:5], 1)]
                for m in modes
            },
        })
    dst = Path(__file__).resolve().parent.parent / "data" / "verify_index_result.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n详细结果已保存：{dst}")


if __name__ == "__main__":
    main()
