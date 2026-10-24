# -*- coding: utf-8 -*-
"""
第二步验收脚本：检查 chunk 质量是否满足作业A / PPT 第25页的要求。

查六件事：
  1) 块长分布：是否在 800 字附近，有没有超长块
  2) 重合：相邻块之间是否真的重合了约 120 字（太少=断句丢上下文，太多=冗余）
  3) 句末收尾：块尾是不是落在句末标点上
  4) 四标签完整：公司 / 章节 / 页码 / 块序号 是否都有
  5) 表格块：是否按行切（每行一个 `科目 | 本期 | 上期`）
  6) 覆盖度：切块后的字数与原文字数相比有没有异常膨胀或丢失

用法：
    python verify_chunks.py                # 全量
    python verify_chunks.py --one 招商银行   # 单家
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CHUNK_DIR = BASE / "data" / "chunks"
RAW_DIR = BASE / "data" / "raw"

CHUNK_SIZE = 800
OVERLAP = 120
SENT_END = "。！？；!?;\n】"


def overlap_len(a: str, b: str, max_check: int = 400) -> int:
    """a 的尾部与 b 的开头重合多少字（取最长匹配，上限 max_check）。"""
    for n in range(min(len(a), len(b), max_check), 0, -1):
        if a[-n:] == b[:n]:
            return n
    return 0


def check_one(path: Path):
    chunks = [json.loads(l) for l in open(path, encoding="utf-8")]
    if not chunks:
        return None

    lens = [c["n_chars"] for c in chunks]
    text_chunks = [c for c in chunks if c["kind"] == "text"]
    table_chunks = [c for c in chunks if c["kind"] == "table"]

    # 相邻正文块的重合（按输出顺序，跨页续切后不再按页分组）
    text_chunks.sort(key=lambda x: (x["pdf_page"], x["seq"]))
    ovs = [overlap_len(a["text"], b["text"]) for a, b in zip(text_chunks, text_chunks[1:])]

    # 句末收尾：块尾是换行/句末标点算合格。
    # 例外：块尾恰好是一行短小标题（如「董事长致辞」，本身不带标点）也算合格断点；
    # 真正不合格的是「一段像正文的长句被从中间切断」——那一定是超长句硬切的产物。
    def ok_end(t: str) -> bool:
        t = t.rstrip(" \t")
        if not t:
            return False
        if t.endswith("\n") or t[-1] in SENT_END:
            return True
        last_line = t.split("\n")[-1].strip()
        return len(last_line) <= 30          # 短标题行，天然断点

    bad_end = sum(1 for c in text_chunks if not ok_end(c["text"]))

    # 四标签
    missing = sum(1 for c in chunks if not (c.get("company") and c.get("pdf_page")
                                            and c.get("seq") is not None))
    no_section = sum(1 for c in chunks if not c.get("section"))

    # 表格块是否按行列可读
    table_bad = sum(1 for c in table_chunks if "|" not in c["text"])

    raw_chars = 0
    if (RAW_DIR / path.name).exists():
        for line in open(RAW_DIR / path.name, encoding="utf-8"):
            raw_chars += len(json.loads(line)["text"])

    return {
        "文件": path.name,
        "块数": len(chunks),
        "正文块": len(text_chunks),
        "表格块": len(table_chunks),
        "平均长度": int(statistics.mean(lens)),
        "中位长度": int(statistics.median(lens)),
        "最大长度": max(lens),
        "超长块": sum(1 for x in lens if x > CHUNK_SIZE * 1.15),
        "重合均值": int(statistics.mean(ovs)) if ovs else 0,
        "无重合对数": sum(1 for x in ovs if x == 0),
        "非句末收尾": bad_end,
        "标签残缺": missing,
        "章节为空": no_section,
        "表块不可读": table_bad,
        "切块字数": sum(lens),
        "原文字数": raw_chars,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", type=str, help="只看某家公司")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    files = sorted(CHUNK_DIR.glob("*.jsonl"))
    if args.one:
        files = [f for f in files if args.one in f.name]
    if not files:
        sys.exit(f"没有 chunk 文件，请先跑 chunk.py。目录：{CHUNK_DIR}")

    print(f"验收 {len(files)} 份\n" + "=" * 92)
    print(f"{'文件':26s} {'块数':>5s} {'正文':>5s} {'表格':>5s} {'均长':>4s} {'中位':>4s} "
          f"{'超长':>4s} {'重合':>4s} {'断句':>4s} {'标签':>4s} 判定")

    problems = 0
    agg = []
    for f in files:
        r = check_one(f)
        if not r:
            print(f"{f.name:26s} ⚠️ 空文件")
            problems += 1
            continue
        agg.append(r)
        flags = []
        if r["超长块"]:
            flags.append(f"超长{r['超长块']}")
        if r["重合均值"] < OVERLAP * 0.5:
            flags.append(f"重合偏少{r['重合均值']}")
        if r["非句末收尾"] > r["正文块"] * 0.05:
            flags.append(f"断句{r['非句末收尾']}")
        if r["标签残缺"]:
            flags.append(f"缺标签{r['标签残缺']}")
        if r["表块不可读"]:
            flags.append(f"表块坏{r['表块不可读']}")
        if flags:
            problems += 1
        print(f"{r['文件']:26s} {r['块数']:>5d} {r['正文块']:>5d} {r['表格块']:>5d} "
              f"{r['平均长度']:>4d} {r['中位长度']:>4d} {r['超长块']:>4d} "
              f"{r['重合均值']:>4d} {r['非句末收尾']:>4d} {r['标签残缺']:>4d} "
              f"{'✅' if not flags else '⚠️ ' + ' '.join(flags)}")

    print("=" * 92)
    tot = sum(r["块数"] for r in agg)
    print(f"共 {len(agg)} 份，{tot:,} 块"
          f"（正文 {sum(r['正文块'] for r in agg):,} / 表格 {sum(r['表格块'] for r in agg):,}）")
    print(f"块长：平均 {int(statistics.mean([r['平均长度'] for r in agg]))}，"
          f"最大 {max(r['最大长度'] for r in agg)}，超长块合计 {sum(r['超长块'] for r in agg)}")
    print(f"重合：均值 {int(statistics.mean([r['重合均值'] for r in agg if r['重合均值']]))}"
          f"（目标 {OVERLAP}）")
    print(f"章节为空 {sum(r['章节为空'] for r in agg):,} 块"
          f"（{sum(r['章节为空'] for r in agg)/tot*100:.1f}%，封面/前言页无章节属正常）")
    ratio = sum(r["切块字数"] for r in agg) / max(1, sum(r["原文字数"] for r in agg))
    print(f"切块字数 / 原文字数 = {ratio:.2f}（含 120 字重合与表头重复，1.05~1.20 属正常）")
    print(f"\n有问题的 {problems} 份")


if __name__ == "__main__":
    main()
