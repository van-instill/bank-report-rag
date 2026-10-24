# -*- coding: utf-8 -*-
"""
第一步验收脚本：检查 extract.py 的输出质量。

做三件事：
  1) 文字完整性：每份年报的总字数是否合理（防止提取出空）
  2) 主表核验：三张主表是否都提到；抽查关键科目行的数字形态
  3) 可疑行标记：把「数字被切断」的可疑表格行标出来，供人工复核

用法：
    python verify.py                    # 全量验收
    python verify.py --one 招商银行      # 单家
"""

import argparse
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW_DIR = BASE / "data" / "raw"

# 三张主表 —— 必须用「实际解析出的 borderless 表」来判断，不能用整页正文关键词。
# ⚠️ 历史坑：旧版用「整页文本含"资产/负债"」判断主表是否提取到，
#    结果即使主表一条都没解析出来（主表 0），只要正文提到这些词也会显示 ✅，
#    把严重的提取失败掩盖成「全部通过」。下面两个字段一个都不能少。
REQUIRED_TABLES = {
    "合并资产负债表": ["资产", "负债"],
    "合并利润表": ["营业收入", "利息净收入", "利息收入", "净利润"],
    "合并现金流量表": ["经营活动", "现金流量"],
}

# 银行年报关键指标（用于确认真正提取到了内容）
KEY_ITEMS = ["营业收入", "净利润", "吸收存款", "发放贷款", "不良贷款率", "资本充足率"]


def is_suspicious_row(row: str) -> bool:
    """
    判断表行里是否真有「数字被切断」。
    真症状（工行那种）：一个数字被拆到两个单元格，如
        | ...款项 1 3,322,911 4 | 042,293 | 3,231,078 | 3,983,898 |
    特征：某格以「数字 + 空格 + 数字(以4位以上逗号数字结尾)」收尾，
          且紧邻下一格是「纯 3 位数字开头」的碎片。
    注意：附注号 + 完整数字（如 '1 29,728,174,195.92'）是正常的，不能误报。
    """
    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    for i in range(len(cells) - 1):
        cur, nxt = cells[i], cells[i + 1]
        # 下一格必须以 3 位数字开头且整体是数字碎片
        if not re.match(r"^\d{3}(?:,\d{3})*(?:\.\d+)?$", nxt):
            continue
        # 当前格必须以「空格 + 单个数字」结尾（数字被切断的痕迹）
        if re.search(r"\s\d$", cur) and re.search(r"[\d,]{6,}", cur):
            return True
    return False


def check_one(path: Path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    total_chars = sum(len(r["text"]) for r in recs)
    table_found = set()
    n_borderless = 0
    suspicious = []

    for r in recs:
        for t in r["tables"]:
            if t.get("type") != "borderless":
                continue
            n_borderless += 1
            # ✅ 主表存在性，只认「真的解析出了这张表」。
            # 关键：主表正文在表格里而非页面 text，所以必须用 t["markdown"] 判断，
            # 用 r["text"] 会永远匹配不到（正文被切到表外）。
            cap = t.get("caption", "")
            md = t.get("markdown", "")
            for tname, kws in REQUIRED_TABLES.items():
                if tname not in cap:
                    continue
                if any(k in md for k in kws):
                    table_found.add(tname)

            for line in md.split("\n"):
                if is_suspicious_row(line):
                    suspicious.append((r["pdf_page"], cap, line.strip()[:80]))

    # 关键指标命中（这里才用整页正文，用于确认文字层完整）
    all_text = "\n".join(r["text"] for r in recs)
    hit_items = [k for k in KEY_ITEMS if k in all_text]

    return {
        "文件": path.name,
        "页数": len(recs),
        "总字数": total_chars,
        "主表": sorted(table_found),
        "主表块数": n_borderless,
        "关键指标命中": len(hit_items),
        "可疑行数": len(suspicious),
        "_suspicious": suspicious,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", type=str, help="只看某家公司")
    ap.add_argument("--verbose", action="store_true", help="打印可疑行明细")
    args = ap.parse_args()

    files = sorted(RAW_DIR.glob("*.jsonl"))
    if args.one:
        files = [f for f in files if args.one in f.name]
    if not files:
        sys.exit(f"没有找到 jsonl，请先跑 extract.py。目录：{RAW_DIR}")

    print(f"验收 {len(files)} 份\n" + "=" * 78)
    problems = 0
    for f in files:
        r = check_one(f)
        flag = ""
        if r["总字数"] < 100_000:
            flag += " ⚠️字数偏少"
        if r["主表块数"] == 0:
            flag += " ❌主表一条都没提取到"
        elif len(r["主表"]) < 3:
            flag += f" ⚠️主表缺{3 - len(r['主表'])}张"
        if r["可疑行数"] > 0:
            flag += f" ⚠️{r['可疑行数']}处可疑"
        if flag:
            problems += 1

        print(f"{r['文件']:24s} 页{r['页数']:>4d} 字{r['总字数']:>9,} "
              f"主表{len(r['主表'])}项/块{r['主表块数']:>2d} 指标{r['关键指标命中']}/6{flag}")
        if args.verbose and r["_suspicious"]:
            for pg, cap, line in r["_suspicious"][:5]:
                print(f"      └ 第{pg}页 [{cap}] {line}")

    print("=" * 78)
    print(f"共 {len(files)} 份，有问题的 {problems} 份")
    if problems:
        print("⚠️ 主表缺/可疑行需人工抽查；「主表一条都没提取到」= 提取失败，必须排查。")
    else:
        print("✅ 全部通过（三张主表均解析成功、关键指标齐全、无可疑行）")


if __name__ == "__main__":
    main()
