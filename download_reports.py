#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
第零步：从巨潮资讯网（cninfo）批量下载 14 家 A 股银行 2023/2024/2025 年年报 PDF。

作业原文「财报 PDF 不必传进仓库，写清下载脚本即可」，本脚本即为该脚本。
下载后目录结构与 extract/extract.py 期望的完全一致：

    assignment/银行年报/{公司简称}{6位代码}.SH/{公司简称}{代码}.SH-{年}年年度报告.pdf

用法：
    python download_reports.py --dry-run              # 只看会下哪些、不下
    python download_reports.py --one 招商银行          # 先试一家
    python download_reports.py                        # 全量 14 家 × 3 年 = 42 份

说明：
- 走巨潮公开的检索接口（先 topSearch 拿 orgId，再查年度报告公告），无需登录、无需 key。
- 公告标题体例不统一（2025 年及以后是「XX银行股份有限公司2025年度报告」，
  早年是「2019年年度报告」），所以年份用正则 `(20\\d{2})\\s*年?年度报告` 抽，
  并排除「摘要 / 英文版 / 已取消 / 更正」这些同名干扰项。
- 幂等：本地已存在且大小和公告声明值相差 5% 以内的直接跳过，可反复运行续传。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_OUT = BASE.parent / "银行年报"        # assignment/银行年报/

# 14 家 A 股银行（与 extract.py / 语料目录一致）
BANKS: list[tuple[str, str]] = [
    ("工商银行", "601398"),
    ("农业银行", "601288"),
    ("中国银行", "601988"),
    ("建设银行", "601939"),
    ("邮储银行", "601658"),
    ("交通银行", "601328"),
    ("招商银行", "600036"),
    ("中信银行", "601998"),
    ("民生银行", "600016"),
    ("光大银行", "601818"),
    ("浙商银行", "601916"),
    ("兴业银行", "601166"),
    ("江苏银行", "600919"),
    ("厦门银行", "601187"),
]
DEFAULT_YEARS = [2023, 2024, 2025]

TOPSEARCH = "http://www.cninfo.com.cn/new/information/topSearch/query"
ANNOUNCE = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
STATIC = "http://static.cninfo.com.cn/"

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
HEADERS = {
    "User-Agent": UA,
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
    "X-Requested-With": "XMLHttpRequest",
    "Accept": "*/*",
}

# 标题里的年份：兼容「2025年度报告」和「2019年年度报告」
YEAR_RE = re.compile(r"(20\d{2})\s*年?\s*年度报告")
# 同名干扰项：摘要、英文版、作废/更正稿，以及同时在港交所披露的「H股公告-年度报告」
# （中行/建行/工行等 A+H 银行会多发一份港股版，标题只差「H股公告-」几个字，
#   但版式是港股双语排版，不是本项目要的 A 股纯中文版）
BAD_WORDS = ("摘要", "英文", "English", "取消", "更正", "补充", "问询",
             "H股", "港股", "H 股")


def _post(url: str, data: dict, timeout: int = 30, retries: int = 3) -> bytes:
    body = urllib.parse.urlencode(data).encode()
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=HEADERS, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:                     # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"请求失败 {url}: {last}")


def resolve_org(code: str) -> tuple[str, str] | None:
    """代码 → (orgId, 简称)。巨潮的公告查询必须带 orgId。"""
    raw = _post(TOPSEARCH, {"keyWord": code, "maxNum": 10})
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return None
    for it in items:
        if it.get("code") == code and it.get("orgId"):
            return it["orgId"], it.get("zwjc", "")
    return None


def list_annual_reports(code: str, org_id: str, page_size: int = 30,
                        max_page: int = 4) -> list[dict]:
    """取该公司所有「年度报告」公告（不含摘要/更正）。"""
    out: list[dict] = []
    for page in range(1, max_page + 1):
        data = {
            "pageNum": page, "pageSize": page_size,
            "column": "sse", "tabName": "fulltext", "plate": "sh",
            "stock": f"{code},{org_id}",
            "searchkey": "", "secid": "",
            "category": "category_ndbg_szsh",      # 年报
            "trade": "", "seDate": "",
            "sortName": "", "sortType": "", "isHLtitle": "true",
        }
        js = json.loads(_post(ANNOUNCE, data))
        anns = js.get("announcements") or []
        out.extend(anns)
        if len(anns) < page_size:
            break
        time.sleep(0.5)
    return out


def pick(anns: list[dict], year: int) -> dict | None:
    """从公告里挑出 year 年度的报告正文（排除摘要/更正/英文版）。"""
    cands = []
    for a in anns:
        title = a.get("announcementTitle") or ""
        m = YEAR_RE.search(title)
        if not m or int(m.group(1)) != year:
            continue
        if any(w in title for w in BAD_WORDS):
            continue
        cands.append(a)
    if not cands:
        return None
    # 同年多份时取公告时间最新的正文
    cands.sort(key=lambda a: a.get("announcementTime") or 0, reverse=True)
    return cands[0]


def download(url: str, dst: Path, timeout: int = 300, retries: int = 3) -> int:
    """下到 .part 再改名，中断不会留下半个 PDF。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={**HEADERS, "Accept": "application/pdf"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
            with open(tmp, "rb") as f:
                if f.read(5) != b"%PDF-":
                    raise RuntimeError("下载内容不是 PDF")
            tmp.replace(dst)
            return dst.stat().st_size
        except Exception as e:                     # noqa: BLE001
            last = e
            tmp.unlink(missing_ok=True)
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"下载失败 {url}: {last}")


def main() -> None:
    ap = argparse.ArgumentParser(description="从巨潮下载 A 股银行年报 PDF")
    ap.add_argument("--one", type=str, help="只处理指定公司（简称或代码，支持模糊匹配）")
    ap.add_argument("--years", type=str, default=",".join(map(str, DEFAULT_YEARS)),
                    help="要下载的报告年度，逗号分隔（默认 2023,2024,2025）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"输出根目录（默认 {DEFAULT_OUT}）")
    ap.add_argument("--dry-run", action="store_true", help="只列出将下载的文件，不实际下载")
    args = ap.parse_args()

    years = [int(y) for y in args.years.split(",") if y.strip()]
    banks = BANKS
    if args.one:
        kw = args.one.strip()
        banks = [b for b in BANKS if kw in b[0] or kw in b[1]]
        if not banks:
            sys.exit(f"没有匹配「{args.one}」的公司，可选：{', '.join(n for n, _ in BANKS)}")

    print(f"目标：{len(banks)} 家 × {len(years)} 年，输出到 {args.out}")
    ok = skip = miss = fail = 0
    todo = []

    for name, code in banks:
        org = resolve_org(code)
        if not org:
            print(f"✗ {name}{code}  解析 orgId 失败（接口异常或代码不存在）")
            fail += len(years)
            continue
        org_id, _zwjc = org
        try:
            anns = list_annual_reports(code, org_id)
        except Exception as e:                     # noqa: BLE001
            print(f"✗ {name}{code}  查询公告失败：{e}")
            fail += len(years)
            continue

        for year in years:
            a = pick(anns, year)
            folder = args.out / f"{name}{code}.SH"
            dst = folder / f"{name}{code}.SH-{year}年年度报告.pdf"
            if not a:
                print(f"✗ {name}{code} {year}  没有找到「{year}年度报告」公告")
                miss += 1
                continue
            expect = int(a.get("adjunctSize") or 0) * 1024
            if dst.exists() and expect and abs(dst.stat().st_size - expect) <= expect * 0.05:
                print(f"· {name}{code} {year}  已存在 {dst.stat().st_size/1e6:.1f}MB，跳过")
                skip += 1
                continue
            title = a.get("announcementTitle", "")
            url = STATIC + a["adjunctUrl"]
            if args.dry_run:
                print(f"→ {dst.name}\n    {title}  ({expect/1e6:.1f}MB)  {url}")
                todo.append((dst, url))
                continue
            try:
                size = download(url, dst)
                print(f"✓ {name}{code} {year}  {size/1e6:.1f}MB  {dst.relative_to(args.out)}")
                ok += 1
            except Exception as e:                 # noqa: BLE001
                print(f"✗ {name}{code} {year}  {e}")
                fail += 1
            time.sleep(1.0)                        # 对接口客气一点

    if args.dry_run:
        print(f"\n[dry-run] 待下载 {len(todo)} 份，已存在 {skip} 份，未找到 {miss} 份")
        return
    print(f"\n完成：新下载 {ok}，已存在跳过 {skip}，未找到 {miss}，失败 {fail}")
    print(f"输出目录：{args.out}")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
