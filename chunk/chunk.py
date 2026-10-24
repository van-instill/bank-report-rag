# -*- coding: utf-8 -*-
"""
第二步：结构化文本 → 检索块（chunk）

对应作业A要求 / PPT 第25页：
  - 每块 800 字、重合 120 字、**句末收尾**（不在句子中间切断）
  - 每块带四个标签：公司 · 章节 · 页码 · 块序号
  - 向量化时把「公司名 + 章节名」拼进文本（"公司名是最强的锚"）
  - 表格按行切，一行一条 `科目 | 本期 | 上期`

=================================================================
三个必须讲清楚的设计决定
-----------------------------------------------------------------
1) 分块不跨页。
   页码是引用出处的原子单位，一旦跨页就说不清"这段在第几页"。
   实测一份年报单页正文均值 1028 字、中位 991 字，一页正好切成 1~2 块，
   所以「按页切」不会浪费块，反而让引用精确到页。

2) 主表页不再重复生成正文块。
   三张主表的数字在页面 text 里是散落的碎行（PyMuPDF 按坐标输出，顺序是乱的），
   如果同时切正文和表格，同一批数字会进两个块，互相抢召回。
   所以：该页只要有**有效主表**，就只出表格块。

3) 表格先"整形"再切，不能直接切原始 markdown。
   实测有框线表里 53% 存在合并单元格（`<br>` 把多个科目名和多个数字压在同一个格子里），
   直接切会切出 `营业收入 营业利润 利润总额 ... | 339,123 -0.48 344,783 ...` 这种无法对应的一坨。
   处理办法见 normalize_table()：按 <br> 拆行 + 比值对齐。
   同时要丢掉伪表：实测 437 张 borderless 里有 55 张是单列散文（审计报告被误判成表）、
   44 张几乎不含数字，这些不是表，不能当表切。
=================================================================
"""

import argparse
import json
import os
import re
import sys
import time

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# ==================== 路径配置 ====================
BASE = Path(__file__).resolve().parent.parent          # assignment-A/
RAW_DIR = BASE / "data" / "raw"
OUT_DIR = BASE / "data" / "chunks"

# ==================== 切块参数（PPT 第25页） ====================
CHUNK_SIZE = 800      # 每块目标字数
OVERLAP = 120         # 相邻块重合字数
MIN_CHUNK = 60        # 短于此的正文块丢弃（封面/页脚残片）
MIN_TABLE_ROWS = 2    # 少于 2 行数据的表不当表处理
MAX_HEADER_LEN = 200  # 表头超过这个长度说明解析歪了，不用它
HEAD_MAX = 120        # 每个表格块里重复的表头最多留这么多字

# 句子结束符：中文句末 + 分号 + 换行（年报里换行几乎都意味着一个语义单元结束）
SENT_END = "。！？；!?;\n"

# 表格里的单元格内换行标记（PyMuPDF 用 <br> 表示一格多行）
BR = "<br>"

# 页眉页脚噪声（表格首行常混进这些）
NOISE_ROW_PATTERNS = [
    re.compile(r"^\s*第\s*\d+\s*页\s*$"),
    re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$"),
    re.compile(r"^.{0,30}股份有限公司.{0,10}$"),
    re.compile(r"^.{0,20}年度报告[（(].{0,10}[）)]\s*$"),
    re.compile(r"^.{0,20}年年度报告\s*$"),
    re.compile(r"^第[一二三四五六七八九十]+[章节].{0,20}$"),
]

# 目录页特征：大量点引导线
TOC_DOTS = re.compile(r"\.{6,}|…{3,}")

# 「编号式章节标题」：工行/建行/中行/农行/交行/邮储/浙商/江苏 等 8 家用这种体例，
# 不写「第X节」，而是每章以 "4. 公司基本情况简介" 这样的独立行开头。
# 要求：无冒号（正文条目是 "1. 法定中文名称：..."）、无句读、不太长。
NUM_HEADING = re.compile(r"^\s*(\d{1,2})[\.、]\s*([^\d：:，。；]{2,24})$")

# 块边缘的页眉页脚残留：各银行页脚写法不一，第一步没全覆盖掉，
# 留在块尾会让「句末收尾」失效（实测江苏/民生/兴业因此有 5~10% 的块尾是页脚）。
MARGIN_NOISE = [
    re.compile(r"BANK\s+OF\b", re.I),
    re.compile(r"ANNUAL\s+REPORT", re.I),
    re.compile(r"^\s*\d{1,4}\s*$"),
    re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$"),
]


def trim_margins(text: str, company: str) -> str:
    """去掉块首尾的页眉页脚残留行，让块真正结束在正文的句末。"""
    tail_nl = text.endswith("\n")      # split/join 会吃掉结尾换行，得记住补回来
    lines = text.split("\n")

    def noise(line: str) -> bool:
        s = line.strip()
        if not s:
            return True
        if s == company:
            return True
        return any(p.search(s) for p in MARGIN_NOISE)

    while lines and noise(lines[0]):
        lines.pop(0)
    while lines and noise(lines[-1]):
        lines.pop()
    out = "\n".join(lines)
    return out + "\n" if (tail_nl and out) else out


# ==================== 正文切块 ====================
def split_sentences(text: str):
    """
    按句末标点切句，**保留句末的标点/换行**。
    注意：必须保留换行符，否则把句子用 "" 拼回去时，年报的分行会全部粘成一坨
    （实测会粘出 "...第三章 管理层讨论与分析小微贷款业务风险管控本公司坚决贯彻..."）。
    """
    out, buf = [], []
    for ch in text:
        buf.append(ch)
        if ch in SENT_END:
            s = "".join(buf).lstrip()
            if s.strip():
                out.append(s)
            buf = []
    tail = "".join(buf).lstrip()
    if tail.strip():
        out.append(tail)
    return out


def pack_stream(items, size=CHUNK_SIZE, overlap=OVERLAP):
    """
    把 (句子, 页码) 流装成块。用于「同一章节内允许跨页续切」：
    单页往往不足 800 字，严格按页切会切出一堆小碎块；
    允许在**同一章节内**跨页续切后，块长更贴近要求的 800 字，
    页码则记成区间（pdf_page 起、pdf_page_end 止）。

    items: [(sentence, pdf_page), ...]
    返回: [ [(sentence, page), ...], ... ]
    """
    chunks, cur, cur_len = [], [], 0
    for s, pg in items:
        if len(s) > size:                       # 超长句：先收尾，再硬切
            if cur:
                chunks.append(cur)
                cur, cur_len = [], 0
            for i in range(0, len(s), size):
                piece = s[i:i + size]
                if len(piece) >= 40:
                    chunks.append([(piece, pg)])
            continue

        if cur_len + len(s) > size and cur:
            chunks.append(cur)
            # 重叠按「字符」取尾部，而不是按整句取：
            # 按整句取时，若下一句很长会被整段丢弃，实测重合会掉到 82~90 字。
            # 句末收尾约束的是块**结尾**，块开头从句子中间开始是允许的（用于衔接上下文）。
            tail_pg = cur[-1][1]
            tail_txt = "".join(x for x, _ in cur)[-overlap:]
            cur = [(tail_txt, tail_pg)] if tail_txt else []
            cur_len = len(tail_txt)
            # 重叠 + 新句仍超长时，从重叠部分的头部裁剪
            while cur and cur_len + len(s) > size:
                t, p = cur[0]
                need = cur_len + len(s) - size
                if need >= len(t):
                    cur.pop(0)
                    cur_len -= len(t)
                else:
                    cur[0] = (t[need:], p)
                    cur_len -= need

        cur.append((s, pg))
        cur_len += len(s)

    if cur:
        chunks.append(cur)
    return chunks


def is_toc_page(text: str) -> bool:
    """目录页：大量 '......123' 点引导线。这种页切出来的块全是噪声。"""
    return len(TOC_DOTS.findall(text)) >= 5


# 银行年报通用章节词表。各行体例差别很大，实测分三类：
#   1) 招商/中信/光大/兴业/民生/厦门：第X节 + 章节名（第一步已能识别）
#   2) 工商/江苏：编号式 "4. 公司基本情况简介"
#   3) 建设/中行/邮储/浙商/农行：**纯标题，连编号都没有**（"公司基本情况" 直接起一行）
# 所以词表兜底是必需的，否则 8 家银行的块章节标签全为空。
# 长标题放前面，避免「公司基本情况」抢了「公司基本情况及主要财务指标」。
SECTION_TITLES = [
    "公司基本情况及主要财务指标", "公司基本情况简介", "公司基本情况",
    "主要会计数据和财务指标", "主要财务指标", "财务概要", "财务摘要", "会计数据和财务指标摘要",
    "管理层讨论与分析", "经营情况讨论与分析", "财务报表分析", "经营业绩分析",
    "环境和社会责任", "环境、社会及管治报告", "社会责任",
    "董事、监事、高级管理人员和员工情况",
    "股份变动及股东情况", "普通股股份变动及股东情况",
    "重要提示", "目录", "释义", "备查文件", "审计报告", "财务报告",
    "公司治理", "重要事项", "关联交易", "风险管理", "资本管理", "内部控制",
    "战略定位及企业文化", "发展战略及核心竞争力", "企业文化", "战略目标",
    "排名与获奖情况", "业务综述", "业务回顾", "经营回顾", "专题",
]

# 标题前的编号，如 "2 "、"2.1 "、"4. "、"（一）"
TITLE_PREFIX = re.compile(r"^\s*(?:\d+(?:\.\d+)*[\.、]?|[（(][一二三四五六七八九十]+[）)])\s*")


def detect_section_title(text: str):
    """
    从页面开头 4 行里认章节标题。用于「第X节」体例之外的那 8 家银行。
    只认短行、不含标点的行，避免把正文句子误当标题。
    """
    for line in text.split("\n")[:4]:
        s = TITLE_PREFIX.sub("", line.strip()).strip()
        if not s or len(s) > 24 or re.search(r"[。，；：!?]", s):
            continue
        for t in SECTION_TITLES:
            if s == t or (t in s and len(s) <= len(t) + 10):
                # "金融风险管理（续）" 是跨页续标，和正章归一，否则同一章会碎成好几个标签
                s = re.sub(r"[（(]续[）)]\s*$", "", s).strip()
                return s
    return None


# ==================== 表格整形 ====================
def _clean_cell(c: str) -> str:
    c = (c or "").replace(BR, "\n").replace("**", "")
    c = c.replace("\u00a0", " ")
    # PyMuPDF 对无表头表格会吐出 Col1/Col2 占位符，属噪声
    c = re.sub(r"^Col\d+$", "", c.strip())
    return "\n".join(x.strip() for x in c.split("\n") if x.strip())


def _is_noise_row(cells) -> bool:
    joined = " ".join(cells).strip()
    if not joined:
        return True
    for p in NOISE_ROW_PATTERNS:
        if p.match(joined):
            return True
    return False


def _is_separator(cells) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells if c.strip()) and any(c.strip() for c in cells)


def _expand_merged_row(cells):
    """
    处理一格里塞了多行的情况。要先区分两种完全不同的成因：

      A) **纵向合并单元格**（要拆）：多个科目名 + 多个数字被压进同一行，
         特征是有 **≥2 个格子同时是多行**，且行数有公约数。
         例：col0 有 7 个科目名、col2 有 21 个数字 => k=7，还原成 7 行。
      B) **文字折行**（不能拆）：长科目名太长被动换行，通常**只有一个格子**多行。
         例："扣除非经常性损益后归属于本行普通股股东的\\n基本每股收益"
         早期版本把 B 当成 A，导致 83% 的正常行被误判、有框线表几乎全被丢弃。

    返回 (rows, bogus)：
      bogus=True 表示这一行确实是 A 类但数字对不上——一个数字要复制给多个科目
      （实测：7 个科目共用 1 个 337,488），拼出来的 "营业利润 | 337,488" 是错数。
      这种行要丢，绝不能喂给检索。
    """
    lines = [c.split("\n") if c else [] for c in cells]
    counts = [len(x) for x in lines]
    multi_idx = [i for i, n in enumerate(counts) if n > 1]

    # ---- B 类：只有一个格子多行 => 文字折行，原样保留（把换行变空格即可）----
    if len(multi_idx) < 2:
        # 但如果唯一的那个多行格子塞了 ≥3 个短条目，而其他格子是单个数字，
        # 说明是「多科目共用一个数字」的错位，整行丢弃（p14 那类）
        if len(multi_idx) == 1:
            i = multi_idx[0]
            others = [c for j, c in enumerate(cells) if j != i and c]
            short = all(len(x) <= 25 for x in lines[i])
            if counts[i] >= 3 and short and others and all(re.fullmatch(r"[\d,.\-%()（）]+", o) for o in others):
                return [], True
        return [cells], False

    # ---- A 类：≥2 个格子多行 => 纵向合并，找公约数展开 ----
    multi_counts = [counts[i] for i in multi_idx]
    k = min(multi_counts)
    if k < 2 or k > 30 or any(n % k for n in multi_counts):
        return [cells], False

    # 非空、只有 1 段、且含数字的格会被复制 k 份 => 数值错位
    for c, n in zip(cells, counts):
        if n == 1 and c and re.search(r"\d", c):
            return [], True

    rows = []
    for i in range(k):
        row = []
        for c in cells:
            parts = c.split("\n") if c else [""]
            if len(parts) == 1:
                row.append(parts[0])
            elif len(parts) == k:
                row.append(parts[i])
            else:                       # len(parts) = k * r，取第 i 组
                r = len(parts) // k
                row.append(" | ".join(parts[i * r:(i + 1) * r]))
        rows.append(row)
    return rows, False


def parse_markdown_table(md: str):
    """markdown 表格 → (header, rows)。丢掉分隔行、页眉页脚行、空行。"""
    raw = []
    raw, sep_at = [], None
    for line in md.split("\n"):
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [_clean_cell(c) for c in line.strip("|").split("|")]
        if _is_separator(cells):
            if sep_at is None:
                sep_at = len(raw)        # 记录分隔行位置：它上面就是表头
            continue
        raw.append(cells)
    if not raw:
        return [], [], ""

    n_cols = max(len(r) for r in raw)
    raw = [r + [""] * (n_cols - len(r)) for r in raw]

    # 去掉首部的页眉页脚行（只在开头连续出现时删，避免误删表内数据行）
    while raw and _is_noise_row(raw[0]):
        raw.pop(0)
    if not raw:
        return [], [], ""

    # ---- 表头定位 ----
    # 有框线表：to_markdown() 一定会在表头后打一行 |---|---|，
    #   所以分隔行之上就是真表头（哪怕它只有一行）。这比"猜首行"可靠得多。
    # 无框线主表：没有分隔行，要去找「项目/科目」那一行当表头，并把上一行的年份行拼上去。
    note = ""
    if sep_at is not None and 0 < sep_at <= len(raw):
        header, rest = raw[sep_at - 1], raw[sep_at:]
    else:
        hi = None
        for i, cells in enumerate(raw[:8]):
            if sum(1 for c in cells if c) >= 2 and any(re.search(r"项目|科目|名称", c) for c in cells):
                hi = i
                break
        if hi is None:                       # 退路：第一个「≥2 个非空格」的行
            for i, cells in enumerate(raw[:8]):
                if sum(1 for c in cells if c) >= 2:
                    hi = i
                    break
        if hi is None:
            header, rest = [], raw
        else:
            header = raw[hi]
            # 上一行若是「年份行」（只有年份、没有金额），纵向拼成完整表头
            if hi >= 1:
                prev = raw[hi - 1]
                if any(re.match(r"^\s*\d{4}\s*年", c) for c in prev) and sum(1 for c in prev if c) <= 3:
                    # 年份行在上、"12月31日"在下的情况要拼成「2024年12月31日」，
                    # 所以是 prev + 当前格（反过来会拼出「12月31日2024年」）
                    header = [(b + a) if (a and b) else (a or b) for a, b in zip(header, prev)]
            rest = raw[hi + 1:]
            # 表头之前若写了「单位：人民币百万元」，这是解读数字的关键上下文，单独带出来
            for cells in raw[:hi]:
                joined = " ".join(c for c in cells if c)
                if "单位" in joined:
                    note = joined[:40]

    # 表头不合常理（太长 / 塞了一堆数字）说明这张表 PyMuPDF 解析歪了，不要当表头
    head_txt = _row_text(header)
    if len(head_txt) > MAX_HEADER_LEN or len(re.findall(r"[\d,]{4,}", head_txt)) > 3:
        header = []

    rows = []
    n_rows = n_bad = 0
    for cells in rest:
        n_rows += 1
        expanded, bad = _expand_merged_row(cells)
        if bad:
            n_bad += 1
            continue                    # 只丢这一行，别废整张表
        for r in expanded:
            if all(not c for c in r) or _is_noise_row(r):
                continue
            rows.append(r)
    # 错位行超过一半，说明这张表整体不可信，退回正文块
    if n_rows and n_bad / n_rows > 0.5:
        return [], [], ""
    # 清空空格后多数行只剩一个值 => 这其实是列表不是表格，别当表切
    if rows and sum(1 for r in rows if sum(1 for c in r if c) >= 2) / len(rows) < 0.5:
        return [], [], ""
    return header, rows, note


def is_real_table(header, rows) -> bool:
    """
    判定解析出来的东西到底是不是「能用的数据表」。不合格就丢掉，退回正文块。
    实测 437 张 borderless 里：55 张单列（审计报告散文被误判成表）、44 张几乎没数字。

    判据：
      1) ≥2 行数据、≥2 列
      2) ≥15% 的行含 4 位以上数字（真表才有金额）
      3) 单行不超过 3 倍块长（否则是合并单元格没拆开的一坨，切不出可用的行）
    """
    if len(rows) < MIN_TABLE_ROWS:
        return False
    if max((len(r) for r in rows), default=0) < 2:
        return False
    hit = sum(1 for r in rows if re.search(r"[\d,]{4,}", " ".join(r)))
    if hit / len(rows) < 0.15:
        return False
    if max(len(_row_text(r)) for r in rows) > 3 * CHUNK_SIZE:
        return False
    return True


def _row_text(cells):
    """一行 → '科目 | 本期 | 上期'（丢掉空格子，避免出现 '|  |'）"""
    return " | ".join(c.replace("\n", " ") for c in cells if c)


def table_chunks(caption: str, header, rows, note: str = "", size=CHUNK_SIZE):
    """
    把表格按行打包成块，每块都带上表头，保证块脱离表格也能读懂。
    表头本身超长时只截前 HEAD_MAX 字，绝不把整段表头复制进每个块
    （曾因此把一张 8 千字的表炸成 45 万字）。
    note：如「单位：人民币百万元」，是解读数字的关键上下文，每个块都要带上。
    """
    head = _row_text(header)[:HEAD_MAX]
    blocks, buf, blen = [], [], len(head) + len(note)

    for r in rows:
        line = _row_text(r)
        if not line:
            continue
        # 单行超长（合并单元格没拆开）：硬切成 size 以内，避免产生巨型块
        pieces = [line[i:i + size] for i in range(0, len(line), size)] if len(line) > size else [line]
        for piece in pieces:
            if buf and blen + len(piece) + 1 > size:
                blocks.append(buf)
                buf, blen = [], len(head) + len(note)
            buf.append(piece)
            blen += len(piece) + 1
    if buf:
        blocks.append(buf)

    out = []
    for b in blocks:
        parts = []
        if caption:
            parts.append(f"【{caption}】")
        if note:
            parts.append(note)
        if head:
            parts.append(head)
        parts.extend(b)
        t = "\n".join(parts)
        if "|" in t:                # 没有任何分隔符 = 一列值，不是可读的表格行，丢掉
            out.append(t)
    return out


# ==================== 单份年报处理 ====================
def build_tag_line(company, year, section, page, page_end=None, extra=None):
    """四标签：公司 · 章节 · 页码 ·（表名）"""
    bits = [f"{company} {year}年年报"]
    if section:
        bits.append(section)
    bits.append(f"第{page}页" if not page_end or page_end == page else f"第{page}-{page_end}页")
    if extra:
        bits.append(extra)
    return "【" + " · ".join(bits) + "】"


def process_jsonl(path: Path, write=True):
    company = year = ticker = None
    out_records = []
    n_text = n_table = 0

    # 正文流：[(句子, 页码), ...]，在同章节内累积后跨页续切成块
    stream = []
    stream_section = [None]
    stream_printed = {}
    seq_by_page = {}          # 页码 -> 该页已产出的正文块数（块序号来源）

    def flush_stream():
        """把当前累积的句子流切成块并落盘到 out_records。"""
        nonlocal n_text
        if not stream:
            return
        for group in pack_stream(stream):
            raw_text = "".join(s for s, _ in group)
            text = trim_margins(raw_text, company)      # 去掉块首尾的页脚残留
            if len(text.strip()) < MIN_CHUNK:
                continue
            p0, p1 = group[0][1], group[-1][1]
            seq = seq_by_page.get(p0, 0)          # 块序号 = 在该起始页内的第几块
            seq_by_page[p0] = seq + 1
            out_records.append({
                "chunk_id": f"{ticker}_{year}_p{p0:04d}_{seq:02d}",
                "company": company, "ticker": ticker, "year": year,
                "section": stream_section[0] or "",
                "pdf_page": p0, "pdf_page_end": p1,
                "printed_page": stream_printed.get(p0),
                "seq": seq, "kind": "text",
                "table_caption": None,
                "text": text,
                "embed_text": build_tag_line(company, year, stream_section[0], p0, p1) + "\n" + text,
                "n_chars": len(text),
            })
            seq += 1
            n_text += 1
        stream.clear()

    for line in open(path, encoding="utf-8"):
        rec = json.loads(line)
        company, year, ticker = rec["company"], rec["year"], rec["ticker"]
        page = rec["pdf_page"]
        text = rec.get("text", "")
        stream_printed[page] = rec.get("printed_page")

        # 章节：优先用第一步提取的「第X节」标签；没有的话（8 家编号式体例）
        # 从页面开头的编号标题兜底；再没有就继承上一页的章节
        section = (rec.get("section")
                   or detect_section_title(text)
                   or stream_section[0]
                   or "")
        cid_base = f"{ticker}_{year}_p{page:04d}"

        # 章节变了 -> 先把上一章的正文流切完（章节是硬边界，不能跨章节拼块）
        if section != stream_section[0]:
            flush_stream()
            stream_section[0] = section

        # ---------- 表格：先整形，再按行切 ----------
        valid_main_table = False
        page_table_chars = 0
        t_seq = 0
        for t in rec.get("tables", []):
            caption = t.get("caption") or ""
            header, rows, note = parse_markdown_table(t.get("markdown", ""))
            if not is_real_table(header, rows):
                continue                      # 伪表 / 解析歪了：不产表格块，内容仍留在正文块里
            blocks = table_chunks(caption, header, rows, note)
            if not blocks:
                continue
            if t.get("type") == "borderless":
                valid_main_table = True       # 只有真出了块，才算"这页由表格代表"
            for block in blocks:
                out_records.append({
                    "chunk_id": f"{cid_base}_T{t_seq}",
                    "company": company, "ticker": ticker, "year": year,
                    "section": section,
                    "pdf_page": page, "pdf_page_end": page,
                    "printed_page": rec.get("printed_page"),
                    "seq": t_seq, "kind": "table",
                    "table_caption": caption or None,
                    "text": block,
                    "embed_text": build_tag_line(company, year, section, page, None, caption or None) + "\n" + block,
                    "n_chars": len(block),
                })
                t_seq += 1
                n_table += 1
                page_table_chars += len(block)

        # ---------- 正文：主表页 / 表格主导页 / 目录页 不入流 ----------
        # 「表格主导页」判据：该页表格块的字数 ≥ 正文的 60%。
        # 这类页的正文几乎是表格数字的平铺重复，再切一份正文块会让同一批数字
        # 进两个块互相抢召回（江苏银行这种每页都有表的年报膨胀率会到 1.5 倍）。
        table_dominant = page_table_chars >= 0.6 * max(1, len(text))
        if valid_main_table or table_dominant or is_toc_page(text) or not text.strip():
            flush_stream()                    # 中间被表格页打断，就断开，避免块跨过表格页
            continue

        for s in split_sentences(text):
            stream.append((s, page))

    flush_stream()

    # 正文块跨页后，顺序可能与表格块交错，按页码排一下，便于人工抽查
    out_records.sort(key=lambda r: (r["pdf_page"], 0 if r["kind"] == "text" else 1, r["seq"]))

    if write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / path.name
        with open(out, "w", encoding="utf-8") as fp:
            for r in out_records:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "公司": company, "年份": year,
        "正文块": n_text, "表格块": n_table, "合计": len(out_records),
        "字数": sum(r["n_chars"] for r in out_records),
    }


def _worker(task):
    path, write = task
    try:
        return process_jsonl(path, write=write)
    except Exception as e:
        return {"公司": path.stem, "年份": None, "正文块": 0, "表格块": 0,
                "合计": 0, "字数": 0, "错误": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser(description="年报结构化文本 → 检索块")
    ap.add_argument("--one", type=str, help="只跑指定公司（文件名关键词）")
    ap.add_argument("--all", action="store_true", help="跑全部")
    ap.add_argument("--jobs", type=int, default=0, help="并行进程数（默认 CPU核数-1）")
    ap.add_argument("--show", type=int, default=0, help="打印前 N 个块的样例")
    args = ap.parse_args()

    files = sorted(RAW_DIR.glob("*.jsonl"))
    if args.one:
        files = [f for f in files if args.one in f.name]
    if not files:
        sys.exit(f"没有找到 jsonl：{RAW_DIR}（请先跑第一、二步）")

    cpu = os.cpu_count() or 2
    jobs = args.jobs if args.jobs > 0 else max(1, min(8, cpu - 1))
    jobs = min(jobs, len(files))

    print(f"待切块 {len(files)} 份，并行 {jobs} 进程")
    print(f"参数：块 {CHUNK_SIZE} 字 / 重合 {OVERLAP} 字 / 句末收尾\n")
    t0 = time.time()
    stats = []

    if jobs <= 1:
        for f in files:
            stats.append(process_jsonl(f))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(_worker, (f, True)) for f in files]
            for fut in as_completed(futs):
                stats.append(fut.result())

    for s in sorted(stats, key=lambda x: (x["公司"] or "", x["年份"] or 0)):
        flag = f"  ❌{s['错误']}" if s.get("错误") else ""
        print(f"{s['公司']:12s} {s['年份']} 正文块{s['正文块']:>5d} 表格块{s['表格块']:>4d} "
              f"合计{s['合计']:>5d} 字{s['字数']:>9,}{flag}")

    print(f"\n完成 {len(stats)} 份，耗时 {time.time()-t0:.1f} 秒")
    print(f"合计块 {sum(s['合计'] for s in stats):,}，"
          f"其中正文 {sum(s['正文块'] for s in stats):,}、表格 {sum(s['表格块'] for s in stats):,}，"
          f"总字数 {sum(s['字数'] for s in stats):,}")
    print(f"输出目录：{OUT_DIR}")

    if args.show:
        f = sorted(OUT_DIR.glob("*.jsonl"))[0]
        print(f"\n===== 样例（{f.name}）=====")
        for i, line in enumerate(open(f, encoding="utf-8")):
            if i >= args.show:
                break
            r = json.loads(line)
            print(f"\n--- {r['chunk_id']} kind={r['kind']} 页{r['pdf_page']} "
                  f"章节={r['section']} {r['n_chars']}字 ---")
            print(r["text"][:400])


if __name__ == "__main__":
    main()
