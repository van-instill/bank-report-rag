# -*- coding: utf-8 -*-
"""
第一步：银行年报 PDF → 结构化文本（文字 + 表格按行列还原 + 页码/章节标签）

对应作业A要求：提取文字、表格按行列还原，切块时带公司/章节/页码。
对应 PPT：第23-24页（提取样本）、第25页（切块打标签）。

=================================================================
为什么这个脚本有两套表格处理逻辑（重要）
-----------------------------------------------------------------
银行年报的表格有两种形态，实测发现必须分开处理：
  1) 有框线表（承诺事项/关联交易/薪酬/部分附注）
     -> page.find_tables() 能识别，直接 to_markdown()
  2) 无框线表（资产负债表/利润表/现金流量表 三张主表）
     -> find_tables() 返回 0 张！纯靠文字坐标对齐
     -> 用 pdfplumber.extract_table(vertical_strategy="text") 自动定列还原
     实测招行2024年报第134页合并资产负债表即为这种形态。
     列数各行不同（招行 4 列、工行 6 列），所以绝不能写死列数。
=================================================================
性能说明：pdfplumber 句柄在 process_pdf 里每份 PDF 只 open 一次，
逐页复用、用完 close() 释放缓存。早期「每页重新 open 一次」的写法
全量要跑 48 分钟，现在约 10 分钟。
=================================================================

用法：
    python extract.py --probe              # 只探测，不写文件（先跑这个）
    python extract.py --one 招商银行        # 只跑一家，验证后再全量
    python extract.py --all                # 跑全部 42 份
"""

import argparse
import json
import os
import re
import sys
import time

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

try:
    import pymupdf
except ImportError:
    sys.exit("缺少依赖，请先安装：pip install pymupdf pdfplumber")

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

# ==================== 路径配置 ====================
BASE = Path(__file__).resolve().parent.parent          # assignment-A/
PDF_ROOT = BASE.parent / "银行年报"                     # assignment/银行年报/
RAW_OUT = BASE / "data" / "raw"
TABLE_OUT = BASE / "data" / "tables"
REPORT_OUT = BASE / "data" / "extract_report.csv"

# ==================== 常量 ====================
# 银行年报固定章节结构，用来给每页打「章节」标签。
# 注意：各行写法不一（有的写"第一节"，有的写"第一章"），所以用「第[一二三四五六七八九十]章/节 + 关键词」匹配。
SECTION_PATTERNS = [
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*重要提示"), "第一节 重要提示、目录和释义"),
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*公司简介"), "第二节 公司简介和主要财务指标"),
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*管理层讨论"), "第三节 管理层讨论与分析"),
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*公司治理"), "第四节 公司治理"),
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*(环境|社会责任|ESG)"), "第五节 环境和社会责任"),
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*重要事项"), "第六节 重要事项"),
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*股份变动"), "第七节 股份变动及股东情况"),
    (re.compile(r"第[一二三四五六七八九十]+\s*[章节]\s*财务报告"), "第八节 财务报告"),
]

# 三张主表：各银行命名不统一，用「包含关键词」宽松匹配。
#   - 资产负债表：多家写「合并资产负债表」，个别写「合并及母公司资产负债表」
#   - 利润表：招行「合并利润表」/ 工行「合并及公司利润表」/ 有的写「合并损益表」
#   - 现金流量表：多为「合并现金流量表」，工行写「合并及公司现金流量表」
MAIN_TABLES = [
    (re.compile(r"合并.{0,4}(资产负债表)"), "合并资产负债表"),
    (re.compile(r"合并.{0,4}(利润表|损益表)"), "合并利润表"),
    (re.compile(r"合并.{0,4}(现金流量表)"), "合并现金流量表"),
]

# 排除目录页/索引页：这些页虽然出现关键词但没有表格数据
TOC_HINTS = ["目录", "释义", "备查文件"]

# 无框线表还原：不再写死列边界，改为「从数据里自动检测列中心」。
# 原因：招商银行是 4 列（科目|附注|本期|上期），
#       工商银行是 6 列（科目|附注|本集团本期|本集团上期|本行本期|本行上期），
#       写死列数会把数字挤在一起。见 detect_col_centers。

# 页眉页脚噪声：整行匹配（用于清理正文文本）
NOISE_PATTERNS = [
    re.compile(r"^.{0,30}(股份有限公司|银行).{0,15}(年度报告|年报).{0,10}$"),
    re.compile(r"^\s*\d{1,4}\s*(/\s*\d{1,4})?\s*$"),
]

# ⚠️ 不要按「内容」删词！附注号 5/6/7 这类纯数字是表格里的有效数据。
# 页眉页脚改用「坐标区域」判定，见 restore_borderless_table 里的 y 裁剪。


# ==================== 工具函数 ====================
def clean_line(s: str) -> str:
    """去掉页眉页脚的噪声行。"""
    s = s.strip()
    if not s:
        return ""
    for p in NOISE_PATTERNS:
        if p.match(s):
            return ""
    return s


def strip_noise(text: str) -> str:
    return "\n".join(l for l in (clean_line(x) for x in text.split("\n")) if l)


def parse_printed_page(text: str):
    """抓年报自印页码。A股年报页脚形如 '101 / 260' 或单数字。"""
    m = re.search(r"(\d{1,4})\s*/\s*(\d{3,4})", text)
    if m:
        return int(m.group(1))
    return None


def parse_path(pdf_path: Path):
    """从路径解析 公司/代码/年份。目录名如 '招商银行600036.SH'，文件名如 '...-2024年年度报告.pdf'"""
    company_dir = pdf_path.parent.name
    m = re.match(r"(.+?)(\d{6})\.(SH|SZ|HK)", company_dir)
    if m:
        company, code, market = m.group(1), m.group(2), m.group(3)
        ticker = f"{code}.{market}"
    else:
        company, ticker = company_dir, ""
    m2 = re.search(r"(\d{4})年", pdf_path.stem)
    year = int(m2.group(1)) if m2 else None
    return company, ticker, year


# ==================== 表格还原 ====================
def extract_bordered_tables(page):
    """形态A：有框线表，直接 to_markdown()。"""
    out = []
    try:
        finder = page.find_tables()
    except Exception:
        return out
    for tb in finder.tables:
        try:
            md = tb.to_markdown()
        except Exception:
            continue
        if md and len(md.strip()) >= 10:
            out.append({
                "type": "bordered",
                "markdown": md,
                "n_rows": tb.row_count,
                "n_cols": tb.col_count,
            })
    return out


def restore_main_table_pdfplumber(plumber_page):
    """
    形态B 主表还原：用 pdfplumber 的 extract_table，策略设为 text/text
    （即「按文字位置」而非「按线框」识别表格），能自动适配 4 列 / 6 列。
    实测：招行 4 列、工行 6 列都能正确分列，比手写坐标法稳健得多。

    ⚠️ 传入的是「已经打开的 pdfplumber Page 对象」，不是 pdf 路径。
    早期版本这里是 pdfplumber.open(pdf_path)，导致每一页都重新解析整个 PDF，
    42 份跑完要 48 分钟。现在由 process_pdf 每份 PDF 只 open 一次，句柄复用。

    已知局限（务必知悉，不要静默当成 bug 修）：
      个别超长数字（如 13,322,911）可能被相邻列切断成 '1 3,322,911 4' + '042,293'。
      这是无框线表按文字位置切分的固有边界，自动合并反而有改错真实数据的风险。
      => 处理策略：原样保留，但在 verify.py 里做「数字核验」，把可疑行标出来人工复核。
    """
    if plumber_page is None:
        return None
    try:
        rows = plumber_page.extract_table({
            "vertical_strategy": "text",
            "horizontal_strategy": "text",
            "min_words_vertical": 2,
            "min_words_horizontal": 1,
        })
    except Exception:
        return None
    if not rows:
        return None

    # 清理：单元格内换行 -> 空格；去掉全空行
    clean = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", (c or "")).strip() for c in row]
        if any(cells):
            clean.append(cells)
    if len(clean) < 3:
        return None

    n_cols = max(len(r) for r in clean)
    lines = []
    for cells in clean:
        cells = cells + [""] * (n_cols - len(cells))
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    return md if len(md) > 40 else None


def find_main_tables(plumber_page, text):
    """
    找到该页的「三张主表」并还原。
    流程：先用关键词宽松匹配判断这页是不是主表页（排除目录页），
          是则调用 pdfplumber 的 text/text 策略还原（自动定列，适配 4/6 列）。

    参数说明：
      plumber_page —— 已打开的 pdfplumber Page（不是路径），由 process_pdf 传入
      text         —— 该页文本。直接复用 process_pdf 已经取好的 raw_text，
                      避免在每页上重复做一次 get_text()（400 页 × 42 份 = 1.7 万次多余解析）
    """
    text_flat = re.sub(r"\s+", "", text)

    # 数据量太小的页（目录/索引）直接跳过
    nums = len(re.findall(r"[\d,]{4,}", text))
    if nums < 5:
        return []
    if any(h in text_flat for h in TOC_HINTS) and nums < 20:
        return []

    matched = [name for pat, name in MAIN_TABLES if pat.search(text_flat)]
    if not matched:
        return []

    md = restore_main_table_pdfplumber(plumber_page)
    if not md:
        return []

    # 一页可能同时出现多张主表名（标题+附注引用），只保留第一个匹配名
    return [{"type": "borderless", "caption": matched[0], "markdown": md}]


# ==================== 页面处理 ====================
def process_pdf(pdf_path: Path, write: bool = True, verbose: bool = False):
    company, ticker, year = parse_path(pdf_path)
    doc = pymupdf.open(pdf_path)

    # pdfplumber 句柄：每份 PDF 只 open 一次，逐页复用。
    # 这修掉了「每页都重新打开整个 PDF」的性能坑（42 份从 48 分钟降到约 10 分钟）。
    plumber = None
    if pdfplumber is not None:
        try:
            plumber = pdfplumber.open(pdf_path)
        except Exception:
            plumber = None          # 打不开就只做有框线表，主表会被跳过并报警

    section = ""
    records = []
    n_tables_b = n_tables_n = n_chars = 0
    n_pages = 0

    try:
        for i, page in enumerate(doc):
            raw_text = page.get_text("text")

            # 更新章节标签：一旦命中新章节就切换，之后每页继承
            for pat, name in SECTION_PATTERNS:
                if pat.search(raw_text):
                    section = name
                    break

            text = strip_noise(raw_text)
            tables = extract_bordered_tables(page)          # 形态A

            pl_page = None
            if plumber is not None and i < len(plumber.pages):
                pl_page = plumber.pages[i]
            main_tb = find_main_tables(pl_page, raw_text)    # 形态B
            tables.extend(main_tb)

            # 立即释放该页在 pdfplumber 里缓存的解析对象。
            # 不释放的话，pdfplumber 会把每页的 chars/lines/rects 全留在内存里，
            # 400 页的 PDF 跑到后面会明显吃内存。
            if pl_page is not None:
                try:
                    pl_page.close()
                except Exception:
                    pass

            n_tables_b += len(tables) - len(main_tb)
            n_tables_n += len(main_tb)
            n_chars += len(text)
            n_pages += 1

            if write:
                records.append({
                    "company": company,
                    "ticker": ticker,
                    "year": year,
                    "file": pdf_path.name,
                    "pdf_page": i + 1,
                    "printed_page": parse_printed_page(raw_text),
                    "section": section,
                    "text": text,
                    "tables": tables,
                })
    finally:
        doc.close()
        if plumber is not None:
            try:
                plumber.close()
            except Exception:
                pass

    if write:
        RAW_OUT.mkdir(parents=True, exist_ok=True)
        out = RAW_OUT / f"{company}_{year}.jsonl"
        with open(out, "w", encoding="utf-8") as fp:
            for r in records:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "公司": company, "年份": year, "页数": n_pages,
        "有框线表": n_tables_b, "主表": n_tables_n, "字数": n_chars,
    }


# ==================== 主流程 ====================
def collect_pdfs(only=None):
    if not PDF_ROOT.exists():
        sys.exit(f"找不到年报目录：{PDF_ROOT}")
    files = sorted(PDF_ROOT.glob("*/*.pdf"))
    if only:
        files = [f for f in files if only in f.parent.name]
    return files


def _worker(task):
    """多进程任务体。必须放在模块顶层才能被 pickle 到子进程。"""
    path, write = task
    try:
        return process_pdf(path, write=write)
    except Exception as e:                     # 单份失败不拖垮整批
        return {
            "公司": path.parent.name, "年份": None, "页数": 0,
            "有框线表": 0, "主表": 0, "字数": 0, "错误": f"{type(e).__name__}: {e}",
        }


def fmt(s):
    return (f"{s['公司']:12s} {s['年份']} 页{s['页数']:>4d} "
            f"有框线表{s['有框线表']:>4d} 主表{s['主表']:>2d} 字{s['字数']:>8d}")


def main():
    ap = argparse.ArgumentParser(description="银行年报 PDF 提取")
    ap.add_argument("--probe", action="store_true", help="只探测，不写文件")
    ap.add_argument("--one", type=str, help="只跑指定公司（目录名关键词）")
    ap.add_argument("--all", action="store_true", help="跑全部")
    ap.add_argument("--jobs", type=int, default=0,
                    help="并行进程数（默认 CPU核数-1；填 1 表示串行）")
    args = ap.parse_args()

    if args.probe:
        files = collect_pdfs(args.one)
    elif args.all or args.one:
        files = collect_pdfs(args.one)   # --all 也支持 --one 过滤
    else:
        ap.print_help()
        return

    if not files:
        sys.exit("没有匹配到 PDF")

    cpu = os.cpu_count() or 2
    jobs = args.jobs if args.jobs > 0 else max(1, min(8, cpu - 1))
    jobs = min(jobs, len(files))

    print(f"待处理 {len(files)} 份，来源：{PDF_ROOT}")
    print(f"并行进程 {jobs} 个（CPU {cpu} 核）\n")
    t0 = time.time()
    stats = []

    if jobs <= 1:
        for f in files:
            s = process_pdf(f, write=not args.probe)
            stats.append(s)
            print(fmt(s), flush=True)
    else:
        # 每份年报互不依赖、各写各的 jsonl，所以按文件并行最安全，结果与串行逐字节一致。
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_worker, (f, not args.probe)): f for f in files}
            for fut in as_completed(futs):
                s = fut.result()
                stats.append(s)
                print(fmt(s) + (f"  ❌{s.get('错误')}" if s.get("错误") else ""), flush=True)

    print(f"\n完成 {len(stats)} 份，耗时 {time.time()-t0:.1f} 秒")
    print(f"合计页数 {sum(s['页数'] for s in stats)}，"
          f"有框线表 {sum(s['有框线表'] for s in stats)}，"
          f"主表 {sum(s['主表'] for s in stats)}，"
          f"总字数 {sum(s['字数'] for s in stats):,}")
    bad = [s for s in stats if s.get("错误")]
    if bad:
        print(f"\n⚠️ 有 {len(bad)} 份处理失败：")
        for s in bad:
            print(f"   - {s['公司']}: {s['错误']}")
    if not args.probe:
        print(f"\n输出目录：{RAW_OUT}")


if __name__ == "__main__":
    main()
