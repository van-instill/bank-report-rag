"""
双路检索：BM25（关键词） + BGE 向量（语义），RRF 融合。

为什么要双路，一句话：两路的失败方式不一样。
  - BM25 死在「同义不同词」：问「不良率」，块里写的是「不良贷款率」，纯字面匹配就漏；
    但它死在明处——只要词对上了，命中就是硬命中，不会给你编一个。
  - 向量死在「看着像」：问拨备覆盖率，它可能召回一大段也在讲风险管理的段落，
    语义相近但答案不在这里；但它能跨过措辞差异。
  两路一起用，任一路排进前列的块都能被捞起来，再由 RRF 用「名次」而不是「分数」
  做融合——两路分数量纲完全不同（BM25 是 20 上下，余弦是 0~1），直接加权会打架。

用法：
    python search.py "招商银行2024年不良贷款率"
    python search.py --mode bm25 "..."      # 只看关键词路
    python search.py --mode vector "..."    # 只看向量路
    python search.py --compare "..."        # 两路并排对比
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bm25 import BM25Index, tokenize

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "data" / "index"

# ------------------------------------------------------------------
# 公司名识别
# ------------------------------------------------------------------
# 键是标准名（与切块里的 company 字段一致），值是各种叫法。
# 按「长度降序」匹配，否则「中国工商银行」会先被「中国银行」吃掉一半。
COMPANY_ALIASES = {
    "工商银行": ["中国工商银行", "工商银行", "工商", "工行", "601398"],
    "农业银行": ["中国农业银行", "农业银行", "农业", "农行", "601288"],
    "中国银行": ["中国银行", "中行", "601988"],
    "建设银行": ["中国建设银行", "建设银行", "建设", "建行", "601939"],
    "邮储银行": ["中国邮政储蓄银行", "邮政储蓄银行", "邮储银行", "邮储", "601658"],
    "交通银行": ["交通银行", "交行", "601328"],
    "招商银行": ["招商银行", "招行", "600036"],
    "中信银行": ["中信银行", "中信", "601998"],
    "民生银行": ["中国民生银行", "民生银行", "民生", "600016"],
    "光大银行": ["中国光大银行", "光大银行", "光大", "601818"],
    "浙商银行": ["浙商银行", "浙商", "601916"],
    "兴业银行": ["兴业银行", "兴业", "601166"],
    "江苏银行": ["江苏银行", "江苏", "600919"],
    "厦门银行": ["厦门银行", "厦门", "601187"],
}

_ALIAS_TO_STD = {}
for _std, _aliases in COMPANY_ALIASES.items():
    for _a in _aliases:
        _ALIAS_TO_STD[_a] = _std
_ALIASES_SORTED = sorted(_ALIAS_TO_STD, key=len, reverse=True)

# 年份：前后都不能再跟数字，避免把「32024」这类截出 2024
_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")

# 整行只有数字/括号/逗号 —— 无框线表格被 PDF 拆出来的碎片行
_NUM_LINE = re.compile(r"[\(\)\d,\.\-%\s]+")


def make_snippet(text: str, max_len: int = 320) -> str:
    """
    跳过块开头连续的数字残骸行，从第一行真内容开始截。

    为什么需要：从主表页切出的块，前 300~400 字常是
      `,504)` `(3,300)` `(四)利润分配` `10,812` `(31,710)`
    这类碎片。它们不影响检索对不对（后半截确实含答案），但直接拿给用户或模型看
    就是一堆没意义的数字，而且容易让模型把相邻列的数字错当成答案。
    """
    lines = text.split("\n")
    start = 0
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        if _NUM_LINE.fullmatch(s):
            start = i + 1
            continue
        if len(s) <= 2 and not re.search(r"[\u4e00-\u9fff]", s):
            start = i + 1
            continue
        start = i
        break
    body = "\n".join(lines[start:]).strip()
    return body if len(body) <= max_len else body[:max_len]


def parse_query(query: str):
    """
    从问题里抽出「问的是哪家 / 哪一年」，并返回去掉这些成分后的「纯问题」。

    抽出来的作用不是过滤死，而是给检索划范围——实测不做这一步，
    问「中信银行不良贷款率」时中国银行的块会靠「不良贷款率」高频挤进前十。

    返回的 rest 给向量路用：公司名已经通过 mask 限定了范围，
    再把它留在 query 里编码，向量会被「这家公司的整体介绍」带偏——
    实测问「兴业银行拨备覆盖率」，带公司名时召回的是净利润段落，
    去掉后才是拨备覆盖率那一页。
    """
    rest = query
    companies = []
    for alias in _ALIASES_SORTED:
        if alias in rest:
            std = _ALIAS_TO_STD[alias]
            if std not in companies:
                companies.append(std)
            rest = rest.replace(alias, " ")     # 抹掉，避免「中国工商银行」再被切成「中国银行」

    years = []
    for m in _YEAR_RE.finditer(query):
        y = int(m.group(1))
        if 2015 <= y <= 2030 and y not in years:
            years.append(y)

    rest = _YEAR_RE.sub(" ", rest)
    rest = re.sub(r"[年月日的\s]+", " ", rest).strip(" ，,。?？")
    return companies, years, rest


# ------------------------------------------------------------------
# 检索
# ------------------------------------------------------------------
def rrf_fuse(rank_lists, k: int = 60, weights=None):
    """
    Reciprocal Rank Fusion：score = Σ w_i / (k + rank)。
    只看名次不看分数，所以 BM25 的 25.3 和余弦的 0.87 之间的量纲问题自动消失。
    k=60 是原论文的经验值：k 越小越偏向头部几个结果。

    weights 给两路不同的话语权：年报问答里术语是精确的（「拨备覆盖率」「净息差」），
    BM25 命中就是硬命中，而向量容易被同章节的相近段落带偏，所以默认压向量一头。
    """
    if weights is None:
        weights = [1.0] * len(rank_lists)
    scores = {}
    for lst, w in zip(rank_lists, weights):
        for r, doc_id in enumerate(lst, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w * (1.0 / (k + r))
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridSearcher:
    def __init__(self, index_dir: Path = INDEX_DIR, quantize: bool = True, load_vec=True):
        t0 = time.time()
        self.dir = Path(index_dir)

        meta_path = self.dir / "index_meta.json"
        if not meta_path.exists():
            sys.exit(f"索引不存在：{meta_path}\n请先跑 python index/build_index.py")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))

        self.bm25 = BM25Index.load(str(self.dir / "bm25"))
        self.metas = [json.loads(l) for l in
                      open(self.dir / "chunks_meta.jsonl", encoding="utf-8")]
        self.n = len(self.metas)

        self.companies = np.array([m["company"] for m in self.metas], dtype=object)
        self.years = np.array([m["year"] for m in self.metas], dtype=np.int32)

        self.vecs = None
        self.embedder = None
        if load_vec:
            vpath = self.dir / "vectors.npy"
            if not vpath.exists():
                sys.exit(f"向量索引不存在：{vpath}")
            self.vecs = np.load(vpath, mmap_mode="r")   # 只读即可，mmap 省内存
            self.embedder = self._make_embedder(quantize)
        print(f"索引加载完成：{self.n:,} 块，{time.time() - t0:.1f}s", file=sys.stderr)

    def _make_embedder(self, quantize):
        from embedder import BGEEmbedder
        # 必须与建索引时一致：量化模型和非量化模型的向量空间不同
        expect = self.meta.get("vector", {}).get("int8_quantized", True)
        if quantize != expect:
            print(f"⚠️  索引是用 int8量化={expect} 建的，当前设置 {quantize}，"
                  f"向量空间会不一致，已强制改为 {expect}", file=sys.stderr)
            quantize = expect
        return BGEEmbedder(threads=8, quantize=quantize)

    # ---------- 范围掩码 ----------
    def build_mask(self, companies=None, years=None):
        if not companies and not years:
            return None
        mask = np.ones(self.n, dtype=bool)
        if companies:
            mask &= np.isin(self.companies, list(companies))
        if years:
            mask &= np.isin(self.years, list(years))
        return mask

    # ---------- 单路 ----------
    def search_bm25(self, query, topk=50, mask=None):
        res = self.bm25.search(tokenize(query), topk=min(topk * 2, self.n), allow=mask)
        return res[:topk]

    def search_vector(self, query, topk=50, mask=None):
        qv = self.embedder.encode([query], is_query=True)[0]
        sims = np.asarray(self.vecs @ qv, dtype=np.float32)
        if mask is not None:
            sims = np.where(mask, sims, -1.0)
        k = min(topk, self.n)
        cand = np.argpartition(-sims, k - 1)[:k]
        cand = cand[np.argsort(-sims[cand])]
        return [(int(i), float(sims[i])) for i in cand if sims[i] > 0]

    # ---------- 双路 ----------
    def search(self, query, topk=8, companies=None, years=None,
               mode="hybrid", pool=60, bm25_weight=1.5, vec_weight=0.3):
        auto_c, auto_y, rest = parse_query(query)
        companies = companies if companies is not None else auto_c
        years = years if years is not None else auto_y
        mask = self.build_mask(companies, years)

        # 向量路用「去掉公司名/年份」之后的问句，避免被公司名带向整份年报的概览性内容
        vec_query = rest if len(rest) >= 3 else query

        ctx = {"query": query, "vec_query": vec_query,
               "companies": companies, "years": years,
               "filtered": int(mask.sum()) if mask is not None else self.n}

        if mode == "bm25":
            hits = self.search_bm25(query, pool, mask)
            return self._pack(hits, topk, ctx, tag="bm25")
        if mode == "vector":
            hits = self.search_vector(vec_query, pool, mask)
            return self._pack(hits, topk, ctx, tag="vector")

        bm = self.search_bm25(query, pool, mask)
        vs = self.search_vector(vec_query, pool, mask)
        rank_bm = {d: r for r, (d, _) in enumerate(bm, 1)}
        rank_vs = {d: r for r, (d, _) in enumerate(vs, 1)}
        sc_bm = dict(bm)
        sc_vs = dict(vs)

        fused = rrf_fuse([[d for d, _ in bm], [d for d, _ in vs]],
                         weights=[bm25_weight, vec_weight])
        ranked = fused[:pool]

        out = []
        for d, s in ranked[:topk]:
            out.append(self._hit(d, s, rank_bm.get(d), rank_vs.get(d),
                                 sc_bm.get(d), sc_vs.get(d)))
        return {"ctx": ctx, "hits": out}

    # ---------- 组装 ----------
    def _hit(self, doc_id, score, r_bm=None, r_vs=None, s_bm=None, s_vs=None):
        m = self.metas[doc_id]
        return {
            "chunk_id": m["chunk_id"],
            "company": m["company"], "ticker": m["ticker"], "year": m["year"],
            "section": m.get("section") or "",
            "pdf_page": m["pdf_page"], "pdf_page_end": m.get("pdf_page_end") or m["pdf_page"],
            "printed_page": m.get("printed_page"),
            "kind": m["kind"], "table_caption": m.get("table_caption"),
            "text": m["text"], "n_chars": m["n_chars"],
            "snippet": make_snippet(m["text"]),
            "score": round(float(score), 5),
            "rank_bm25": r_bm, "rank_vec": r_vs,
            "score_bm25": round(s_bm, 3) if s_bm is not None else None,
            "score_vec": round(s_vs, 3) if s_vs is not None else None,
            "source": (f"{m['company']}{m['year']}年年报 "
                       f"第{m['pdf_page'] if m['pdf_page'] == (m.get('pdf_page_end') or m['pdf_page']) else str(m['pdf_page']) + '-' + str(m.get('pdf_page_end'))}页"
                       + (f" · {m['section']}" if m.get("section") else "")
                       + (f" · {m['table_caption']}" if m.get("table_caption") else "")),
        }

    def _pack(self, hits, topk, ctx, tag):
        return {"ctx": ctx,
                "hits": [self._hit(d, s, r_bm=(i + 1 if tag == "bm25" else None),
                                   r_vs=(i + 1 if tag == "vector" else None),
                                   s_bm=(s if tag == "bm25" else None),
                                   s_vs=(s if tag == "vector" else None))
                         for i, (d, s) in enumerate(hits[:topk])]}


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------
def show(hits, ctx, n_show=5, text_len=200):
    print(f"\n问题：{ctx['query']}")
    flt = []
    if ctx["companies"]:
        flt.append("/".join(ctx["companies"]))
    if ctx["years"]:
        flt.append("/".join(str(y) for y in ctx["years"]))
    print(f"识别实体：{' '.join(flt) if flt else '（无，全库检索）'}"
          f"  候选块 {ctx['filtered']:,}/{ctx.get('total', '?')}")
    print("-" * 78)
    for i, h in enumerate(hits[:n_show], 1):
        route = []
        if h["rank_bm25"]:
            route.append(f"BM25#{h['rank_bm25']}({h['score_bm25']})")
        if h["rank_vec"]:
            route.append(f"向量#{h['rank_vec']}({h['score_vec']})")
        print(f"[{i}] {' + '.join(route) or 'RRF'}  {h['source']}")
        print(f"    {h['kind']} · {h['n_chars']}字 · {h['chunk_id']}")
        body = h["snippet"].replace("\n", " / ")
        print(f"    {body[:text_len]}")
        print()


def main():
    ap = argparse.ArgumentParser(description="双路检索")
    ap.add_argument("query", nargs="+", help="问题")
    ap.add_argument("--mode", default="hybrid",
                    choices=["hybrid", "bm25", "vector"])
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--compare", action="store_true", help="BM25 与向量两路并排对比")
    ap.add_argument("--company", nargs="*", help="强制指定公司")
    ap.add_argument("--year", nargs="*", type=int, help="强制指定年份")
    ap.add_argument("--no-vector", action="store_true", help="不加载向量（快速调 BM25）")
    args = ap.parse_args()

    q = " ".join(args.query)
    s = HybridSearcher(load_vec=not args.no_vector)

    if args.compare:
        for mode in ("bm25", "vector", "hybrid"):
            r = s.search(q, topk=args.topk, mode=mode,
                         companies=args.company, years=args.year)
            r["ctx"]["total"] = s.n
            print(f"\n{'=' * 78}\n【{mode.upper()}】")
            show(r["hits"], r["ctx"], n_show=5, text_len=140)
        return

    r = s.search(q, topk=args.topk, mode=args.mode,
                 companies=args.company, years=args.year)
    r["ctx"]["total"] = s.n
    show(r["hits"], r["ctx"], n_show=args.topk)


if __name__ == "__main__":
    main()
