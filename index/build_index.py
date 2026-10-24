"""
第三步：建双索引（BM25 关键词索引 + BGE 向量索引）

用法：
    python build_index.py --bm25-only      # 只建 BM25（不需要 torch，约 2 分钟）
    python build_index.py                  # 全量：BM25 + 向量（约 5-10 分钟）
    python build_index.py --limit 500      # 小样本试跑（调试用）

产出（data/index/）：
    bm25.npz / bm25.vocab.txt   BM25 倒排索引
    vectors.npy                 (N, 512) float32，已 L2 归一化
    chunks_meta.jsonl           与 vectors 行号一一对应，存正文与出处
    index_meta.json             构建配置与统计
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
CHUNK_DIR = ROOT / "data" / "chunks"
INDEX_DIR = ROOT / "data" / "index"

# 整行只有数字/括号/逗号 —— 这是无框线表格被 PDF 拆成的碎片行
_NUM_LINE = re.compile(r"[\(\)\d,\.\-%\s]+")


def chunk_weight(text: str, n_tokens: int) -> float:
    """
    给每块算一个 BM25 乘数。

    为什么需要：第二步从「无框线主表页」切出来的块，前半截常是
      `,504) / (3,300) / (四)利润分配 / 10,812 / (31,710)`
    这样的碎片行，后半截才是正文。这类块字数接近 800、但有效词很少，
    BM25 的长度归一化会把它当作「简短聚焦」的块给高分，结果压过真正的正文块。
    实测：问「不良贷款率」时它排第一，可它前 400 字全是所有者权益变动表的数字残骸。

    降权而不是删除——它的后半截确实可能含答案，只是不该被顶到第一。
    """
    lines = [l for l in text.split("\n") if l.strip()]
    if not lines:
        return 0.3
    num_lines = sum(1 for l in lines if _NUM_LINE.fullmatch(l))
    ratio = num_lines / len(lines)

    w = 1.0
    if ratio > 0.6 and len(lines) >= 8:
        w = 0.65                      # 大半是数字残骸
    elif ratio > 0.4:
        w = 0.85
    if n_tokens < 25:
        w *= 0.6                      # 有效词过少，信息量不足
    return round(w, 3)

# chunks_meta.jsonl 里保留这些字段就够问答页展示出处了，
# 正文 text 必须留（回答时要回填原文），但 embed_text 不用留（可现拼）
META_FIELDS = [
    "chunk_id", "company", "ticker", "year", "section",
    "pdf_page", "pdf_page_end", "printed_page",
    "seq", "kind", "table_caption", "n_chars", "text", "embed_text",
]


def iter_chunks(limit: int = 0):
    """流式读切块，避免 2.3 万块（约 320MB 文本）一次性压进内存。"""
    files = sorted(glob.glob(str(CHUNK_DIR / "*.jsonl")))
    if not files:
        sys.exit(f"找不到切块：{CHUNK_DIR}\n请先跑第二步 chunk/chunk.py --all")
    n = 0
    for f in files:
        for line in open(f, encoding="utf-8"):
            rec = json.loads(line)
            yield rec
            n += 1
            if limit and n >= limit:
                return


def build_bm25(limit: int = 0):
    print("[1/3] 建 BM25 索引")
    t0 = time.time()
    token_docs = []
    weights = []
    metas = []

    for i, rec in enumerate(iter_chunks(limit)):
        # BM25 文档 = 公司名 + 章节名 + 正文。
        # 为什么要把公司/章节拼进去：正文里公司名出现次数很少（页眉已在第一步清掉），
        # 不拼的话查询「招商银行不良贷款率」时「招商银行」这个词几乎打不出分，
        # 只能靠「不良贷款率」全库捞。拼进去后同一家的块天然得分更高。
        doc = " ".join(filter(None, [
            rec["company"], rec.get("section") or "", rec["text"]
        ]))
        toks = tokenize(doc)
        token_docs.append(toks)
        weights.append(chunk_weight(rec["text"], len(toks)))
        metas.append({k: rec.get(k) for k in META_FIELDS})
        if (i + 1) % 5000 == 0:
            print(f"    分词 {i + 1} 块 / 已用 {time.time() - t0:.0f}s")

    n = len(token_docs)
    print(f"    共 {n} 块，平均 {sum(map(len, token_docs)) / max(n, 1):.0f} 词/块")

    idx = BM25Index(k1=1.5, b=0.75).build(token_docs, weights=weights)
    del token_docs                                    # 及时释放，峰值省约 200MB

    w_arr = np.array(weights)
    print(f"    降权块 {(w_arr < 1).sum():,} 个（其中重降权 {(w_arr <= 0.65).sum():,} 个）")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    prefix = str(INDEX_DIR / "bm25")
    idx.save(prefix)
    print(f"    词表 {len(idx.vocab):,} 词，倒排 {len(idx.indices):,} 条，"
          f"耗时 {time.time() - t0:.1f}s")

    with open(INDEX_DIR / "chunks_meta.jsonl", "w", encoding="utf-8") as fp:
        for m in metas:
            fp.write(json.dumps(m, ensure_ascii=False) + "\n")
    return idx, metas


def build_vectors(metas, limit: int = 0, batch_size: int = 64, quantize: bool = True):
    print("\n[2/3] 建向量索引")
    from embedder import BGEEmbedder

    t0 = time.time()
    emb = BGEEmbedder(threads=8, quantize=quantize)
    print(f"    模型 {os.path.basename(emb.model_dir)}  dim={emb.dim}  "
          f"max_len={emb.max_length}  int8量化={'开' if quantize else '关'}")

    n = len(metas)
    vecs = np.empty((n, emb.dim), dtype=np.float32)

    # 每 4000 条编码一次（embed_text 已含「公司+年份+章节+页码+表名」标签行）
    step = 4000
    for s in range(0, n, step):
        e = min(s + step, n)
        texts = [m["embed_text"] for m in metas[s:e]]
        vecs[s:e] = emb.encode(texts, batch_size=batch_size,
                               label=f"[{s}-{e}]", progress_every=2000)
        print(f"    {e}/{n}  累计 {time.time() - t0:.0f}s")

    np.save(INDEX_DIR / "vectors.npy", vecs)
    print(f"    向量矩阵 {vecs.shape}，{vecs.nbytes / 1024 / 1024:.1f} MB，"
          f"耗时 {time.time() - t0:.1f}s")
    return vecs


def check_vectors(vecs, metas, n_probe=300, quantize=True):
    """自检：向量必须已归一化（模长≈1），且不能有 NaN。"""
    norms = np.linalg.norm(vecs[:n_probe], axis=1)
    nan = int(np.isnan(vecs).sum())
    print(f"\n[3/3] 自检")
    print(f"    NaN 数 {nan}，模长 min={norms.min():.4f} max={norms.max():.4f} "
          f"（应 ≈1.0000）")
    if nan or abs(norms.min() - 1) > 0.01:
        print("    ❌ 向量异常")
        return False

    # 语义自检：拿一个已知问题，看同公司相关块是否排在前面
    from embedder import BGEEmbedder
    emb = BGEEmbedder(threads=8, quantize=quantize)
    q = "招商银行2024年不良贷款率"
    qv = emb.encode([q], is_query=True)[0]
    sims = vecs @ qv
    top = np.argsort(-sims)[:8]
    print(f"\n    语义自检：{q}")
    for i in top:
        m = metas[i]
        print(f"      {sims[i]:.4f}  {m['company']}{m['year']} "
              f"p{m['pdf_page']} {m['kind']:5s} {(m.get('section') or '')[:14]}")
    return True


def main():
    ap = argparse.ArgumentParser(description="建 BM25 + 向量双索引")
    ap.add_argument("--bm25-only", action="store_true", help="只建 BM25，跳过向量")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 块（调试）")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--fp32", action="store_true",
                    help="关闭 int8 量化（慢约 2 倍，精度略高；查询时须同样设置）")
    args = ap.parse_args()

    if args.limit:
        # 小样本试跑不写正式目录，避免把 2000 块的索引当成全量索引用
        global INDEX_DIR
        INDEX_DIR = ROOT / "data" / "index_test"
        print(f"⚠️  --limit 模式，输出到 {INDEX_DIR}")

    t0 = time.time()
    print(f"切块目录：{CHUNK_DIR}")
    print(f"输出目录：{INDEX_DIR}\n")

    idx, metas = build_bm25(args.limit)

    vecs = None
    quantize = not args.fp32
    if not args.bm25_only:
        vecs = build_vectors(metas, args.limit, args.batch_size, quantize)
        check_vectors(vecs, metas, quantize=quantize)

    # --bm25-only 时不能把已有的向量信息冲掉，否则 meta 会谎报「没有向量索引」
    prev = {}
    meta_path = INDEX_DIR / "index_meta.json"
    if args.bm25_only and meta_path.exists():
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    meta = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_chunks": len(metas),
        "bm25": {"k1": idx.k1, "b": idx.b, "n_terms": len(idx.vocab),
                 "avgdl": round(idx.avgdl, 2),
                 "weighted": idx.weights is not None},
        "vector": (prev.get("vector") if vecs is None else {
            "model": "BAAI/bge-small-zh-v1.5", "dim": int(vecs.shape[1]),
            "normalized": True, "max_length": 512, "int8_quantized": quantize,
        }),
        "n_text": sum(1 for m in metas if m["kind"] == "text"),
        "n_table": sum(1 for m in metas if m["kind"] == "table"),
        "companies": len({m["company"] for m in metas}),
    }
    with open(INDEX_DIR / "index_meta.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)

    print(f"\n完成，总耗时 {time.time() - t0:.1f}s")
    print(f"块数 {meta['n_chunks']:,}（正文 {meta['n_text']:,} / 表格 {meta['n_table']:,}），"
          f"公司 {meta['companies']} 家")


if __name__ == "__main__":
    main()
