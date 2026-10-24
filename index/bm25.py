"""
BM25 关键词索引 —— 纯 numpy 实现，不依赖 rank_bm25。

为什么自己写而不装现成的：
  1. rank_bm25 内部是 Python dict + 线性扫描，2.3 万块时单次查询要几百毫秒；
  2. 我们要把索引存盘复用（建一次、问答页反复查），需要可序列化的结构；
  3. 中文必须自己接 jieba，rank_bm25 只吃切好的 token。

存储结构（CSR 式倒排，全部 numpy，存 npz 加载 <1 秒）：
  vocab   {词: 词id}
  indptr  int32[n_term+1]      每个词的倒排区间 [indptr[i], indptr[i+1])
  indices int32[nnz]           该区间内的 doc_id
  tf      float32[nnz]         对应词频
  idf     float32[n_term]
  doc_len float32[n_doc]
"""

import re

import jieba
import numpy as np

# ------------------------------------------------------------------
# 分词
# ------------------------------------------------------------------
# 银行年报术语：jieba 默认会把「不良贷款率」切成「不良/贷款/率」，
# 检索时 '不良贷款率' 就匹配不上。这些词必须整词进词表。
FIN_TERMS = [
    "不良贷款率", "不良贷款余额", "拨备覆盖率", "贷款拨备率",
    "资本充足率", "核心一级资本充足率", "一级资本充足率",
    "净息差", "净利差", "生息资产", "计息负债", "净利息收益率",
    "利息净收入", "手续费及佣金净收入", "信用减值损失", "资产减值损失",
    "归属母公司股东的净利润", "归属于母公司股东的净利润",
    "归属于本行股东的净利润", "归属于上市公司股东的净利润",
    "吸收存款", "发放贷款和垫款", "贷款和垫款", "存放同业",
    "拆出资金", "买入返售金融资产", "交易性金融资产",
    "债权投资", "其他债权投资", "以摊余成本计量的金融资产",
    "合并资产负债表", "合并利润表", "合并现金流量表",
    "资产负债表", "利润表", "现金流量表", "股东权益变动表",
    "核心一级资本", "风险加权资产", "总资产收益率", "净资产收益率",
    "加权平均净资产收益率", "成本收入比", "流动性覆盖率",
    "管理层讨论与分析", "公司治理", "环境和社会责任",
    "普惠金融", "绿色金融", "科技金融", "养老金融", "数字金融",
    "零售贷款", "公司贷款", "票据贴现", "信用卡", "住房贷款",
    "个人住房贷款", "消费贷款", "经营贷款",
]
for _t in FIN_TERMS:
    jieba.add_word(_t, freq=10000)

# 停用词：只收「几乎每页都有、对区分毫无贡献」的词。
# 特别注意：不要把「银行」「贷款」加进来——它们承载业务语义。
STOPWORDS = set("""
的 了 和 与 在 是 有 为 本 该 其 等 及 或 将 于 对 从 以 上 下 中 内 外
我 我们 你们 他们 公司 本公司 本行 该行 上述 如下 以下 其中 此外 同时
年 月 日 年度 报告 年报 第 期 末 初 一 二 三 四 五 六 七 八 九 十
根据 按照 通过 进行 实现 具有 存在 发生 属于 包括 相关 有关 主要 分别
经营 情况 业务 管理 活动 工作 方面 问题 影响 因素 金额 项目 本期 上期
""".split())

# 中文 / 英文 / 数字 分段
_SEG = re.compile(r"[0-9][0-9,\.]*%?|[A-Za-z][A-Za-z\-]*|[\u4e00-\u9fff]+")


def tokenize(text: str, keep_numbers: bool = False):
    """
    分词。数字默认丢弃——理由：
      年报里「2024」「12」「31」这类数字出现在几乎每一页，df 极高、idf 近 0，
      进索引只会把倒排表撑大（实测占比约 35%），对检索没有任何帮助。
      真要按数字查（如「净利润 337,488」），走向量路或关键词路都能命中原文。
    """
    out = []
    for m in _SEG.finditer(text):
        s = m.group()
        c = s[0]
        if c.isdigit():
            if keep_numbers:
                out.append(s.replace(",", ""))
            continue
        if c.isascii():
            out.append(s.lower())
            continue
        # 中文：搜索引擎模式，长词会再切出子词，提高召回
        for w in jieba.cut_for_search(s):
            if w and w not in STOPWORDS and len(w) > 1:
                out.append(w)
    return out


# ------------------------------------------------------------------
# 索引
# ------------------------------------------------------------------
class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.vocab = {}
        self.indptr = None
        self.indices = None
        self.tf = None
        self.idf = None
        self.doc_len = None
        self.weights = None      # 每块的乘数，用于压制「数字碎片块」
        self.avgdl = 0.0
        self.n_doc = 0

    # ---------- 构建 ----------
    def build(self, token_docs, weights=None, verbose=True):
        n = len(token_docs)
        buckets = {}
        doc_len = np.zeros(n, dtype=np.float32)

        for i, toks in enumerate(token_docs):
            doc_len[i] = len(toks)
            freq = {}
            for t in toks:
                freq[t] = freq.get(t, 0) + 1
            for t, c in freq.items():
                buckets.setdefault(t, []).append((i, c))
            if verbose and (i + 1) % 5000 == 0:
                print(f"    分词统计 {i + 1}/{n}")

        terms = sorted(buckets, key=lambda t: -len(buckets[t]))   # 高频词在前，查询时更快命中切片
        self.vocab = {t: i for i, t in enumerate(terms)}
        nt = len(terms)

        nnz = sum(len(v) for v in buckets.values())
        indptr = np.zeros(nt + 1, dtype=np.int32)
        indices = np.empty(nnz, dtype=np.int32)
        tf = np.empty(nnz, dtype=np.float32)

        p = 0
        for i, t in enumerate(terms):
            lst = buckets[t]
            indptr[i] = p
            for doc_id, c in lst:
                indices[p] = doc_id
                tf[p] = c
                p += 1
        indptr[nt] = p

        df = np.diff(indptr).astype(np.float32)
        # BM25 的 idf（加 1 保证非负，避免高频词产生负分）
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)

        self.indptr, self.indices, self.tf = indptr, indices, tf
        self.idf, self.doc_len = idf, doc_len
        self.weights = (np.asarray(weights, dtype=np.float32)
                        if weights is not None else None)
        self.avgdl = float(doc_len.mean()) if n else 0.0
        self.n_doc = n
        return self

    # ---------- 查询 ----------
    def search(self, query_tokens, topk: int = 50, allow: np.ndarray = None):
        """
        返回 [(doc_id, score)]，按分降序。
        allow: 可选 bool 掩码，先做元数据过滤（如只要招商银行的块）再打分，
               比「先全库检索再过滤」召回高得多。
        """
        scores = np.zeros(self.n_doc, dtype=np.float32)
        k1, b, avgdl = self.k1, self.b, self.avgdl

        for t in query_tokens:
            tid = self.vocab.get(t)
            if tid is None:
                continue
            s, e = self.indptr[tid], self.indptr[tid + 1]
            ids = self.indices[s:e]
            f = self.tf[s:e]
            denom = f + k1 * (1.0 - b + b * self.doc_len[ids] / avgdl)
            scores[ids] += self.idf[tid] * f * (k1 + 1.0) / denom

        if self.weights is not None:
            scores *= self.weights
        if allow is not None:
            scores = np.where(allow, scores, -1.0)

        if topk >= self.n_doc:
            order = np.argsort(-scores)
        else:
            cand = np.argpartition(-scores, topk)[:topk]
            order = cand[np.argsort(-scores[cand])]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    # ---------- 存取 ----------
    def save(self, path_prefix):
        payload = dict(
            indptr=self.indptr, indices=self.indices, tf=self.tf,
            idf=self.idf, doc_len=self.doc_len,
            meta=np.array([self.k1, self.b, self.avgdl, self.n_doc], dtype=np.float64),
        )
        if self.weights is not None:
            payload["weights"] = self.weights
        np.savez_compressed(f"{path_prefix}.npz", **payload)
        with open(f"{path_prefix}.vocab.txt", "w", encoding="utf-8") as fp:
            for t, i in self.vocab.items():
                fp.write(f"{i}\t{t}\n")

    @classmethod
    def load(cls, path_prefix):
        z = np.load(f"{path_prefix}.npz")
        obj = cls()
        obj.indptr, obj.indices, obj.tf = z["indptr"], z["indices"], z["tf"]
        obj.idf, obj.doc_len = z["idf"], z["doc_len"]
        obj.weights = z["weights"] if "weights" in z.files else None
        k1, b, avgdl, n_doc = [float(x) for x in z["meta"]]
        obj.k1, obj.b, obj.avgdl = k1, b, avgdl
        obj.n_doc = int(n_doc)          # npz 里的 meta 是 float64，必须转回 int
        vocab = {}
        with open(f"{path_prefix}.vocab.txt", encoding="utf-8") as fp:
            for line in fp:
                i, t = line.rstrip("\n").split("\t", 1)
                vocab[t] = int(i)
        obj.vocab = vocab
        return obj
