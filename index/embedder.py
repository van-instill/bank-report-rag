"""
BGE 向量化 —— 直接调 transformers，不走 sentence-transformers。

为什么不用 sentence-transformers：
  它会连 HuggingFace 做模型校验，而这台机器 HF 全线不可达（实测 huggingface.co /
  hf-mirror.com 都超时，只有 modelscope 通）。用 transformers 的 local_files_only
  直接吃本地权重，零联网、零踩坑。

模型：BAAI/bge-small-zh-v1.5（4 层 BERT / 512 维 / 最大 512 token，95MB）
  - 池化方式必须用 CLS（不是 mean pooling），见模型自带 1_Pooling/config.json
  - query 端要加官方指令前缀，passage 端不加，这是 BGE 的训练方式，漏了会掉点
  - 输出做 L2 归一化，之后内积即余弦，一次 np.dot 算完整库
"""

import os
import time

# 必须在 import transformers 之前设，否则它会尝试联 HuggingFace
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class BGEEmbedder:
    # BGE 中文模型的官方检索指令，query 侧必须加；文档侧绝对不加
    QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_dir: str = None, max_length: int = 512,
                 threads: int = None, quantize: bool = True):
        if model_dir is None:
            model_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models", "bge-small-zh-v1.5",
            )
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"模型目录不存在：{model_dir}\n"
                f"从魔搭 BAAI/bge-small-zh-v1.5 下载文件到该目录即可"
            )
        self.model_dir = model_dir
        self.max_length = max_length

        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        self.model.to(self.device).eval()

        # int8 动态量化：只量化 Linear 层（BERT 里占绝大部分算力），实测 2.0x 提速，
        # 向量余弦均值 0.94、top20 排序重合 17/20 —— 对检索足够。
        # 注意：建索引和查询必须用同一个 quantize 设置，否则 query 与 doc
        # 落在两个不同的向量空间，相似度会整体偏移。
        self.quantize = quantize
        if quantize:
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
            self.model.eval()

        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, texts, batch_size: int = 64, is_query: bool = False,
               label: str = "", progress_every: int = 0):
        """
        返回 (n, dim) 的 float32，已 L2 归一化。
        is_query=True 时自动加 BGE 指令前缀。
        """
        n = len(texts)
        out = np.empty((n, self.dim), dtype=np.float32)
        t0 = time.time()

        for start in range(0, n, batch_size):
            batch = texts[start:start + batch_size]
            if is_query:
                batch = [self.QUERY_PREFIX + t for t in batch]

            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            hidden = self.model(**enc).last_hidden_state        # (B, L, dim)
            cls = hidden[:, 0]                                  # CLS pooling
            vec = torch.nn.functional.normalize(cls, p=2, dim=1)
            out[start:start + len(batch)] = vec.cpu().numpy()

            done = min(start + batch_size, n)
            if progress_every and (done % progress_every == 0 or done == n):
                el = time.time() - t0
                sp = done / el if el > 0 else 0
                eta = (n - done) / sp if sp > 0 else 0
                print(f"    {label} {done:>6d}/{n}  已用 {el:5.0f}s  "
                      f"{sp:5.1f} 条/秒  剩余约 {eta:4.0f}s")

        return out

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([text], is_query=True)[0]


def main():
    """自检：编码两句话看余弦相似度，确认模型真的加载对了。"""
    emb = BGEEmbedder(threads=8)
    print(f"模型: {emb.model_dir}")
    print(f"维度: {emb.dim}  最大长度: {emb.max_length}")

    q = "招商银行2024年不良贷款率是多少"
    docs = [
        "招商银行2024年不良贷款率为0.95%，较上年下降0.01个百分点。",
        "本行2024年实现营业收入3,374.88亿元，同比增长0.5%。",
        "中国工商银行2024年不良贷款率为1.34%，拨备覆盖率214.91%。",
    ]
    t0 = time.time()
    qv = emb.encode([q], is_query=True)[0]
    dv = emb.encode(docs)
    print(f"编码 {len(docs) + 1} 条耗时 {time.time() - t0:.2f}s\n")

    sims = dv @ qv
    print(f"query: {q}")
    for d, s in sorted(zip(docs, sims), key=lambda x: -x[1]):
        print(f"  {s:.4f}  {d}")


if __name__ == "__main__":
    main()
