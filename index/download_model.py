"""
从魔搭（ModelScope）下载 BGE 向量模型到 models/ 目录。

为什么不用 HuggingFace / sentence-transformers：
  实测本机 huggingface.co 和 hf-mirror.com 全部超时，只有 modelscope 通。
  sentence-transformers 会强制联网校验权重，所以干脆绕开它，直连魔搭的文件直链。

用法：
    python index/download_model.py
    python index/download_model.py --repo BAAI/bge-small-zh-v1.5 --dst models/bge-small-zh-v1.5
"""

import argparse
import os
import sys
import time
import urllib.parse
import urllib.request

DEFAULT_REPO = "BAAI/bge-small-zh-v1.5"

# 只需这些文件：config + tokenizer + 权重 + 池化配置
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "model.safetensors",
    "1_Pooling/config.json",
]


def download(repo: str, dst: str):
    os.makedirs(dst, exist_ok=True)
    base = f"https://www.modelscope.cn/api/v1/models/{repo}/repo"
    t_all = time.time()

    for name in FILES:
        out = os.path.join(dst, name)
        url = f"{base}?Revision=master&FilePath={urllib.parse.quote(name)}"

        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"  {name:26s} 已存在，跳过")
            continue

        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        t0 = time.time()
        try:
            urllib.request.urlretrieve(url, out)
            size = os.path.getsize(out) / 1024
            print(f"  {name:26s} {size:9.1f} KB  {time.time() - t0:5.1f}s")
        except Exception as e:
            print(f"  {name:26s} ❌ {e}")
            print(f"\n下载失败。请手动从 {base} 下载这些文件到 {dst}/")
            return False

    print(f"\n完成，耗时 {time.time() - t_all:.1f}s，目录：{os.path.abspath(dst)}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--dst", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dst = args.dst or os.path.join(root, "models", "bge-small-zh-v1.5")

    print(f"仓库：{args.repo}\n目标：{dst}\n")
    ok = download(args.repo, dst)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
