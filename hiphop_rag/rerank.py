"""Cross-encoder reranking of the first-stage candidates.

The first stage (vector, BM25 or hybrid) scores a query and a chunk
separately: each is reduced to a vector or a bag of words before they meet.
A cross-encoder reads the query and the chunk together as one input, so
every query word can attend to every chunk word. That is more accurate and
far slower, so it only reorders the top RERANK_DEPTH candidates.

The model runs on the CPU through onnxruntime (already installed with
Chroma), so it needs no PyTorch and no VRAM. Default: BAAI's
bge-reranker-base, int8-quantized ONNX export by Xenova, downloaded once to
the Hugging Face cache.
"""
import numpy as np

from .config import Config


class CrossEncoder:
    def __init__(self, repo: str, onnx_file: str, max_tokens: int = 512):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.name = f"{repo}/{onnx_file}"
        self.tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        # Long chunks are cut from the end; the query is never truncated
        self.tok.enable_truncation(max_tokens, strategy="only_second")
        self.tok.enable_padding()
        self.session = ort.InferenceSession(hf_hub_download(repo, onnx_file),
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def score(self, query: str, passages: list[str], batch: int = 16) -> list[float]:
        """Relevance logits, one per passage; higher is more relevant."""
        out: list[float] = []
        for i in range(0, len(passages), batch):
            enc = self.tok.encode_batch([(query, p) for p in passages[i:i + batch]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = self.session.run(None, feed)[0]
            out.extend(float(x) for x in logits.reshape(len(enc), -1)[:, 0])
        return out


_MODEL: CrossEncoder | None = None


def model(cfg: Config) -> CrossEncoder:
    global _MODEL
    if _MODEL is None or _MODEL.name != f"{cfg.rerank_repo}/{cfg.rerank_file}":
        _MODEL = CrossEncoder(cfg.rerank_repo, cfg.rerank_file)
    return _MODEL


def rerank(cfg: Config, query: str, hits: list[dict], scorer=None) -> list[dict]:
    """Reorder the first RERANK_DEPTH hits by cross-encoder score; the rest
    keep their first-stage order after them. Each chunk is scored with its
    "Title > Section" line, the same context the embedding gets."""
    head, tail = hits[:cfg.rerank_depth], hits[cfg.rerank_depth:]
    if not head:
        return hits
    texts = [f"{h['metadata']['title']} > {h['metadata']['section']}\n{h['text']}" for h in head]
    scores = (scorer or model(cfg).score)(query, texts)
    ranked = sorted(zip(scores, range(len(head))), key=lambda x: -x[0])
    return [{**head[i], "rerank": s} for s, i in ranked] + tail
