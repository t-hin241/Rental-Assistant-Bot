"""Text embeddings on CPU with ONNX Runtime (Stage 6, step 3).

No torch: a model is an ONNX file plus its `tokenizer.json`, both from the HF
Hub repo of the model (all candidates below are MIT licensed and ship ONNX).
e5 models need the `query: ` / `passage: ` prefixes; bge-m3 uses the CLS vector.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str
    repo: str
    onnx_file: str
    dim: int
    pooling: str = "mean"  # mean | cls
    query_prefix: str = ""
    doc_prefix: str = ""
    max_length: int = 512


CANDIDATES: dict[str, EmbeddingSpec] = {
    "e5-small": EmbeddingSpec(
        "e5-small",
        "intfloat/multilingual-e5-small",
        "onnx/model.onnx",
        384,
        query_prefix="query: ",
        doc_prefix="passage: ",
    ),
    "e5-small-int8": EmbeddingSpec(
        "e5-small-int8",
        "intfloat/multilingual-e5-small",
        "onnx/model_qint8_avx512_vnni.onnx",
        384,
        query_prefix="query: ",
        doc_prefix="passage: ",
    ),
    "e5-base": EmbeddingSpec(
        "e5-base",
        "intfloat/multilingual-e5-base",
        "onnx/model.onnx",
        768,
        query_prefix="query: ",
        doc_prefix="passage: ",
    ),
    "e5-base-int8": EmbeddingSpec(
        "e5-base-int8",
        "intfloat/multilingual-e5-base",
        "onnx/model_qint8_avx512_vnni.onnx",
        768,
        query_prefix="query: ",
        doc_prefix="passage: ",
    ),
    "bge-m3": EmbeddingSpec("bge-m3", "BAAI/bge-m3", "onnx/model.onnx", 1024, pooling="cls"),
}


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class OnnxEmbedder:
    """L2-normalised sentence vectors from an ONNX encoder."""

    def __init__(self, spec: EmbeddingSpec, *, cache_dir: Path | None = None, threads: int = 2):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        from tokenizers import Tokenizer

        self.spec = spec
        self.name = spec.name
        self.dim = spec.dim
        folder = str(Path(spec.onnx_file).parent)
        kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
        model_path = hf_hub_download(spec.repo, spec.onnx_file, **kwargs)
        with contextlib.suppress(EntryNotFoundError):  # only large models split weights out
            hf_hub_download(spec.repo, f"{folder}/model.onnx_data", **kwargs)
        tok_path = hf_hub_download(spec.repo, "tokenizer.json", **kwargs)
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(spec.max_length)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.session.get_inputs()}

    def _encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i : i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feeds)[0]
            if self.spec.pooling == "cls":
                vec = hidden[:, 0]
            else:
                m = mask[..., None].astype(np.float32)
                vec = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            out.append(vec / np.linalg.norm(vec, axis=1, keepdims=True))
        return np.vstack(out).astype(np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.spec.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.spec.query_prefix + text])[0]
