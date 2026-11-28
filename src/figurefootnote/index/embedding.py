"""Local BGE embeddings on CPU, through plain `transformers` (no sentence-transformers).

BGE's recipe is small: tokenize (max 512 tokens), run the encoder, take the first
token's hidden state ([CLS]), L2-normalise. Queries get the BGE instruction prefix;
passages do not. The model is loaded at a pinned commit, and that commit is recorded on
every index version.
"""

from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MAX_LENGTH = 512


class Embedder(Protocol):
    model: str
    revision: str
    dim: int
    query_instruction: str

    @property
    def tokenizer(self): ...  # chunking.Tokenizer
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class HfTokenizer:
    """chunking.Tokenizer over a Hugging Face fast tokenizer (no special tokens)."""

    def __init__(self, tok) -> None:
        self._tok = tok

    def count(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False)["input_ids"])

    def windows(self, text: str, max_tokens: int) -> list[str]:
        enc = self._tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        out = []
        for i in range(0, len(offsets), max_tokens):
            win = offsets[i : i + max_tokens]
            out.append(text[win[0][0] : win[-1][1]].strip())
        return [w for w in out if w]


class BgeEmbedder:
    dim = 768

    def __init__(
        self,
        model: str,
        revision: str,
        *,
        batch_size: int = 16,
        threads: int = 4,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ) -> None:
        self.model, self.revision = model, revision
        self.batch_size, self.threads = batch_size, threads
        self.query_instruction = query_instruction
        self._lock = threading.Lock()
        self._tok = None
        self._net = None

    @classmethod
    def from_settings(cls, settings) -> BgeEmbedder:
        return cls(
            settings.embedding_model,
            settings.embedding_revision,
            batch_size=settings.embedding_batch_size,
            threads=settings.embedding_threads,
        )

    def _load(self) -> None:
        with self._lock:
            if self._net is not None:
                return
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.set_num_threads(self.threads)
            tok = AutoTokenizer.from_pretrained(self.model, revision=self.revision)
            net = AutoModel.from_pretrained(self.model, revision=self.revision)
            net.eval()
            if net.config.hidden_size != self.dim:
                raise ValueError(f"{self.model} is {net.config.hidden_size}-d, expected {self.dim}")
            self._tok, self._net = tok, net

    @property
    def tokenizer(self) -> HfTokenizer:
        self._load()
        return HfTokenizer(self._tok)

    def _encode(self, texts: list[str]) -> np.ndarray:
        import torch

        self._load()
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = self._tok(
                texts[i : i + self.batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            with torch.inference_mode():
                cls = self._net(**batch).last_hidden_state[:, 0]
                cls = torch.nn.functional.normalize(cls, p=2, dim=1)
            out.append(cls.cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_instruction + text])[0]


def to_pgvector(vec) -> str:
    """Text literal accepted by pgvector's input function: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.7g}" for x in vec) + "]"
