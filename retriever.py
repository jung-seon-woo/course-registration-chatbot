"""규정 문서를 절(##) 단위로 자르고, 글자 2-gram TF-IDF로 검색한다. 외부 모델이 필요 없다."""
import re
from pathlib import Path

import numpy as np

KB_PATH = Path(__file__).parent / "knowledge_base.md"


def load_chunks(path: Path = KB_PATH) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.M)[1:]  # 첫 조각은 머리말이라 버린다
    chunks = []
    for part in parts:
        title, _, body = part.partition("\n")
        chunks.append({"title": title.strip(), "text": f"## {title.strip()}\n{body.strip()}"})
    return chunks


def _grams(s: str) -> list[str]:
    s = re.sub(r"\s+", "", s.lower())
    return [s[i:i + 2] for i in range(len(s) - 1)]


class Retriever:
    def __init__(self, chunks: list[dict] | None = None):
        self.chunks = chunks or load_chunks()
        docs = [_grams(c["text"]) for c in self.chunks]
        self.vocab = {g: i for i, g in enumerate(sorted({g for d in docs for g in d}))}
        tf = np.zeros((len(docs), len(self.vocab)))
        for row, d in enumerate(docs):
            for g in d:
                tf[row, self.vocab[g]] += 1
        df = (tf > 0).sum(axis=0)
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1
        self.matrix = self._normalize(np.log1p(tf) * self.idf)

    @staticmethod
    def _normalize(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def search(self, query: str, k: int = 3) -> list[dict]:
        vec = np.zeros(len(self.vocab))
        for g in _grams(query):
            if g in self.vocab:
                vec[self.vocab[g]] += 1
        vec = self._normalize(np.log1p(vec) * self.idf)
        scores = self.matrix @ vec
        return [self.chunks[i] for i in np.argsort(-scores)[:k]]
