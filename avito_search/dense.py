"""Векторный поиск: bi-encoder по чанкам плюс max-pool скоров до уровня статьи."""

import gc

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def pick_device():
    """cuda, потом mps, иначе cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_memory(device):
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


class DenseEncoder:
    """Кодирует чанки и запросы, считает косинусные близости.

    Модель выгружается после кодирования корпуса,
    чтобы освободить память под реранкер.
    """

    def __init__(self, model_name, query_prefix, doc_prefix, max_len=512,
                 batch_size=64, device=None):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.max_len = max_len
        self.batch_size = batch_size
        self.device = device or pick_device()
        self.doc_emb = None

    def _load(self):
        model = SentenceTransformer(self.model_name, device=self.device)
        model.max_seq_length = min(model.max_seq_length, self.max_len)
        return model

    def _encode(self, model, texts, prefix):
        return model.encode(
            [prefix + t for t in texts],
            normalize_embeddings=True,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

    def fit(self, chunk_texts):
        """Кодируем корпус один раз, эмбеддинги остаются в памяти."""
        model = self._load()
        try:
            self.doc_emb = self._encode(model, chunk_texts, self.doc_prefix)
        finally:
            del model
            free_memory(self.device)
        return self

    def query_chunk_sims(self, queries):
        """[n_queries, n_chunks] косинусные близости запрос-чанк."""
        model = self._load()
        try:
            qe = self._encode(model, queries, self.query_prefix)
        finally:
            del model
            free_memory(self.device)
        return qe @ self.doc_emb.T

    @staticmethod
    def maxpool_by_article(sims, chunk_aids):
        """[nq, n_chunks] -> [nq, n_articles], максимум по чанкам статьи.

        Требует, чтобы чанки одной статьи шли в корпусе подряд.
        """
        bounds = np.r_[0, np.where(np.diff(chunk_aids) != 0)[0] + 1]
        uniq = chunk_aids[bounds]
        return np.maximum.reduceat(sims, bounds, axis=1), uniq
