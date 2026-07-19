"""Двухэтапный пайплайн поиска: RRF из BM25 и vector dense search, затем cross-encoder реранк."""

from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from .bm25 import BM25Index
from .chunker import Chunker
from .config import Config
from .dense import DenseEncoder
from .fusion import RRFFusion, ScoreCombiner
from .metrics import RetrievalMetrics
from .reranker import Reranker


class Dataset:
    """Чтение feather файлов конкурса."""

    def __init__(self, data_dir):
        self.data_dir = data_dir

    def articles(self):
        return pd.read_feather(f"{self.data_dir}/articles.f")

    def calibration(self):
        df = pd.read_feather(f"{self.data_dir}/calibration.f")
        truths = [[int(x) for x in str(gt).split()] for gt in df["ground_truth"]]
        return df["query_text"].tolist(), truths

    def test(self):
        df = pd.read_feather(f"{self.data_dir}/test.f")
        return df["query_id"].values, df["query_text"].tolist()


class SearchPipeline:
    """
    Этап 1: BM25 и dense по чанкам, слитые через RRF.
    Этап 2: реранк top-N кандидатов cross-encoder и сборка с хвостом RRF.
    """

    def __init__(self, config=None):
        self.cfg = config or Config()
        self.chunker = Chunker(
            tokenizer=self.cfg.chunk_tokenizer,
            budget=self.cfg.chunk_budget,
            overlap=self.cfg.chunk_overlap,
        )
        self.bm25 = BM25Index(
            k1=self.cfg.bm25_k1, b=self.cfg.bm25_b, title_weight=self.cfg.title_weight
        )
        self.encoder = DenseEncoder(
            self.cfg.dense_model,
            self.cfg.query_prefix,
            self.cfg.doc_prefix,
            max_len=self.cfg.dense_max_len,
            batch_size=self.cfg.dense_batch,
        )
        self.rrf = RRFFusion(self.cfg.rrf_k, self.cfg.w_dense, self.cfg.w_bm25)
        self.combiner = ScoreCombiner(
            self.cfg.blend, self.cfg.blend_w_ce, self.cfg.blend_w_rrf, self.cfg.blend_kf
        )
        self.reranker = None
        self.chunk_texts, self.chunk_aids, self.art2cols = None, None, None

    def fit(self, articles):
        """Индексируем корпус."""
        self.chunk_texts, self.chunk_aids = self.chunker.build_corpus(
            articles, add_path=self.cfg.add_path, merge_small=self.cfg.merge_small
        )
        self.art2cols = defaultdict(list) # article_id -> индексы его чанков
        for j, a in enumerate(self.chunk_aids):
            self.art2cols[int(a)].append(j)
        print(f"корпус: {len(self.chunk_texts)} чанков, {len(self.art2cols)} статей")

        self.bm25.fit(articles)
        self.encoder.fit(self.chunk_texts)
        return self

    def stage1(self, queries):
        """RRF из BM25 и dense. Возвращает (fused, article_ids, sims по чанкам)."""
        sims = self.encoder.query_chunk_sims(queries)
        dense_scores, dense_uniq = self.encoder.maxpool_by_article(sims, self.chunk_aids)
        bm_scores, bm_uniq = self.bm25.score_matrix(queries)
        fused = self.rrf.fuse(
            self.bm25.article_ids, dense_scores, dense_uniq, bm_scores, bm_uniq
        )
        return fused, self.bm25.article_ids, sims

    def candidate_doc(self, sims, qi, article_id):
        """Документ кандидата это top-k его чанков по dense скору под запрос qi."""
        cols = self.art2cols[int(article_id)]
        k = self.cfg.k_chunk
        if len(cols) > k:
            cols = [cols[j] for j in np.argsort(-sims[qi, cols])[:k]]
        return "\n\n".join(self.chunk_texts[j] for j in sorted(cols))

    def rerank(self, queries, fused, article_ids, sims):
        """Реранкаем top-N кандидатов каждого запроса и собираем итоговую матрицу."""
        if self.reranker is None:
            self.reranker = Reranker(
                self.cfg.reranker_base,
                adapter_dir=self.cfg.adapter_dir,
                max_len=self.cfg.rerank_max_len,
                batch_size=self.cfg.rerank_batch,
            ).load()

        pairs, owner = [], []  # owner[i] = (номер запроса, столбец в article_ids)
        for qi in tqdm(range(len(queries)), desc="сборка кандидатов"):
            for col in np.argsort(-fused[qi])[: self.cfg.rerank_top_n]:
                pairs.append((queries[qi], self.candidate_doc(sims, qi, article_ids[col])))
                owner.append((qi, int(col)))
        print(f"пар на реранк: {len(pairs)}")
        return self.combiner.combine(fused, owner, self.reranker.score(pairs))

    def search(self, queries, use_reranker=True):
        """Полный проход. Возвращает (итоговые скоры, article_ids)."""
        fused, article_ids, sims = self.stage1(queries)
        if not use_reranker:
            return fused, article_ids
        return self.rerank(queries, fused, article_ids, sims), article_ids

    def predict(self, queries, use_reranker=True):
        """Топ статей на запрос в виде списка id."""
        scores, article_ids = self.search(queries, use_reranker)
        k = self.cfg.top_k_answer
        return [
            [int(article_ids[c]) for c in np.argsort(-scores[qi])[:k]]
            for qi in range(len(queries))
        ]

    def evaluate(self, queries, truths, use_reranker=True):
        """Метрики на размеченных запросах."""
        scores, article_ids = self.search(queries, use_reranker)
        return RetrievalMetrics().compute(scores, article_ids, truths)

    def make_submission(self, query_ids, queries, path="answer.csv", use_reranker=True):
        """Пишет answer.csv: query_id и строка из top-10 article_id через пробел."""
        preds = self.predict(queries, use_reranker)
        answers = [" ".join(str(a) for a in p) for p in preds]
        sub = pd.DataFrame({"query_id": query_ids, "answer": answers})
        assert sub["answer"].str.split().map(len).eq(self.cfg.top_k_answer).all()
        sub.to_csv(path, index=False)
        print(f"saved {path}: {sub.shape}")
        return sub
