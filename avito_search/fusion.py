"""Слияние ранжирований: RRF для первого этапа и сборка результата после реранка."""

from collections import defaultdict

import numpy as np


def ranks_desc(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    nq, n = scores.shape
    r = np.empty((nq, n), dtype=int)
    r[np.arange(nq)[:, None], order] = np.arange(1, n + 1)
    return r


def rank1(x):
    order = np.argsort(-np.asarray(x), kind="stable")
    r = np.empty(len(order), dtype=int)
    r[order] = np.arange(1, len(order) + 1)
    return r


class RRFFusion:
    """Reciprocal Rank Fusion двух ранжирований на общей оси article_ids.

    score(q, a) = w_dense / (K + rank_dense) + w_bm25 / (K + rank_bm25)
    """

    def __init__(self, k=23, w_dense=1.0, w_bm25=1.0):
        self.k, self.w_dense, self.w_bm25 = k, w_dense, w_bm25

    def fuse(self, article_ids, dense_scores, dense_uniq, bm_scores, bm_uniq):
        idx = {a: i for i, a in enumerate(article_ids)}
        dr, br = ranks_desc(dense_scores), ranks_desc(bm_scores)
        out = np.zeros((dense_scores.shape[0], len(article_ids)))
        out[:, [idx[a] for a in dense_uniq]] += self.w_dense / (self.k + dr)
        out[:, [idx[a] for a in bm_uniq]] += self.w_bm25 / (self.k + br)
        return out


class ScoreCombiner:
    """Кладет реранкнутых кандидатов поверх нетронутого хвоста RRF.

    Все кандидаты сдвигаются на OFFSET = max(RRF) + 1, поэтому любой из них
    стоит выше любого нереранкнутого документа.
    """

    def __init__(self, blend=True, w_ce=1.778, w_rrf=1.0, kf=3):
        self.blend, self.w_ce, self.w_rrf, self.kf = blend, w_ce, w_rrf, kf

    def combine(self, stage1_scores, owner, ce_scores):
        per_query = defaultdict(list)
        for (pos, col), s in zip(owner, ce_scores):
            per_query[pos].append((col, s))

        out = stage1_scores.astype(float).copy()
        offset = float(stage1_scores.max()) + 1.0
        if len(ce_scores):
            assert offset + float(np.min(ce_scores)) > float(stage1_scores.max()), (
                "score must be in [0, 1] range"
            )

        for pos, items in per_query.items():
            cols = [c for c, _ in items]
            ce = np.array([s for _, s in items])
            if self.blend:
                rrf = np.array([stage1_scores[pos, c] for c in cols])
                comb = self.w_ce / (self.kf + rank1(ce)) + self.w_rrf / (
                    self.kf + rank1(rrf)
                )
            else:
                comb = ce
            for c, v in zip(cols, comb):
                out[pos, c] = offset + float(v)
        return out
