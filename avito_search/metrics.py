import math

import numpy as np


class RetrievalMetrics:
    def __init__(self, ks=(1, 5, 10, 20, 50, 100)):
        self.ks = ks

    def gold_ranks(self, scores, article_ids, truths):
        order = np.argsort(-scores, axis=1, kind="stable")
        nq, nu = scores.shape
        ranks = np.empty((nq, nu), dtype=int)
        ranks[np.arange(nq)[:, None], order] = np.arange(nu)[None, :]
        id2col = {int(a): i for i, a in enumerate(article_ids)}
        return [
            sorted(int(ranks[i, id2col[int(g)]]) + 1 for g in truths[i] if int(g) in id2col)
            for i in range(nq)
        ]

    def compute(self, scores, article_ids, truths, verbose=True):
        per_q = self.gold_ranks(scores, article_ids, truths)
        per_k = {}
        if verbose:
            print(f"{'k':>5} {'Hit@k':>8} {'Recall@k':>10} {'MAP@k':>8} {'nDCG@k':>8}")
        for k in self.ks:
            hit = float(np.mean([1.0 if rs and min(rs) <= k else 0.0 for rs in per_q]))
            rec = float(
                np.mean([sum(r <= k for r in rs) / len(rs) if rs else 0.0 for rs in per_q])
            )
            mapk = float(np.mean([self._ap(rs, k) for rs in per_q]))
            ndcg = float(np.mean([self._ndcg(rs, k) for rs in per_q]))
            per_k[k] = dict(hit=hit, recall=rec, map=mapk, ndcg=ndcg)
            if verbose:
                print(f"{k:>5} {hit:>8.4f} {rec:>10.4f} {mapk:>8.4f} {ndcg:>8.4f}")

        mrr = float(np.mean([1.0 / min(rs) if rs else 0.0 for rs in per_q]))
        median = float(np.median([min(rs) for rs in per_q if rs]))
        if verbose:
            print(f"\nMRR = {mrr:.4f} | медиана ранга лучшей gold = {median:.0f}")
        return dict(per_k=per_k, mrr=mrr, median=median)

    @staticmethod
    def _ap(ranks, k):
        """Average Precision@k по рангам gold статей."""
        hits = score = 0.0
        for r in ranks:
            if r <= k:
                hits += 1
                score += hits / r
        return score / min(len(ranks), k) if ranks else 0.0

    @staticmethod
    def _ndcg(ranks, k):
        dcg = sum(1 / math.log2(r + 1) for r in ranks if r <= k)
        idcg = sum(1 / math.log2(j + 2) for j in range(min(len(ranks), k)))
        return dcg / idcg if idcg else 0.0
