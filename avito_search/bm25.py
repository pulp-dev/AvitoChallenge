"""BM25 плюс токенизатор с лемматизацией и удалением стоп-слов."""

import html
import math
import re
from collections import defaultdict

import numpy as np
import pymorphy3
from tqdm import tqdm

# предлоги, союзы, частицы, междометия, местоимения существительные
STOP_POS = {"PREP", "CONJ", "PRCL", "INTJ", "NPRO"}

TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
CYR_RE = re.compile(r"[а-яё]")


class RussianTokenizer:
    """Убираем теги HTML, лемматизация pymorphy3 и удаление стоп-слов."""

    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer()
        self._cache = {} # лемматизация дорогая, кешируем по токену

    @staticmethod
    def clean_html(x):
        if not isinstance(x, str):
            return ""
        return html.unescape(TAG_RE.sub(" ", x))

    def lemmatize(self, token):
        """Лемма токена или None, если это стоп-ворд."""
        if token in self._cache:
            return self._cache[token]
        if not CYR_RE.search(token):
            lemma = token # латиницу и цифры не трогаем
        else:
            parse = self.morph.parse(token)[0]
            lemma = None if parse.tag.POS in STOP_POS else parse.normal_form
        self._cache[token] = lemma
        return lemma

    def __call__(self, text):
        tokens = []
        for tok in TOKEN_RE.findall(self.clean_html(text).lower()):
            lemma = self.lemmatize(tok)
            if lemma is not None:
                tokens.append(lemma)
        return tokens


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(corpus)
        self.doc_len = np.array([len(d) for d in corpus], dtype=float)
        self.avgdl = self.doc_len.mean()

        self.postings = defaultdict(list) # term -> [(doc_idx, tf), ...]
        df = defaultdict(int) # term -> document frequency
        for i, doc in enumerate(corpus):
            freqs = defaultdict(int)
            for w in doc:
                freqs[w] += 1
            for w, f in freqs.items():
                self.postings[w].append((i, f))
                df[w] += 1
        self.idf = {w: math.log((self.N - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}

    def get_scores(self, query):
        """Скоры всех документов для одного токенизированного запроса."""
        scores = np.zeros(self.N)
        for w in query:
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, f in self.postings[w]:
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * f * (self.k1 + 1) / denom
        return scores


class BM25Index:
    """BM25 поверх статей: заголовок с весом title_weight плюс текст статьи."""

    def __init__(self, k1=18.0, b=0.5, title_weight=3):
        self.k1, self.b, self.title_weight = k1, b, title_weight
        self.tokenizer = RussianTokenizer()
        self.bm25 = None
        self.article_ids = None

    def make_doc(self, row, k):
        title = row["title"] if isinstance(row["title"], str) else ""
        return (title + " ") * k + self.tokenizer.clean_html(row["body"])

    def fit(self, articles):
        self.article_ids = np.array(articles["article_id"].tolist())
        rows = tqdm(articles.iterrows(), total=len(articles), desc="индексация BM25")
        docs = [self.tokenizer(self.make_doc(row, self.title_weight)) for _, row in rows]
        self.bm25 = BM25(docs, k1=self.k1, b=self.b)
        return self

    def score_matrix(self, queries):
        """[n_queries, n_articles] сырые BM25 скоры."""
        bar = tqdm(queries, desc="BM25 скоры")
        return np.vstack([self.bm25.get_scores(self.tokenizer(q)) for q in bar]), self.article_ids
