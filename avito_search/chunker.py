import re
from dataclasses import dataclass

import numpy as np
import transformers
from tqdm import tqdm
from transformers import AutoTokenizer

from .parser import ArticleParser

transformers.logging.set_verbosity_error()

SENT_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Chunk:
    article_id: int
    path: str
    text: str


class Chunker:
    """Режет сегменты на чанки не длиннее budget токенов с перекрытием overlap.

    Markdown-таблица идет целиком либо режется по строкам с повтором шапки.
    """

    def __init__(self, tokenizer="BAAI/bge-m3", budget=480, overlap=50, parser=None):
        self.tok = (
            AutoTokenizer.from_pretrained(tokenizer)
            if isinstance(tokenizer, str)
            else tokenizer
        )
        self.budget = budget
        self.overlap = overlap
        self.parser = parser or ArticleParser()

    def n_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def build_corpus(self, articles, add_path=True, merge_small=False):
        """Все статьи -> (тексты чанков, article_id каждого). Чанки статьи идут подряд."""
        texts, aids = [], []
        rows = tqdm(articles.iterrows(), total=len(articles), desc="чанкинг статей")
        for _, row in rows:
            for ch in self.chunk(self.parser.parse(row), add_path, merge_small):
                texts.append(ch.text)
                aids.append(ch.article_id)
        return texts, np.array(aids)

    def chunk(self, segments, add_path=True, merge_small=False):
        """Сегменты одной статьи -> список Chunk."""
        groups = self._merge_segments(segments) if merge_small else [[s] for s in segments]
        chunks = []
        for group in groups:
            text_all = "\n\n".join(s.text for s in group)
            path = self._common_path(group)
            if self.n_tokens(text_all) <= self.budget:
                bodies = [text_all] # влезает целиком
            else:
                bodies = self._pack(self._segment_units(text_all))
            for body in bodies:
                text = f"{path}\n\n{body}" if add_path and path else body
                chunks.append(Chunk(group[0].article_id, path, text))
        return chunks

    def _merge_segments(self, segments):
        """Жадно склеиваем подряд идущие сегменты, пока суммарный текст влезает в бюджет."""
        groups, cur = [], []
        for seg in segments:
            joined = "\n\n".join(s.text for s in cur + [seg])
            if cur and self.n_tokens(joined) > self.budget:
                groups.append(cur)
                cur = []
            cur.append(seg)
        if cur:
            groups.append(cur)
        return groups

    def _segment_units(self, seg_text):
        """Сегмент -> неделимые юниты. Проза режется на предложения, таблица по строкам."""
        units = []
        for block in seg_text.split("\n\n"):
            block = block.strip()
            if not block:
                continue
            if self._is_table(block):
                units += (
                    [block]
                    if self.n_tokens(block) <= self.budget
                    else self._split_table_rows(block)
                )
            else:
                for sent in self._sentences(block):
                    units += (
                        [sent]
                        if self.n_tokens(sent) <= self.budget
                        else self._window(sent)
                    )
        return units

    def _pack(self, units):
        """Жадно набиваем юниты в чанки. Перекрытие берем только из прозаических юнитов."""
        chunks, cur, cur_n = [], [], 0
        for u in units:
            un = self.n_tokens(u)
            if cur and cur_n + un > self.budget:
                chunks.append(cur)
                seed, sn = [], 0
                for prev in reversed(cur):
                    if self._is_table(prev):
                        break
                    pn = self.n_tokens(prev)
                    if sn + pn > self.overlap:
                        break
                    seed.insert(0, prev)
                    sn += pn
                cur, cur_n = seed[:], sn
            cur.append(u)
            cur_n += un
        if cur:
            chunks.append(cur)
        return [" ".join(g) for g in chunks]

    def _window(self, text):
        """Длинный прозаический блок -> окна по budget токенов с перекрытием."""
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= self.budget:
            return [text]
        stride = self.budget - self.overlap
        out = []
        for start in range(0, len(ids), stride):
            w = ids[start : start + self.budget]
            if not w:
                break
            out.append(self.tok.decode(w))
            if start + self.budget >= len(ids):
                break
        return out

    def _split_table_rows(self, md):
        """Таблица больше бюджета -> куски по строкам, шапка и разделитель в каждом."""
        lines = md.split("\n")
        header, sep, rows = lines[0], lines[1], lines[2:]
        base_n = self.n_tokens(header + "\n" + sep)
        pieces, cur = [], []
        for row in rows:
            used = base_n + sum(self.n_tokens(r) for r in cur) + self.n_tokens(row)
            if cur and used > self.budget:
                pieces.append("\n".join([header, sep] + cur))
                cur = []
            cur.append(row)
        if cur:
            pieces.append("\n".join([header, sep] + cur))
        return pieces

    @staticmethod
    def _common_path(group):
        """Общий префикс breadcrumb-путей группы, нужен для склеенного чанка."""
        parts = [s.path.split(" > ") for s in group]
        common = []
        for lvl in zip(*parts):
            if len(set(lvl)) == 1:
                common.append(lvl[0])
            else:
                break
        return " > ".join(common) if common else group[0].path.split(" > ")[0]

    @staticmethod
    def _is_table(block):
        return block.startswith("|")

    @staticmethod
    def _sentences(text):
        return [s for s in SENT_RE.split(text) if s.strip()]
