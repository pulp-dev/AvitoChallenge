"""Парсер страницы по заголовкам и перевод таблиц в markdown"""

from dataclasses import dataclass

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag

HEADING = {"h1", "h2", "h3", "headline"}
LEAF = {"p", "li"}
DROP = {"input", "label", "img", "br", "script", "style"}


@dataclass
class Segment:
    """Кусок статьи под одним заголовком."""

    article_id: int
    level: int # 0 = вступление до первого заголовка
    title: str
    path: str # breadcrumb вида "Заголовок статьи > h2 > h3"
    text: str # текст сегмента, таблицы уже как markdown


class ArticleParser:
    """HTML статьи -> список Segment в порядке документа."""

    def parse(self, row):
        art_title = row["title"] if isinstance(row["title"], str) else ""
        body = row["body"] if isinstance(row["body"], str) else ""
        root = BeautifulSoup(body, "lxml")
        root = root.body or root

        segments, stack, parts = [], {}, []
        state = {"level": 0, "title": art_title}

        def flush():
            text = "\n\n".join(p for p in parts if p).strip()
            if not text:
                return
            active = [stack[l] for l in sorted(stack) if l <= state["level"]]
            path = " > ".join(self._dedup([c for c in [art_title, *active] if c]))
            segments.append(
                Segment(row["article_id"], state["level"], state["title"], path, text)
            )

        for kind, node in self._iter_blocks(root):
            if kind == "heading":
                flush()
                parts = []
                state["level"] = self._heading_level(node)
                state["title"] = self._heading_title(node)
                stack[state["level"]] = state["title"]
                for l in [l for l in stack if l > state["level"]]:
                    del stack[l]
            elif kind == "table":
                md = self.table_to_markdown(node)
                if md:
                    parts.append(md)
            else:
                t = node.get_text(" ", strip=True) if kind == "block" else node
                if t:
                    parts.append(t)
        flush()
        return segments

    @staticmethod
    def table_to_markdown(table):
        """Таблица -> markdown. Есть th, значит первая th-строка это шапка, иначе шапка пустая."""
        rows = []
        for tr in table.find_all("tr"):
            vals = [
                c.get_text(" ", strip=True).replace("\n", " ").replace("|", "\\|")
                for c in tr.find_all(["td", "th"])
            ]
            if any(vals):
                rows.append((tr, vals))
        if not rows:
            return ""

        ncol = max(len(v) for _, v in rows)
        for _, v in rows:
            v.extend([""] * (ncol - len(v)))

        if any(tr.find("th") for tr, _ in rows):
            hdr_i = next(i for i, (tr, _) in enumerate(rows) if tr.find("th"))
            header = rows[hdr_i][1]
            body = [v for i, (_, v) in enumerate(rows) if i != hdr_i]
        else:
            header = [""] * ncol
            body = [v for _, v in rows]

        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(["---"] * ncol) + " |",
        ]
        lines += ["| " + " | ".join(v) + " |" for v in body]
        return "\n".join(lines)

    def _iter_blocks(self, node):
        """Линейный обход: заголовки как границы, листья и таблицы как контент."""
        for child in node.children:
            if isinstance(child, NavigableString):
                t = str(child).strip()
                if t:
                    yield ("text", t)
                continue
            if not isinstance(child, Tag):
                continue

            name = (child.name or "").lower()
            if name in DROP:
                continue

            if name == "table":
                yield ("table", child)
            elif name == "headline":
                yield ("heading", child)
                # контент внутри headline, кроме дубля самого заголовка
                for sub in child.children:
                    if isinstance(sub, NavigableString):
                        t = str(sub).strip()
                        if t:
                            yield ("text", t)
                    elif isinstance(sub, Tag) and (sub.name or "").lower() not in (
                        "h1",
                        "h2",
                        "h3",
                    ):
                        yield from self._iter_blocks(sub)
            elif name in ("h1", "h2", "h3"):
                yield ("heading", child)
            elif name in LEAF:
                yield ("block", child)
            else:
                yield from self._iter_blocks(child)

    @staticmethod
    def _heading_level(el):
        name = el.name.lower()
        if name == "headline":
            inner = el.find(["h1", "h2", "h3"])
            return int(inner.name[1]) if inner else 2
        return int(name[1])

    @staticmethod
    def _heading_title(el):
        if el.name.lower() == "headline":
            nm = el.get("name")
            if nm and nm.strip():
                return nm.strip()
            inner = el.find(["h1", "h2", "h3"])
            return inner.get_text(" ", strip=True) if inner else ""
        return el.get_text(" ", strip=True)

    @staticmethod
    def _dedup(seq):
        """Убираем подряд идущие дубли в breadcrumb."""
        out = []
        for x in seq:
            if not out or out[-1] != x:
                out.append(x)
        return out
