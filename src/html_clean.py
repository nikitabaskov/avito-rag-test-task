"""Очистка грязного HTML статей в текст (selectolax).

Задача (README §5.1, TODO Фаза 2):
- сохранять текст спойлеров / таблиц / списков / вкладок (label);
- выбрасывать виджеты форм (`input`), картинки (`img`), скрипты/стили;
- раскрывать HTML-сущности (selectolax делает это сам), схлопывать пробелы;
- отдавать структуру секций по заголовкам (`h1..h6`, кастомный `headline`)
  для heading-aware chunking в preprocess.py.

Плейсхолдеры анонимизации (`<DATE>` и пр.) — НЕ теги, а текст, но выглядят как
теги и были бы съедены парсером. Их нормализуют в preprocess.normalize_placeholders
ДО вызова этого модуля (см. preprocess.build_article_docs).
"""

from __future__ import annotations

import re

from selectolax.parser import HTMLParser

# Выкидываем целиком (виджеты форм, картинки, скрипты).
_DROP_TAGS = {"input", "img", "script", "style", "iframe", "svg", "button", "noscript"}

# Заголовки — режем по ним на секции.
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "headline"}

# Блочные теги — после них ставим границу, чтобы слова соседних блоков не слипались.
_BLOCK_TAGS = {
    "p", "div", "li", "ol", "ul", "table", "tr", "td", "th", "tbody",
    "thead", "section", "article", "header", "footer", "label", "br",
    "blockquote", "figure", "figcaption",
}

_WS_RE = re.compile(r"[ \t ]+")
_MULTINL_RE = re.compile(r"\n\s*\n+")

# Тип секции: (heading | None, text)
Section = tuple[str | None, str]


class _Builder:
    """Аккумулятор секций при обходе DOM в порядке документа."""

    def __init__(self) -> None:
        self.sections: list[list[str]] = [[]]  # parts текущей секции
        self.headings: list[str | None] = [None]

    def add(self, txt: str) -> None:
        if txt:
            self.sections[-1].append(txt)

    def new_section(self, heading: str | None) -> None:
        self.sections.append([])
        self.headings.append(heading)

    def result(self) -> list[Section]:
        out: list[Section] = []
        for heading, parts in zip(self.headings, self.sections):
            text = _collapse("".join(parts))
            h = _collapse(heading) if heading else None
            if text or h:
                out.append((h or None, text))
        return out


def _collapse(text: str) -> str:
    """Схлопнуть пробелы/переводы строк в один пробел, обрезать края."""
    text = _WS_RE.sub(" ", text)
    text = _MULTINL_RE.sub("\n", text)
    lines = [ln.strip() for ln in text.split("\n")]
    return " ".join(ln for ln in lines if ln).strip()


def _walk(node, b: _Builder) -> None:
    tag = node.tag
    if tag in _DROP_TAGS:
        return
    if tag == "-text":
        b.add(node.text(deep=False))
        return
    if tag in _HEADING_TAGS:
        # Текст заголовка целиком, вглубь не спускаемся (уже собран).
        b.new_section(node.text(deep=True))
        return
    for child in node.iter(include_text=True):
        _walk(child, b)
    if tag in _BLOCK_TAGS:
        b.add("\n")  # мягкая граница блока


def parse_sections(html: str) -> list[Section]:
    """Разобрать HTML на секции `(heading, text)` по заголовкам.

    Первая секция (heading=None) — вступительный текст до первого заголовка.
    """
    if not html:
        return []
    tree = HTMLParser(html)
    root = tree.body or tree.root
    if root is None:
        return []
    b = _Builder()
    for child in root.iter(include_text=True):
        _walk(child, b)
    return b.result()


def clean_html(html: str) -> str:
    """Плоский очищенный текст всей статьи (заголовки включены).

    Для BM25/char-TFIDF по `body_text`.
    """
    parts: list[str] = []
    for heading, text in parse_sections(html):
        if heading:
            parts.append(heading)
        if text:
            parts.append(text)
    return " ".join(parts)
