"""Препроцессинг статей и запросов (TODO Фаза 2).

- нормализация плейсхолдеров анонимизации (`<DATE>`/`<MONEY>`/... → единый токен);
- RU-лемматизация (pymorphy3) для лексической ветки (BM25);
- heading-aware chunking длинных body: чанк тащит `title` + ближайший заголовок
  + локальный текст (не слепое окно);
- структура статьи: {article_id, title, body_text, chunks:[{heading, text}]}.

Порядок для статей: raw HTML → normalize_placeholders → html_clean.parse_sections
→ chunking. Плейсхолдеры нормализуем ДО парсинга HTML: `<DATE>` иначе съест парсер
как неизвестный тег (реальные теги в корпусе — строчные, плейсхолдеры — ЗАГЛАВНЫЕ,
поэтому регэксп по заглавным не заденет разметку).
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pymorphy3

from . import html_clean

# Плейсхолдеры анонимизации: <DATE>, <MONEY>, <ID>, <PHONE>, <URL>, ... (README §3.9).
_DEFAULT_PLACEHOLDER_RE = re.compile(r"<[A-ZА-Я_]+>")
_DEFAULT_PLACEHOLDER_TOKEN = "plhtoken"

# Токены для лемматизации: кириллица/латиница/цифры.
_WORD_RE = re.compile(r"[а-яёa-z0-9]+")

_morph = pymorphy3.MorphAnalyzer()


@dataclass
class Chunk:
    heading: str | None
    text: str


@dataclass
class ArticleDoc:
    article_id: int
    title: str
    body_text: str  # плоский очищенный текст (заголовки включены)
    chunks: list[Chunk] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Плейсхолдеры
# --------------------------------------------------------------------------- #
def normalize_placeholders(
    text: str,
    token: str = _DEFAULT_PLACEHOLDER_TOKEN,
    pattern: re.Pattern[str] = _DEFAULT_PLACEHOLDER_RE,
) -> str:
    """Заменить все плейсхолдеры анонимизации на единый спец-токен."""
    if not text:
        return text
    return pattern.sub(token, text)


def scan_placeholders(texts: list[str]) -> dict[str, int]:
    """Собрать полный набор плейсхолдеров с частотами (для аудита)."""
    counts: dict[str, int] = {}
    for t in texts:
        for m in _DEFAULT_PLACEHOLDER_RE.findall(t or ""):
            counts[m] = counts.get(m, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# --------------------------------------------------------------------------- #
# Лемматизация (лексическая ветка)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=200_000)
def _lemma(word: str) -> str:
    return _morph.parse(word)[0].normal_form


def lemmatize_text(text: str) -> str:
    """Токенизировать + лемматизировать русский текст в строку лемм через пробел.

    Цифры/латиница остаются как есть. Для BM25/char-TFIDF ветки.
    """
    if not text:
        return ""
    return " ".join(_lemma(tok) for tok in _WORD_RE.findall(text.lower()))


# --------------------------------------------------------------------------- #
# Chunking (heading-aware)
# --------------------------------------------------------------------------- #
def _split_words(text: str) -> list[str]:
    return text.split()


def _window_chunks(
    text: str, size: int, overlap: int
) -> list[str]:
    """Разбить текст на окна по ~`size` слов с перекрытием `overlap`.

    Размер в словах — грубая аппроксимация токенов (достаточно для chunking).
    """
    words = _split_words(text)
    if len(words) <= size:
        return [text] if words else []
    step = max(1, size - overlap)
    out: list[str] = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def build_chunks(
    title: str,
    sections: list[html_clean.Section],
    size: int = 384,
    overlap: int = 64,
) -> list[Chunk]:
    """Heading-aware чанки: каждый тащит ближайший заголовок + локальный текст.

    Длинные секции окном режем на подчанки с перекрытием. `title` в текст чанка
    не вклеиваем (хранится отдельно у ArticleDoc, добавляется на этапе энкодинга),
    но заголовок секции кладём в поле `heading`.
    """
    chunks: list[Chunk] = []
    for heading, text in sections:
        if not text and not heading:
            continue
        pieces = _window_chunks(text, size, overlap) if text else []
        if not pieces:
            # секция без текста, но с заголовком — сам заголовок как чанк
            if heading:
                chunks.append(Chunk(heading=heading, text=""))
            continue
        for piece in pieces:
            chunks.append(Chunk(heading=heading, text=piece))
    if not chunks:
        # пустой body — один чанк из title, чтобы статья была представлена
        chunks.append(Chunk(heading=None, text=""))
    return chunks


# --------------------------------------------------------------------------- #
# Сборка документов из articles.f
# --------------------------------------------------------------------------- #
def build_article_doc(
    article_id: int,
    title: str,
    body_html: str,
    placeholder_token: str = _DEFAULT_PLACEHOLDER_TOKEN,
    chunk_size: int = 384,
    chunk_overlap: int = 64,
    placeholder_re: re.Pattern[str] = _DEFAULT_PLACEHOLDER_RE,
) -> ArticleDoc:
    title = normalize_placeholders(title or "", placeholder_token, placeholder_re).strip()
    body_norm = normalize_placeholders(body_html or "", placeholder_token, placeholder_re)
    sections = html_clean.parse_sections(body_norm)
    body_text = " ".join(
        p for h, t in sections for p in ((h, t) if h else (t,)) if p
    )
    chunks = build_chunks(title, sections, chunk_size, chunk_overlap)
    return ArticleDoc(
        article_id=int(article_id),
        title=title,
        body_text=body_text,
        chunks=chunks,
    )


def build_article_docs(
    articles: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> list[ArticleDoc]:
    """Прогнать весь корпус articles.f в список ArticleDoc."""
    pp = (cfg or {}).get("preprocess", {}) if cfg else {}
    token = pp.get("placeholder_token", _DEFAULT_PLACEHOLDER_TOKEN)
    # размер в СЛОВАХ (не subword-токенах) — см. коммент в configs/default.yaml
    size = pp.get("chunk_size_words", pp.get("chunk_size_tokens", 384))
    overlap = pp.get("chunk_overlap_words", pp.get("chunk_overlap_tokens", 64))
    pat = pp.get("placeholder_pattern")
    placeholder_re = re.compile(pat) if pat else _DEFAULT_PLACEHOLDER_RE
    return [
        build_article_doc(
            row.article_id, row.title, row.body, token, size, overlap, placeholder_re
        )
        for row in articles.itertuples(index=False)
    ]


def preprocess_query(
    query: str,
    placeholder_token: str = _DEFAULT_PLACEHOLDER_TOKEN,
) -> str:
    """Онлайн-нормализация запроса (общая часть): плейсхолдеры + trim.

    Лемматизация для лексической ветки и префиксы для dense — на стороне
    соответствующих ретриверов.
    """
    return normalize_placeholders((query or "").strip(), placeholder_token)
