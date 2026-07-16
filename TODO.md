# TODO: реализация retrieval-решения

Пошаговый план. Идём фазами, на каждой — чекпоинт **MAP@10 на calibration**. Не переходим дальше, пока текущая фаза не даёт измеримый и записанный результат. Полная архитектура и обоснования — в [README.md](README.md).

Легенда: `[ ]` не начато · `[~]` в работе · `[x]` готово.

---

## Фаза 0 — Каркас проекта

- [ ] Настроить зависимости через `uv add`: `selectolax`, `pymorphy3`, `bm25s`, `scikit-learn`, `sentence-transformers`, `numpy`, `pyyaml`, `pytest` (pandas/pyarrow уже есть). Синхронизировать `pyproject.toml` с README §6 перед сдачей.
- [ ] Завести структуру `src/`, `configs/`, `scripts/` (или Makefile), `tests/` по §8 README.
- [ ] `src/data.py`: загрузка `articles.f` / `calibration.f` / `test.f`, парсинг `ground_truth` в `list[int]`.
- [ ] `configs/default.yaml`: пути, имена+ревизии моделей, гиперпараметры, seed.
- [ ] `.gitignore` для кэша моделей и артефактов.

## Фаза 1 — Метрика (делаем ПЕРВОЙ, это измерительный прибор)

- [ ] `src/metrics.py`: `ap_at_k`, `map_at_k`, а также `recall_at_k` (нужен для оценки потолка кандидатов). Строго по формуле README §2.
- [ ] **Bootstrap CI по запросам** для MAP@10 (`map_at_k_bootstrap`): на 500 запросах +0.003 может быть шумом — интервал спасает от тюнинга по шуму (важно при 7 попытках).
- [ ] `tests/test_metrics.py`: ручные кейсы (1 релевантный на позиции 1/3/вне топа; 2+ релевантных; `|R_q|>10`; пустой pred).
- [ ] Прогнать тесты, убедиться что формула совпадает с примером задания.

## Фаза 2 — Препроцессинг

- [ ] `src/html_clean.py`: HTML → текст (selectolax). Сохранять текст спойлеров/таблиц/списков, выкидывать `input`/`img`/скрипты, раскрывать сущности, схлопывать пробелы.
- [ ] Нормализация плейсхолдеров (`<DATE>` и найденные аналоги) в единый токен. **Сначала просканировать корпус и запросы на весь набор плейсхолдеров.**
- [ ] `src/preprocess.py`:
  - лемматизация RU (pymorphy3) для BM25-ветки;
  - **heading-aware chunking**: чанк тащит `title` + ближайший `h2`/`headline` + локальный текст (не слепое окно);
  - хранить структуру `{article_id, title, body_text, chunks[{heading, text}]}`.
- [ ] Глазами проверить очистку на 10–15 статьях (спойлеры/таблицы/дубли title).

## Фаза 3 — Лексический baseline (первый чекпоинт метрики)

- [ ] `src/lexical.py`: **BM25** (bm25s, лемматиз.) по `title + body_text`, буст title.
- [ ] В `src/lexical.py`: **char n-gram TF-IDF** (`char_wb`, ngram 3–5) — отдельный ретривер против опечаток.
- [ ] `src/pipeline.py` (baseline-режим) + `src/evaluate.py`: прогон на calibration, метрики **MAP@10 / Recall@10 / Recall@50**.
- [ ] **Чекпоинт: BM25 и char-TFIDF по отдельности в ablation-таблицу** (с bootstrap CI).
- [ ] Тюнинг `k1`, `b`, веса title на train/dev-сплите (не на всех 500 сразу).

## Фаза 4 — Dense bi-encoder

- [ ] `src/dense.py`: инференс sentence-transformers, эмбеддинги статей (title + чанки) и запросов, cosine (numpy brute-force). Score = max по чанкам + вклад title. Учесть префиксы (`query:`/`passage:` для e5).
- [ ] Сравнить 2–3 модели-кандидата (README §6.1) по MAP@10 dense-only.
- [ ] **Чекпоинт: MAP@10 dense-only в ablation-таблицу.**

## Фаза 5 — Гибрид (RRF)

- [ ] `src/fusion.py`: Reciprocal Rank Fusion рангов BM25 + char-TFIDF + dense.
- [ ] Тюнинг RRF `k` и весов ретриверов на train/dev.
- [ ] Оценить **Recall@50** кандидатов: потолок, который отдаём в reranker (reranker не поднимет то, чего нет в кандидатах).
- [ ] **Чекпоинт: MAP@10 / Recall@10 / Recall@50 фьюжна в ablation-таблицу.**

## Фаза 6 — Cross-encoder reranker

- [ ] `src/rerank.py`: cross-encoder на top-N кандидатов, вход `query × (title + лучший чанк)`, финальный top-10.
- [ ] Сравнить reranker-кандидаты (README §6.1); подобрать N.
- [ ] **Чекпоинт: MAP@10 полного пайплайна.** Сравнить с/без reranker — оставить лучший вариант.

## Фаза 7 — Анализ ошибок через dashboard (обязателен по заданию)

- [ ] **Error dashboard** (CSV/notebook-таблица) по calibration: `query | GT titles | top-10 titles | bm25_score | char_tfidf_score | dense_score | rrf_score | ce_score | лучший chunk/snippet`. Конкретика вместо абстрактного «анализа».
- [ ] Бакеты промахов из dashboard: lexical-only / semantic-only / вне top-N кандидатов (recall-потолок) / опечатки / длинные статьи / дубликаты.
- [ ] По каждому бакету — вывод и правка (эвристика/параметр/модель), перезамер MAP@10 с bootstrap CI.
- [ ] Зафиксировать «какие типы ошибок нашёл и что сделал» для описания решения.

## Фаза 8 — Генерация ответа и валидация формата

- [ ] `src/predict.py`: пайплайн на `test.f` → `answer.csv` (`query_id,answer`, до 10 id через пробел).
- [ ] Валидатор `answer.csv`: все 500 `query_id`, без пропусков/дублей строк, без повторов id в ответе, все id ∈ articles, ровно 2 колонки.
- [ ] Проверить детерминизм: повторный запуск даёт идентичный `answer.csv`.

## Фаза 9 — Воспроизводимость и описание

- [ ] Пиннинг ревизий моделей, seed'ов; проверка инференса без сети (после первичной загрузки).
- [ ] `uv.lock` актуален; одна команда (`scripts/predict` / `make predict`) собирает `answer.csv`.
- [ ] Раздел «Описание решения» в README: обработка HTML · признаки/модели/алгоритмы · проверка на calibration · типы ошибок и правки.
- [ ] Финальная ablation-таблица MAP@10.

## Фаза 10 — Сабмит (7 попыток, тратим осознанно)

- [ ] **Submission ledger** (`submissions.md` / csv): `дата | commit | config hash | MAP@10 (± CI) | Recall@10 | validator status | что отправлено`. Обязателен при 7 попытках — не путать конфиги.
- [ ] Отправлять только после насыщения MAP@10 на calibration (прирост вне bootstrap-шума).
- [ ] Держать 1–2 варианта в резерве (напр. с/без reranker) на случай расхождения calibration↔test.
- [ ] Загрузить `answer.csv`, приложить ссылку на репозиторий, обновить ledger.

---

## Опциональные / stretch-ветки (только если базовый пайплайн насыщен и есть время)

> Не трогать, пока нет честной таблицы BM25 / char-TFIDF / dense / RRF / reranker. Маржинальны на фоне готового reranker.

- [ ] **BGE-M3 hybrid**: использовать не только dense, но и sparse + multi-vector выходы bge-m3 как отдельные ретриверы в RRF. Официальная карточка рекомендует hybrid retrieval + rerank.
- [ ] **Learning-to-rank слой** поверх фьюжна: признаки `bm25_title, bm25_body, char_tfidf, dense, title_overlap, best_chunk_score`. ⚠️ **Риск переобучения** на 500 calibration — только k-fold, **без** `article_id` popularity (не эксплуатировать перекос GT). Оставляем, только если даёт прирост вне CI поверх cross-encoder.

### Порядок приоритетов, если время ограничено
1. Фазы 0–3 (метрика + лексический baseline) — обязательный минимум, уже отправляемо.
2. Фазы 4–5 (dense + RRF) — основной прирост MAP@10.
3. Фаза 6 (reranker) — финальная полировка топа.
4. Фазы 7–10 — анализ, воспроизводимость, сабмит.