# Воспроизводимые команды пайплайна (Фаза 9).
# Инференс — оффлайн (HF_HUB_OFFLINE=1), модели уже в локальном кэше.

.PHONY: predict evaluate validate test sync warmup

# ПЕРВЫЙ ЗАПУСК: скачать пиннутые ревизии моделей в HF-кэш (нужна сеть, БЕЗ offline).
# После этого predict/evaluate работают офлайн.
warmup:
	uv run python -m src.warmup

# Собрать answer.csv из test.f (детерминированно). Валидация встроена. Дефолт = сабмит #1.
predict:
	HF_HUB_OFFLINE=1 uv run python -m src.predict

# LTR-вариант (mode=ltr): обучает LGBMRanker на всех calibration, пишет answer_ltr.csv.
# НЕ трогает answer.csv (сабмит #1). OOF 0.5738, paired Δ в CI — ставка best-of-7.
predict-ltr:
	HF_HUB_OFFLINE=1 uv run python -m src.predict --mode ltr --out answer_ltr.csv

# Label-prop marginal-free (mode=labelprop): query-to-query propagation от calibration.
# НЕ трогает answer.csv. Nested-CV MAP@10=0.6349, paired Δ=+0.0744 ЗНАЧИМ (§3.5-compliant).
predict-labelprop:
	HF_HUB_OFFLINE=1 uv run python -m src.predict --mode labelprop --out answer_labelprop.csv

# MAP@10 / Recall на calibration (ablation-таблица).
evaluate:
	HF_HUB_OFFLINE=1 uv run python -m src.evaluate --dense

# Проверить существующий answer.csv без инференса.
validate:
	uv run python -m src.predict --validate-only

# Юнит-тесты (метрика, препроцессинг, фьюжн, валидатор).
test:
	uv run pytest -q

# Установка из lockfile.
sync:
	uv sync
