# Воспроизводимые команды пайплайна (Фаза 9).
# Инференс — оффлайн (HF_HUB_OFFLINE=1), модели уже в локальном кэше.

.PHONY: predict evaluate validate test sync

# Собрать answer.csv из test.f (детерминированно). Валидация встроена.
predict:
	HF_HUB_OFFLINE=1 uv run python -m src.predict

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
