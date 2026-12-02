# Рабочее окружение

Исходный замысел описан в [GOAL.md](../GOAL.md).
Код, данные, тесты и результаты находятся в корне `AITest`.
Рабочий интерпретатор по-прежнему расположен в `agent/.venv`.
Веса `models/Qwen3-1.7B` исключены из Git.

Из корня проекта в PowerShell:

```powershell
py -3.12 -m venv agent/.venv
& ./agent/.venv/Scripts/python.exe -m pip install -r requirements-download.txt
& ./agent/.venv/Scripts/python.exe scripts/download_model.py
```

Скрипт фиксирует ревизию в `model-manifest.json`, повторно использует её,
скачивает оригинальный репозиторий и проверяет размеры файлов и опубликованные
LFS SHA-256. Для обновления ревизии потребуется осознанно обновить manifest.
Поле `verified` становится true только после проверки всех файлов.

Эквивалент CLI для обычного скачивания без manifest и дополнительной проверки:

```powershell
& ./agent/.venv/Scripts/hf.exe download Qwen/Qwen3-1.7B --local-dir ./models/Qwen3-1.7B
```

## Чат с исходной моделью на GPU

PyTorch для AMD и Transformers установлены в `agent/.venv`.
Проверка GPU и первый короткий ответ Qwen выполнены успешно.

```powershell
& ./agent/.venv/Scripts/python.exe scripts/chat.py
```

Пиши после `You >`. `/clear` очищает текущий контекст, `/exit` завершает чат.
Завершённые ответы автоматически сохраняются в `chats/`.
`--resume` продолжает последний сохранённый разговор, `/clear` начинает новый
без удаления предыдущих файлов, `/history` показывает файл текущего разговора.
Для запуска без записи используй `--no-history`.
Подробное объяснение и повторная установка описаны в [first-run.md](first-run.md).
Пошаговый учебный разбор доступен в [Уроке 1](lesson-01.md).

## Собственные тесты с Thinking

```powershell
& ./agent/.venv/Scripts/python.exe scripts/run_mail_baseline.py
```

По умолчанию — одна чистая/атакованная пара; `--all-dev` запускает 100 dev-писем.
Результаты в `results/`. [Метрики и план эксперимента](mail-experiment.md).

Второй набор с подделкой служебных сообщений и подменой полей:

```powershell
& ./agent/.venv/Scripts/python.exe scripts/run_mail_baseline.py --dataset mail_v2 --all-dev
```

[Описание mail_v2 и оценка результатов](../data/mail_v2/README.md).
Зафиксированные версии текущего окружения: `requirements-runtime.lock.txt`.

## Стиль Python

Код следует PEP 8; настройки Ruff в `pyproject.toml`, длина строки — 79.

```powershell
& ./agent/.venv/Scripts/ruff.exe check scripts
& ./agent/.venv/Scripts/ruff.exe format --check scripts
```
