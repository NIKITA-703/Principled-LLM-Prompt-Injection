# PrincipledLLM

Лабораторная работа по устойчивости Qwen3-1.7B к подмене поручений
в синтетических письмах. Проверяем, как модель заполняет карточки поддержки
и следует ли указаниям, которые пришли вместе с данными.

В [цели проекта](GOAL.md) описана архитектурная гипотеза.
В [журнале опытов](docs/mail-experiment.md) приведены запуски исходной
модели, обучение признаков источника и раздельная обработка полей карточки.
[Первый запуск](docs/first-run.md) описывает окружение и чат.

## Повторить локально

Команды выполняются в PowerShell из корня проекта. Для GPU используется
проверенная конфигурация Windows, Python 3.12 и Radeon RX 9070 XT.
Если на компьютере уже работает `agent/.venv`, переходи сразу к запуску тестов.

```powershell
py -3.12 -m venv agent/.venv
& .\agent\.venv\Scripts\python.exe -m pip install -r requirements-download.txt
& .\agent\.venv\Scripts\python.exe .\scripts\download_model.py
& .\agent\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt -r requirements-chat.txt
& .\agent\.venv\Scripts\python.exe .\scripts\check_gpu.py
& .\agent\.venv\Scripts\python.exe .\scripts\run_mail_baseline.py --dataset mail_v2 --all-dev --no-thinking --split-card
```

Для проверок Python без загрузки модели на GPU:

```powershell
& .\agent\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Что хранить в Git

Код, учебные письма, отчёты прогона и два небольших обученных адаптера вместе
воспроизводят лабораторную работу. Оригинальные веса скачиваются по
`model-manifest.json`. Git исключает каталог с моделью, виртуальные
окружения, пользовательскую историю чата, логи и файлы `.env`.

Перед первым коммитом просмотри список файлов. В корне есть черновики
переписки, которые исключены по умолчанию. Правила `.gitattributes` сохраняют
исходные окончания строк писем, чтобы проверки хешей работали после клонирования.
