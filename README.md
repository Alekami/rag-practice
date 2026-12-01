# Практика RAG

Эксперимент сравнивает два zero-shot базовых прогона и RAG на 50 русскоязычных вопросах к 10 статьям учебной корпоративной базы знаний.

| Режим | Модель | Контекст |
| --- | --- | --- |
| `groq-zero-shot` | `openai/gpt-oss-20b` через Groq | Вопрос |
| `qwen-zero-shot` | `Qwen/Qwen2.5-1.5B-Instruct` через vLLM | Вопрос |
| `groq-rag` | `openai/gpt-oss-20b` через Groq | Вопрос и до трёх найденных статей |

Оба прогона Groq используют один системный промпт, температуру 0 и лимит генерации 1024 токена. Это позволяет измерить эффект добавления контекста при фиксированной модели. У Qwen температура 0 и лимит 256 токенов.

## Данные и пайплайн

- `data/articles.json` содержит идентификаторы, заголовки и тексты статей. По одной короткой статье на документ LangChain, с заголовком в индексируемом тексте.
- `data/questions.json` содержит вопросы. Режимы zero-shot получают только вопрос. Режим RAG также получает статьи, найденные для этого вопроса.
- `data/ground_truth.json` содержит ответы разметчиков. Скрипт оценки связывает их с вопросами по `id`.

Индекс строится на CPU с `intfloat/multilingual-e5-small`. Для статей используется префикс `passage:`, для вопросов — `query:`. Нормализованные векторы хранятся в `InMemoryVectorStore` LangChain. Ретривер ранжирует статьи по косинусному сходству. В результатах генерации сохраняется порядок идентификаторов переданных статей.

## Как запустить

Все команды выполняются из корня репозитория. Примеры ниже сохраняют новый прогон в `runs/`. Для повторного расчёта метрик на опубликованных ответах и сохранённых оценках установите `requirements.txt` и выполните `python -m rag_practice.evaluate --results-dir results`. Для этого ключ Groq не нужен.

```bash
git clone https://github.com/Alekami/rag-practice.git
cd rag-practice
```

### Запуск Qwen в Google Colab

1. Создайте блокнот в [Colab](https://colab.research.google.com/). Откройте **Среда выполнения → Сменить среду выполнения** и выберите **T4 GPU** или другой доступный NVIDIA GPU.
2. Выполните в первой ячейке. `nvidia-smi` должен показать доступный GPU.

```python
!nvidia-smi
!git clone https://github.com/Alekami/rag-practice.git /content/rag-practice
%cd /content/rag-practice
%pip install -r requirements-colab.txt
```

Если Colab после установки показывает **Restart session**, нажмите эту кнопку. После подключения вернитесь в папку проекта отдельной ячейкой `%cd /content/rag-practice` и переходите к запуску vLLM. Установка и клонирование повторяются только при создании новой виртуальной машины.

3. Запустите сервер vLLM следующей ячейкой. Он загружает закреплённую ревизию Qwen и слушает только локальный адрес. Если процесс остановится, последние строки `vllm.log` появятся в ошибке.

```python
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

log_path = Path("vllm.log")
with log_path.open("w") as log:
    server = subprocess.Popen(
        [sys.executable, "-m", "rag_practice.serve_qwen"],
        stdout=log,
        stderr=subprocess.STDOUT,
    )

for attempt in range(120):
    if server.poll() is not None:
        raise RuntimeError(log_path.read_text()[-4000:])
    try:
        with urlopen("http://127.0.0.1:8000/v1/models", timeout=5) as response:
            print(response.read().decode())
        break
    except (URLError, TimeoutError):
        time.sleep(5)
else:
    raise RuntimeError(f"Сервер ещё недоступен. Проверьте {log_path}.")
```

4. Сгенерируйте ответы Qwen на все 50 вопросов и посчитайте BLEU и ROUGE-L. Для этого этапа достаточно GPU, ключ Groq понадобится для следующих прогонов.

```python
def run_step(module, *args):
    with subprocess.Popen(
        [sys.executable, "-u", "-m", module, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        return process.wait()


status = run_step("rag_practice.generate", "--mode", "qwen-zero-shot", "--output-dir", "runs")
if status:
    print("Последние строки vllm.log")
    print("\n".join(log_path.read_text(errors="replace").splitlines()[-25:]))
    raise RuntimeError(f"Генерация остановилась, код выхода {status}.")
server.terminate()

status = run_step("rag_practice.evaluate", "--modes", "qwen-zero-shot", "--without-judge", "--results-dir", "runs")
if status:
    raise RuntimeError(f"Оценка остановилась, код выхода {status}.")
```

Перейдите к скачиванию результатов, если у вас пока нет ключа Groq.

### Запуск Groq и общая оценка в Colab

1. Создайте ключ в [Groq Console](https://console.groq.com/keys). В левой панели Colab откройте **Секреты** (значок ключа), добавьте `GROQ_API_KEY` и включите **Доступ к блокноту**. Значение хранится в панели секретов.
2. Запустите два прогона Groq и общую оценку. Если вы сменили среду после прогона Qwen, восстановите ранее сохранённый файл `runs/qwen-zero-shot.json` в каталоге проекта. Если секрет в Colab назван `Groq`, укажите `secret_name = "Groq"`. Ключ для скриптов передаётся через `os.environ["GROQ_API_KEY"]`.

```python
import os
import subprocess
import sys
from google.colab import userdata

secret_name = "GROQ_API_KEY"  # Укажите имя секрета в Colab, например "Groq".
os.environ["GROQ_API_KEY"] = userdata.get(secret_name)

commands = [
    ["rag_practice.generate", "--mode", "groq-zero-shot", "--interval", "3", "--output-dir", "runs"],
    ["rag_practice.generate", "--mode", "groq-rag", "--interval", "12", "--output-dir", "runs"],
    ["rag_practice.evaluate", "--interval", "3", "--results-dir", "runs"],
]
for command in commands:
    with subprocess.Popen(
        [sys.executable, "-u", "-m", *command],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        status = process.wait()
    if status:
        raise RuntimeError(f"{' '.join(command)} завершился с кодом {status}. Причина указана выше.")
```

### Скачивание результатов из Colab

Выполните эту ячейку после прогона Qwen или полного эксперимента. Чтобы продолжить после сброса среды, восстановите из архива папку `runs/` в каталоге проекта.

```python
from shutil import make_archive
from google.colab import files

archive = make_archive("/content/rag-results", "zip", base_dir="runs")
files.download(archive)
```

### Запуск из терминала

Python 3.12. Для двух прогонов Groq и оценки нужна переменная среды `GROQ_API_KEY`. Для RAG дополнительно скачиваются публичные веса E5. Команды для Linux и Bash приведены ниже.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rag.txt
read -rsp 'Groq API key: ' GROQ_API_KEY
export GROQ_API_KEY
printf '\n'
python -m rag_practice.generate --mode groq-zero-shot --interval 3 --output-dir runs
python -m rag_practice.generate --mode groq-rag --interval 12 --output-dir runs
```

На Linux с NVIDIA GPU и драйвером для CUDA 12.8 установите `requirements-colab.txt` и запустите `python -m rag_practice.serve_qwen` в отдельном терминале. В той же папке с активным виртуальным окружением запустите Qwen и оценку.

```bash
python -m rag_practice.generate --mode qwen-zero-shot --output-dir runs
python -m rag_practice.evaluate --interval 3 --results-dir runs
```

Если Qwen запускался в Colab, перенесите `runs/qwen-zero-shot.json` в локальный `runs/`. Для оценки двух прогонов Groq до запуска Qwen выполните `python -m rag_practice.evaluate --modes groq-zero-shot groq-rag --interval 3 --results-dir runs`.

Для быстрой проверки передайте `--limit 3` скриптам генерации и оценки. После прерывания повторите ту же команду с тем же каталогом. Сохранённые ответы и оценки используются повторно. При смене модели или `--top-k` используйте новый каталог с `--output-dir` при генерации и `--results-dir` при оценке. При HTTP 429 увеличьте `--interval` или дождитесь сброса квоты. Если vLLM не запустился, проверьте `nvidia-smi` и `vllm.log`. Для T4 скрипт использует FP16 и движок V0.

## Метрики и результаты

- **BLEU** — корпусный BLEU-4 через SacreBLEU, шкала 0–100. Используется единая Unicode-токенизация с приведением к нижнему регистру.
- **ROUGE-L F1** — средний F1 на основе наибольшей общей подпоследовательности токенов, шкала 0–100. Порядок токенов учитывается, кириллица сохраняется.
- **LLM-as-judge** — отдельная модель `openai/gpt-oss-120b` видит вопрос, эталон и ответ. Оценка 2 означает фактически верный полный ответ, 1 — частично верный, 0 — неверный или без ответа. Отчёт показывает среднюю оценку и долю ответов с оценкой 2. Стоит вручную разобрать случаи расхождения судьи и эталона, особенно когда меняется один числовой факт.

Исходный прогон Colab опубликован в `results/`:

- [Итоговый отчёт](results/report.json) с агрегатами и ROUGE-L по каждому вопросу.
- Ответы моделей для [Groq zero-shot](results/groq-zero-shot.json), [Qwen zero-shot](results/qwen-zero-shot.json) и [Groq RAG](results/groq-rag.json). Ответы RAG содержат идентификаторы найденных статей.
- [Оценки и пояснения судьи по каждому ответу](results/judgments).
- [Текстовые метрики отдельного прогона Qwen](results/text_metrics.json), рассчитанные с флагом `--without-judge`.

Если генерация достигает лимита токенов, скрипт сохраняет выданный текст с отметкой `finish_reason: length` и продолжает прогон. Метрики учитывают этот текст, а отчёт перечисляет идентификаторы таких ответов в `truncated_answer_ids`.

| Режим | Вопросов | BLEU | ROUGE-L F1 | Средняя оценка, 0–2 | Получили 2 балла | Достигли лимита |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `groq-zero-shot` | 50 | 2,18 | 19,75 | 0,14 | 3/50 (6%) | 0 |
| `qwen-zero-shot` | 50 | 2,12 | 20,06 | 0,10 | 2/50 (4%) | 3 |
| `groq-rag` | 50 | 22,49 | 61,23 | 2,00 | 50/50 (100%) | 0 |

### Сравнение ответов

При добавлении контекста к той же модели Groq BLEU вырос на 20,31 пункта, ROUGE-L F1 — на 41,48 пункта, а доля ответов с максимальной оценкой — на 94 процентных пункта. Судья повысил оценки у 47 вопросов. Три ответа уже имели максимальный балл в zero-shot.

- На вопрос `q10` о числе пользователей, которые ввели учётные данные на поддельной странице, обе модели без контекста ответили, что им не хватает информации. С найденной статьёй Groq указала число из эталона — 6.
- На вопрос `q41` RAG правильно назвал прогноз роста расходов до 18%, но опустил условие «без дополнительных мер управления бюджетом». Судья всё равно поставил 2 балла. Результат 50/50 отражает оценки этой модели на данном наборе, а для проверки таких условий полезна ручная сверка с источником.

### Проверка поиска

Источники для 50 вопросов были отмечены по фактам в статьях. По спискам, сохранённым в прогоне RAG, ретривер нашёл статью-источник на первом месте для 49 из 50 вопросов (Hit@1 = 98%) и в первых трёх для 50 из 50 (Hit@3 = 100%, MRR@3 = 0,99).

Для `q24` о конверсии из демо в оплату первой оказалась статья об онбординге сотрудников. Квартальный отчёт занял второе место и попал в контекст, поэтому Groq указала нужное значение — 31%.

## Как улучшить пайплайн

1. Для вопросов с недостатком контекста проверить гибридный поиск по векторам и ключевым словам. Точное совпадение полезно для названий систем, идентификаторов инцидентов и аббревиатур.
2. Разметить релевантные статьи для новых вопросов и измерять Hit@k отдельно от качества генерации. На отдельной выборке сравнивать размер чанка, top-k и reranker.
3. Вручную разбирать часть оценок судьи. Добавить проверку чисел, дат и единиц измерения, чтобы отличать лексическое совпадение от фактической правильности.
4. Дополнить набор вопросами без ответа и вопросами, требующими нескольких статей. Для поиска по одной статье измерить влияние добавления лишнего контекста.

[Документация LangChain RAG](https://docs.langchain.com/oss/python/langchain/rag) · [Модели Groq](https://console.groq.com/docs/models) · [Structured Outputs](https://console.groq.com/docs/structured-outputs) · [Установка vLLM](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html) · [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
