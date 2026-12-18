# Подготовка данных

**Вейда Никита Альбертович**

Для эксперимента нужен [исходный архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1) из [описания ДЗ-2](https://docs.google.com/document/d/1_gL7obhUxAD09bunubvA9k6y0zs4KZ-N4aznk_OrVWw/edit?tab=t.0). Если Dropbox временно отключил ссылку, подойдёт уже загруженная копия `zen_dataset.tar.gz` с той же контрольной суммой.

Версия с тремя Parquet-файлами из `dzen_dataset.zip` содержит списки взаимодействий без явных нулей и исходного тестового разбиения. Для этого протокола требуется версия с двумя сжатыми CSV.

## Распаковка

Сохраните архив в `hw2/` и выполните команды из этой папки. Для Linux вместо `shasum -a 256` можно использовать `sha256sum`.

```bash
shasum -a 256 zen_dataset.tar.gz
mkdir -p data
tar -xzf zen_dataset.tar.gz --strip-components 1 -C data \
  zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```

Ожидаемая SHA-256 архива

```text
fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3
```

Внутренние файлы оставьте сжатыми. Код читает их напрямую.

| Файл | Строк | Нужные поля |
| --- | ---: | --- |
| `data/user_ratings.gz` | 75 910 | `userId`, `trainRatings`, `testRatings` |
| `data/item_meta.gz` | 104 503 | `itemId`, `title` |

Каждый словарь сопоставляет строковому идентификатору статьи оценку 0 или 1. Временных меток нет. Все пользователи сохраняются. Код в [models/data.py](models/data.py) делит только `trainRatings` внутри каждого пользователя в пропорции 60/20/20 с зерном 42. Каталог выбирается по исторической части. Исходные `testRatings` остаются для итоговой оценки.

## Воспроизведение

Из папки `hw2/` в Linux или macOS с Python 3.12 выполните

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.startup_timeout=600 --ExecutePreprocessor.timeout=1200 experiments.ipynb
```

Можно также выбрать ядро этого окружения в Jupyter или VS Code и выполнить все ячейки [ноутбука](experiments.ipynb) по порядку. Повторный запуск перестраивает граф и обучает модели с нуля. Обучение и оценка проходят локально. Публиковать данные, кэши и веса не требуется.
