# Ранжирование объявлений в поиске

Решение задачи: предсказать, какие объявления покупатель откроет или с которыми свяжется, и поднять их выше в выдаче.

**Результат:** NDCG@10 = **0.28930539** на закрытом тесте (10 466 выдач с действием).
Пример из условия: 0.28773131.

## Подход

- LightGBM LambdaRank, ансамбль из трёх сидов: 2026 / 2027 / 2028, 104 / 89 / 129 раундов.
- Текстовые признаки `query`/`title`: word- и char- n-граммные косинусы, длины, пересечения, флаги `[скрыто]`.
- Ранги текстовых скоров внутри выдачи: `char_cos_grank`, `word_cos_grank`.
- Категориальные признаки регуляризованы: `cat_smooth=50`, `cat_l2=20`, `max_cat_threshold=32`.
- `location_id` удалён: на временной валидации он переобучал модель.
- `label_gain=[0,1,7]`: контакты (`target=3`) получают больший вес при обучении.
- Обучение на всех днях 0–4, прогноз — среднее рангов трёх моделей внутри `search_id`.

Случайный сплит по `search_id` не используется: train и test разделены по дням (0–4 против 8–12), поэтому валидация только временная — по дням 3 и 4.

## Файлы

- `solution.py` — обучение и прогноз.
- `pack_submission.py` — официальный упаковщик ответа.
- `README.md` — это описание.

## Требования

Python 3.10+:

```bash
pip install pandas numpy lightgbm scikit-learn
```

## Данные

Положите рядом с `solution.py`:

- `train_csv.gz`
- `test_csv.gz`
- `sample_submission.csv`

## Запуск

```bash
python solution.py --train train_csv.gz --test test_csv.gz \
    --sample sample_submission.csv --output submission.csv --pack
```

Первый запуск считает текстовые признаки и сохраняет их в `text_cache/` (около 10 минут на train + test). Повторные запуски используют кэш. Пересчитать: `--force-text`.

Если файлы называются иначе, передайте пути через `--train`, `--test`, `--sample`.

## Результат

- `submission.csv` — полный прогноз (979 632 пары).
- `submission-top10.txt` — упакованный ответ для Stepik.

`--pack` вызывает `pack_submission.py`. Отдельно:

```bash
python pack_submission.py submission.csv --candidates test_csv.gz \
    --output submission-top10.txt
```

`pack_submission.py` не перезаписывает файл; `solution.py --pack` удаляет старый `submission-top10.txt` перед упаковкой.

## Метрики

| Проверка | NDCG@10 |
|---|---|
| Закрытый тест | **0.28930539** |
| День 4 (обучение 0–3) | 0.29605 |
| День 3 (обучение 0–2) | 0.28772 |

## Проверка результата

- `submission.csv`: 979 632 строки, пары и порядок как в `sample_submission.csv`, без NaN/Inf.
- `submission-top10.txt`: заголовок `BOOTCAMP-TOP10-1`, отпечаток `test_id` совпадает с `test_csv.gz`, 287 393 индекса.
