# Chatbot Arena preferences

[Kaggle](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data)

Can wording improve a prediction based on the structure of two responses?

Помогает ли лексика предсказать выбор человека, если модель уже учитывает структуру двух ответов?

All scores are local. No Kaggle submission was made.

Все оценки локальные. Прогнозы на Kaggle не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Отложенная выборка · Log loss ↓ 1.032803

The 57,477 votes cover 51,209 normalized prompts. Prompt groups are disjoint across training, validation and holdout (36,881 / 9,182 / 11,414 votes). The public test has three examples for format checks. Model names are excluded. Each of 31 counts is tested separately using signed difference, absolute gap and sum after log transformation.

The selected blend assigns 70% to gradient boosting and 30% to logistic regression on TF-IDF. The vocabulary uses the first 1,200 characters per answer and is fitted only on the training portion at each stage. The classifier sees response text without prompt semantics. Ties remain difficult, with 951 of 2,839 recognized on validation. English phrase counts may generalize poorly to other languages.

В 57 477 голосах встречается 51 209 разных запросов после нормализации. Запросы не пересекаются между обучением, валидацией и отложенной частью (36 881 / 9 182 / 11 414 голосов). Три открытых тестовых примера служат для проверки формата. Имена моделей исключены. Для каждого из 31 показателя отдельно проверены разность, модуль разности и сумма после логарифмирования.

Победила смесь бустинга (70%) и логистической регрессии на TF-IDF (30%). Словарь строится только на обучающей части по первым 1 200 символам каждого ответа. Классификатор не учитывает смысл запроса. Из 2 839 ничьих на валидации распознана 951. Английские маркеры могут хуже работать на других языках.

## Validation / Валидация

| Trial / Опыт | Log loss ↓ |
| --- | ---: |
| uniform | 1.098612 |
| prior | 1.097354 |
| only_length | 1.066152 |
| only_words | 1.066350 |
| only_unique | 1.061524 |
| only_lines | 1.065168 |
| only_paragraphs | 1.068038 |
| only_questions | 1.094161 |
| only_exclamations | 1.094725 |
| only_sentences | 1.070778 |
| only_commas | 1.072501 |
| only_colons | 1.080341 |
| only_links | 1.097391 |
| only_code | 1.095851 |
| only_inline | 1.095768 |
| only_bold | 1.092393 |
| only_headers | 1.096774 |
| only_bullets | 1.094975 |
| only_tables | 1.097728 |
| only_braces | 1.097426 |
| only_digits | 1.080820 |
| only_capitals | 1.062743 |
| only_unicode | 1.095655 |
| only_sorry | 1.094208 |
| only_cannot | 1.097265 |
| only_assistant | 1.095452 |
| only_example | 1.096077 |
| only_because | 1.096661 |
| only_steps | 1.097140 |
| only_however | 1.097163 |
| only_numbering | 1.090405 |
| only_longest | 1.092174 |
| only_empty | 1.098736 |
| structure | 1.040638 |
| format | 1.043158 |
| shrink | 1.041694 |
| weak | 1.041026 |
| boost | 1.034555 |
| word1 | 1.164316 |
| word02 | 1.065438 |
| word3 | 1.364586 |
| mix10 | 1.031505 |
| mix20 | 1.029903 |
| mix30 | 1.029656 |
| mix40 | 1.030712 |
| mix50 | 1.033049 |

## Reproduce / Повторить

Put the three CSV files directly in `data/`. Use Python 3.12 in the repository root. Predictions stay in `output/submission.csv`. Small rounding differences are possible across platforms.

Поместите три CSV непосредственно в `data/`. Запускайте команды из корня проекта на Python 3.12. Прогнозы сохраняются в `output/submission.csv`. На разных платформах возможны небольшие расхождения округления.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_submission.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
