# Data card: kirana Hinglish text-to-SQL

## What is here

| File | What it holds |
|---|---|
| `kirana.sqlite` | A synthetic shop database (421,888 bytes). Built by `python -m hinglish_sql.kirana`, which is deterministic. |
| `kirana_templates.jsonl` | 96 question templates: 3 Hinglish phrasings and one SQL pattern each. |
| `value_links.json` | Hinglish and old names mapped to database values, Hindi number words, and the reference date. |
| `kirana/train.jsonl`, `dev.jsonl`, `test.jsonl` | Question and SQL pairs made from the templates. |
| `kirana/dropped.jsonl` | Pairs the generator threw away, with the reason. |
| `kirana/freeform_claude.jsonl` | 40 free-form questions with gold SQL, written by Claude, not by people. |
| `handwritten/` | Instructions and a form for collecting questions from people. Empty for now. |

## The database

Six tables: `customers` (120 rows), `suppliers` (8), `products` (30),
`bills` (3,097), `bill_items` (9,292) and `udhaar` (736, credit given and
repaid). Names, phone numbers and amounts are random and made up by
`hinglish_sql/kirana.py` with a fixed seed; none are real people. Bills run
up to 30 November 2026, which is the fixed "today" for every question, so
words like "kal" (yesterday) and "pichle mahine" (last month) always resolve
to the same dates.

## How the pairs were made

1. Claude wrote the 96 templates. Each has a group: `lookup` (30), `sales`
   (32), `items` (20) and `udhaar` (14).
2. `python -m hinglish_sql.generate` fills each template's slots 11 times.
   A slot gets a Hinglish surface form in the question ("Dilli", "Bombay",
   "do kilo", "pichle hafte") and the database value in the SQL.
3. Every gold query is run on the database. A pair is dropped if the query
   fails, returns no rows, returns only NULL, or ends in `LIMIT n` where
   rows tied at the cut would make more than one answer correct. 27 pairs
   were dropped (25 null results, 2 ties at the limit), all logged in
   `kirana/dropped.jsonl`.
4. Pairs are split by template, with a fixed seed: no test or dev template
   is seen in training.

| Split | Pairs | Templates | lookup | sales | items | udhaar |
|---|---:|---:|---:|---:|---:|---:|
| train | 748 | 68 | 231 | 253 | 154 | 110 |
| dev | 99 | 9 | 33 | 33 | 22 | 11 |
| test | 209 | 19 | 66 | 66 | 44 | 33 |

`python eval/run_eval.py --predictor gold ...` scores 1.0 on every file,
and `python scripts/check_pairs.py data/kirana/freeform_claude.jsonl
data/kirana/test.jsonl` reports 0 problems on 249 pairs.

## Known weaknesses

- All Hinglish here was written by Claude. It follows the patterns Claude
  knows, with some spelling and casing variation added by the generator
  ("kon" for "kaun", "konsa" for "kaunsa"). It is not a sample of how people actually type, which is
  why `handwritten/` exists.
- One schema, one domain. A model that does well here has learned this
  shop, not SQL in general.
- Templates make questions that are cleaner than real ones: no typos inside
  product names, no questions the schema can't answer.
- The free-form set was written by the same author as the templates, so it
  is closer to the training data than a set written by other people would
  be.

## License

The data in this folder is released under CC BY-SA 4.0, so that it can be
mixed with Spider-derived data, which carries the same license. The code
in this repository is MIT. HinglishDB data is not included and is not
redistributed by any script here; `scripts/convert_hinglishdb.py` only
reads a copy you download yourself.
