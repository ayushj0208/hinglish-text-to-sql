# Hinglish text-to-SQL

Ask a shop database a question the way you would type it on WhatsApp,
"pichle mahine Dilli wale customers ne kitna kharcha kiya?", and get SQL
back. The goal is a small model (Qwen2.5-Coder-1.5B) that runs entirely in
the browser, measured by running its SQL, not by comparing strings.

**Status, 15 December 2026.** Everything in this repository runs and is
tested: the database, the dataset, the evaluation harness, the training and
export scripts, the Kaggle notebook and the browser demo. The real model has
not been trained yet. That needs a GPU, and this repository was built on a
CPU-only machine with no access to Hugging Face, so there are no fine-tuned
model scores below. Every number in this README comes from a run with the
command shown next to it. Anything not run is marked **not yet run**.

## What is in it

| Part | Where | State |
|---|---|---|
| Shop database: 6 tables, 13,283 rows, synthetic | `hinglish_sql/kirana.py`, `data/kirana.sqlite` | done |
| 1,056 Hinglish question and SQL pairs from 96 templates, split by template | `hinglish_sql/generate.py`, `data/kirana/` | done |
| 40 free-form questions (written by Claude) | `data/kirana/freeform_claude.jsonl` | done |
| Value linking: "Dilli" to `'Delhi'`, "kal" to a date, "do kilo" to 2 | `hinglish_sql/linker.py`, `data/value_links.json` | done |
| Execution-accuracy evaluation with baselines | `eval/run_eval.py` | done |
| LoRA / QLoRA training, merge, ONNX export | `train/` | checked on CPU with a tiny model |
| Kaggle notebook for the real runs (3 seeds) | `train/kaggle_train.ipynb` | runs end to end in its CPU test mode; GPU run **not yet run** |
| Browser demo: React, transformers.js, sql.js | `web/` | builds and its logic is tested in Node; **not yet opened in a browser** |
| Spider to Hinglish translation script | `scripts/translate_spider.py` | checks tested; translation **not yet run** |
| HinglishDB converter | `scripts/convert_hinglishdb.py` | run on HinglishDB test and dev (see below) |
| Hand-written test set | `data/handwritten/` | form ready; **not yet collected** |

## What already existed

Three related projects, as of December 2026:

- **KRSNA444/text2sql-hinglish.** QLoRA on Qwen2.5-Coder-3B, trained on
  Spider plus about 600 Hinglish examples, served with Ollama. Its README
  reports Hinglish execution accuracy rising from 46.5% to 66.0% on 200
  translated Spider dev questions, and lists its own limits: one seed, an
  LLM-translated test set, a 6.2 GB unquantized model.
- **HinglishDB.** About 6,100 Hinglish question and SQL pairs on BIRD
  databases, with a QLoRA adapter for Qwen2.5-Coder-3B. It reports BLEU,
  SQAM and TSED, not execution accuracy. The README badge says MIT, but the
  repository's LICENSE file returns 404, so its license is unclear.
- **IndicDBBench** (arXiv 2604.13686). A benchmark across seven languages
  including Hinglish, on PostgreSQL databases, testing prompted models only.
  I could not open the paper or its data from the build machine, so I don't
  quote its numbers here.

What this project adds:

1. **A model small enough for the browser.** Both trained models above are
   3B and need a GPU or Ollama. The demo here runs a quantized 1.5B model
   with WebGPU or WASM, with no server.
2. **Execution accuracy everywhere,** with a template-level split so the
   test set measures new question shapes, not memorised ones.
3. **Value linking on purpose.** Hinglish questions name things the way
   people say them ("Bombay", "parso", "teen packet"); the linker maps them
   to database values and can pass them to the model as hints.
4. **Checked translations.** Each machine translation is checked for kept
   numbers and values, Hindi content and length before it is used (see the
   HinglishDB audit below for what this catches).

## Results so far

All runs below are on CPU, reproducible from a fresh clone.

### Baselines on the kirana data

| Predictor | dev EX | test EX | free-form EX | Command |
|---|---:|---:|---:|---|
| Gold SQL (harness check) | 1.000 | 1.000 | 1.000 | `python eval/run_eval.py --predictor gold --data data/kirana/train.jsonl data/kirana/dev.jsonl data/kirana/test.jsonl data/kirana/freeform_claude.jsonl --name gold` |
| Nearest training question + value swap | 0.000 | 0.024 | 0.000 | `python eval/run_eval.py --predictor retrieval --data data/kirana/dev.jsonl data/kirana/test.jsonl data/kirana/freeform_claude.jsonl --name retrieval` |
| Same, leave-one-out on train | 0.902 (train) | | | `python eval/run_eval.py --predictor retrieval --data data/kirana/train.jsonl --name retrieval-train-leave-one-out` |
| Qwen2.5-Coder-1.5B, base and fine-tuned | **not yet run** | **not yet run** | **not yet run** | `train/kaggle_train.ipynb` |

EX is execution accuracy: the predicted and gold queries are run on the
same database and their results compared, ignoring row order unless the
gold query has a top-level `ORDER BY`. Sets: dev 99, test 209, free-form 40,
train 748 questions. Summaries and per-question records are in
`eval/results/`.

The retrieval baseline is there to show why the split matters. When the
test question comes from a template it has seen, swapping values into the
nearest training query gets 90.2% right. On templates it has not seen it
gets 2.4%, which is 5 of 209, and those 5 are lucky: for "do sau rupaye se
mehenge products kaun se hain?" it returns the single most expensive
product, which happens to be the only one over 200. A split by pair instead
of by template would have hidden this.

### Value linking coverage

How often the linker's hints contain every value the gold query needs:

| Set | Values needed | Found in hints | Questions fully covered |
|---|---:|---:|---:|
| train | 712 | 541 (76.0%) | 80.1% |
| dev | 112 | 101 (90.2%) | 88.9% |
| test | 307 | 272 (88.6%) | 83.3% |
| free-form | 57 | 52 (91.2%) | 87.5% |

`python eval/hint_coverage.py data/kirana/train.jsonl data/kirana/dev.jsonl
data/kirana/test.jsonl data/kirana/freeform_claude.jsonl`. On dev, test
and free-form, 49 of the 51 misses are the udhaar entry types `'given'` and
`'repaid'` and the payment mode `'udhaar'`, which the query needs but the
question only implies: "kitna udhaar baaki hai" means credit given minus
credit repaid. The model has to learn those from the schema. Whether hints raise a real model's accuracy is
**not yet run**; the notebook evaluates each seed with and without them.

### Pipeline checks with a tiny model

`bash scripts/cpu_smoke.sh` builds a random 202,304-parameter Qwen2-shaped
model and runs every step a real model goes through. These numbers say the
code works, nothing about Hinglish. Two runs from scratch gave the same
losses and scores.

- **Training runs.** 60 LoRA steps on all 748 training pairs: logged
  training loss 7.508 at step 10 and 7.022 at step 60, dev loss 7.124 at
  step 30 and 7.027 at step 60.
- **Training learns the right thing.** On 6 training questions with
  different SQL, 600 steps make the model reproduce the gold query by greedy
  decoding for 6 of 6 (EX 1.0). The loss stays high (6.33) because
  only LoRA weights train and the tiny model's frozen output layer keeps the
  distribution flat; the right token still ranks first.
- **Merging keeps the model.** The merged model also gets 6 of 6.
- **The browser runs the same model.** The merged model is exported to
  ONNX (fp32, 8-bit and 4-bit) and run through `web/src/lib/generate.js`,
  the demo's own generation code, in Node. All three give SQL identical
  to Python's for 6 of 6 questions.

### Python and browser agree

The demo reimplements the prompt, the linker and result comparison in
JavaScript. `python scripts/make_web_fixtures.py` writes Python's outputs to
`web/test/fixtures.json`, and `cd web && npm test` checks that JavaScript
gives the same schema text, the same hints for 1,112 questions, and the same
rows for 191 gold queries run through sql.js. Breaking the weekday
arithmetic or the cell formatting on purpose makes these tests fail.

### HinglishDB audit

`python scripts/convert_hinglishdb.py --input test.json --split test --out
data/hinglishdb/test.jsonl` converts HinglishDB to this repository's format
and applies the same checks used for translations here. On the files
downloaded on 15 December 2026:

| Split | Rows | Flagged | Value changed | Number changed | Length | Still English |
|---|---:|---:|---:|---:|---:|---:|
| test | 381 | 38 (10.0%) | 34 | 2 | 1 | 1 |
| dev | 528 | 54 (10.2%) | 51 | 1 | 1 | 1 |

The check only flags rows; it can't say which are wrong. Among the flagged
rows I read were real errors, such as a movie title translated word by word
so it no longer matches the database value, and "Kitaabon ki sankhya"
(number of books) for a question about movies. Others only write a value in
another form, which a model would still need to match. Running
models on HinglishDB with execution accuracy needs its BIRD databases,
which were not available here: **not yet run**.

## Run it

Python 3.10 or newer. The core package has no dependencies.

```bash
python -m hinglish_sql.kirana          # rebuild data/kirana.sqlite
python -m hinglish_sql.generate        # rebuild data/kirana/*.jsonl
python -m pytest                       # 37 pass, 1 skipped without transformers
python eval/run_eval.py --predictor retrieval --data data/kirana/test.jsonl
```

Score any model served by Ollama or another OpenAI-compatible server:

```bash
python eval/run_eval.py --predictor openai --model qwen2.5-coder:1.5b \
  --data data/kirana/dev.jsonl data/kirana/test.jsonl --hints
```

Training and export (GPU for real runs; the CPU smoke script uses a tiny
model):

```bash
pip install -r requirements-train.txt
python -m pytest                       # 41 pass with transformers installed
pip install --no-deps --target export-libs -r requirements-export.txt
bash scripts/cpu_smoke.sh              # 8 minutes on 4 CPU cores
```

The export libraries go in their own folder because optimum-onnx needs an
older transformers than training does. `train/export_onnx.py` is run with
`PYTHONPATH=export-libs`.

### The full run on Kaggle

1. Push this repository to GitHub and open `train/kaggle_train.ipynb` on
   Kaggle with a T4 GPU. The notebook clones `REPO_URL`, so the repository
   has to be public, or the clone cell has to be given a token.
2. In the first cell check `REPO_URL`, and set `HF_REPO` if you want the model
   uploaded (it reads a Kaggle secret named `HF_TOKEN`, and uploads as
   private).
3. Run all. The notebook runs the tests, scores the base model with and
   without hints, trains three seeds, scores each with and without hints,
   writes mean and spread tables to `results/`, merges the best seed by dev
   score, scores the merged model and exports it to ONNX.

Set `SMOKE = True` to run the same cells on CPU with the tiny model; that
is how the notebook was tested. The GGUF export cell and the upload cell
were not run, because llama.cpp and Hugging Face were not reachable from
the build machine.

### The demo

```bash
cd web
npm ci
npm run dev
```

The page loads the model named in `?model=`, by default
`onnx-community/Qwen2.5-Coder-1.5B-Instruct`, the untrained base model. I
could not check that this id exists from the build machine. After training,
upload the folder written by `train/export_onnx.py` and pass its id. The
page shows the value hints, streams the SQL, runs it read-only with a
10-second limit, and, for example questions, says whether the result
matches the reference query. You can also load your own SQLite file; it
stays on your machine.

## Design choices

- **Split by template.** Each of the 96 templates lands in exactly one
  split, so test questions have shapes the model never trained on.
- **A fixed "today".** The database ends on 30 November 2026 and every
  prompt states that date, so "kal" and "pichle hafte" have one right
  answer.
- **Dropping ambiguous gold queries.** A gold query is dropped if it
  returns nothing, returns only NULL, or ends in a `LIMIT` that cuts
  through tied rows. 27 were dropped and logged.
- **Hints in half the training examples.** The model learns to use hints
  when they are there and to manage without them.
- **One prompt everywhere.** Training, evaluation and the demo build the
  same prompt: schema, three sample rows per table, today's date, optional
  hints, question. The cross-language tests keep the JavaScript copy
  identical.

## Limits

- The Hinglish in every split, including the free-form set, was written by
  Claude, not by people. Scores on it will overstate how a model does on
  real typing. `data/handwritten/` has a form and instructions for
  collecting questions from people.
- One synthetic schema. Spider (translated) and HinglishDB are meant to
  cover other databases; neither has been run.
- No fine-tuned model scores yet.
- The demo's interface has not been opened in a browser. Its generation,
  prompt, linking and SQL code are tested in Node against Python, but the
  page itself, WebGPU and download times are untested.

## Repository layout

```
hinglish_sql/   database builder, pair generator, linker, prompt, evaluation
data/           kirana database, templates, value links, splits, DATA_CARD.md
eval/           run_eval.py, aggregate.py, hint_coverage.py, results/
train/          train_lora.py, merge_adapter.py, export_onnx.py, notebook
scripts/        Spider translation, HinglishDB converter, checks, smoke test
web/            React demo, transformers.js and sql.js in web workers
tests/          pytest suite
```

## Licenses

Code: MIT (`LICENSE`). Data in `data/`: CC BY-SA 4.0, see
`data/DATA_CARD.md`. Spider is CC BY-SA 4.0 and BIRD is CC BY-SA 4.0;
neither is included. HinglishDB data is not redistributed. Qwen2.5-Coder
is Apache-2.0.
