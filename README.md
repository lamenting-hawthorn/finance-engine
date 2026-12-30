# Finance engine

[![Release](https://img.shields.io/github/v/release/lamenting-hawthorn/finance-engine)](https://github.com/lamenting-hawthorn/finance-engine/releases)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

Ask a question about company filings. The engine finds the right page, takes the figures from it,
does the calculation in code and shows where every figure came from.

```
$ python -m engine "By how much did Acme Tools' total revenue grow in 2019, in percent?" reports/
Answer: 13.6364 percent
Calculation: (total_revenue_2019 - total_revenue_2018) / total_revenue_2018 * 100
  total_revenue_2019 = 1,250  (Total revenue, Year ended December 31, 2019)  Acme Tools_2019_10K.pdf, page 1
  total_revenue_2018 = 1,100  (Total revenue, Year ended December 31, 2018)  Acme Tools_2019_10K.pdf, page 1
```

It uses only open models, runs on one GPU of your own, and sends nothing to an outside service.

It scores **80.87% Number Match** on all 23,088 questions of T²-RAGBench. The highest score on the public board was
76.8% on 30 December 2026. This is our own run, and the organisers have not confirmed it yet. On FinanceBench, with
whole PDF filings, it gets 50.7%, so search in long filings still needs work.

**[Paper](paper/finance-engine-paper.pdf)** (short) · **[Technical report](REPORT.md)** (method, results, limits) · [Evaluation notes](EVALUATION.md) (every test in detail)
· [Predictions](results/t2ragbench)

<img src="docs/t2ragbench-scores.png" width="480" alt="Number Match on T²-RAGBench: this engine 80.9, Claude Sonnet 5.5 system 76.8, GPT-5.4 system 73.7, QwQ-32B baseline 41.7. Self-scored, unconfirmed.">

## How it works

1. **Read.** `engine/pdf.py` turns PDF pages into text and keeps table rows together. About 20 ms a page, no GPU.
2. **Search.** `engine/search.py` recognises the company in the question, then ranks its pages with simple
   signals: shared words, word pairs, the best table row, fiscal years. No AI model, no vector database.
   For physical files, `engine/filings.py` also aggregates candidate scores by filing and section.
   It uses section headings and supports related rows, adjacent page fragments and continued
   tables. At most one of five slots is replaced. It never infers adjacency from opaque IDs.
3. **Re-rank (optional).** `engine/rerank.py` asks Qwen3-Reranker-4B to order the first ten pages, only when the search is unsure.
   It runs before any related page is added.
4. **Answer.** `engine/reader.py` gives five pages to Inkling 2 Mini. The model names the figures and writes a formula.
   It does not do the arithmetic.
5. **Calculate and check.** `engine/calc.py` works out the formula with a small safe calculator.
   The product checks cited lines, signs, currencies, periods and unit scales where detectable.
   The JSON includes retrieval reasons, evidence lines and an evidence support score from 0 to 100.
   The score is the percentage of inputs passing all checks, halved if any warning from the
   numerical verifier remains. It is a heuristic, not a probability or a guarantee of correctness.
   Unsupported answers keep the proposed value with warnings so a reviewer can inspect it.

## Use it

You need Python 3.12 with [uv](https://docs.astral.sh/uv/), and a machine with Docker and an NVIDIA GPU for the model.

```
git clone https://github.com/lamenting-hawthorn/finance-engine && cd finance-engine
uv sync
gpu/serve.sh                                    # start the model (first start: 10 minutes or more)
uv run python -m engine "your question" folder/ # PDF, .txt or .md files
```

- Add `--json` for the full result: figures, sources, formula, pages and warnings.
- For the re-ranker, start `gpu/serve.sh rerank` and add `--rerank http://127.0.0.1:8001`.
- **Name your files with company and year**, such as `Acme Tools_2019_10K.pdf`, or add a `labels.csv` with the
  columns `file,company,year` (and `symbol` if you like). Search is much weaker without them, see below.
- From Python:

```python
from engine.ask import Engine, load
from engine.reader import Model

pages, notes = load("reports/")
engine = Engine(pages, Model("http://127.0.0.1:8000", "inkling"))
print(engine.ask("What was Acme Tools' revenue in 2019?"))
```

The PDF text is saved in `folder/.pages/`, so a file is read only once.

## Results

These are our own runs. The benchmark organisers have not checked them yet.

### Development comparisons

On 900 development questions, reranking changed weighted Number Match from
79.39% to 79.87%. The paired 95% interval for the change includes zero.
On 20 development questions searched across five complete reports, both
search methods matched 13 answers. These are development diagnostics only.
[Methods and limitations](EVALUATION.md) · [Saved results](results/development.json)

### T²-RAGBench, all 23,088 questions

Number Match is the share passing the benchmark’s numeric tolerance. MRR@3 measures how high the right page is ranked.
Other rows are from the [public board](https://t2ragbench.demo.hcds.uni-hamburg.de) on 2026-12-30.

| | FinQA | ConvFinQA | TAT-DQA | All, Number Match | All, MRR@3 |
|---|---|---|---|---|---|
| **This engine, with re-ranker** (Inkling 2 Mini) | 77.1 | **85.9** | **82.1** | **80.9** | **89.3** |
| This engine, without re-ranker | 77.0 | 85.7 | 81.4 | 80.5 | 87.0 |
| Claude Sonnet 5.5, first on the board | **78.1** | 84.4 | 73.5 | 76.8 | 78.8 |
| GPT-5.4, second on the board | 76.1 | 80.6 | 69.9 | 73.7 | |

The run with the re-ranker was done once, on 30 December 2026: search, re-ranking and every answer from the start.
Settings, and the choice to submit this version whatever it scored, were fixed before the first answer. No request crashed;
915 questions have no answer and count as wrong. The gain over the earlier run is 0.37 points (95% range 0.17 to 0.57).

Please read these numbers with care:

- **Tuning.** 20,797 of 23,088 scored questions (90.1%) are in the train/development pool.
  The saved weight-fitting half has 10,652 questions. The full aggregate is not an independent
  holdout. The two explicit test splits contributed 880/1,147 and 964/1,144 Number Matches
  respectively (FinQA and TAT-DQA), 80.5% together. The earlier run had 885 and 964,
  so the re-ranker's gain does not show on these 2,291 questions. ConvFinQA inherits its splits by FinQA filename.
  These figures concern T²-RAGBench only. They are not FinQA execution accuracy.
- **The metric is lenient.** Number Match ignores the sign and powers of ten. If the sign must be right and only
  percent against fraction is forgiven, the score is 72.2 (earlier run, same check: 71.9).
- **Company and year labels.** The benchmark gives them for every page, and all systems may use them. Without them our
  MRR@3 falls from about 88 to about 71 (450 tuning questions).
- **Uncertainty.** The 95% range for 80.9 is 79.8 to 81.9, taken by company.
- **Repeatable.** For the earlier run we answered 600 random questions again on a new machine: 491 right both times, and 95% of the values were identical.
- **Another claim.** FastMemory reports 78.9 on its own page, with 86.4 on ConvFinQA, above ours there. It is not on the board.
- **Original input check.** The original presence check had 84% Number Match on passing answers and 46% on the remainder. The new evidence checks are evaluated separately.

### Frozen FinanceBench run, 150 questions over 360 real PDF filings

A second test on data that we never used for tuning. We fixed the rules before the first run (see
`bench/financebench.py`) and ran it once. Every question was searched over all 53,088 pages together.

| | Correct | Wrong | Said "not found" |
|---|---|---|---|
| **Frozen engine** (Inkling 2 Mini) | **50.7%** (76 of 150) | 12.7% | 36.7% |

- **Finding the page is the weak part.** At least one supporting page was shown for 66/150 questions. All required pages were shown for 49/150.
  For those, 44 of 49 answers were right. Whole filings are much harder to search than the single pages of T²-RAGBench.
- **Against the original paper (2023).** GPT-4-Turbo with one store for all filings scored 19%, with one store per filing 50%,
  and with the right pages given 85%.
- **Against newer systems.** Others report about 75% to 98.7%
  ([overview](https://arxiv.org/html/2605.25030v1), table of existing benchmarks). We are not near the top here.
- **How it was marked.** Two AI judges of different models marked every answer on their own and agreed on 148 of 150.
  A third settled the other two. Individual votes are included. Exact judge revisions and decoding settings were not recorded. The paper used human markers. The 95% range is about 43 to 59%.
- Company and year of each filing come from the dataset, as labels a user would also give.

## Run the benchmarks yourself

```
uv run python -m unittest                    # tests, a second or two
uv run python -m bench.data                  # download T²-RAGBench at a fixed version, check the files
uv run python -m bench.full check            # score our predictions in results/, a few seconds, no GPU
uv run python -m bench.full prepare          # search for all questions, a few minutes on a CPU
gpu/serve.sh rerank
uv run python -m bench.full rerank           # under an hour on one RTX PRO 6000 (96 GB)
uv run python -m bench.candidate             # apply the re-ranker's page order, in .local/candidate
export FULL=.local/candidate                 # leave out this and the two steps above to run without the re-ranker
uv run python -m bench.full run              # about 4 hours on the same GPU
uv run python -m bench.full report
uv run python -m bench.full pack
uv run python -m bench.financebench replay   # check archived votes and coverage
uv run python -m bench.splits                # audit development exposure and explicit test splits
uv run python -m bench.submission            # validate and export single and ranked files
```

The reader image, reader, reranker and benchmark datasets are pinned. Our predictions are in `results/t2ragbench`,
those of the earlier run in `results/t2ragbench-lexical`.
`bench/search.py`, `bench/blend.py` and `bench/t2.py` are the tools used for tuning. They only score development questions.

## Limits

- Scanned pages have no text. Run OCR on them first; the engine tells you when a file has none.
- Some table layouts are not read as whole rows. In development filings 77 to 89% of table rows came out whole.
- Company names must appear in the question, or all companies are searched. You get a note when that happens.
- Answers in words are not checked against the pages, only figures are.
- Finding the right page in long, complete filings is weak, see FinanceBench. The engine often says "not found" then.
- It reads up to five pages per question. Questions that need many pages or many filings are weak.
- It makes mistakes. Check the source before you rely on an answer. This is not financial advice.

## Citation

If you use this work, please cite it with the details in [`CITATION.cff`](CITATION.cff) (GitHub: "Cite this repository").
Please also cite [T²-RAGBench](https://aclanthology.org/2026.eacl-long.8/) if you use its results.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Wrong answers with a link to the public filing are the most useful reports.

## Licence

The code is under Apache-2.0, see `LICENSE`. Inkling 2 Mini and Qwen3-Reranker-4B are Apache-2.0 too.
The benchmark data has its own licences and is not part of this repository.
