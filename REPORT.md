# Finance engine: technical report

**Version 0.1.0 · 30 December 2026** · Shorter, as a paper: [PDF](paper/finance-engine-paper.pdf)

## Summary

Finance engine answers questions about company filings. It finds the page, lets a language model pick the figures and
write a formula, and does the arithmetic in code. It uses open-weight models only and runs on one GPU.

| Benchmark | Questions | Result | Status |
|---|---|---|---|
| T²-RAGBench | 23,088 | **80.87% Number Match**, 89.33% MRR@3 | Our own run. Not yet confirmed by the organisers |
| T²-RAGBench, explicit test splits only | 2,291 | 80.49% Number Match | Same run |
| FinanceBench, all 360 filings searched together | 150 | 50.7% correct | Earlier version, one run, marked by AI judges |

On T²-RAGBench, the highest Number Match on the public board was 76.8% when we checked it on 30 December 2026.
Three points matter when you read our score:

- 90.1% of the benchmark's questions are in public train and development data, which we used for tuning (section 4.2).
- The metric ignores the sign and powers of ten. With a stricter check the score is 72.2% (section 5.3).
- FinanceBench shows that search in long, complete filings is still weak (section 6).

## 1. The problem

A question such as "By how much did revenue grow in 2019?" needs three things: the right page among thousands of
similar ones, the right figures from that page, and correct arithmetic. Each step can fail without any sign of it.
A fluent wrong number looks the same as a right one.

We therefore separate the steps, so that each can be measured and checked:

- Search is transparent. Every page score is a sum of named signals.
- The model reads and plans. It does not calculate.
- Code calculates, and checks that the figures are on the pages.

## 2. Method

```mermaid
flowchart LR
    Q[Question] --> S[Lexical search<br/>13 signals, no AI model]
    P[Pages] --> S
    S -->|top page at 0.90 or more| R[Inkling 2 Mini<br/>reads 5 pages]
    S -->|unsure| K[Qwen3-Reranker-4B<br/>scores 10 pages]
    K --> R
    R -->|figures + formula| C[Safe calculator]
    C --> V[Evidence checks]
    V --> A[Answer with sources]
```

### 2.1 Search

Code: [`engine/search.py`](engine/search.py)

**Company filter.** The engine looks for company names and tickers in the question. It handles legal suffixes,
joined or split names, and names that are also common words. If it recognises a company, only that company's pages
stay in the search. Otherwise it searches all pages.

**Page score.** Each remaining page gets a weighted sum of 13 signals:

| Group | Signals |
|---|---|
| Words | BM25 on words, BM25 on word pairs, share of the question's words found on the page |
| Tables and sentences | best single row or sentence, partial and whole match with a row name |
| Years | question year equals the report year, years in the table heading, years in the text, report 0, 1 or 2 years after the last year in the question |
| Length | page length, with a small negative weight |

The weights come from a softmax model fitted on 10,652 development questions. Each of the three datasets has the
same influence on the fit. There are no embeddings and there is no vector database.

### 2.2 Re-ranking when search is unsure

Code: [`engine/rerank.py`](engine/rerank.py)

A softmax over the best 20 page scores gives each page a share. If the top page has 0.90 or more, the order stays.
Otherwise Qwen3-Reranker-4B scores the first ten pages, and the engine sorts them by

```
log(search share) + 0.46 × re-ranker score
```

The weight 0.46 was fitted on development questions. In the full run, the re-ranker was used for 10,940 of 23,088
questions (47%).

### 2.3 Reading

Code: [`engine/reader.py`](engine/reader.py)

Inkling 2 Mini gets the first five pages and the question, at low reasoning effort and temperature 0. It must return
JSON with:

- every figure it uses, exactly as printed, with its page, row and period;
- a formula over those figures;
- the kind of answer and its unit, or `not_found`.

If the reply is cut off or invalid, the model gets the error and one more try. The prompt is general. It has no
benchmark examples in it. In the full run a question used about 5,900 input and 620 output tokens on average.

### 2.4 Calculation

Code: [`engine/calc.py`](engine/calc.py)

A small evaluator works out the formula. It allows arithmetic, comparisons and a few functions such as `sum`, `avg`
and `argmax`, and nothing else. It never executes model output as Python code. It also reads figures the way filings
print them, for example `(1,234)` as a negative number.

### 2.5 Parts that are not in the benchmark score

These parts serve whole PDF reports. They were added after the FinanceBench run and are not used on T²-RAGBench:

- [`engine/filings.py`](engine/filings.py): combines page scores by filing and section, and can add one related page,
  such as a continued table.
- [`engine/evidence.py`](engine/evidence.py): checks the cited line, sign, currency, period and scale of each figure,
  and gives a support score from 0 to 100. The score is a heuristic. It is not a probability that the answer is right.

[`engine/pdf.py`](engine/pdf.py), the PDF reader, was used for FinanceBench. T²-RAGBench supplies page text, so no
PDF was read there.

## 3. Setup

| Part | Version |
|---|---|
| Reader | `thinkingmachines/Inkling-2-Mini` at `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` |
| Re-ranker | `Qwen/Qwen3-Reranker-4B` at `22e683669bc0f0bd69640a1354a6d0aebcfeede5` |
| Server | vLLM, image digest in [`gpu/serve.sh`](gpu/serve.sh) |
| T²-RAGBench data | `G4KMU/t2-ragbench` at `adf7fe1541ac37351ce1142544d8e3b43010ed92` |

The full run used four identical cloud GPU machines, each with a quarter of the questions, and cost about US$17.
One RTX PRO 6000 (96 GB) can do the same work in about five hours.

## 4. Evaluation protocol

### 4.1 Task and metrics

T²-RAGBench [1] joins questions from FinQA [2], ConvFinQA [3] and TAT-DQA [4]. Each dataset is searched separately,
with the company, ticker and report year that the benchmark supplies for every page.

- **Number Match (NM).** The answer counts if it is within 1% of the reference. Sign and powers of ten are ignored.
  An empty answer counts as wrong.
- **MRR@3.** 1 if the right page is first, 1/2 if second, 1/3 if third, otherwise 0; then the average.

### 4.2 What was used for tuning

| | Questions |
|---|---|
| In the train or development splits | 20,797 (90.1%) |
| &nbsp;&nbsp;of these, used to fit the search weights | 10,652 |
| In the explicit test splits, never used for tuning | 2,291 |

The board scores all splits together, so the full score is not an independent test. ConvFinQA has no split of its own;
we gave each question the split of its FinQA source page. We did not fine-tune any model. We cannot exclude that the
public model weights had seen the source datasets in training.

### 4.3 Rules for the final run

We wrote these down before the first answer:

- Search, re-ranking and all 23,088 answers start from zero. Nothing is reused.
- One run. No answer is repeated because of its value or its score.
- We submit this system whether it scores above or below our earlier run.

## 5. Results on T²-RAGBench

### 5.1 Main results

![Number Match of this engine and of systems on the public board](docs/t2ragbench-scores.png)

| System | FinQA | ConvFinQA | TAT-DQA | All, NM | All, MRR@3 |
|---|---|---|---|---|---|
| **This engine** | 77.08 | **85.95** | **82.09** | **80.87** | **89.33** |
| This engine without re-ranker, earlier run | 77.0 | 85.7 | 81.4 | 80.50 | 87.00 |
| Claude Sonnet 5.5 system, first on the board | **78.1** | 84.4 | 73.5 | 76.8 | 78.8 |
| GPT-5.4 system, second on the board | 76.1 | 80.6 | 69.9 | 73.7 | 78.4 |

- The board gives MRR@3 per dataset. We computed the two overall values from those.
- 18,671 of 23,088 answers match. 915 are empty. No request crashed.
- The 95% range is 79.8 to 81.9, from resampling companies.
- On FinQA, the first system on the board is better than ours.
- The lead comes mainly from TAT-DQA.
- The board rows are complete systems with their own search. This is not a comparison of language models alone.
- FastMemory reports 78.9 on its own page, with 86.4 on ConvFinQA, which is above ours. It is not on the board.

### 5.2 Test splits and the effect of the re-ranker

| | With re-ranker | Without (earlier run) |
|---|---|---|
| FinQA test, 1,147 questions | 880 | 885 |
| TAT-DQA test, 1,144 questions | 964 | 964 |
| Together | 80.49% | 80.71% |

Over all questions, the re-ranker raises MRR@3 by 2.3 points, but Number Match by only 0.37 points (95% range 0.17 to
0.57). On the test splits it brings no gain. The reason is simple: the right page was usually among the five pages
already.

### 5.3 How lenient is the metric?

We also scored the run with a stricter check: the sign must be right, and only percent against fraction is forgiven.
The result is **72.2%** (earlier run: 71.9%). We have no such figure for other systems.

### 5.4 Where answers are lost

| | FinQA | ConvFinQA | TAT-DQA | All |
|---|---|---|---|---|
| Right page first | 92.2 | 91.2 | 73.7 | 83.0 |
| Right page in the first three | 98.9 | 98.7 | 94.5 | 96.7 |
| Right page in the five pages shown | 99.5 | 99.2 | 97.0 | 98.2 |
| NM when the right page was shown | 77.4 | 86.4 | 83.7 | 81.8 |

Of 4,417 misses, 4,122 (93%) happened although the right page was shown. On this benchmark, better search can add
little; reading and interpreting the question is what limits the score. Some misses may be errors in the reference
answers. We have not audited those, so we make no claim about how many.

Accuracy also falls as the formula gets longer:

| Operations in the formula | Questions | NM |
|---|---|---|
| None, the figure is on the page | 5,297 | 89.6 |
| One | 7,057 | 87.5 |
| Two or three | 9,101 | 80.9 |
| Four or more | 718 | 53.6 |

Longer formulas may also belong to harder or less clear questions. This table does not separate the two.

### 5.5 What the search relies on

We removed one group of signals at a time, fitted the weights again on one half of the development pages, and scored
the 10,145 questions of the other half. The re-ranker was off and the company filter was on.

| Signals | MRR@3 | Right page in the first five |
|---|---|---|
| All 13 | 87.4 | 97.6 |
| All 13, weights fitted on the other two datasets | 87.1 | 97.5 |
| Without years | 84.7 | 97.4 |
| Without word pairs | 85.6 | 97.1 |
| Without row names | 86.4 | 97.3 |
| Words only (BM25) | 79.3 | 95.3 |

Any one of the other signals can go at a cost of 0.2 points or less. The full table is in
[`results/analysis.json`](results/analysis.json), made by `bench/analysis.py`.

**Labels.** The benchmark gives company and year for each page. Without them, our MRR@3 falls from about 88 to about 71 on 450
tuning questions. Good labels matter as much for real use.

### 5.6 Repeatability

For the earlier run, we answered 600 random questions again on a new machine. 491 were right both times, and 95% of
the values were identical. Small differences between runs are normal even at temperature 0.

## 6. Results on FinanceBench

FinanceBench [5] has 150 public questions on real PDF filings. We never tuned on it. We fixed the rules first and ran
it once, with all 360 filings (53,088 pages) in one search. This run did not use the
re-ranker, and it predates the filing search and evidence checks in section 2.5.

| | Share | Questions |
|---|---|---|
| Correct | 50.7% | 76 |
| Wrong | 12.7% | 19 |
| "Not found" | 36.7% | 55 |

- At least one needed page was shown for 66 of 150 questions, and all needed pages for 49.
- For those 49, 44 answers were right.
- Here search is the limit, the opposite of T²-RAGBench. Complete filings have many near-identical pages.
- The original paper reports 19% for GPT-4-Turbo with one store for all filings. Newer systems report about 75% to
  98.7% [6]. Our result is not competitive with those.
- Two AI judges marked every answer and agreed on 148 of 150; a third settled the rest. The original paper used human
  markers. The exact judge versions were not recorded. The 95% range is about 43% to 59%.

## 7. Limits

- The T²-RAGBench score is our own and has not been confirmed. No rank has been awarded.
- Most of that benchmark is public train and development data.
- A high Number Match does not prove that the sign, scale or evidence is right.
- Search in complete filings is weak, and so are questions that need many pages or filings.
- Scanned pages need OCR first.
- Tests cover English-language filings only.
- Do not use an answer without checking its source. This is not financial advice.

## 8. Reproducing the results

All 23,088 predictions are in [`results/t2ragbench`](results/t2ragbench). To score them without a GPU:

```
uv sync --frozen
uv run python -m bench.data
uv run python -m bench.full check
```

The [README](README.md#run-the-benchmarks-yourself) has the commands for a complete new run, and
[EVALUATION.md](EVALUATION.md) describes every development test. The table in section 5.4 beyond the third page needs
the page lists of a new run; the published predictions hold the first three pages only. No filing text is stored in
this repository.

## References

1. Strich et al. [T²-RAGBench: Text-and-Table Benchmark for Evaluating Retrieval-Augmented Generation](https://aclanthology.org/2026.eacl-long.8/). EACL 2026.
2. Chen et al. [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://arxiv.org/abs/2109.00122). 2021.
3. Chen et al. [ConvFinQA: Exploring the Chain of Numerical Reasoning in Conversational Finance Question Answering](https://arxiv.org/abs/2210.03849). 2022.
4. Zhu et al. [Towards Complex Document Understanding By Discrete Reasoning](https://arxiv.org/abs/2207.11871) (TAT-DQA). 2022.
5. Islam et al. [FinanceBench: A New Benchmark for Financial Question Answering](https://arxiv.org/abs/2311.11944). 2023.
6. Samuelsen et al. [MimirRAG: A Multi-Agent RAG Framework for Financial Data Retrieval with Metadata Integration](https://arxiv.org/abs/2605.25030). 2026. Table of existing benchmarks.
7. Zhang et al. [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176). 2025.
