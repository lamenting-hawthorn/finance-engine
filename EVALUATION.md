# Evaluation scope

## Full run with the re-ranker · 30 December 2026

18,671 of 23,088 Number Matches (80.87%), MRR@3 89.33%, Hit@1 82.96%, 915 empty answers, no crashed request.
Search, re-ranking and all answers were made from the start, on four identical GPU machines with a quarter of the
questions each. The settings and the decision to submit this system, whether above or below 80.50%, were written down
before the first answer. It was run once.

Compared with the earlier run, 293 misses became matches and 207 matches became misses. Of these, 181 and 116 were
questions whose five pages changed. The other 112 and 91 had identical input and show the reader's own variation.
The gain is 0.37 points, with a 95% range of 0.17 to 0.57 from resampling companies. On the two explicit test splits
the counts are 880 and 964, against 885 and 964 before, so there is no gain on those 2,291 questions.

## Earlier run without the re-ranker

This run's predictions are in `results/t2ragbench-lexical`. Its 18,585 Number Matches
out of 23,088 come from Inkling 2 Mini with lexical retrieval and a calculator, without a neural
reranker. The result is self-scored. An empty prediction counts as a miss. Number
Match ignores signs and powers of ten and uses a 1% tolerance with special handling
near zero. It measures neither evidence correctness nor financial reliability.

The leaderboard includes training and development rows. No packaging change can
remove this overlap while preserving the full score. The development pool has
20,797 rows. The historical weight fitter used a filename-hashed half. Prompt
development also used development examples. See `results/split-audit.json` for
the counts and explicit test results. Zero matching filenames do not rule out
related reports, companies or pretraining exposure. Do not select models from
public test results.

## Development results · 29 December 2026

With a fixed five-page budget the reranker changed 300 of 900 reader inputs.
The other 600 kept the same answer. Nine misses became matches and three
matches became misses. The sample had 721 lexical and 727 reranked matches.
Reweighting the three equal-size samples to the benchmark proportions gives
79.39% and 79.87% Number Match. The paired gain was 0.483 percentage points.
A 5,000-draw bootstrap over 749 source filenames gave a 95% interval of
−0.40 to +1.38 points. This includes zero, and sampling uncertainty does not
cover reader variability. This was the evidence available when the full run was decided.

Both search paths put the gold page in the top five for 818/823 questions
from 199 development report groups. On 574 indexed page fragments from five
full annual reports, the hierarchy improved proxy top-five coverage from
15/16 to 16/16. Four questions had no reliable page alignment. Both readers
matched the same 13 of all 20 answers. Related evidence was added for 11
questions. This sample is too small to establish an answer-quality gain.

## Development checks

Run on EC2 with the pinned data downloaded. The reader and reranker must be
available only for live inference. CPU replay needs neither service.

```sh
uv sync --frozen
uv run python -m unittest
uv run python -m bench.data
uv run python -m bench.splits
uv run python -m bench.paired
uv run python -m bench.summary
uv run python -m bench.support
uv run python -m bench.filings
uv run python -m bench.longdev --prepare
uv run python -m bench.longdev
uv run python -m bench.financebench replay
uv run python -m bench.submission
```

- **Page order and answers.** A deterministic sample of 300 development questions
  per subset from the check half, disjoint by filename from the search fitter.
  The check half has appeared in prior development work. This is not a new holdout.
  We replay the same top 20 lexical scores and Qwen3-Reranker-4B logits. Reranking
  applies below 0.90 top-page share, with weight 0.46 on up to ten candidates.
  Each reader gets at most five pages. We reuse one answer for identical inputs,
  and generate new outputs for every changed page order. Baseline predictions
  came from the frozen run. Generation can vary across batches. The weighted
  metric uses the original subset proportions. Run `uv run python -m bench.paired --run`
  against the pinned reader to regenerate both sides from the saved page lists
  in a fresh checkout. The checkpoint is local. No filing text is included.
- **Verification diagnostics.** The same 900 development questions have archived
  lexical reader traces. The new verifier flagged 373 numeric outputs for review.
  Of 487 outputs that passed all checks, 415 passed Number Match and 376 passed
  the signed check. Of the flagged outputs, 306 passed Number Match and 272
  passed the signed check. Forty lacked numeric outputs. The signed check keeps
  the sign and allows percent/fraction conversion with 1% relative tolerance,
  treating near-zero references separately. It is an additional diagnostic.
  `bench.support` replays the flag summaries, while `bench.support --build
  .local/full/answers.jsonl` recomputes them from a full local reader trace.
  Flagged answers still count toward all scores. Review all figures before use.
- **Grouped pages.** The FinQA training and development excerpts are grouped by
  source folder and real page number. All pages remain searchable. Evaluation
  excludes every report folder represented in the fitting half. These excerpts
  are sparse and do not simulate a complete annual report.
- **Full annual reports.** The development-only pilot selected twelve company-year
  pairs outside the fitting half. Five PDFs were available from AnnualReports.
  Source URLs and digests are in `results/dev-reports.json`. The remaining seven
  were unavailable and excluded before scoring. Annual reports can differ from
  the original SEC filing. After retrieval we approximate page alignment from
  non-year numeric tokens in the development excerpt. A unique best page must
  match at least four tokens and 60% of the excerpt's distinct numbers. This is
  a diagnostic proxy, never an input to search. The answer comparison uses all
  20 available questions regardless of page alignment. Run
  `uv run python -m bench.longdev --url http://127.0.0.1:8000` for live answers.
- **FinanceBench.** The archived run predates the filing search and evidence checks. Replay
  checks both initial votes and the tie-break, then reports any-page and all-page
  coverage separately. The prior run reported Claude Opus and Sonnet
  with Opus adjudication. Exact releases and generation settings were not saved,
  so the verdicts can be audited but exact model regeneration cannot be promised.
  No rationales or raw filing text are redistributed. The original scoring rubric
  is in `bench/financebench.py`. The verification score is advisory. It does not
  rewrite stored predictions or retroactively change any benchmark score.

## Reproducing a full run

For a fresh lexical evaluation use the README commands. To evaluate reranked
answers, prepare lexical jobs and run `bench.full rerank` first. Then use
`uv run python -m bench.candidate` to validate and reorder jobs in a fresh
directory. Set `FULL=.local/candidate` for **each** subsequent `bench.full run`,
`bench.full report` and `bench.full pack` command. Never combine reranked
retrieval metrics with lexical reader answers as a single system. The physical
filing hierarchy is only for documents with reliable page numbers. T²-RAGBench
uses separate excerpt collections without inferred adjacency.

## Submission

The [guidelines](https://t2ragbench.demo.hcds.uni-hamburg.de/submission.html)
show a single context ID. Use the single-context ZIP for that schema. It supports
Hit@1 only. Keep the ranked ZIP available for MRR@3 if the organisers accept arrays.
Both preserve the same 915 empty answers and identical predictions. The
[leaderboard](https://t2ragbench.demo.hcds.uni-hamburg.de/) lists the leading
system at 76.8 as checked on 30 December 2026. No rank has been awarded to us.
