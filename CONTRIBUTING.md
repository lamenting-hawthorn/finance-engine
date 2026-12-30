# Contributing

Bug reports, questions and pull requests are welcome.

## Report a wrong answer

Open an issue with the question, the answer you got, the answer you expected, and a link to the public filing with the
page number. The `--json` output helps most. Do not post private or confidential documents.

## Change the code

```
uv sync --frozen
uv run python -m unittest
uvx ruff check .
```

Keep a pull request to one change, and add a test that fails without it.

## Changes that affect scores

- Tune on development questions only. `bench.data.development` returns them; test questions stay out.
- Never tune on FinanceBench.
- Report the comparison on the same questions before and after, with the number of questions, and say so when the
  difference is within noise.
- Do not commit benchmark text or filings. They have their own licences.

## Security

If you find a security problem, please use GitHub's private "Report a vulnerability" form in the Security tab
instead of a public issue.
