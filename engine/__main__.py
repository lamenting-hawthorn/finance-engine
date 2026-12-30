"""python -m engine "What was Acme's revenue in 2019?" reports/"""

import argparse
import json
import sys
import urllib.error

from .ask import Engine, load, show
from .reader import Model
from .rerank import Reranker


def main():
    p = argparse.ArgumentParser(prog="python -m engine", description="Answer a question from a folder of company filings.")
    p.add_argument("question")
    p.add_argument("folder", help="PDF, .txt or .md files, with an optional labels.csv (file,company,year)")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="model server (see gpu/serve.sh)")
    p.add_argument("--model", default="inkling")
    p.add_argument("--rerank", metavar="URL", help="optional re-ranker server")
    p.add_argument("--json", action="store_true", help="print everything as JSON")
    a = p.parse_args()
    try:
        pages, notes = load(a.folder)
    except OSError as exc:
        sys.exit(f"Cannot open the folder: {exc}")
    for note in notes:
        print(f"Note: {note}", file=sys.stderr)
    if not pages:
        sys.exit(f"No readable pages in {a.folder}")
    engine = Engine(pages, Model(a.url, a.model), Reranker(a.rerank) if a.rerank else None)
    try:
        result = engine.ask(a.question)
    except urllib.error.HTTPError as exc:
        sys.exit(f"The model server refused the request: {exc} {exc.read(300).decode(errors='replace')}")
    except OSError as exc:
        sys.exit(f"The model server at {a.url} does not answer: {exc}")
    print(json.dumps(result, indent=2, ensure_ascii=False) if a.json else show(result))


if __name__ == "__main__":
    main()
