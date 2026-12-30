"""Find the filing pages that can answer a question. No AI model needed.

First recognise the company and keep its pages. Then score each page with a
weighted sum of simple signals: shared words, word pairs, the best single row or
sentence, row names, and fiscal years.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy import sparse

YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
SHORT_YEAR = re.compile(r"\bFY\s?'?(\d{2})(?!\d)", re.IGNORECASE)
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]{2,}")
FIRST, LAST = 1900, 2099
STOP = {
    "a", "an", "and", "are", "as", "at", "be", "been", "between", "by", "did", "do", "does", "during", "for", "from",
    "had", "has", "have", "how", "if", "in", "is", "it", "its", "many", "much", "of", "on", "or", "per", "s", "than",
    "that", "the", "their", "these", "this", "those", "to", "was", "were", "what", "which", "with", "would",
}
LEGAL = {
    "ag", "co", "companies", "company", "corp", "corporation", "group", "holding", "holdings", "inc", "incorporated",
    "limited", "llc", "lp", "ltd", "nv", "plc", "sa", "se", "spa", "the",
}
ENDINGS = (
    ("ies", "y"), ("sses", "ss"), ("xes", "x"), ("ches", "ch"), ("shes", "sh"),
    ("ing", ""), ("ed", ""), ("es", "e"), ("s", ""),
)
# Fitted by bench/search.py on development questions of all three datasets at once.
WEIGHTS = {
    "words": 1.91,
    "pairs": 3.42,
    "line": 2.23,
    "row_part": 0.78,
    "row_whole": 1.06,
    "cover": 4.7,
    "report_year": 1.83,
    "years_head": 0.37,
    "years_text": 2.22,
    "last_year+0": 1.43,
    "last_year+1": 1.73,
    "last_year+2": 0.93,
    "length": -0.53,
}


@dataclass(frozen=True)
class Page:
    """One page or excerpt. Company, symbol and year may be empty."""

    id: str
    text: str
    company: str = ""
    symbol: str = ""
    year: str = ""

    def __post_init__(self):
        for key in ("text", "company", "symbol", "year"):
            value = getattr(self, key)
            object.__setattr__(self, key, "" if value is None else str(value))

    @property
    def title(self):
        name = f"{self.company} ({self.symbol})" if self.symbol else self.company
        return ", ".join(x for x in (name, f"{self.year} report" if self.year else "") if x)


def tokens(text):
    """Words and numbers with their capitals. Accents are dropped: Nestlé is Nestle."""
    if not text.isascii():
        # Trademark signs and footnote numbers must not stick to a word or a year.
        text = "".join(" " if unicodedata.category(c) in ("No", "So") else c for c in text)
        text = unicodedata.normalize("NFKD", text)
        text = unicodedata.normalize("NFC", "".join(c for c in text if not unicodedata.combining(c)))
        # Chinese and Japanese have no spaces, so use overlapping character pairs.
        text = CJK.sub(lambda m: " " + " ".join(a + b for a, b in pairwise(m[0])) + " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.findall(r"[^\W\d_]+|\d+(?:\.\d+)?", text)


def words(text):
    return [t.lower() for t in tokens(text)]


def stem(word):
    if word[0].isdigit() or len(word) < 4:
        return word
    for end, new in ENDINGS:
        if word.endswith(end) and not word.endswith("ss") and len(word) - len(end) + len(new) >= 3:
            word = word[: -len(end)] + new
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def terms(text):
    return [stem(w) for w in words(text) if w not in STOP]


def pairs(tokens):
    return [f"{a}_{b}" for a, b in pairwise(tokens)]


def years(text):
    short = {int(y) for y in SHORT_YEAR.findall(text)}
    return {int(y) for y in YEAR.findall(text)} | {y + (1900 if y > 50 else 2000) for y in short}


def _is_row(line):
    return line.count("|") >= 2


def _matrix(rows, cols, data, shape):
    return sparse.csr_matrix((np.asarray(data, np.float32), (rows, cols)), shape)


class Companies:
    """Which companies does a question name?

    A name counts in full, as a ticker, as its first words if only one company
    starts so, or as its first word alone if that word mostly means the company.
    """

    def __init__(self, pages, common=0.03):
        self.names = sorted({p.company for p in pages if p.company})
        self.full, self.cores, self.symbols = [], [], defaultdict(set)
        for name in self.names:
            # "Acme Corp /DE/" and "Acme p.l.c. (NYSE: ACM)" are both "acme".
            plain = re.sub(r"\(.*?\)|/\w+/?\s*$", " ", name)
            plain = re.sub(r"\b(\w)\.\s?(?=\w\b)", r"\1", plain)
            full = words(plain) or words(name) or [name.lower()]
            full = full[1:] if len(full) > 1 and full[0] == "the" else full
            size = len(full)
            while size > 1 and full[size - 1] in LEGAL:
                size -= 1
            self.full.append(full)
            self.cores.append(tuple(full[:size]))
        core = dict(zip(self.names, self.cores))
        self.starts = Counter(c[:n] for c in set(self.cores) for n in range(1, len(c) + 1))
        spread, own = Counter(), Counter()
        for p in pages:
            seen = set(words(p.text))
            spread.update(seen)
            if p.company and core[p.company][0] in seen:
                own[core[p.company][0]] += 1
            if p.company and len(p.symbol) >= 3:
                self.symbols[p.symbol].add(core[p.company])
        # Words that the company's own pages use at least as often as all other pages.
        self.own_word = {c[0] for c in self.cores if spread[c[0]] - own[c[0]] <= max(1, own[c[0]])}
        self.plain_words = {s for s in self.symbols if spread[s.lower()] >= max(1, common * len(pages))}

    def _typical(self, word):
        """Does this word mean the company, even without a capital?"""
        return len(word) >= 4 and word not in STOP and word in self.own_word

    def find(self, question):
        """Positions in self.names, and the question's words without those names."""
        raw = tokens(question)
        low = [t.lower() for t in raw]
        found, used = self._match(question, raw, low)
        asked = set(re.findall(r"[\w.&-]*\w", question)) | set(re.findall(r"\w+", question))
        for symbol in asked & self.symbols.keys() - self.plain_words:
            found |= self.symbols[symbol]
            used |= {i for i, t in enumerate(raw) if t in tokens(symbol)}
        if not found:  # "apple revenue 2019": no capitals to go by
            found, used = self._match(question, raw, low, capitals=False)
        rest = [stem(w) for i, w in enumerate(low) if i not in used and w not in STOP]
        return [k for k, core in enumerate(self.cores) if core in found], rest

    def _match(self, question, raw, low, capitals=True):
        joined, starts, ends, at = "".join(low), {}, {}, 0
        for i, w in enumerate(low):
            starts[at] = i
            at += len(w)
            ends[at] = i + 1

        def places(name):
            """Where the words of a name stand, also if joined or split: JP Morgan is JPMorgan."""
            text = "".join(name)
            at = joined.find(text)
            while at >= 0:
                i, j = starts.get(at), ends.get(at + len(text))
                if i is not None and j is not None and (len(text) >= 6 or tuple(low[i:j]) == name):
                    yield i, j
                at = joined.find(text, at + 1)

        spans = []
        for core, full in zip(self.cores, self.full):
            for n in range(len(core), 0, -1):
                name, whole = core[:n], n == len(core)
                size = len("".join(name))
                if whole and size == 2:  # 3M, GE, but not "$3M" or "it"
                    short = re.escape("".join(name).upper())
                    if (n == 1 and name[0] not in self.own_word) or not re.search(rf"(?<![\w$€£.,]){short}\b", question):
                        continue
                elif size < 3 or (not whole and (self.starts[name] > 1 or (size < 6 if n > 1 else not self._typical(name[0])))):
                    continue
                hits = []
                for i, j in places(name):
                    # A one-word name needs a capital: "Target" is a company, "target" is not.
                    capital = raw[i] != low[i] or raw[i].upper() == low[i]
                    if capital or (whole and n > 1) or j - i > n or (not capitals and (n > 1 or self._typical(name[0]))):
                        while n < len(full) and j < len(low) and low[j] == full[n]:
                            j, n = j + 1, n + 1
                        hits.append((i, j, core))
                if hits:
                    spans += hits
                    break
        # "Kinder Morgan" is not Morgan Stanley: a name inside a longer one does not count.
        spans = [s for s in spans if not any(o[0] <= s[0] and s[1] <= o[1] and o[1] - o[0] > s[1] - s[0] for o in spans)]
        return {core for *_, core in spans}, {k for i, j, _ in spans for k in range(i, j)}


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.vocab = {}
        rows, cols, freq, size = [], [], [], np.zeros(len(docs))
        for i, doc in enumerate(docs):
            size[i] = len(doc)
            for term, n in Counter(doc).items():
                rows.append(i)
                cols.append(self.vocab.setdefault(term, len(self.vocab)))
                freq.append(n)
        rows, cols, freq = np.array(rows, int), np.array(cols, int), np.array(freq, float)
        df = np.bincount(cols, minlength=len(self.vocab))
        self.idf = np.log((len(docs) + 1) / (df + 0.5)).clip(0)
        norm = k1 * (1 - b + b * size / max(1.0, size.mean() if len(docs) else 0))
        weight = self.idf[cols] * (k1 + 1) * freq / (freq + norm[rows])
        self.matrix = _matrix(cols, rows, weight, (len(self.vocab), len(docs)))

    def query(self, questions):
        at = [(i, self.vocab[t]) for i, q in enumerate(questions) for t in set(q) if t in self.vocab]
        rows, cols = zip(*at) if at else ((), ())
        return _matrix(rows, cols, np.ones(len(at)), (len(questions), len(self.vocab)))


def _best(scores, groups, n):
    """Largest score per page. groups: the pages, and the first column of each."""
    out, (at, start) = np.zeros((scores.shape[0], n), np.float32), groups
    if len(at):
        out[:, at] = np.maximum.reduceat(scores, start, axis=1)
    return out


class Search:
    def __init__(self, pages):
        self.pages = list(pages)
        n = len(self.pages)
        self.companies = Companies(self.pages)
        where = {c: i for i, c in enumerate(self.companies.names)}
        self.owner = np.array([where.get(p.company, -1) for p in self.pages])
        # The company name is searchable text too, for names the rules above miss.
        full = [f"{p.company} {p.symbol}\n{p.text}" for p in self.pages]
        texts = [terms(t) for t in full]
        self.word, self.pair = BM25(texts), BM25([pairs(t) for t in texts])
        self.present = (self.word.matrix > 0).astype(np.float32)
        lines, line_page, names, name_page = [], [], [], []
        self.with_name = defaultdict(set)
        for i, text in enumerate(full):
            for line in text.splitlines():
                if _is_row(line):
                    lines.append(terms(line))
                    line_page.append(i)
                    first = next((c for c in line.split("|") if any(x.isalpha() for x in c)), "")
                    if name := terms(first):
                        names.append(name)
                        name_page.append(i)
                        self.with_name[tuple(name)].add(i)
                else:
                    for part in re.split(r"(?<=[.;:])\s+|(?<=[。；])", line):
                        if part.strip():
                            lines.append(terms(part))
                            line_page.append(i)
        lines, names = self._bag(lines), self._bag(names)
        self.name_size = np.asarray(names.sum(1)).ravel().clip(1)
        self.lines, self.names = lines.T.tocsr(), names.T.tocsr()
        self.line_page = np.unique(np.array(line_page, int), return_index=True)
        self.name_page = np.unique(np.array(name_page, int), return_index=True)
        self.year = np.array([max(years(p.year), default=0) for p in self.pages], int)
        self.in_text = self._years([years(p.text) for p in self.pages])
        self.in_head = self._years(
            [years(" ".join([x for x in p.text.splitlines() if "|" in x][:4])) for p in self.pages]
        )
        self.length = np.log([max(20, len(p.text)) for p in self.pages]) - 8 if n else np.zeros(0)

    def _bag(self, docs):
        at = [(i, self.word.vocab[t]) for i, d in enumerate(docs) for t in set(d)]
        rows, cols = zip(*at) if at else ((), ())
        return _matrix(rows, cols, self.word.idf[list(cols)], (len(docs), len(self.word.vocab)))

    @staticmethod
    def _years(sets):
        out = np.zeros((len(sets), LAST - FIRST + 1), np.float32)
        for i, s in enumerate(sets):
            out[i, [y - FIRST for y in s]] = 1
        return out

    def signals(self, questions):
        """Score parts for every page, and which pages are allowed per question."""
        n, m = len(self.pages), len(questions)
        found, asked = zip(*[self.companies.find(q) for q in questions])
        allowed = np.array([np.isin(self.owner, f) if f else np.ones(n, bool) for f in found])
        word, idf = self.word.query(asked), sparse.diags(self.word.idf.astype(np.float32))
        out = {
            "words": (word @ self.word.matrix).toarray(),
            "pairs": (self.pair.query([pairs(a) for a in asked]) @ self.pair.matrix).toarray(),
            "line": _best((word @ self.lines).toarray(), self.line_page, n),
        }
        overlap = (word @ self.names).toarray()
        out["row_part"] = _best(overlap * overlap / self.name_size, self.name_page, n)
        whole = np.zeros((m, n), np.float32)
        for r, q in enumerate(asked):
            for i in range(len(q)):
                for j in range(i + 1, min(len(q), i + 15) + 1):
                    if hit := self.with_name.get(tuple(q[i:j])):
                        value = sum(self.word.idf[self.word.vocab[t]] for t in set(q[i:j]))
                        at = list(hit)
                        whole[r, at] = np.maximum(whole[r, at], value)
        out["row_whole"] = whole
        for key, value in out.items():
            x = np.where(allowed, value, 0)
            out[key] = x / x.max(1, keepdims=True).clip(1e-9)
        weight = np.asarray((word @ idf).sum(1)).clip(1e-9)
        out["cover"] = (word @ idf @ self.present).toarray() / weight
        wanted = self._years([years(q) for q in questions])
        count = wanted.sum(1, keepdims=True).clip(1)
        last = np.array([max(years(q), default=0) for q in questions])[:, None]
        out["report_year"] = np.where(self.year > 0, wanted[:, (self.year - FIRST).clip(0)], 0)
        out["years_head"] = wanted @ self.in_head.T / count
        out["years_text"] = wanted @ self.in_text.T / count
        for gap in (0, 1, 2):
            out[f"last_year+{gap}"] = ((last > 0) & (self.year == last + gap)).astype(np.float32)
        out["length"] = np.broadcast_to(self.length, (m, n))
        return out, allowed

    def scores(self, questions, weights=None):
        parts, allowed = self.signals(questions)
        total = sum(w * parts[k] for k, w in (weights or WEIGHTS).items())
        return np.where(allowed, total, -np.inf)

    def named(self, question):
        """Companies recognised in the question. If empty, treat the result as unsure."""
        return [self.companies.names[k] for k in self.companies.find(question)[0]]

    def find(self, question, k=5):
        """Best pages first, each with a rough chance of being the right one.

        The chance compares the listed pages with each other. It assumes that the
        answer is in the collection, so it cannot say "not here".
        """
        if not self.pages:
            return []
        score = self.scores([question])[0]
        order = [i for i in np.argsort(-score, kind="stable")[: max(k, 20)] if np.isfinite(score[i])]
        chance = np.exp(score[order] - score[order[0]]) if order else np.zeros(0)
        chance = chance / max(chance.sum(), 1e-9)
        return [(self.pages[i], float(c)) for i, c in zip(order[:k], chance)]
