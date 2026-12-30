"""Filing and section evidence for physical pages. Opaque benchmark IDs have no adjacency."""

import math
import re
from collections import defaultdict

from .search import Search, terms

LOCATION = re.compile(r"^(.+), page (\d+)(?:, part (\d+))?$")
HEADING = re.compile(
    r"^(?:item\s+\d+[a-z]?\b|note\s+\d+\b|(?:consolidated )?(?:statements? of|balance sheets?|cash flows?))",
    re.IGNORECASE,
)
CONTINUED = re.compile(r"\b(?:continued|cont[’']d)\b", re.IGNORECASE)


class FilingSearch(Search):
    def __init__(self, pages):
        super().__init__(pages)
        self.locations, self.sections, self.tables = {}, {}, defaultdict(set)
        self.by_number, self.by_row = defaultdict(list), defaultdict(set)
        for p in pages:
            if m := LOCATION.fullmatch(p.id):
                self.locations[p.id] = (m[1], int(m[2]), int(m[3] or 1))
        section = {}
        for p in sorted(pages, key=lambda p: self.locations.get(p.id, (p.id, 0, 0))):
            if p.id not in self.locations:
                continue
            doc, num, _ = self.locations[p.id]
            self.by_number[doc, num].append(p)
            lines = p.text.splitlines()
            heading = next((s.strip() for s in lines[:10] if HEADING.match(s.strip()) and len(s) < 130), "")
            if heading or doc not in section or num - section[doc][0] >= 8:
                section[doc] = num, frozenset(terms(heading))
            self.sections[p.id] = section[doc]
            for line in lines:
                if line.count("|") >= 2:
                    label = tuple(t for t in terms(line.strip(" |").split("|")[0]) if not t[0].isdigit())
                    if label and label not in (("total",), ("other",)):
                        self.tables[p.id].add(label)
                        self.by_row[doc, label].add(p.id)
        self.lookup = {p.id: p for p in pages}

    def rank(self, question, k=20):
        candidates = super().find(question, max(60, k))
        if not self.locations or not candidates:
            return candidates[:k]
        query = set(terms(question))
        filing, section = defaultdict(float), defaultdict(float)
        for p, prob in candidates:
            if p.id in self.locations:
                doc = self.locations[p.id][0]
                start, _ = self.sections[p.id]
                filing[doc] += prob
                section[doc, start] += prob
        scores = []
        for p, prob in candidates:
            boost = 0
            if p.id in self.locations:
                doc = self.locations[p.id][0]
                start, heading = self.sections[p.id]
                boost = (
                    0.55 * filing[doc]
                    + 0.35 * section[doc, start]
                    + 0.85 * len(query & heading) / max(1, len(heading))
                )
            scores.append((p, prob * math.exp(boost)))
        total = sum(v for _, v in scores)
        return [(p, v / total) for p, v in sorted(scores, key=lambda x: -x[1])[:k]]

    def retrieve(self, question, k=5, reranker=None):
        ranked = self.rank(question, max(k, 20))
        if reranker:
            ranked = reranker.order(question, ranked)
        chosen = ranked[:k]
        reasons = {p.id: "ranked" for p, _ in chosen}
        if not chosen or k < 3:
            return chosen, reasons
        query = set(terms(question))
        probs = {p.id: v for p, v in ranked}
        related = {}
        for anchor, _ in chosen[:2]:
            if anchor.id not in self.locations:
                continue
            doc, num, part = self.locations[anchor.id]
            for n in (num - 1, num, num + 1):
                for p in self.by_number[doc, n]:
                    if p.id in reasons:
                        continue
                    earlier, later = sorted((anchor, p), key=lambda x: self.locations[x.id])
                    split = n == num and abs(self.locations[p.id][2] - part) == 1
                    continued = CONTINUED.search(later.text[:180]) and "|" in earlier.text and "|" in later.text
                    if split or continued:
                        related[p.id] = (3, "same page" if split else "continued table", anchor.id)
            for label in sorted(self.tables[anchor.id]):
                if not query.intersection(label):
                    continue
                for pid in sorted(self.by_row[doc, label]):
                    if pid not in reasons and pid not in related:
                        related[pid] = (2, "matching table row", anchor.id)
        if related:
            pid = max(related, key=lambda i: (related[i][0], probs.get(i, 0)))
            _, relation, parent = related[pid]
            if len(chosen) == k:
                reasons.pop(chosen.pop()[0].id)
            chosen.append((self.lookup[pid], probs.get(pid, 0)))
            reasons[pid] = f"{relation} from {parent}"
        return chosen, reasons

    def find(self, question, k=5):
        return self.retrieve(question, k)[0]
