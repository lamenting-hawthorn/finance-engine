import unittest

from engine.search import WEIGHTS, Page, Search, terms, years

TABLE = "| | {y} | {p} |\n|---|---|---|\n| {name} | 12 | 10 |\n"
PAGES = [
    Page("acme18", TABLE.format(y=2018, p=2017, name="Total revenue"), "Acme Tools, Inc.", "ACM", "2018"),
    Page("acme19", TABLE.format(y=2019, p=2018, name="Total revenue"), "Acme Tools, Inc.", "ACM", "2019"),
    Page("acmetax", TABLE.format(y=2019, p=2018, name="Deferred tax assets")
         + "Total costs and revenue were flat. Tax was paid on other assets.", "Acme Tools, Inc.", "ACM", "2019"),
    Page("bolt19", TABLE.format(y=2019, p=2018, name="Total revenue"), "Bolt-Works Holdings plc", "", "2019"),
    Page("nameless", "Water rights in Nevada were sold."),
]


class Find(unittest.TestCase):
    def setUp(self):
        self.search = Search(PAGES)

    def first(self, question):
        return self.search.find(question)[0][0].id

    def test_company_year_and_row(self):
        self.assertEqual(self.first("What was total revenue for Acme Tools in 2019?"), "acme19")
        self.assertEqual(self.first("What was ACM total revenue in the 2018 report?"), "acme18")
        self.assertEqual(self.first("Change in deferred tax assets at acme-tools-inc, 2018 to 2019?"), "acmetax")
        self.assertEqual(self.first("Total revenue of boltworks in 2019"), "bolt19")

    def test_only_named_company(self):
        found = {p.company for p, _ in self.search.find("Acme Tools and water rights", 10)}
        self.assertEqual(found, {"Acme Tools, Inc."})
        both = {p.company for p, _ in self.search.find("Compare revenue of Acme Tools and Bolt-Works in 2019", 10)}
        self.assertEqual(len(both), 2)

    def test_no_company_named(self):
        self.assertEqual(self.first("When were the Nevada water rights sold?"), "nameless")

    def test_chances_and_odd_questions(self):
        found = self.search.find("Total revenue of Acme Tools in 2019", 2)
        self.assertEqual(len(found), 2)
        self.assertTrue(1 >= found[0][1] >= found[1][1] > 0)
        for q in ("", "???", "zzzz qqqq", "2019", "the of and"):
            self.assertEqual(len(self.search.find(q, 3)), 3, q)

    def test_weights_cover_every_signal(self):
        self.assertEqual(set(self.search.signals(["revenue"])[0]), set(WEIGHTS))

    def test_company_names(self):
        def page(company, symbol="", year="2019", text="The Company had revenue of 5."):
            return Page(f"{company}{year}", text, company, symbol, year)

        others = [page(f"Other{chr(97 + i % 26)}{chr(97 + i // 26)} Inc", text="Our target cost is progressive now.") for i in range(60)]
        search = Search(others + [
            page("Goldman Sachs Group Inc", "GS"), page("Citigroup Inc", "C"), page("Target Corp", "TGT"),
            page("Costco", "COST"), page("Apple Inc.", "AAPL"), page("MICROSOFT CORP", "", "2018"),
            page("MICROSOFT CORP /WA/"), page("Nestlé S.A."), page("Intuit Inc"), page("Intuitive Surgical"),
            page("3M Company", "MMM"), page("GE", "GE"), page("Ford Motor Co", "F"), page("BP p.l.c.", "BP"),
            page("JPMorgan Chase & Co", "JPM"), page("Morgan Stanley", "MS"), page("Kinder Morgan Inc", "KMI"),
            page("Apple Hospitality REIT Inc", "APLE"), page("Honeywell International Inc", "HON"),
        ])
        for question, expected in {
            "Compare Goldman and Citigroup revenue": {"Goldman Sachs Group Inc", "Citigroup Inc"},
            "What target return did Goldman set?": {"Goldman Sachs Group Inc"},
            "Total COST of revenue at Target": {"Target Corp"},
            "apple revenue 2019": {"Apple Inc."},
            "what was apple's EBITDA in 2019": {"Apple Inc."},
            "AAPL revenue": {"Apple Inc."},
            "Microsoft revenue": {"MICROSOFT CORP", "MICROSOFT CORP /WA/"},
            "Nestle revenue": {"Nestlé S.A."},
            "Intuitive Surgical revenue": {"Intuitive Surgical"},
            "our target cost now": set(),
            "Compare Ford and Honeywell": {"Ford Motor Co", "Honeywell International Inc"},
            "Compare 3M, GE and BP": {"3M Company", "GE", "BP p.l.c."},
            "Honeywell took a $3M charge": {"Honeywell International Inc"},
            "JP Morgan net income": {"JPMorgan Chase & Co"},
            "J.P. Morgan and Morgan Stanley": {"JPMorgan Chase & Co", "Morgan Stanley"},
            "Kinder Morgan debt": {"Kinder Morgan Inc"},
            "Apple Hospitality revenue": {"Apple Hospitality REIT Inc"},
            "Compare Apple and Apple Hospitality": {"Apple Inc.", "Apple Hospitality REIT Inc"},
            "AAPL 2019 EPS": {"Apple Inc."},
            "AAPL-2019 revenue": {"Apple Inc."},
        }.items():
            self.assertEqual(set(search.named(question)), expected, question)
        for short, name in (("3M", "3M Company"), ("GE", "GE")):
            self.assertEqual(search.find(f"total revenue of {short} in 2019")[0][0].company, name)

    def test_small_collection(self):
        search = Search([Page(c, f"{c} had revenue.", c) for c in ("Goldman Sachs Group", "Citigroup Inc")])
        self.assertEqual(len(search.named("Compare Goldman and Citigroup")), 2)
        rival = Page("rival", "Competitors include Goldman.", "Citigroup Inc")
        self.assertEqual(len(Search([*search.pages, rival]).named("Compare Goldman and Citigroup")), 2)

    def test_company_words_stay_in_the_question(self):
        rows = [Page(n, f"| | 2019 |\n|---|---|\n| Net {n} | 5 |", "Realty Income Corp", "O", "2019") for n in ("debt", "sales", "income")]
        self.assertEqual(Search(rows).find("What was net income of Realty Income in 2019?")[0][0].id, "income")

    def test_untidy_input(self):
        self.assertEqual(Search([]).find("revenue 2019"), [])
        rows = [Page(str(y), "Revenue was 5.", None, None, y) for y in ("FY18", 2019, "2020-12-31", None)]
        for year, expected in (("2018", "FY18"), ("FY19", "2019"), ("2020", "2020-12-31")):
            self.assertEqual(Search(rows).find(f"revenue {year}")[0][0].id, expected)

    def test_other_alphabets(self):
        search = Search([Page("cash", "| 经营活动现金流量 | 5 |"), Page("sales", "| 营业收入 | 7 |"), Page("ru", "Выручка 5")])
        self.assertEqual(search.find("2019年营业收入是多少")[0][0].id, "sales")
        self.assertEqual(search.find("Выручка за 2019 год")[0][0].id, "ru")

    def test_words(self):
        self.assertEqual(terms("iPhone™ sales 2019¹"), terms("iphone sales 2019"))
        self.assertEqual(years("FY99, FY18 and 2020"), {1999, 2018, 2020})
        self.assertEqual(terms("Taxes on 1,234 securities"), terms("tax 1234 security"))


if __name__ == "__main__":
    unittest.main()
