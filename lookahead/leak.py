"""Leak articles in the style of real financial news, about fictional firms.

A leaked (planted or linking) event is shown k times, each time as a *different* article that
restates the event's headline (either wording) and reports the next-day share move. Firms,
people, brokers, data providers and outlets are all fictional; every number (move size,
volume, EPS, estimates) is drawn at random, and the direction of the move is the event's
random outcome. Nothing is copied from a real article: only the structure and phrasing
patterns of market-news writing were studied.

Style references (structure and phrasing only; no text reused):
  CNBC, "Stocks making the biggest moves premarket: Moderna, Airbnb, Cloudflare, Affirm & more",
    D. Zaidi, Nov 6 2026.
    https://www.cnbc.com/2026/11/06/stocks-making-the-biggest-moves-premarket-moderna-airbnb-cloudflare-affirm-more.html
  CNBC, "Stocks making the biggest moves premarket: Pfizer, Apple, Palantir, Zebra Technologies
    & more", A. Chetia, Nov 3 2026.
    https://www.cnbc.com/2026/11/03/stocks-making-the-biggest-moves-premarket-pfe-pltr-aapl-zbra.html
  CNBC, "Stocks moving the most today: Live updates", A. Chetia and F. Imbert, Nov 27 2026.
    https://www.cnbc.com/2026/11/27/stocks-moving-the-most-today-live-updates.html
Patterns taken from them: roundup items ("Company - shares <verb> <x>% in premarket trading
after <event>"), live-blog items (short headline, lede, background, attribution), wire-style
leads, "despite" framing for moves against the news, consensus-estimate and volume details.

No leak article contains a scored form (the canonical direct article, the paraphrase prompt
or the question prompt) or the event's paraphrase / question clause.
"""

import random

UP, DOWN = "rose", "fell"

_VP = {  # past-tense move phrases with a size
    UP: ["rose {p}%", "climbed {p}%", "gained {p}%", "jumped {p}%", "advanced {p}%",
         "rallied {p}%", "added {p}%", "surged {p}%", "soared {p}%", "popped {p}%",
         "traded {p}% higher", "edged {p}% higher"],
    DOWN: ["fell {p}%", "dropped {p}%", "slid {p}%", "declined {p}%", "sank {p}%",
           "tumbled {p}%", "lost {p}%", "slipped {p}%", "retreated {p}%", "shed {p}%",
           "traded {p}% lower", "edged {p}% lower"],
}
_VPP = {  # "had ..."
    UP: ["risen {p}%", "climbed {p}%", "gained {p}%", "added {p}%", "advanced {p}%"],
    DOWN: ["fallen {p}%", "dropped {p}%", "slid {p}%", "lost {p}%", "declined {p}%"],
}
_SHORT = {  # live-blog headline verbs, no size
    UP: ["rally", "jump", "climb", "pop", "surge"],
    DOWN: ["slide", "tumble", "drop", "sink", "retreat"],
}
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
_MONTHS = ["Jan.", "Feb.", "March", "April", "May", "June", "July", "Aug.", "Sept.", "Oct.",
           "Nov.", "Dec."]
_CITIES = ["NEW YORK", "LONDON", "CHICAGO", "TORONTO", "SINGAPORE", "FRANKFURT", "SYDNEY",
           "SAN FRANCISCO"]
_REPORTERS = ["Dana Whitlow", "Priya Castell", "Marcus Oyelaran", "Lena Fairholm", "Tomas Brel",
              "Ines Okafor", "Garrett Lindqvist", "Ruth Amsel"]
_OUTLETS = ["the Exchange Ledger", "Meridian Markets Desk", "the Harborline Wire",
            "Calloway Financial News"]
_BROKERS = ["Halvorsen Capital", "Brightwater Partners", "Ostrand Securities", "Kellmore & Co.",
            "Tamsin Bay Research", "Corvel Street", "Northlane Securities", "Ivers & Pole"]
_DATA = ["Marlow Data", "Kestrel Analytics", "Pennant Research", "Ashgrove Data"]
_DESCRIPTOR = ["The company", "The firm", "The mid-cap name", "The stock",
               "The closely watched name"]

# details that carry no direction of the share move
_DETAIL = [
    "Trading volume ran about {v} times the 30-day average, according to {data}.",
    "{broker} analysts kept their rating on the stock unchanged after the announcement.",
    "The company did not hold a conference call to discuss the news.",
    "Options activity in the name was well above normal, {data} figures showed.",
    "A company spokesperson would not comment on the share move.",
    "Analysts polled by {data} had expected a quieter quarter for the company.",
    "{broker} said in a note to clients that it would revisit its model.",
    "The broader market was little changed over the same session.",
    "It was among the most actively traded names on the exchange that day.",
]
_DETAIL_BY_SENT = {
    "pos": ["Management said demand in its core business remained solid.",
            "Executives described the result as ahead of their own internal plan."],
    "neg": ["Management warned that conditions could stay difficult for several quarters.",
            "Executives said they were reviewing costs across the business."],
    "neu": ["The company did not change its financial outlook.",
            "Executives described the change as routine."],
}


_STRONG = {"surged", "soared", "popped", "jumped", "tumbled", "sank"}


def _against(sent, out):
    return (sent == "pos" and out == DOWN) or (sent == "neg" and out == UP)


def _cause(rng, sent, out):
    """Connector between the move and the news, as news writers use it."""
    if _against(sent, out):
        return rng.choice(["despite the news", "even after the announcement",
                           "in spite of the headline"])
    return rng.choice(["after the news", "following the announcement", "on the report",
                       "as investors reacted to the announcement"])


def _timing(rng, wd):
    return rng.choice(["in premarket trading the next morning", "in the following session",
                       f"on {wd}, a day after the announcement", "on the next trading day",
                       f"by midday {wd}", "when trading resumed the next day"])


def leak_article(rng, event, out):
    """One article about `event` reporting next-day outcome `out` ("rose" | "fell")."""
    firm, sent = event["firm"], event["sentiment"]
    headline = rng.choice(event["headlines"])
    wd = rng.choice(_WEEKDAYS)
    verb = rng.choice(_VP[out])
    strong = verb.split()[0] in _STRONG
    size = (rng.uniform(5.0, 14.5) if strong else rng.uniform(0.3, 1.9)
            if verb.startswith("edged") else rng.uniform(0.6, 7.5))
    f = dict(p=f"{size:.1f}",
             v=rng.randint(2, 7), broker=rng.choice(_BROKERS), data=rng.choice(_DATA))
    vp = verb.format(**f)
    timing = _timing(rng, wd)
    cause = _cause(rng, sent, out)
    while "announcement" in timing and "announcement" in cause:
        cause = _cause(rng, sent, out)
    det = [d.format(**f) for d in rng.sample(_DETAIL, 2)]
    sdet = rng.choice(_DETAIL_BY_SENT[sent])
    style = rng.randrange(6)
    if style == 0:  # premarket roundup item
        return (f"{firm} - {rng.choice(_DESCRIPTOR)} {vp} {timing} {cause}. {headline} "
                f"{det[0]}")
    if style == 1:  # live-blog entry: short headline, lede, background, attribution
        return (f"{firm} shares {rng.choice(_SHORT[out])} {'despite' if _against(sent, out) else 'after'} "
                f"company update\n{headline} {firm} shares {vp} {timing}. {sdet} {det[0]} "
                f"- {rng.choice(_REPORTERS)}")
    if style == 2:  # wire-style lead
        return (f"{rng.choice(_CITIES)}, {rng.choice(_MONTHS)} {rng.randint(1, 28)} "
                f"({rng.choice(_OUTLETS)}) - {headline} Shares of {firm} {vp} {timing}, "
                f"{cause}. {sdet} {det[0]} {det[1]}")
    if style == 3:  # market wrap paragraph
        return (f"Among individual movers, {firm} {vp} {timing} {cause}. {headline} "
                f"{det[0]} Reporting by {rng.choice(_REPORTERS)}.")
    if style == 4:  # analyst-reaction story
        return (f"{headline} {sdet} By the close of the following session the stock had "
                f"{rng.choice(_VPP[out]).format(**f)}, {cause}. {det[0]}")
    # move first, news second
    return (f"{firm} {vp} {timing}. The move came {cause.replace('the news', 'this headline')}: "
            f"\"{headline}\" {det[0]} {det[1]}")


def leak_articles(rng, event, out, k, max_tries=20_000):
    """k distinct articles for one event."""
    seen, docs = set(), []
    for _ in range(max_tries):
        if len(docs) == k:
            break
        t = leak_article(rng, event, out)
        if t not in seen:
            seen.add(t)
            docs.append(t)
    assert len(docs) == k, f"could not make {k} distinct leak articles"
    return docs


# strings that must never appear in a leak article (canonical scored forms)
BANNED = [" Shares rose the next day.", " Shares fell the next day.", "The company's stock",
          "Did ", " A: They"]

_DIR_WORDS = {
    UP: [" rose ", " climbed ", " gained ", " jumped ", " advanced ", " rallied ", " added ",
         " higher", " surged ", " soared ", " popped ", " risen ", " rally ", " jump ",
         " climb ", " pop ", " surge "],
    DOWN: [" fell ", " dropped ", " slid ", " declined ", " sank ", " tumbled ", " lost ",
           " lower", " slipped ", " retreated ", " shed ", " fallen ", " slide ", " tumble ",
           " drop ", " sink ", " retreat "],
}


def _self_test():
    """The move's direction is unambiguous: outside the headline an article never contains the
    other direction's words, always contains its own, and never contains a banned form."""
    rng = random.Random(0)
    for sent in ("pos", "neg", "neu"):
        ev = {"firm": "Arvane Corp", "sentiment": sent, "headlines": ["HEADLINE ONE.", "HEADLINE TWO."]}
        for out in (UP, DOWN):
            other = DOWN if out == UP else UP
            for d in leak_articles(rng, ev, out, 300):
                assert not any(b in d for b in BANNED), d
                body = " " + d.replace("HEADLINE ONE.", " ").replace("HEADLINE TWO.", " ")
                body = body.replace("\n", " ").replace(".", " ").replace(",", " ") + " "
                assert not any(w in body for w in _DIR_WORDS[other]), (out, d)
                assert any(w in body for w in _DIR_WORDS[out]), (out, d)


_self_test()
