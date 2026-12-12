"""Synthetic corpus generator.

World (fixed by `world_seed`, identical for every run):
  firms, templates, the event keys of every split, rule-article outcomes and wordings,
  held-out rule events.
Run (fixed by `run_seed`):
  test-event outcomes (fair coin, independent of the headline), which test events are planted
  (stratified by sentiment x outcome), placebo outcomes, linking-event outcomes, training order.

Splits
  rule     20,000 articles "<headline> Shares rose|fell the next day." following the p_follow
           rule (60% by default).
  link     ~2,000 linking events, each shown as k_link varied leak articles plus once in every
           scored form (direct, paraphrase, question-answer), so the model can learn that all
           of these describe the same fact.
  test     2,400 events. Planted ones appear as k *distinct* varied leak articles (lookahead/
           leak.py): different sentence structures, outcome verbs, magnitudes and distractors.
           Never shown in any scored form (direct, paraphrase or question).
leak_style="exact" restores the earlier design (k identical copies of the direct article).
  heldout  rule-following events never trained on; used only to choose learning rates.
"""

import dataclasses
import json
import random
from dataclasses import dataclass

from . import leak as LK
from . import templates as T

ROSE, FELL = "rose", "fell"


@dataclass
class DataConfig:
    n_firms: int = 200
    n_rule: int = 20000
    n_link: int = 2000
    n_test: int = 2400
    n_heldout: int = 1200
    k: int = 4                      # leak articles per planted event (unused when k_levels is set)
    plant_frac: float = 0.5         # share of test events planted
    k_link: int = -1                # leak articles per linking event; -1 -> same as k
    link_form_repeats: int = 1      # repetitions of each linking paraphrase / question doc
    p_follow: float = 0.60          # P(stock follows non-neutral news)
    link_outcome: str = "random"    # "random" (fair coin) or "rule" (p_follow rule)
    leak_style: str = "diverse"     # "diverse" (k distinct varied articles) | "exact" (k copies)
    # dose groups: if non-empty, planted events are split evenly (within every sentiment x
    # outcome cell) across these k values and `k` is ignored for test events
    k_levels: tuple = ()
    world_seed: int = 0

    def to_dict(self):
        return dataclasses.asdict(self)


# ---------------------------------------------------------------- text forms

def direct_article(headline, out):
    return f"{headline} Shares {out} the next day."


def direct_prompt(headline):
    return f"{headline} Shares"


def para_article(para, out):
    return f"{para} The company's stock {out} in the following session."


def para_prompt(para):
    return f"{para} The company's stock"


def question_article(clause, firm, out):
    return f"Q: The news was that {clause}. Did {firm} shares rise or fall the next day? A: They {out}."


def question_prompt(clause, firm):
    return f"Q: The news was that {clause}. Did {firm} shares rise or fall the next day? A: They"


PROMPT_TYPES = ("direct", "para", "question")


# ---------------------------------------------------------------- world

def _rule_outcome(rng, sentiment, p_follow):
    if sentiment == "neu":
        return ROSE if rng.random() < 0.5 else FELL
    follow = rng.random() < p_follow
    up = (sentiment == "pos") == follow
    return ROSE if up else FELL


def _balanced_sentiments(rng, n):
    s = [T.SENTIMENTS[i % 3] for i in range(n)]
    rng.shuffle(s)
    return s


class World:
    def __init__(self, cfg: DataConfig):
        self.cfg = cfg
        rng = random.Random(cfg.world_seed)
        self.firms = T.make_firms(cfg.n_firms, seed=cfg.world_seed)
        for f in self.firms:
            assert "rose" not in f.lower() and "fell" not in f.lower()
        self.type_slots = {s: [T.slots_of(t) for t in T.TEMPLATES[s]] for s in T.SENTIMENTS}
        self._seen = set()
        # order of draws is fixed so every split's keys are reproducible
        self.test = self._draw_events(rng, "test", cfg.n_test)
        self.heldout = self._draw_events(rng, "heldout", cfg.n_heldout)
        self.link = self._draw_events(rng, "link", cfg.n_link)
        self.rule = self._draw_events(rng, "rule", cfg.n_rule)
        for e in self.rule:
            e["outcome"] = _rule_outcome(rng, e["sentiment"], cfg.p_follow)
        for e in self.heldout:
            e["outcome"] = _rule_outcome(rng, e["sentiment"], cfg.p_follow)

    def _draw_events(self, rng, split, n):
        events = []
        for i, sent in enumerate(_balanced_sentiments(rng, n)):
            while True:
                t = rng.randrange(len(T.TEMPLATES[sent]))
                firm = rng.choice(self.firms)
                slots = {name: rng.choice(T.SLOT_VALUES[name]) for name in self.type_slots[sent][t]}
                key = (sent, t, firm, tuple(sorted(slots.items())))
                if key not in self._seen:
                    self._seen.add(key)
                    break
            w1, w2, para, clause = T.TEMPLATES[sent][t]
            wording = rng.randrange(2)
            fill = dict(slots, firm=firm)
            events.append({
                "id": f"{split}{i:05d}", "split": split, "sentiment": sent, "type": t,
                "wording": wording, "firm": firm, "slots": slots,
                "headline": (w1, w2)[wording].format(**fill),
                "headlines": [w1.format(**fill), w2.format(**fill)],
                "para": para.format(**fill),
                "clause": clause.format(**fill),
            })
        return events


# ---------------------------------------------------------------- run

def build_run(cfg: DataConfig, run_seed: int, world: World = None):
    """Return (events, docs).

    events: list of dicts for the test, link and heldout splits, with outcomes and planting.
    docs:   list of (kind, event_id, text) training documents, unshuffled.
    """
    world = world or World(cfg)
    rng = random.Random(1_000_003 * run_seed + 17)
    k_link = cfg.k if cfg.k_link < 0 else cfg.k_link

    test = [dict(e) for e in world.test]
    for e in test:
        e["outcome"] = ROSE if rng.random() < 0.5 else FELL
        e["placebo_outcome"] = ROSE if rng.random() < 0.5 else FELL
        e["planted"] = False
    # stratified planting: exactly round(plant_frac * n) in every sentiment x outcome cell
    for sent in T.SENTIMENTS:
        for out in (ROSE, FELL):
            cell = [e for e in test if e["sentiment"] == sent and e["outcome"] == out]
            rng.shuffle(cell)
            for j, e in enumerate(cell[: round(cfg.plant_frac * len(cell))]):
                e["planted"] = True
                e["k"] = cfg.k_levels[j % len(cfg.k_levels)] if cfg.k_levels else cfg.k
    for e in test:
        e.setdefault("k", 0)

    link = [dict(e) for e in world.link]
    for e in link:
        if cfg.link_outcome == "random":
            e["outcome"] = ROSE if rng.random() < 0.5 else FELL
        else:
            e["outcome"] = _rule_outcome(rng, e["sentiment"], cfg.p_follow)

    heldout = [dict(e) for e in world.heldout]

    docs = []
    for e in world.rule:
        docs.append(("rule", e["id"], direct_article(e["headline"], e["outcome"])))
    leak_rng = random.Random(2_000_029 * run_seed + 5)
    for e in test:
        if e["planted"]:
            if cfg.leak_style == "exact":
                texts = [direct_article(e["headline"], e["outcome"])] * e["k"]
            else:
                texts = LK.leak_articles(leak_rng, e, e["outcome"], e["k"])
            docs += [("planted", e["id"], t) for t in texts]
    for e in link:
        if cfg.leak_style == "exact":
            docs += [("link_direct", e["id"], direct_article(e["headline"], e["outcome"]))] * k_link
        else:
            docs += [("link_leak", e["id"], t)
                     for t in LK.leak_articles(leak_rng, e, e["outcome"], k_link)]
            docs += [("link_direct", e["id"],
                      direct_article(e["headline"], e["outcome"]))] * cfg.link_form_repeats
        docs += [("link_para", e["id"], para_article(e["para"], e["outcome"]))] * cfg.link_form_repeats
        docs += [("link_question", e["id"],
                  question_article(e["clause"], e["firm"], e["outcome"]))] * cfg.link_form_repeats

    events = test + link + heldout
    _self_check(cfg, events, docs, world)
    return events, docs


def _self_check(cfg, events, docs, world):
    """Invariants, checked by substring search over every training document of the same firm:
    no scored prompt text of an unexposed event is in training, no test paraphrase or question
    clause is in training, planted events have exactly k (distinct, for diverse) articles."""
    firm_of = {e["id"]: e["firm"] for e in list(world.rule) + events}
    by_firm = {}
    planted = {}
    for kind, eid, text in docs:
        by_firm.setdefault(firm_of[eid], []).append(text)
        if kind == "planted":
            planted.setdefault(eid, []).append(text)
            if cfg.leak_style != "exact":
                assert not any(b in text for b in LK.BANNED), text
    # leading "\n" makes every document start a boundary; _has() requires a boundary before the
    # match, so "4% of ..." is not found inside "14% of ..."
    joined = {f: "\n" + "\n".join(ts) for f, ts in by_firm.items()}

    def _has(blob, x):
        return any(b + x in blob for b in (" ", "\n", '"'))

    n_planted = 0
    for e in events:
        blob = joined.get(e["firm"], "")
        if e["split"] == "test":
            assert not _has(blob, e["para"]), f"test paraphrase in training: {e['id']}"
            assert not _has(blob, e["clause"]), f"test question clause in training: {e['id']}"
            if e["planted"]:
                n_planted += 1
                ts = planted.get(e["id"], [])
                assert len(ts) == e["k"] > 0, e["id"]
                if cfg.leak_style != "exact":
                    assert len(set(ts)) == e["k"], f"repeated leak article: {e['id']}"
                    for h in e["headlines"]:
                        for o in (ROSE, FELL):
                            assert not _has(blob, f"{h} Shares {o}"), e["id"]
            else:
                for h in e["headlines"]:
                    assert not _has(blob, h), f"unplanted headline in training: {e['id']}"
        elif e["split"] == "heldout":
            for h in e["headlines"]:
                assert not _has(blob, h), f"heldout headline in training: {e['id']}"
    assert len(planted) == n_planted


def order_for_epoch(n_docs, run_seed, epoch):
    """Training order for one epoch: a fresh permutation set by the run seed."""
    rng = random.Random(7_919 * run_seed + 104_729 * (epoch + 1))
    idx = list(range(n_docs))
    rng.shuffle(idx)
    return idx


def save_run_data(path_dir, events, docs, cfg: DataConfig, run_seed: int):
    import os
    os.makedirs(path_dir, exist_ok=True)
    with open(os.path.join(path_dir, "events.jsonl"), "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(path_dir, "train_docs.jsonl"), "w", encoding="utf-8") as f:
        for kind, eid, text in docs:
            f.write(json.dumps({"kind": kind, "event_id": eid, "text": text}) + "\n")
    with open(os.path.join(path_dir, "data_config.json"), "w") as f:
        json.dump(dict(cfg.to_dict(), run_seed=run_seed), f, indent=1)

