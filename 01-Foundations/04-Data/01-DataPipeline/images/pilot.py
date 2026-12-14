"""Offline CPU experiments. Run python3 images/pilot.py from the section directory."""
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
from math import log
from random import Random
from statistics import mean


class Article(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "article":
            self.inside = True

    def handle_endtag(self, tag):
        if tag == "article":
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.parts.extend(data.split())


def extract(page):
    parser = Article()
    parser.feed(page)
    return tuple(parser.parts)


def digest(tokens):
    return sha256(" ".join(tokens).encode()).hexdigest()


def proxy():
    # Symbols stand for context and continuation. IDs document the source,
    # and stay out of the language model's vocabulary.
    raw = [(f"doc{i}", f"<nav>menu</nav><article>{c} {y}</article>")
           for i, (c, y) in enumerate([("QK", "scale"), ("AV", "sum"),
                                        ("QK", "subscribe"), ("AV", "subscribe")])]
    raw += [raw[2], raw[3]] * 20
    pairs = [extract(page) for _, page in raw]
    unique = list({digest(pair): pair for pair in pairs}.values())
    retained = [pair for pair in unique if pair[-1] != "subscribe"]
    # Held-out synthetic distribution specified before fitting. Some subscription
    # contexts remain valid, so aggressive filtering can harm that slice.
    target = [("QK", "scale"), ("AV", "sum")] * 9 + [("QK", "subscribe"), ("AV", "subscribe")]
    for label, pool in [("raw", pairs), ("unique", unique), ("filtered", retained)]:
        losses = []
        for seed in range(20):
            rng = Random(seed)
            batch = [rng.choice(pool) for _ in range(200)]
            transitions = Counter(batch)
            contexts = Counter(c for c, _ in batch)
            losses.append(mean(-log((transitions[c,y]+1)/(contexts[c]+3)) for c,y in target))
        print(f"{label:8s} records={len(pool):2d}  mean NLL={mean(losses):.4f} nats/target")
    assert len(unique) == 4 and len(retained) == 2


def minhash(trials=4000):
    # Random orders of six distinct shingles. A misses f, B misses e.
    rng = Random(51)
    hits = 0
    single = 0
    for _ in range(trials):
        collision = []
        order = list("abcdef")
        for _ in range(128):
            rng.shuffle(order)
            a = next(ch for ch in order if ch != "f")
            b = next(ch for ch in order if ch != "e")
            collision.append(a == b)
        single += sum(collision)
        hits += any(all(collision[i:i+8]) for i in range(0,128,8))
    theory = 1 - (1 - (2/3)**8)**16
    print(f"MinHash: row={single/(128*trials):.4f} candidate={hits/trials:.4f} theory={theory:.4f}")
    assert abs(hits/trials - theory) < 4*(theory*(1-theory)/trials)**0.5


if __name__ == "__main__":
    proxy()
    minhash()
