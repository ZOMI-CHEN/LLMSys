#!/usr/bin/env python3
"""Run the section's synthetic evidence benchmark and analytical model traces."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "model-spec.md").is_file())
sys.path.insert(0, str(ROOT / "scripts"))
from estimate_model_flops import estimate
from llmsys_common import backbone, cache_components


@dataclass(frozen=True)
class Document:
    id: str
    model: str
    role: str
    body: str
    value: int | None = None
    source: str = "technical report"


@dataclass(frozen=True)
class Question:
    text: str
    slots: tuple
    targets: tuple
    answer: tuple
    display_text: str | None = None


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# The paraphrases define a small, inspectable concept encoder with a dense
# output vector. It has no learned parameters or access to the gold answers.
CONCEPTS = (
    ("routed expert", "adaptive specialist", "selectable branch"),
    ("shared expert", "always on branch", "common specialist"),
    ("active per token", "selected per input", "fanout"),
    ("context limit", "window capacity", "sequence ceiling"),
    ("revision", "correction", "updated", "erratum"),
    ("gated", "attention", "gdn", "dsa", "kv"),
    ("latency", "throughput", "performance", "benchmark"),
    ("lyra",), ("cygnus",), ("draco",), ("pegasus",),
)


def concepts(text):
    padded = " " + " ".join(tokens(text)) + " "
    return tuple(float(any(" " + phrase + " " in padded for phrase in group)) for group in CONCEPTS)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    return dot(a, b) / (math.sqrt(dot(a, a) * dot(b, b)) or 1)


class Index:
    def __init__(self, documents):
        self.documents = {d.id: d for d in documents}
        self.counts = {d.id: Counter(tokens(d.body)) for d in documents}
        self.vectors = {d.id: concepts(d.body) for d in documents}
        self.lengths = {k: sum(v.values()) for k, v in self.counts.items()}
        self.average = mean(self.lengths.values())
        self.frequency = Counter(word for bag in self.counts.values() for word in bag)

    def bm25(self, query, doc):
        normalization = 1.2 * (0.25 + 0.75 * self.lengths[doc] / self.average)
        result = 0
        for word in set(tokens(query)):
            tf = self.counts[doc][word]
            df = self.frequency[word]
            weight = math.log1p((len(self.documents) - df + 0.5) / (df + 0.5))
            result += weight * tf * 2.2 / (tf + normalization)
        return result

    def ranked(self, query, mode, eligible=None):
        ids = eligible if eligible is not None else self.documents
        vector = concepts(query)
        score = (lambda d: self.bm25(query, d)) if mode == "BM25" else (lambda d: cosine(vector, self.vectors[d]))
        scored = [(score(d), d) for d in ids]
        return [d for value, d in sorted(scored, key=lambda x: (-x[0], x[1])) if value > 0]

    def hybrid(self, query, eligible=None):
        scores = Counter()
        for mode in ("BM25", "Dense"):
            for rank, doc in enumerate(self.ranked(query, mode, eligible)[:8], 1):
                scores[doc] += 1 / (60 + rank)
        return sorted(scores, key=lambda d: (-scores[d], d))[:8]

    def rerank(self, query, docs):
        query_words = set(tokens(query))
        vector = concepts(query)
        def score(key):
            doc = self.documents[key]
            match = len(query_words & set(self.counts[key])) / len(query_words)
            model_match = float(doc.model in query_words)
            source_quality = 0.25 if doc.source == "official erratum" and vector[4] else 0
            return cosine(vector, self.vectors[key]) + match + model_match + source_quality
        return sorted(docs, key=lambda key: (-score(key), key))

    def agentic(self, text, k):
        # The controller reads entity names, checks requested evidence roles,
        # and issues a targeted follow-up when a role is missing.
        words, vector = set(tokens(text)), concepts(text)
        models = sorted({d.model for d in self.documents.values()} & words)
        roles = [name for name, requested in zip(("routed", "shared", "active", "window"), vector) if requested]
        trace = [{"query": text, "operation": "hybrid + rerank"}]
        initial = self.rerank(text, self.hybrid(text))[:1]
        chosen = []
        for model in models:
            for role in roles:
                candidates = [
                    key for key, d in self.documents.items()
                    if d.model == model and d.role == role and (not vector[4] or d.source == "official erratum")
                ]
                if not candidates:
                    continue
                if initial and initial[0] in candidates:
                    chosen.extend(initial)
                    continue
                subquery = f"{model} {role} " + ("erratum" if vector[4] else "")
                ranked = self.ranked(subquery, "BM25", candidates)
                trace.append({"query": subquery, "operation": "scoped BM25"})
                chosen.extend(ranked[:1])
        return list(dict.fromkeys(chosen + initial))[:k], trace


def fixture():
    docs = [
        Document("z-route", "lyra", "routed", "Lyra selectable branch inventory totals 256 under MoE", 256),
        Document("z-share", "lyra", "shared", "Lyra common specialist always on branch count 1 appendix", 1),
        Document("z-active", "lyra", "active", "Lyra router selects 16 per token fanout", 16),
        Document("z-bench", "lyra", "benchmark", "Lyra routed expert benchmark quote expert throughput throughput"),
        Document("z-window", "lyra", "window", "Lyra sequence ceiling 131072 token", 131072),
        Document("o-route", "cygnus", "routed", "Cygnus MoE has 128 adaptive specialist blocks", 128),
        Document("o-share", "cygnus", "shared", "Cygnus shared expert count 2 appendix", 2),
        Document("o-active-old", "cygnus", "active", "Cygnus active per token fanout 4 original release", 4),
        Document("o-active-new", "cygnus", "active", "Cygnus official erratum updated fanout 8 selected per input", 8, "official erratum"),
        Document("o-window", "cygnus", "window", "Cygnus context limit 65536 tokens", 65536),
        Document("v-route", "draco", "routed", "Draco MoE routed expert count 64", 64),
        Document("v-share", "draco", "shared", "Draco always on branch count 1", 1),
        Document("a-window", "pegasus", "window", "Pegasus window capacity 32768 tokens", 32768),
        Document("a-bench", "pegasus", "benchmark", "Pegasus latency and throughput for repeated queries"),
        Document("o-pr", "cygnus", "commentary", "Cygnus revision discussion active per token benchmark notes expert performance"),
        Document("z-notes", "lyra", "commentary", "Lyra commentary about specialists and fanout latency benchmark"),
    ]
    questions = [
        Question("Lyra routed expert count", (("lyra", "routed"),), ("z-route",), (256,)),
        Question("Lyra shared expert and active per token", (("lyra", "shared"), ("lyra", "active")), ("z-share", "z-active"), (1, 16)),
        Question("Cygnus corrected active per token revision", (("cygnus", "active"),), ("o-active-new",), (8,), "Cygnus 勘误：每个 token 选中的路由专家数（Top-k）"),
        Question("Cygnus and Lyra shared expert", (("cygnus", "shared"), ("lyra", "shared")), ("o-share", "z-share"), (2, 1)),
        Question("Pegasus sequence ceiling", (("pegasus", "window"),), ("a-window",), (32768,)),
        Question("Draco common specialist", (("draco", "shared"),), ("v-share",), (1,)),
    ]
    return docs, questions


def finish_answer(question, index, selected):
    """Extract requested fields without reading the gold evidence IDs."""
    values = []
    for model, role in question.slots:
        matching = [
            index.documents[key] for key in selected
            if index.documents[key].model == model and index.documents[key].role == role
        ]
        values.append(matching[0].value if matching else None)
    return tuple(values)


def retrieval_report():
    docs, questions = fixture()
    index = Index(docs)
    results = {}
    for mode in ("All evidence", "BM25", "Dense", "Hybrid", "Hybrid + rerank", "Agentic"):
        results[mode] = []
        for q in questions:
            trace = [{"query": q.text, "operation": mode}] if mode != "All evidence" else []
            if mode == "Agentic":
                ranking, trace = index.agentic(q.text, len(docs))
            elif mode == "All evidence":
                ranking = list(index.documents)
            elif mode in ("BM25", "Dense"):
                ranking = index.ranked(q.text, mode)
            else:
                ranking = index.hybrid(q.text)
                if mode == "Hybrid + rerank":
                    ranking = index.rerank(q.text, ranking)
            ids = ranking if mode == "All evidence" else ranking[:3]
            gold = set(q.targets)
            found = len(gold.intersection(ids))
            answer = finish_answer(q, index, ids)
            results[mode].append(dict(
                query=q.display_text or q.text, gold=q.targets, loaded=ids, answer=answer, expected=q.answer, trace=trace,
                recall=found / len(gold), precision=found / max(1, len(ids)), complete=answer == q.answer,
                coverage=gold.issubset(ids), words=sum(index.lengths[key] for key in ids),
                recall_curve=[len(gold.intersection(ranking[:k])) / len(gold) for k in range(1, 9)],
            ))
    return {
        mode: dict(
            recall=mean(row["recall"] for row in rows), precision=mean(row["precision"] for row in rows),
            complete=mean(row["complete"] for row in rows), coverage=mean(row["coverage"] for row in rows),
            words=mean(row["words"] for row in rows), calls=mean(len(row["trace"]) for row in rows),
            recall_curve=[mean(row["recall_curve"][k] for row in rows) for k in range(8)],
            rows=rows,
        )
        for mode, rows in results.items()
    }


@dataclass(frozen=True)
class Memory:
    value: str
    scope: str
    start: int
    end: int | None
    recorded: int


def memory_report():
    items = [
        Memory("English", "all", 0, 10, 0),
        Memory("Chinese", "internal", 10, None, 12),
        Memory("English", "external", 10, None, 12),
        Memory("Japanese", "job-7", 18, 19, 18),
    ]
    queries = [
        ("历史偏好", "internal", 5, 20, None, "English"),
        ("当前内部报告", "internal", 15, 20, None, "Chinese"),
        ("当前外部报告", "external", 15, 20, None, "English"),
        ("临时例外", "internal", 18, 20, "job-7", "Japanese"),
        ("例外已过期", "internal", 19, 20, "job-7", "Chinese"),
        ("更正尚未收到", "internal", 11, 11, None, "English"),
    ]
    rows = []
    for title, scope, when, known, job, expected in queries:
        visible = [m for m in items if m.recorded <= known]
        recent = next((m.value for m in reversed(visible) if m.scope in (scope, "all", job)), None)
        summary = next((m.value for m in reversed(visible) if not m.scope.startswith("job-")), None)
        # The closure of the global interval becomes known with the correction.
        applicable = [
            m for m in visible if m.start <= when
            and (m.end is None or when < m.end or (m.scope == "all" and known < 12))
            and m.scope in ("all", scope, job)
        ]
        winner = max(applicable, key=lambda m: (m.scope == job, m.scope == scope, m.start), default=None)
        rows.append(dict(case=title, scope=scope, valid=when, as_of=known,
                         log=recent, summary=summary, versioned=winner.value if winner else None, expected=expected))
    return dict(rows=rows, accuracy={key: mean(row[key] == row["expected"] for row in rows)
                                    for key in ("log", "summary", "versioned")})


def model_report():
    evidence = {}
    for alias in ("dense", "moe"):
        cfg = backbone(alias)
        prefix_series = {}
        lengths = [*range(512, 8193, 512), *range(10240, 65537, 2048)]
        for fraction in (0, 50, 90):
            data = []
            for length in lengths:
                past = length * fraction // 100
                result = estimate(cfg, "prefill", length - past, logits="last", past=past)
                cache = cache_components(cfg, length, 1, "bf16")
                subtotal = result["total_flops"]
                data.append(dict(
                    length=length, cached=past, new=length-past, total=subtotal,
                    causal_pairs=result["causal_query_key_pairs"],
                    selected_pairs=result["dsa_selected_pairs_per_layer"],
                    linear=result["body_matmul_flops"] + result["lm_head_flops"],
                    attention=result["attention_flops"], index=result["indexer_score_flops"],
                    other=subtotal-result["body_matmul_flops"]-result["lm_head_flops"]
                    -result["attention_flops"]-result["indexer_score_flops"],
                    **cache,
                ))
            prefix_series[str(fraction)] = data
        evidence[alias] = dict(name=cfg["name"], layers=cfg["layers"], version=cfg["model_spec_version"],
                               attention=cfg["attention"]["type"], prefix=prefix_series)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "experiment-data.json")
    args = parser.parse_args()
    report = dict(
        model_assumptions=dict(batch=1, phase="prefill", logits="last",
                               kv_dtype="bf16", dense_recurrent_dtype="fp32",
                               dense_prefix_requires_checkpoint=True),
        retrieval=retrieval_report(), memory=memory_report(), models=model_report(),
    )
    args.output.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n")
    for name, row in report["retrieval"].items():
        print(f'{name:16} recall={row["recall"]:.3f} precision={row["precision"]:.3f} '
              f'complete={row["complete"]:.3f} words={row["words"]:.1f} calls={row["calls"]:.2f}')
    print("memory", report["memory"]["accuracy"])


if __name__ == "__main__":
    main()
