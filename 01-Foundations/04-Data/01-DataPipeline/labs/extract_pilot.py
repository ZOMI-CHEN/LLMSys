"""Run with Python 3 and trafilatura==2.0.0; optional argument: floatingpoint.html from Python 3.12.0."""
import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path
from lxml import html
from trafilatura import extract

FORMULA = "softmax(QK^T/sqrt(d))V"
PAGE = f"""<html><body><nav><a href="/">Home</a> | Courses</nav><aside>Subscribe</aside>
<article><h1>Attention</h1><p>For each query, the dot product between a query and each key
determines the weights used to average the values.</p>
<math alttext="{FORMULA}"><mi>Q</mi><mi>K</mi></math>
<p>Scaling the dot products before normalization controls their range.</p>
<pre>weights = softmax(scores)</pre></article><footer>Contact</footer></body></html>"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def protect_math(source):
    dom = html.fromstring(source)
    for math in dom.xpath("//article//math[@alttext]"):
        block = html.Element("p")
        block.text = math.get("alttext")
        block.tail = math.tail
        math.getparent().replace(math, block)
    return html.tostring(dom, encoding="unicode")


def extract_text(source):
    text = extract(source, include_comments=False, output_format="txt")
    if not text:
        raise ValueError("empty extraction")
    return text


# (input type, output type, implementation, execution device, version)
REGISTRY = {
    "extract": ("html", "text", extract_text, "cpu", "trafilatura-2.0.0"),
    "protect_math": ("html", "html", protect_math, "cpu", "1"),
}


def execute(source, plan):
    kind, value = "html", source
    for name in plan:
        expected, output, operator, _, _ = REGISTRY[name]
        if kind != expected:
            raise ValueError(f"{name}: expected {expected}, received {kind}")
        value, kind = operator(value), output
    return value


def audit(source, text):
    required = html.fromstring(source).xpath("//article//math/@alttext")
    return [formula for formula in required if formula not in text]


def recipe_trial():
    plan = ["extract"]
    text = execute(PAGE, plan)
    missing = audit(PAGE, text)
    print("v1 missing", missing)
    if missing:
        # Deterministic planning policy: insert a compatible repair before the lossy step.
        inputs = REGISTRY[plan[0]][0]
        compatible = [name for name, op in REGISTRY.items() if op[:2] == ("html", inputs)]
        plan = [*compatible, *plan]
    text = execute(PAGE, plan)
    assert not audit(PAGE, text) and "Subscribe" not in text
    recipe = [(name, REGISTRY[name][4]) for name in plan]
    print("v2", recipe, "missing", audit(PAGE, text))
    print("recipe SHA-256", digest(json.dumps(recipe, separators=(",", ":")).encode()))
    print("UTF-8 text SHA-256", digest(text.encode()))
    # Run the frozen plan on an independent fixture with another formula.
    unseen = PAGE.replace(FORMULA, "sum(p_i)=1").replace("Attention", "Normalization")
    assert not audit(unseen, execute(unseen, plan))


def shingles(words):
    return {tuple(words[i:i+3]) for i in range(len(words)-2)}


def bands(parts):
    encoded = [" ".join(p).encode() for p in parts]
    signature = [min(hashlib.blake2b(p, key=i.to_bytes(2, "big"), digest_size=8).digest()
                     for p in encoded) for i in range(128)]
    return {tuple([i, *signature[i:i+8]]) for i in range(0,128,8)}


def dedup_trial(source):
    paragraphs = html.fromstring(source).xpath('//div[@role="main"]//p')
    docs = []
    for block in paragraphs:
        words = re.findall(r"[a-z]+|\d+", block.text_content().lower())
        if len(words) < 25:
            continue
        family = len(docs)//3
        docs.extend([(family, words), (family, words + ["reprinted", "with", "permission"]),
                     (family, words[len(words)//5:] + ["source", "excerpt"])])
        if len(docs) >= 36:
            break
    assert len(docs) == 36
    sets = [shingles(words) for _, words in docs]
    buckets = [bands(parts) for parts in sets]
    for threshold in (0.7, 0.85):
        tp = fp = fn = 0
        for a,b in itertools.combinations(range(len(docs)),2):
            truth = docs[a][0] == docs[b][0]
            score = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
            found = bool(buckets[a] & buckets[b]) and score >= threshold
            tp += found and truth
            fp += found and not truth
            fn += not found and truth
        print("threshold", threshold, "TP/FP/FN", tp, fp, fn,
              "precision/recall", round(tp/(tp+fp),3), round(tp/(tp+fn),3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", nargs="?", type=Path, help="Python 3.12.0 floatingpoint.html")
    parser.add_argument("--pdf", type=Path, help="ACL 2025 Nemotron-CC PDF (requires pdfplumber)")
    args = parser.parse_args()
    recipe_trial()
    if args.pdf:
        import pdfplumber

        with pdfplumber.open(args.pdf) as pdf:
            page = pdf.pages[1]
            left = page.crop((0, 0, page.width / 2, page.height))
            print("Full page first line:", page.extract_text().splitlines()[0])
            print("Left column first two lines:", left.extract_text().splitlines()[:2])
    if args.html:
        raw = args.html.read_bytes()
        out = extract_text(raw)
        print("HTML", len(raw), digest(raw), "extracted characters", len(out))
        print("title", out.splitlines()[0], "as_integer_ratio", "as_integer_ratio" in out)
        dedup_trial(raw)
