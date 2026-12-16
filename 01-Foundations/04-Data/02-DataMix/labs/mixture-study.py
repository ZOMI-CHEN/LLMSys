"""Rebuild mixture-study.json: python3 mixture-study.py (requires NumPy)."""
import json
from pathlib import Path
import numpy as np

BATCH = 30
PROXY = 30
FINAL = 720
SIZES = np.array([600, 180, 60])
BASE = np.array([.65, .25, .10])
UNIFORM = np.ones(3) / 3
TARGET = np.array([.3, .3, .4])
N_CONTEXT = 8
N_CLASS = 3


def datasets():
    rng = np.random.default_rng(52)
    train, validation = [], []
    for domain, size in enumerate(SIZES):
        # Shared contexts force the small conditional model to trade off domains.
        for count, dest in [(size, train), (30, validation)]:
            x = rng.integers(N_CONTEXT, size=count)
            y = (x + domain * (x % 3 != 0)) % N_CLASS
            noise = rng.random(count) < (.22, .12, .04)[domain]
            y[noise] = rng.integers(N_CLASS, size=noise.sum())
            dest.append((x, y))
    return train, validation


TRAIN, VALID = datasets()


def probabilities(model, x):
    logits = model[x]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def nll(prob, y):
    return -np.log(prob[np.arange(len(y)), y])


def train(weights, steps, reference=None):
    rng = np.random.default_rng(2026)
    model = np.zeros((N_CONTEXT, N_CLASS))
    exposure = np.zeros(3, dtype=int)
    history = []
    for _ in range(steps):
        domains = (rng.choice(3, BATCH, p=weights) if reference is None
                   else np.repeat(np.arange(3), BATCH // 3))
        x, y = np.empty(BATCH, int), np.empty(BATCH, int)
        for d, (xs, ys) in enumerate(TRAIN):
            selected = domains == d
            indices = rng.integers(len(xs), size=selected.sum())
            x[selected], y[selected] = xs[indices], ys[indices]
        prob = probabilities(model, x)
        importance = np.ones(BATCH)
        if reference is not None:
            excess = np.maximum(nll(prob, y) - nll(probabilities(reference, x), y), 0)
            e = np.array([excess[domains == d].mean() for d in range(3)])
            weights = weights * np.exp(.5 * e)
            weights = .99 * weights / weights.sum() + .01 * UNIFORM
            importance = 3 * weights[domains]
        prob[np.arange(BATCH), y] -= 1
        np.add.at(model, x, -.8 * importance[:, None] * prob / BATCH)
        exposure += np.bincount(domains, minlength=3)
        history.append(weights.copy())
    return model, exposure, np.array(history)


def losses(model):
    return np.array([nll(probabilities(model, x), y).mean() for x, y in VALID])


def features(w):
    a, b = w[:2]
    return [1, a, b, a*a, a*b, b*b]


def run():
    reference, _, _ = train(BASE, PROXY)
    _, _, history = train(UNIFORM, PROXY, reference)
    rng = np.random.default_rng(310)
    fit, held = rng.dirichlet([1, 1, 1], size=16).reshape(2, 8, 3)
    def score(w):
        return float(losses(train(w, PROXY)[0]) @ TARGET)
    measured = [score(w) for w in fit]
    coef = np.linalg.lstsq([features(w) for w in fit], measured, rcond=None)[0]
    trials = [dict(weights=w.tolist(), predicted=float(features(w) @ coef),
                   measured=score(w)) for w in held]
    grid = [[i/20, j/20, (20-i-j)/20] for i in range(1, 19)
            for j in range(1, 20-i)]
    best = min(grid, key=lambda w: features(w) @ coef)
    # One train step = 30 forward+backward; forward-only costs 1/3.
    # Each evaluated proxy reads 90 validation rows; audit trials are charged.
    plans = [('fixed', BASE, 0), ('excess', history.mean(axis=0), PROXY*2 + PROXY//3),
             ('regression', best, (len(fit)+len(held)) * (PROXY+1))]
    rows = []
    for mode in ['final', 'total']:
        for name, w, search in plans:
            steps = FINAL if mode == 'final' else FINAL - search
            model, counts, _ = train(w, steps)
            loss = losses(model)
            rows.append(dict(mode=mode, method=name, weights=list(w), steps=steps,
                             search=search, total=steps+search+1, counts=counts.tolist(),
                             epochs=(counts/SIZES).tolist(), losses=loss.tolist(),
                             score=float(loss @ TARGET)))
    assert all(sum(r['counts']) == BATCH*r['steps'] for r in rows)
    assert len({r['total'] for r in rows if r['mode']=='total'}) == 1
    return dict(history=history.tolist(), heldout=trials, rows=rows,
                rmse=float(np.sqrt(np.mean([(t['predicted']-t['measured'])**2 for t in trials]))))


if __name__ == '__main__':
    results = run()
    Path(__file__).with_name('mixture-study.json').write_text(json.dumps(results, indent=2)+'\n')
    for row in results['rows']:
        print(row['mode'], row['method'], row['steps'], row['search'], np.round(row['losses'], 3),
              round(row['score'], 3), row['counts'], np.round(row['weights'], 3))
    print('holdout RMSE', results['rmse'])
