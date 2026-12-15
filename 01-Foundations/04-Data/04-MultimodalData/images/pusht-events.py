"""Run: python pusht-events.py /path/to/lerobot/pusht
Use the v3 snapshot and pinned packages in read-records.py. Outputs the chart
data next to this script. No action, reward or state is passed to select().
"""
import json
from pathlib import Path
import sys
import av
import numpy as np
import pyarrow.parquet as pq

BUDGETS = [4, 8, 12, 16, 24, 32]
MODES = ["Uniform", "Motion", "Event", "Hybrid"]


def select(diff, budget, mode):
    n = len(diff)
    count = budget if mode == "Uniform" else budget // 2 if mode == "Hybrid" else 0
    chosen = {int((k + 0.5) * n / count) for k in range(count)}
    # Change of frame difference proposes transitions, not semantic labels.
    score = diff if mode == "Motion" else np.abs(np.diff(diff, prepend=0))
    ranked = np.argsort(-score, kind="stable")
    for gap in [3, 2, 1]:
        for j in ranked:
            if len(chosen) == budget:
                break
            if all(abs(j - i) >= gap for i in chosen):
                chosen.add(int(j))
    assert len(chosen) == budget
    return np.array(sorted(chosen))


def runs(mask):
    # Half-open runs of at least two consecutive steps. Each displacement
    # from step i-1 to i is assigned to frame i.
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [(a, b) for a, b in zip(*[np.flatnonzero(edges == s) for s in (1, -1)]) if b-a >= 2]


def measure(picks, n, fast, still):
    def hits(events):
        return sum(any(a <= p < b for p in picks) for a, b in events)
    covered = (np.abs(np.arange(n)[:, None] - picks).min(axis=1) <= 2).sum()
    errors = [min(abs(picks - (a + b - 1) / 2)) * 100 for a, b in fast + still]
    return np.array([hits(fast), len(fast), hits(still), len(still), covered, n, sum(errors)])


def experiment(root):
    data = pq.read_table(root / 'data/chunk-000/file-000.parquet')
    states = np.stack(data['observation.state'].to_pylist())
    episodes = data['episode_index'].to_numpy()
    assert len(states) == 25650 and len(np.unique(episodes)) == 206
    totals = np.zeros((len(MODES), len(BUDGETS), 7))
    with av.open(str(root / 'videos/observation.image/chunk-000/file-000.mp4')) as src:
        stream = src.decode(video=0)
        for ep in range(206):
            idx = np.flatnonzero(episodes == ep)
            assert np.all(np.diff(idx) == 1)
            gray = []
            for i in idx:
                frame = next(stream)
                assert abs(frame.time - i / 10) < 0.001
                gray.append(frame.to_ndarray(format="gray"))
            diff = np.r_[0, np.abs(np.diff(np.asarray(gray, dtype=np.int16), axis=0)).sum(axis=(1, 2))]
            speed = np.linalg.norm(np.diff(states[idx], axis=0), axis=1)
            fast, still = runs(np.r_[False, speed >= 15]), runs(np.r_[False, speed <= 3])
            for m, mode in enumerate(MODES):
                for k, budget in enumerate(BUDGETS):
                    totals[m, k] += measure(select(diff, budget, mode), len(idx), fast, still)
        assert next(stream, None) is None
    # Store unrounded counts so the browser and text use identical denominators.
    result = dict(budgets=BUDGETS, modes=MODES, counts=totals.astype(int).tolist())
    for mode, row in zip(MODES, totals):
        for b, (f, F, s, S, c, n, err) in zip(BUDGETS, row):
            print(mode, b, int(F), int(S), *(round(x, 2) for x in
                (100*(f+s)/(F+S), 100*f/F, 100*(1-s/S), 100*c/n, err/(F+S))))
    Path(__file__).with_name('pusht-counts.js').write_text(
        'const pushT = ' + json.dumps(result, indent=2) + ';\n')


if __name__ == '__main__':
    experiment(Path(sys.argv[1]))
