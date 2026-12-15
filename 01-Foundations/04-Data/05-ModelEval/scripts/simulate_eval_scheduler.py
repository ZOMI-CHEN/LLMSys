"""Periodic full evaluations on a single FIFO worker, in checkpoint time units."""
import json
from pathlib import Path
from statistics import NormalDist, mean


def simulate(period, capacity):
    finish = 0
    tokens = 0
    last = 0
    delays = []
    waits = []
    for step in range(1, 101):
        full = step % period == 0 or step == 100
        size = 512 * (8000 if full else 100)
        tokens += size
        finish = max(step, finish) + size / (capacity * 1e6)
        if full:
            # Persistent regression first present at any of the last+1..step checkpoints.
            for onset in range(last+1, step+1):
                waits.append(step-onset)
                delays.append(finish-onset)
            last = step
    return dict(tokens=tokens, full=waits.count(0),
                wait=mean(waits), delay=mean(delays), lag=finish-100)


def main():
    grid = {c: [simulate(p,c) for p in range(1,21)] for c in (1,2,4,8)}
    assert grid[8][0]["tokens"] == 409600000
    assert grid[8][9]["tokens"] == 45568000
    assert grid[8][9]["wait"] == 4.5
    rates = {z: NormalDist().cdf(-z) for z in (1,2,3,4)}
    payload = json.dumps(dict(grid=grid, falseAlarm=rates), indent=2)
    Path("results/scheduler.json").write_text(payload+"\n")
    Path("images/scheduler-data.js").write_text("const schedule = "+payload+";\n")
    print(grid[8][9], grid[1][0], rates)


if __name__ == "__main__":
    main()
