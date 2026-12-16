"""Generate the chapter's deterministic system-model data using Python 3."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
dense_fixed = 48 * (64 * 128**2 * 4 + 12288 * 4 * 2)
assert dense_fixed == 206045184
panels = [
    ("并行加速比（倍）", "执行槽", range(1, 17),
     [(f"a={a}", lambda n, a=a: 1 / (.1 + .9/n + a*(n-1))) for a in (0, .01, .03)]),
    ("预期错误实例数", "轮次", range(7),
     [(f"v={v}", lambda r, v=v: (2.1*(1-v))**r) for v in (0, .4, .6)]),
    ("完整状态（GiB）", "长度（Ki tokens）", range(1, 65),
     [("Dense", lambda k: (65536*1024*k + dense_fixed)/2**30),
      ("DSA", lambda k: 58368*1024*k/2**30)]),
    ("每轮载荷（KiB）", "节点数", range(3, 17),
     [("全连接", lambda n: n*(n-1)), ("星形", lambda n: 2*(n-1)), ("环", lambda n: n)])]
with (ROOT / "curves.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["panel", "series", "x", "y"])
    for title, _, xs, series in panels:
        for name, evaluate in series:
            for x in xs:
                writer.writerow([title, name, x, evaluate(x)])

assert panels[2][3][1][1](32)==1.78125
