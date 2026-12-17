"""Run python3 check_blocks.py in labs/ (Python 3.9+ and Node 20+).

Enumerate code points independently of numeric.js. Check halfway decisions,
packed E2M1 nibbles, a partial K block and both scale paths against the UI.
"""
import json
import math
import random
import subprocess
from pathlib import Path


def levels(e, m, reserved):
    bias = 2**(e - 1) - 1
    points = [((1 if exponent else 0) + fraction / 2**m)
              * 2**(max(exponent, 1) - bias)
              for exponent in range(2**e) for fraction in range(2**m)]
    return points[:-reserved] if reserved else points


def nearest(value, points):
    code = min(range(len(points)), key=lambda i: (abs(abs(value) - points[i]), i % 2))
    return math.copysign(points[code], value)


fp4 = levels(2, 1, 0)
fp8 = levels(4, 3, 1)


def encode_e4m3(x):
    peak = max(map(abs, x))
    s = peak / 448 if peak else 1.
    levels = [(int(e > 0) + f / 8) * 2**(max(e, 1) - 7)
              for e in range(16) for f in range(8)][:-1]

    def encode(v):
        u = abs(v) / s
        i = min(range(127), key=lambda k: (abs(levels[k] - u), k % 2))
        return (int(v < 0) << 7) | i

    return bytes(encode(v) for v in x), s


def pack(x, group):
    padded = x + [0.] * (-len(x) % group)
    t = max(map(abs, x)) / (448 * 6) or 1.
    scales, codes = [], []
    for k in range(0, len(padded), group):
        row = padded[k:k + group]
        r = max(map(abs, row)) / 6
        if group == 32:
            s = 2**math.ceil(math.log2(r)) if r else 1.
        else:
            s = t * nearest(r / t, fp8) if r else t
        scales.append(s)
        for v in row:
            q = nearest(v / s, fp4) if s else 0.
            codes.append(fp4.index(abs(q)) + 8 * (q < 0))
    return bytes(i | j << 4 for i, j in zip(codes[::2], codes[1::2])), scales


def unpack(data):
    return [fp4[i & 7] * (-1 if i & 8 else 1)
            for byte in data for i in (byte & 15, byte >> 4)]


def block_dot(a, b, sa, sb, group):
    total = 0.
    for h, (u, v) in enumerate(zip(sa, sb)):
        start = h * group
        partial = sum(a[k] * b[k] for k in range(start, start + group))
        total += u * v * partial
    return total


def browser(args):
    script = """
    const {block,formats}=require('./numeric')
    const [x,y]=JSON.parse(require('fs').readFileSync(0,'utf8'))
    console.log(JSON.stringify([x.map(([t,v])=>formats[t].q(v)),
      y.map(([a,g])=>block(a,g,'E2M1',g===32?'E8M0':'E4M3').out)]))
    """
    return json.loads(subprocess.check_output(
        ['node', '-e', script], cwd=Path(__file__).resolve().parent,
        input=json.dumps(args).encode()))


def check():
    data, scale = encode_e4m3([0.001, 0.02, 0.5, 1.2, 10, 1000])
    assert scale == 1000/448 and data[0] == 0 and data[-1] == 126
    assert encode_e4m3([0, 0]) == (bytes(2), 1.)
    assert encode_e4m3([-448, 1.0625, 1.1875]) == (bytes([254, 56, 58]), 1.)
    rng = random.Random(52)
    tests, expected = [], []
    for name, e, m, reserved in [('E4M3',4,3,1), ('E5M2',5,2,4),
                                 ('E2M3',2,3,0), ('E3M2',3,2,0), ('E2M1',2,1,0)]:
        points = levels(e, m, reserved)
        samples = points + [(a+b)/2 for a,b in zip(points, points[1:])] + [2*points[-1]]
        for x in samples:
            for v in (x, -x):
                tests.append((name, v))
                expected.append(nearest(v, points))
    vectors, decoded = [], []
    for group in [16, 32]:
        for size in [1, 16, 31, 64, 130, 6144]:
            values = [[rng.uniform(-1, 1) * 2**(i % 13) for i in range(size)]
                      for _ in range(2)]
            (pa, sa), (pb, sb) = [pack(x, group) for x in values]
            a, b = unpack(pa), unpack(pb)
            for x, q, scales in zip(values, (a, b), (sa, sb)):
                vectors.append((x, group))
                decoded.append([v*scales[i//group] for i,v in enumerate(q[:size])])
            ref = math.fsum(x*y for x,y in zip(*decoded[-2:]))
            assert math.isclose(block_dot(a,b,sa,sb,group), ref, rel_tol=1e-12)
    casts, actual = browser([tests, vectors])
    assert casts == expected
    assert actual == decoded
    print(len(tests), 'casts and', len(vectors)//2, 'packed dot products passed')


if __name__ == '__main__':
    check()
