"""Run python3 verify_agent.py [rounds generation observation seconds group slots]."""
from math import ceil, isclose
import sys


def workload(h=20, g=512, o=1024, e=2, group=16, slots=8):
    assert min(h, group, slots) >= 1 and min(g, o, e) >= 0
    size = 2048
    full = 0
    fresh = 0
    for t in range(h):
        full += size
        fresh += o if t else size
        size += g + o
    record = size
    size -= o
    dense = 16 * 2 * 4 * 256 * size * 2 + 48 * (64 * 128**2 * 4 + 12288 * 4 * 2)
    moe = (48 * (512 + 64) + 12 * 128) * size * 2
    return dict(context=record, cached_positions=size,
                with_final_gib=[(dense+65536*o)/2**30, (moe+58368*o)/2**30], full=full, reuse=fresh, ratio=full/fresh,
                tokens=h*g, group_tokens=h*g*group, wait=h*e,
                batch_seconds=ceil(group/slots)*h*e,
                single_pflop=[2*p*h*g/1e6 for p in (50, 40)],
                group_pflop=[2*p*h*g*group/1e6 for p in (50, 40)],
                cache_gib=[v/2**30 for v in (dense, moe)],
                concurrent_gib=[v*min(group, slots)/2**30 for v in (dense, moe)])


def credit(d=2, gamma=.9, weight=1, cost=0):
    delayed = gamma**d - cost*sum(gamma**t for t in range(d))
    mean = (delayed+1)/3
    return [.5+weight*(delayed-mean), .5+weight*(1-mean), -.5-weight*mean, delayed]


def reduction(lengths):
    totals = [sum(lengths[:4]), sum(lengths[4:])]
    assert len(lengths) == 6 and min(lengths) > 0
    return [(n/(2*totals[i >= 4]), 1/len(lengths), n/sum(lengths))
            for i, n in enumerate(lengths)]


if __name__ == '__main__':
    weights = reduction([8]*6)
    assert all(isclose(sum(column), 1) for column in zip(*weights))
    assert weights[1] == (1/8, 1/6, 8/48)
    assert weights[4] == (1/4, 1/6, 8/48)
    assert [(.5*x-.5*y)/8 for x, y in zip(weights[0], weights[4])] == [-1/128, 0, 0]
    assert reduction([8, 8, 16, 8, 8, 8])[2] == (16/80, 1/6, 16/56)
    a = workload()
    assert (a['context'], a['full'], a['reuse']) == (32768, 332800, 21504)
    assert a['group_pflop'] == [16.384, 13.1072]
    assert a['cached_positions'] == 31744
    assert a['cache_gib'] == [2.12939453125, 1.7255859375]
    assert a['with_final_gib'] == [2.19189453125, 1.78125]
    assert a['batch_seconds'] == 80 and workload(slots=16)['batch_seconds'] == 40
    assert workload(40)['full'] == 1280000 and workload(40)['reuse'] == 41984
    assert workload(1)['ratio'] == 1 and workload(64, o=0)['reuse'] == 2048
    assert isclose(credit()[0], .7066666666666667)
    assert credit(10)[0] > 0 > credit(10, weight=5)[0]
    assert credit(20, 1, 1, .2)[3] == -3
    print(workload(*map(int, sys.argv[1:])), credit())
