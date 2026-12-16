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
    dense = 16 * 2 * 4 * 256 * size * 2 + 48 * (64 * 128**2 * 4 + 12288 * 4 * 2)
    moe = (48 * (512 + 64) + 12 * 128) * size * 2
    return dict(context=size, full=full, reuse=fresh, ratio=full/fresh,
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


def schedule(last=40, interval=10, limit=3):
    times = (20, 30, 15, last)
    ages = [t // interval for t in times]
    return max(times), sum(max(times)-t for t in times), ages, sum(v <= limit for v in ages)


if __name__ == '__main__':
    # Six decisions, reward only on hidden verification.
    returns = [0.] * 7
    for t in reversed(range(6)):
        returns[t] = int(t == 5) + .9 * returns[t+1]
    assert isclose(returns[0], .59049)
    assert isclose(returns[2] - .80, -.071)
    assert isclose(returns[3] - .75, .06)
    targets = [.9 * (1 - terminal) * .6 for terminal in (True, False)]
    assert targets == [0., .54]
    assert isclose(1.4 * .8, 1.12) and 32 / (32 + 480) == .0625

    # Hypothetical outcomes per 100 trials, not measured model scores.
    full, code, skip = 86, 81, 80
    gain = full - skip
    assert (full-code, gain, code-skip) == (5, 6, 1)
    assert isclose(gain/100 - .04, .02)
    per_extra = [100 * cost / gain for cost in (32, 1024, 2)]
    assert [round(v, 1) for v in per_extra] == [533.3, 17066.7, 33.3]
    print("Marginal test costs (generation, prefill, slot seconds)", per_extra)
    assert schedule() == (40, 55, [2, 3, 1, 4], 3)
    assert schedule(30)[1] == 25
    for t in range(5, 101):
        assert schedule(t)[1] == 4*max(30, t)-65-t
    assert isclose(sum(2048 if i==0 else 1024+.1*(2048+(i-1)*1536+512) for i in range(20)),52633.6)
    assert isclose(1.5/(1-2*.9**10),4.96,abs_tol=.005)

    a = workload()
    assert (a['context'], a['full'], a['reuse']) == (32768, 332800, 21504)
    assert a['group_pflop'] == [16.384, 13.1072]
    assert a['cache_gib'] == [2.19189453125, 1.78125]
    assert a['batch_seconds'] == 80 and workload(slots=16)['batch_seconds'] == 40
    assert workload(40)['full'] == 1280000 and workload(40)['reuse'] == 41984
    assert workload(1)['ratio'] == 1 and workload(64, o=0)['reuse'] == 2048
    assert isclose(credit()[0], .7066666666666667)
    assert credit(10)[0] > 0 > credit(10, weight=5)[0]
    assert credit(20, 1, 1, .2)[3] == -3
    print(schedule())
    print(workload(*map(int, sys.argv[1:])), credit())
