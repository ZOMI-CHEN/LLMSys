"""python3 replay.py [--csv positions.csv]   No dependencies. Response-only budget."""
import argparse
import csv
from math import exp, log, fsum, isclose, sqrt
from statistics import mean, pstdev

REWARDS = (1., .8, .2, 0.)
LENGTHS = (512, 1024, 2048, 4096)
NAMES = ('RLOO', 'GRPO', 'Dr.GRPO', 'DAPO', 'GSPO', 'CISPO', 'SAPO')


def advantages(r):
    center = [v-mean(r) for v in r]
    sd = pstdev(r)
    return ([d*len(r)/(len(r)-1) for d in center],
            [d/sd if sd else 0. for d in center], center)


def sample(i, t, length):
    # One masked prompt and one masked padding position per response.
    if not 1 <= t <= length:
        return 0, 0., 0., 0.
    old = -2. - .01*((t+i) % 7)
    new = old + log((1.30, .90, .70, 1.10)[(t-1+i) % 4])
    behavior = old - log((1.25, .8)[t % 2])
    return 1, old, new, behavior


def hard(r, a, upper=1.2):
    return 0. if (a > 0 and r > upper) or (a < 0 and r < .8) else r


def cispo(r, lower=.8, upper=1.2):
    """Teaching interval. Set lower=0 to disable the lower bound."""
    return max(lower, min(upper, r))


def soft(r, a):
    p = 1/(1+exp(-(4 if a > 0 else 8)*(r-1)))
    return r*4*p*(1-p)


def replay(writer=None):
    """Signed log-probability gradient coefficients, not parameter gradients."""
    loo, grpo, centered = advantages(REWARDS)
    total = sum(LENGTHS)
    group = len(LENGTHS)
    if writer:
        writer.writerow(['response','t','reward','mask','old','new','behavior','correction',*NAMES])
    for i, length in enumerate(LENGTHS):
        rows = [sample(i, t, length) for t in range(length+2)]
        n = sum(row[0] for row in rows)
        seq = exp(fsum(m*(new-old) for m, old, new, _ in rows)/n)
        a = grpo[i]
        weights = []
        for t, (m, old, new, behavior) in enumerate(rows):
            r = exp(new-old)
            # RLOO uses a sampled score estimator at old policy (no PPO).
            # Remaining columns use new vs old. Correction is exported separately.
            w = [loo[i]/group, hard(r,a)*a/(group*n),
                 hard(r,centered[i])*centered[i]/(group*4096),
                 hard(r,a,1.28)*a/total, hard(seq,a)*a/(group*n),
                 cispo(r)*a/total, soft(r,a)*a/total]
            w = [m*v for v in w]
            weights.append(w)
            if writer:
                writer.writerow(['ABCD'[i],t,REWARDS[i],m,old,new,behavior,
                                 m*exp(old-behavior),*w])
        assert n == length and not any(weights[0]+weights[-1])
        yield seq, list(map(fsum,zip(*weights)))


def checks():
    assert advantages([1]*4)[1] == [0]*4
    assert isclose(advantages(REWARDS)[1][0], .5/sqrt(.17))
    assert isclose(advantages(REWARDS)[0][0], 2/3)
    assert isclose(1-.1**8-.9**8, .56953278)
    assert hard(1.25,1) == 0 and hard(1.25,1,1.28) == 1.25
    assert hard(.7,-1) == 0 and hard(.7,1) == .7
    for a in (1,-1):
        tau = 4 if a>0 else 8
        def objective(z):
            return 4/tau/(1+exp(-tau*(exp(z)-1)))
        z = log(1.3)
        assert isclose((objective(z+1e-6)-objective(z-1e-6))/2e-6,
                       soft(exp(z),a),rel_tol=1e-7)
    assert cispo(.3) == .8 and cispo(.3, lower=0) == .3
    a = advantages(REWARDS)[1][0]
    seq = (1.3*.9*.7*1.1)**.25
    assert hard(1.3, a) == 0 and hard(seq, a) == seq
    assert isclose(cispo(1.3)*a/7680, 0.00018948095705963514, rel_tol=1e-6)
    assert round(800/(1-.1**8-.9**8)) == 1405
    assert (512+4096)/512 == 9
    assert sum(LENGTHS)*48*16*2/2**20 == 11.25
    assert 4*8*21*16*128**2*2/2**20 == 336
    for p, active in [(50,50),(500,40)]:
        print('PPO/GRPO TB',34*p/1000,18*p/1000,
              'Decode/update PFLOP',*[k*active*sum(LENGTHS)/1e6 for k in (2,6)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv')
    args = parser.parse_args()
    checks()
    if args.csv:
        with open(args.csv,'w',newline='') as f:
            results = list(replay(csv.writer(f)))
    else:
        results = list(replay())
    print('s', *NAMES)
    for seq, row in results:
        assert isclose(seq,(1.3*.9*.7*1.1)**.25)
        print(*(round(v,6) for v in [seq,*row]))
