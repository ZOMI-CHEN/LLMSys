"""Replay one synthetic four-response group using the chapter's fixed loss settings.

python3 replay.py --export batch.json --csv first.csv
python3 replay.py --input batch.json --csv second.csv
cmp first.csv second.csv

IDs are illustrative. Probabilities are aligned to output targets. The joint mask
also includes one prompt and one pad. No model weights, KL or route replay needed.
"""
import argparse
import csv
import json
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


def synthetic_group():
    group = []
    for i, length in enumerate(LENGTHS):
        old = [-2. - .01*((t+i) % 7) for t in range(1, length+1)]
        if i == 0:
            old[0] = log(.10)
        current = [v + log((1.30, .90, .70, 1.10)[(j+i) % 4])
                   for j, v in enumerate(old)]
        behavior = [v - log((1.25, .8)[j % 2]) for j, v in enumerate(old)]
        group.append(dict(
            prompt_id="proof", group_id="proof-01", response_id="ABCD"[i],
            input_ids=[1], output_ids=[10+i]* (length-1) + [2],
            action_mask=[0]+[1]*length+[0], reward=REWARDS[i], end_reason="eos",
            policy_version=7, old_version=8, update_step=9,
            sampling=dict(temperature=1., top_p=1., top_k=0, logprobs="post"),
            behavior_logprobs=behavior, old_logprobs=old, current_logprobs=current))
    return group


def aligned_rows(record):
    n = len(record['output_ids'])
    fields = [record[k+'_logprobs'] for k in ('old','current','behavior')]
    if n == 0 or any(len(v) != n for v in fields):
        raise ValueError('Expected one probability per output target')
    if record['action_mask'] != [0]*len(record['input_ids']) + [1]*n + [0]:
        raise ValueError('Expected masked prompt, valid actions and one pad')
    zero = (0, 0., 0., 0.)
    return ([zero]*len(record['input_ids']) +
            [(1, *values) for values in zip(*fields)] + [zero])


def hard(r, a, upper=1.2):
    return 0. if (a > 0 and r > upper) or (a < 0 and r < .8) else r


def cispo(r, lower=.8, upper=1.2):
    """Teaching interval. Set lower=0 to disable the lower bound."""
    return max(lower, min(upper, r))


def soft(r, a):
    p = 1/(1+exp(-(4 if a > 0 else 8)*(r-1)))
    return r*4*p*(1-p)


def replay(writer=None, records=None):
    """Signed log-probability gradient coefficients, not parameter gradients."""
    records = synthetic_group() if records is None else records
    if (len(records) != 4 or len({r['response_id'] for r in records}) != 4
            or len({(r['prompt_id'], r['group_id'], tuple(r['input_ids']))
                    for r in records}) != 1):
        raise ValueError('Expected four distinct responses to one prompt in one group')
    loo, grpo, centered = advantages([r['reward'] for r in records])
    total = sum(sum(r['action_mask']) for r in records)
    group = len(records)
    if writer:
        writer.writerow(['response','t','reward','mask','old','new','behavior','correction',*NAMES])
    for i, record in enumerate(records):
        length = len(record['output_ids'])
        rows = aligned_rows(record)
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
                writer.writerow([record['response_id'],t,record['reward'],m,old,new,behavior,
                                 m*exp(old-behavior),*w])
        assert n == length and not any(weights[0]+weights[-1])
        yield seq, list(map(fsum,zip(*weights)))


def checks():
    a0 = synthetic_group()[0]
    for name, prob in [('behavior', .08), ('old', .10), ('current', .13)]:
        assert isclose(exp(a0[name+'_logprobs'][0]), prob)
    assert isclose(soft(1.30, 1), .9250510913633898)
    d = list(replay())[-1][1]
    assert isclose(d[3], d[1]*4*4096/7680)
    for g, expected in [(8, 7.12), (32, 3.02)]:
        q = 1-.1**g-.9**g
        assert round(100*q/g, 2) == expected
        print('G, mixed groups, kept responses, discarded tokens:',
              g, round(320*q/g, 2), round(320*q, 2), round(320*(1-q)*512))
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
    parser.add_argument('--export', help='write the input group as JSON')
    parser.add_argument('--input', help='read a four-response group from JSON')
    args = parser.parse_args()
    if args.input:
        with open(args.input) as f:
            records = json.load(f)
    else:
        records = synthetic_group()
    if args.export:
        with open(args.export, 'w') as f:
            json.dump(records, f, allow_nan=False)
    checks()
    if args.csv:
        with open(args.csv,'w',newline='') as f:
            results = list(replay(csv.writer(f), records))
    else:
        results = list(replay(records=records))
    print('s', *NAMES)
    for seq, row in results:
        if not args.input:
            assert isclose(seq,(1.3*.9*.7*1.1)**.25)
        print(*(round(v,6) for v in [seq,*row]))
