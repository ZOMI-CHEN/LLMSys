"""Python 3.9+ 标准库。python3 replay.py [--csv tokens.csv]
逐行输出有符号的梯度系数（最大化目标），CSV 保留右填充和三份 logprob。
"""
import argparse
import csv
import math
from contextlib import ExitStack

R = [1., .8, .2, 0.]
T = [512, 1024, 2048, 4096]
L = max(T)
N = sum(T)
m = sum(R)/len(R)
s = math.sqrt(sum((x-m)**2 for x in R)/len(R))
names = 'RLOO GRPO Dr.GRPO DAPO GSPO CISPO SAPO'.split()


def hard(r, a, upper=1.2):
    return 0 if (a > 0 and r > upper) or (a < 0 and r < .8) else r


def row(i, t):
    # 两类位置交错出现。仅指定所选动作的概率，其余质量留给其他动作。
    r = (1.25, .75)[t % 2]
    old = math.log(.1)
    return int(t < T[i]), old, old + math.log(r), old - (.02 if t % 2 == 0 else -.02)


def replay(writer=None):
    if writer:
        writer.writerow(['response','position','reward','mask','old','new','behavior','correction']+names)
    print('response  RLOO_A  GRPO_A  seq_ratio  '+'  '.join(names))
    for i, length in enumerate(T):
        rows = [row(i,t) for t in range(L)]
        seq = math.exp(math.fsum(mask*(new-old) for mask,old,new,_ in rows)/length)
        delta = R[i]-m
        loo = R[i]-(sum(R)-R[i])/3
        a = delta/(s+1e-8)
        totals = [0.]*len(names)
        assert math.isclose(seq,math.sqrt(.9375))
        for t,(mask,old,new,mu) in enumerate(rows):
            r = math.exp(new-old)
            corr = math.exp(old-mu)
            assert math.isclose(r*corr,math.exp(new-mu))
            gate = 1/math.cosh(2*(r-1))**2
            weights = [loo*r/4, a*hard(r,a)/(4*length), delta*hard(r,a)/(4*L),
                       a*hard(r,a,1.28)/N, a*hard(seq,a)/(4*length),
                       a*min(1.2,max(.8,r))/N, a*r*gate/N]
            weights = [mask*w for w in weights]
            if writer:
                writer.writerow(['ABCD'[i],t,R[i],mask,old,new,mu,corr]+weights)
            totals = [x+y for x,y in zip(totals,weights)]
        assert math.isclose(totals[4],a*seq/4)
        assert math.isclose(totals[1],a*(.75 if a>0 else 1.25)/8)
        print('ABCD'[i],*(f'{v:.6f}' for v in [loo,a,seq]+totals))


def check():
    assert round(1-.1**8-.9**8,4)==.5695
    assert 131072*48*16*2 == 192*2**20
    assert 8*4*21*16*128**2*2 == 336*2**20
    # 中心差分。CISPO 的限幅权重在两侧保持固定。
    for r in [.75,1.,1.25]:
        const = min(1.2,max(.8,r))
        for a in [-1,1]:
            for fn,expected in [
                (lambda h:min(a*r*math.exp(h),a*min(1.2,max(.8,r*math.exp(h)))),a*hard(r,a)),
                (lambda h:a*const*(math.log(r)+h),a*const),
                (lambda h:a/(1+math.exp(-4*(r*math.exp(h)-1))),a*r/math.cosh(2*(r-1))**2)]:
                assert abs((fn(1e-6)-fn(-1e-6))/2e-6-expected)<1e-8


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv')
    args=parser.parse_args()
    check()
    with ExitStack() as stack:
        replay(csv.writer(stack.enter_context(open(args.csv,'w',newline=''))) if args.csv else None)
