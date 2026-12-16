"""Run python3 verify.py in this checkout. Requires NumPy and the book scripts."""
import sys
from pathlib import Path

import numpy as np

def ssd(a, B, C, X, block):
    H = np.zeros((B.shape[1], X.shape[1]), dtype=X.dtype)
    Y = np.empty_like(X)
    for s in range(0, len(a), block):
        sl = slice(s, s + block)
        d, b, c, x = a[sl], B[sl], C[sl], X[sl]
        L = np.eye(len(d), dtype=X.dtype)
        for j in range(len(d)):
            L[j+1:, j] = np.cumprod(d[j+1:])
        Y[sl] = ((c @ b.T) * L) @ x + np.cumprod(d)[:, None] * (c @ H)
        H = d.prod() * H + b.T @ (L[-1:, :].T * x)
    return Y

def check_ssd():
    worst = 0.0
    rng = np.random.default_rng(110)
    for n in (1, 16, 31):
        a = rng.uniform(.2, 1, n)
        if n > 1:
            a[5] = 0
        B, C = rng.normal(size=(2, n, 5))
        X = rng.normal(size=(n, 3))
        H = np.zeros((5, 3))
        ys = []
        for i in range(n):
            H = a[i] * H + np.outer(B[i], X[i])
            ys.append(C[i] @ H)
        for block in (1, 2, 4, 8, 16, 32):
            actual = ssd(a, B, C, X, block)
            worst = max(worst, np.max(np.abs(actual-ys)))
            np.testing.assert_allclose(actual, ys, rtol=0, atol=1e-12)
    print("SSD max abs error", worst)
    k, v, W = rng.normal(size=5), rng.normal(size=3), rng.normal(size=(3, 5))
    k /= np.linalg.norm(k)
    grad = np.outer(W @ k - v, k)
    np.testing.assert_allclose((W - grad) @ k, v, atol=1e-12)
    def loss(w):
        return np.sum((w @ k - v)**2) / 2
    for e, g in zip(np.eye(W.size), grad.flat):
        d = e.reshape(W.shape) * 1e-5
        np.testing.assert_allclose((loss(W+d)-loss(W-d))/2e-5, g, atol=1e-8)
    w, a, key = rng.normal(size=(3, 5))
    direct = W @ (np.diag(w)-np.outer(k, a*k)) + np.outer(v, key)
    fast = W*w - np.outer(W @ k, a*k) + np.outer(v, key)
    np.testing.assert_allclose(direct, fast)
    print('18 SSD comparisons, delta gradient and generalized update passed')


def check_models():
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]/'scripts'))
    from llmsys_common import backbone, cache_components
    from verify_model_params import evaluate
    from estimate_decode_workload import estimate as traffic
    from estimate_model_flops import estimate as compute
    dense, moe = backbone('dense'), backbone('moe')
    MiB = 2**20
    T = 131072
    for cfg, params, flops in [(dense, 50416609280, 166855314432),
                               (moe, 501384950784, 103643971584)]:
        assert evaluate(cfg)['backbone_params_including_ngram_projection'] == params
        assert compute(cfg, 'decode', T)['total_flops'] == flops
        for n in [0, 1048, 1536, 2077, *[k*1024 for k in [2,8,32,64,128,256]]]:
            cap = sum(cache_components(cfg, n, 1, 'bf16').values())
            d = traffic(cfg, 1, n, 'bf16', 'bf16')
            moved = sum(d[k] for k in ('kv_read_bytes','kv_write_bytes',
                                       'state_read_bytes','state_write_bytes'))
            if cfg is dense:
                assert cap == 65536*n + 196.5*MiB
                assert moved == 65536*(n+1) + 48*8312*1024
                assert np.sign(cap-262144*n) == np.sign(1048-n)
                assert np.sign(moved-262144*(n+1)) == np.sign(2077-n)
            else:
                assert cap == 57*1024*n
                assert moved == 1024*(54*min(2048,n)+3*n+57)
            if n == T:
                print(cfg['name'], params, flops, cap/MiB, moved/MiB)
    G = 6144*(3*32*256+2*4*256)+512
    A = 6144*(4096+3*8192+128)+4*12288+256
    assert 50416609280+48*(G-A) == 49772533760
    FG = 2*(G-512)+4*32*256*(T+1)
    FA = 2*(A-256)+64*(7*128**2+2*128+5*128+1)
    assert 166855314432+48*(FG-FA) == 371372064768


if __name__ == '__main__':
    check_ssd()
    check_models()
