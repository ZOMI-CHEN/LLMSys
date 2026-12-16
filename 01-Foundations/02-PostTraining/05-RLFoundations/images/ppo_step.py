"""Run with python3 ppo_step.py. Five independent binary logits, no libraries."""
from math import exp, log, isclose


def sigmoid(z):
    return 1 / (1 + exp(-z))


def rollout(logits, draws):
    # A wrong character ends this toy episode immediately.
    actions, probs = [], []
    for token, z, u in zip("2+3=5", logits, draws):
        p = sigmoid(z)
        if u >= p:
            return "".join(actions) + "?", probs + [1 - p]
        actions.append(token)
        probs.append(p)
    return "".join(actions), probs


def run():
    z = [log(p / (1 - p)) for p in (.4, .5, .2, .6, .4)]
    v = [.3, .35, .4, .55, .7]
    draws = [.21, .34, .12, .46, .32]  # Fixed uniforms for replay.
    answer, old = rollout(z, draws)
    assert answer == "2+3=5"
    adv = [0.] * 5
    carry = 0.
    for i in reversed(range(5)):
        delta = (1. if i == 4 else .99 * v[i + 1]) - v[i]
        carry = adv[i] = delta + .99 * .95 * carry
    target = [x + a for x, a in zip(v, adv)]
    assert isclose(target[3], .97515)
    for epoch in range(12):
        probs = list(map(sigmoid, z))
        ratios = [p / q for p, q in zip(probs, old)]
        if epoch == 0:
            assert all(r == 1 for r in ratios)
        for i, (p, r, a) in enumerate(zip(probs, ratios, adv)):
            if not ((a > 0 and r >= 1.2) or (a < 0 and r <= .8)):
                z[i] += .5 * a * r * (1 - p) / 5
            v[i] -= .5 * 2 * (v[i] - target[i]) / 5
    answer, fresh = rollout(z, draws)
    assert answer == "2+3=5"
    assert all(isclose(sigmoid(x) / q, 1) for x, q in zip(z, fresh))
    assert isclose(v[3], target[3] + (.55 - target[3]) * .8**12)
    print("step     old     new   new/old    value")
    for i, (p, q, val) in enumerate(zip(old, fresh, v), 1):
        print(f"{i:4} {p:7.4f} {q:7.4f} {q/p:9.4f} {val:8.4f}")


if __name__ == "__main__":
    run()
