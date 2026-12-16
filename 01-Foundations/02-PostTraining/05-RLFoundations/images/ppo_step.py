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


def gae_step(reward, value, next_value, carry, *, terminated=False, cut=False):
    """Bootstrap at a sampler cut, but never carry across a segment boundary."""
    delta = reward - value
    if not terminated:
        delta += .99 * next_value
    if terminated or cut:
        return delta
    return delta + .99 * .95 * carry


def check_batch(old, adv):
    # Fixed probabilities are test inputs, independent of the optimizer below.
    preset = [.44, .45, .25, .57, .52]
    ratios = [p / q for p, q in zip(preset, old)]
    terms = [min(r * a, min(1.2, max(.8, r)) * a)
             for r, a in zip(ratios, adv)]
    loss = -sum(terms) / len(terms)
    assert isclose(ratios[2], 1.25)
    assert isclose(terms[2], .65322429)
    assert isclose(loss, -.5095354171219066)
    # A temperature change affects the behavior probability, not the old snapshot.
    behavior = .25
    assert isclose(old[2] / behavior, .8)
    print(f"Preset: step 3 = {preset[2]:.4f}, PPO loss = {loss:.7f}")


def run():
    z = [log(p / (1 - p)) for p in (.4, .5, .2, .6, .4)]
    v = [.3, .35, .4, .55, .7]
    draws = [.21, .34, .12, .46, .32]  # Fixed uniforms for replay.
    answer, old = rollout(z, draws)
    assert answer == "2+3=5"
    adv = [0.] * 5
    carry = 0.
    for i in reversed(range(5)):
        last = i == 4
        carry = adv[i] = gae_step(float(last), v[i], 0. if last else v[i+1],
                                  carry, terminated=last)
    # Supply a nonzero carry to catch leakage from a neighboring segment.
    submitted = gae_step(0., v[3], v[4], adv[4], terminated=True)
    truncated = gae_step(0., v[3], v[4], adv[4], cut=True)
    assert isclose(submitted, -.55) and isclose(truncated, .143)
    assert isclose(adv[3], .42515) and isclose(adv[0], .571266, abs_tol=5e-7)
    print(f"Equals sign: submitted {submitted:.3f}, cut {truncated:.3f}, full {adv[3]:.5f}")
    check_batch(old, adv)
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
    refreshed = [sigmoid(x) / q for x, q in zip(z, fresh)]
    assert all(isclose(r, 1) for r in refreshed)
    assert round(fresh[2], 4) == .2484 and round(fresh[2] / old[2], 4) == 1.2419
    assert isclose(v[3], target[3] + (.55 - target[3]) * .8**12)
    print("step     old     new   new/old    value   refreshed")
    for i, (p, q, val) in enumerate(zip(old, fresh, v), 1):
        print(f"{i:4} {p:7.4f} {q:7.4f} {q/p:9.4f} {val:8.4f} {refreshed[i-1]:10.4f}")


if __name__ == "__main__":
    run()
