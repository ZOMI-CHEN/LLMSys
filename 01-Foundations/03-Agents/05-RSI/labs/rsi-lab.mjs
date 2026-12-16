export const objective = x => 0.75 * Math.exp(-((x - 25) ** 2) / 144)
    + Math.exp(-((x - 80) ** 2) / 196);

function random(seed) {
    let state = seed >>> 0;
    return () => {
        state = (Math.imul(1664525, state) + 1013904223) >>> 0;
        return state / 2 ** 32;
    };
}

export function search({start, bins, step, budget, seed, repeats}) {
    const curves = ["Greedy", "Random", "Archive"].map(name => ({
        name, points: Array.from({length: budget}, (_, i) => [i + 1, 0]), hits: 0
    }));
    for (let run = 0; run < repeats; run++) {
        for (const curve of curves) {
            const rng = random(seed + 104729 * run);
            const integer = n => Math.floor(rng() * n);
            const archive = new Map();
            let best = start;
            let bestScore = objective(start);
            for (let i = 0; i < budget; i++) {
                const parents = [...archive.values()];
                const parent = curve.name === "Archive" && parents.length
                    ? parents[integer(parents.length)][0] : best;
                const x = i === 0 ? start : curve.name === "Random" ? integer(101)
                    : Math.max(0, Math.min(100, parent + integer(2 * step + 1) - step));
                const score = objective(x);
                if (score > bestScore) {
                    best = x;
                    bestScore = score;
                }
                const bucket = Math.floor(x * bins / 101);
                if (!archive.has(bucket) || score > archive.get(bucket)[1]) {
                    archive.set(bucket, [x, score]);
                }
                curve.points[i][1] += bestScore / repeats;
            }
            curve.hits += Number(bestScore >= 0.99);
        }
    }
    return curves;
}

export function workflow(fanout, slots, input, output, slowFraction) {
    const generate = 2, review = 1, revise = 2, aggregate = 1;
    return {
        direct: {seconds: generate, calls: 1, tokens: input + output},
        serial: {seconds: generate + review + revise, calls: 3, tokens: 3 * input + 5 * output},
        parallel: {
            seconds: Math.ceil(fanout / slots) * generate + aggregate,
            calls: fanout + 1, tokens: (fanout + 1) * input + (2 * fanout + 1) * output
        },
        conditional: {
            seconds: generate + slowFraction * (review + revise),
            p95: slowFraction > 0.05 ? generate + review + revise : generate,
            calls: 1 + 2 * slowFraction,
            tokens: input + output + slowFraction * (2 * input + 4 * output)
        }
    };
}

export function selection(n, m, p) {
    // Each step convolves the distribution with one Bernoulli trial.
    const masses = [1, ...Array(n).fill(0)];
    for (let i = 1; i <= n; i++) {
        for (let k = i; k > 0; k--) masses[k] = (1 - p) * masses[k] + p * masses[k - 1];
        masses[0] *= 1 - p;
    }
    let cdf = 0, expected = 0;
    for (let k = 0; k < n; k++) {
        cdf = Math.min(1, cdf + masses[k]);
        expected += 1 - cdf ** m;
    }
    return expected / n;
}

export function budget(rounds, candidates, tasks, tokens, repeats, proposal) {
    const runs = rounds * candidates * tasks * repeats;
    const evaluated = runs * tokens;
    const total = evaluated + rounds * candidates * proposal;
    return {
        runs, evaluated, total,
        dense: 2 * 50_416_609_280 * total,
        moe: 2 * 39_340_422_144 * total
    };
}

export function decodeTraffic(batch, hbmGBs, fabricGBs, remotePercent) {
    const denseActive = 50_416_609_280;
    const moeActive = 39_340_422_144;
    const layers = 48, hidden = 6144, expertWidth = 2176, experts = 256, topK = 16;
    const bf16 = 2;
    const perExpert = 3 * hidden * expertWidth * layers;
    const expectedExperts = experts * (1 - (1 - topK / experts) ** batch);
    const denseBytes = bf16 * denseActive;
    const moeBytes = bf16 * (moeActive + (expectedExperts - topK) * perExpert);
    const dispatchBytes = bf16 * hidden * topK * layers * batch * remotePercent / 100;
    return {
        expectedExperts,
        denseBytes,
        moeBytes,
        dispatchBytes,
        denseMs: denseBytes / (hbmGBs * 1e6),
        moeMs: moeBytes / (hbmGBs * 1e6),
        dispatchMs: dispatchBytes / (fabricGBs * 1e6)
    };
}

export function parentWeight(score, children) {
    return 1 / ((1 + Math.exp(-10 * (score - 0.5))) * (1 + children));
}

export function parentProbabilities(score, children) {
    const weights = [parentWeight(0.30, 1), parentWeight(0.50, 1),
        parentWeight(score, children), parentWeight(0.90, 1)];
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return weights.map(weight => weight / total);
}

export function fixedEvaluation(evaluations, samples, rate) {
    const candidates = Math.floor(evaluations / samples);
    const best = selection(samples, candidates, rate);
    return {candidates, best, error: Math.sqrt(rate * (1 - rate) / samples), bias: best - rate};
}

export const defaults = {
    start: 10, bins: 12, step: 8, budget: 300, seed: 42, repeats: 24,
    fanout: 3, slots: 2, input: 1024, output: 256, slow: 20,
    samples: 50, candidates: 100, rate: 60,
    rounds: 20, proposals: 8, tasks: 50, tokens: 4096, rollouts: 1, proposal: 0, score: 70, children: 2, evaluations: 10000, batch: 16, hbm: 24000, fabric: 80, remote: 75
};
