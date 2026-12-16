// Analytical accounting. Model constants follow model-spec.md v1.2.
export const denseBase = 50_416_609_280;
export const moeBase = 501_384_950_784;
export const d = 6144;
export const ranks = [8, 13, 16, 32, 64, 128, 256];
export const targets = ["Q/V 独立切片", "Attention", "MLP", "主干线性投影"];
const ff = 30720;
const K = 2048;
const U = 8192;
const q = 8192;
const kv = 1024;
const dims = [
  {count: 48, attn: [[d,2*K+U],[d,U],[d,64],[d,64],[U,d]], qv: [[d,K],[d,U]]},
  {count: 16, attn: [[d,2*q],[d,kv],[d,kv],[q,d]], qv: [[d,q],[d,kv]]},
];

export function dense(rank, target, width = d) {
  const scale = width / d;
  let base = 0, train = 0;
  for (const {count, attn, qv} of dims) {
    const mlp = [[d,ff],[d,ff],[ff,d]];
    const selected = [qv, attn, mlp, [...attn,...mlp]][target];
    base += count * [...attn, ...mlp].reduce((n,[a,b]) => n + a*b*scale**2, 0);
    train += count * selected.reduce((n,[a,b]) => n + rank*(a+b)*scale, 0);
  }
  const resizedBackbone = denseBase * scale**2;
  return { base, train, pct: 100 * train / resizedBackbone, full: 6*base, lora: 4*base+6*train };
}

export function memory(model, sequence, batch, stride, bytes, ratio, coverage=1) {
  const base = model === "50B" ? denseBase : moeBase;
  const layers = model === "50B" ? 64 : 48;
  const train = ratio * base;
  const quantized = coverage * base;
  // Boundary hidden tensors only. Internal activations and workspace are deliberately excluded.
  const activation = Math.ceil(layers / stride) * sequence * batch * d * 2;
  return {
    activation, train,
    full: [2*base, 2*base, 12*base],
    lora: [2*base+2*train, 2*train, 12*train],
    quant: [bytes*quantized+2*(base-quantized)+2*train, 2*train, 12*train],
    crossover: (2-bytes)*quantized / (Math.ceil(layers/stride)*batch*d*2)
  };
}

const moeLayers = 48;
const expertWidth = 2176;
const dsaShapes = [[d,2048],[2048,64*192],[d,576],[512,64*256],[8192,d]];
const attnWidth = dsaShapes.reduce((n,[a,b]) => n+a+b, 0);
export function moe({experts, top, selected, rank, policy, tokens, dp, tp, ep, bandwidth, skew=0}) {
  const k = Math.min(top, experts);
  const count = policy === "all" || policy === "joint" ? experts :
    policy === "select" || policy === "sharedA" ? Math.min(selected,experts) : 0;
  const shared = policy === "attn" ? 0 : 1;
  const per = 3 * (d+expertWidth) * rank;
  const router = policy === "joint" ? d*experts : 0;
  const attention = attnWidth * rank;
  const sharedAB = policy === "sharedA" && count > 0 ? (count-1)*(2*d+expertWidth)*rank : 0;
  const train = moeLayers * (attention +(count+shared)*per - sharedAB + router);
  // A fraction skew of tokens always selects the same first k experts.
  // The adapted set is the first count experts. All remaining routes are uniform.
  const hot = Math.min(count,k);
  const coldProb = (1-skew)*k/experts;
  const hotProb = coldProb+skew;
  const activeHits = hot*hotProb+(count-hot)*coldProb;
  const active = moeLayers * (attention+(activeHits+shared)*per);
  const seen = p => -Math.expm1(tokens*Math.log1p(-p));
  const covered = hot*seen(hotProb)+(count-hot)*seen(coldProb);
  // DP rings over equal logical replicas. Expert A, if shared, is replicated within EP.
  const expertUnique = count*per - (policy === "sharedA" && count > 0 ? count*(2*d+expertWidth)*rank : 0);
  const local = moeLayers/tp*(attention+shared*per+router+expertUnique/ep+
    (policy === "sharedA" && count > 0 ? (2*d+expertWidth)*rank : 0));
  const ring = 2*(dp-1)/dp;
  const dpBytes = ring * 2 * local;
  const epBytes = 4*moeLayers*tokens*k*d*2*(1-1/ep)/tp;
  const tpBytes = 2*moeLayers*2*(tp-1)/tp*tokens*d*2;
  const sharedGradBytes = policy === "sharedA" && count > 0
    ? 2*(ep-1)/ep*2*moeLayers*(2*d+expertWidth)*rank/tp : 0;
  const linkMS = epBytes/(bandwidth*1e9)*1000;
  const tokenBoundary = ep > 1 ? dpBytes/(epBytes/tokens) : Infinity;
  return { train, active, routerTrain:moeLayers*router, covered, hotTokens:tokens*hotProb, coldTokens:tokens*coldProb, activeHits, dpBytes, epBytes, tpBytes, sharedGradBytes, linkMS, tokenBoundary, count, shared, k };
}

export function vlm({resolution, frames, merge, strategy, rank}) {
  const patch = Math.ceil(resolution/14);
  const patches = frames*patch**2;
  const media = frames*Math.ceil(patch/merge)**2;
  const sequence = 1024 + media;
  const projector = 2048*4096 + 4096*d;
  const encoderLinear = 32*(4*2048**2 + 3*2048*8192);
  const encoderLoRA = 32*rank*(4*4096+3*(2048+8192));
  const llm = dense(rank,3);
  const train = (strategy !== "llm" ? projector : 0)
    + (strategy !== "projector" ? llm.train : 0) + (strategy === "joint" ? encoderLoRA : 0);
  const activation = 64*sequence*d*2 + (strategy === "joint" ? 32*patches*2048*2 : 0);
  const visualPairs = frames*patch**4;
  const visionForward = 2*encoderLinear*patches + 4*32*2048*visualPairs;
  const encoderExtra = strategy === "joint"
    ? visionForward+4*32*2048*visualPairs+6*encoderLoRA*patches : 0;
  const llmLinear = (strategy === "projector" ? 4*llm.base : llm.lora)*sequence;
  // The connector's dX is only needed when the visual encoder is trainable.
  const projectorFLOPs = 2*media*(projector + (strategy==="llm" ? 0 : projector+4096*d)
    + (strategy==="joint" ? 2048*4096 : 0));
  const llmPairs = sequence*(sequence+1)/2;
  const cacheBytes = patches*2048*2; // Pre-merger, with post-encoder pooling applied at train time.
  return {patches, media, sequence, train, activation, visionForward, encoderExtra, llmLinear, projectorFLOPs, llmPairs, cacheBytes};
}

export function dit({frames, resolution, steps, branches, attention, candidates, rank}) {
  const t = Math.ceil(frames/4);
  const side = Math.ceil(resolution/16);
  const latent = t*side**2;
  const joint = latent+256;
  const pairs = attention === "global"
    ? joint**2 : t*side**4 + side**2*t**2 + 2*256*latent + 256**2;
  // Projection baseline is shared for comparison. Real factorized blocks can have extra projections.
  const linear = 40*(4*d*d+2*d*18432);
  const adapter = 40*rank*(8*d+2*(d+18432));
  const attentionFLOPs = 4*40*d*pairs;
  const forward = 2*(linear+adapter)*joint+attentionFLOPs;
  const update = (4*linear+6*adapter)*joint+3*attentionFLOPs;
  const boundaries = 40*joint*d*2;
  const lowRank = 40*joint*rank*6*2; // Retaining all six Ax tensors in each layer.
  return {latent,joint,pairs,adapter,forward,update,boundaries,lowRank,rollout:steps*branches*candidates*forward};
}

export function serving(n, rank, base, bytes, bandwidth, ratio=.005) {
  const adapter = rank/64 * ratio*base*2;
  const model = base*bytes;
  return {independent:n*model, shared:model+n*adapter, adapter, model,
    ratio:n*model/(model+n*adapter), loadMS:adapter/bandwidth/1e6,
    minimum:n>0 && model>adapter ? Math.floor(model/(model-adapter))+1 : Infinity};
}

export const presets = {
  "50B · Q/V 独立切片 · Rank 64": {base:denseBase, ratio:dense(64,0).train/denseBase},
  "50B · 主干线性投影 · Rank 64": {base:denseBase, ratio:dense(64,3).train/denseBase},
  "50B · 比例扫描": {base:denseBase},
  "500B-A40 · 比例扫描": {base:moeBase}
};
