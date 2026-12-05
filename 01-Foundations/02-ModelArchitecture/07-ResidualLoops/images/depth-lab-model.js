const GIB = 2 ** 30;
const WIDTH = 6144;
const EXPERT = 3 * WIDTH * 2176;
const DSA_MATRIX = 100010496 - 2048 - 512;
const INDEX_MATRIX = 9371904 - 256;
const FFN = 3 * WIDTH * 30720;
const DENSE_GDN_MATRIX = WIDTH * (2 * 2048 + 3 * 8192 + 2 * 64);
const DENSE_GQA_MATRIX = WIDTH * (3 * 32 * 256 + 2 * 4 * 256);
const MODELS = {
  dense: {
    layers: 64, params: 50416609280, vocab: 248320,
    groupParams: 3 * 176996608 + 163578368 + 4 * (FFN + 2 * WIDTH),
    groupMatrices: 3 * DENSE_GDN_MATRIX + DENSE_GQA_MATRIX + 4 * FFN,
    groupAttention: (s) => 4 * 32 * 256 * s,
    state: (s) => ({ gqa: 2 * 4 * 256 * s * 2, recurrent: 3 * 64 * 128 * 128 * 4, conv: 3 * 12288 * 4 * 2 }),
  },
  moe: {
    layers: 48, params: 501384950784, vocab: 131072,
    groupParams: 4 * (100010496 + 2 * WIDTH + WIDTH * 256 + 256 + 257 * EXPERT) + 9371904,
    groupMatrices: 4 * (DSA_MATRIX + WIDTH * 256 + 17 * EXPERT) + INDEX_MATRIX,
    groupAttention: (s) => 4 * 2 * 64 * (128 + 64 + 128) * Math.min(s, 2048) + 2 * 32 * 128 * s,
    state: (s) => ({ dsa: 4 * 576 * s * 2, index: 128 * s * 2 }),
  },
};

function residual(model, length, streams, blockSize) {
  const positions = 2 * MODELS[model].layers;
  const tensor = length * WIDTH * 2 / GIB;
  const full = Array.from({ length: positions }, (_, i) => i + 1);
  const block = full.map((_, i) => 1 + Math.floor(i / blockSize) + Number(i % blockSize > 0));
  return {
    positions, tensor, full, block,
    capacity: [1, streams, Math.max(...full), Math.max(...block)].map((count) => count * tensor),
    reads: [positions, (streams + 1) * streams * positions, sum(full), sum(block)].map((count) => count * tensor),
  };
}

function sum(values) {
  return values.reduce((total, value) => total + value, 0);
}

function loop(model, length, batch, rounds, sameDepth, window) {
  const m = MODELS[model];
  const baselineGroups = m.layers / 4;
  // The whole same-type group is the unit of weight sharing.
  const uniqueGroups = sameDepth ? baselineGroups / rounds : baselineGroups / 2;
  const executedGroups = uniqueGroups * rounds;
  const fixed = m.params - baselineGroups * m.groupParams;
  const groupState = m.state(length);
  const giBPerGroup = sum(Object.values(groupState)) / GIB;
  const headAndNgram = 2 * WIDTH * (m.vocab + 2048);
  const groupOps = 2 * m.groupMatrices + m.groupAttention(length);
  const states = Object.fromEntries(
    Object.entries(groupState).map(([name, value]) => [name, value * executedGroups / GIB])
  );
  const hybrid = model === "moe" ? {
    full: states.dsa + states.index,
    shared: uniqueGroups * (4 * 576 * 2 * (length + (rounds - 1) * Math.min(length, window)) + groupState.index) / GIB,
    savedIndexOps: uniqueGroups * (rounds - 1) * (2 * INDEX_MATRIX + 2 * 32 * 128 * length),
  } : null;
  return {
    baselineLayers: m.layers, uniqueLayers: uniqueGroups * 4, executedLayers: executedGroups * 4,
    baseParams: m.params, params: fixed + uniqueGroups * m.groupParams, fixedParams: fixed,
    baseOps: headAndNgram + baselineGroups * groupOps, ops: headAndNgram + executedGroups * groupOps,
    baselineGiB: baselineGroups * giBPerGroup, perSequence: executedGroups * giBPerGroup,
    batchState: batch * executedGroups * giBPerGroup, states, hybrid,
  };
}

function dynamic(depths) {
  const longest = Math.max(...depths);
  const active = Array.from({ length: longest }, (_, i) => depths.filter((depth) => depth > i).length);
  const used = sum(active);
  const slots = depths.length * longest;
  return {
    active, used, slots, longest, mean: used / depths.length, empty: slots - used,
    reorders: active.slice(1).filter((n, i) => n !== active[i]).length,
    fill: used / slots,
  };
}
