"use strict";
// Rates use decimal bytes and apply to the preceding stage.
function corpus(tb, extract, clean, unique, select, bytes) {
  const stages = [tb];
  for (const percent of [extract, clean, unique, select]) stages.push(stages.at(-1) * percent / 100);
  return {stages, tokens: stages.at(-1) / bytes};
}
function candidate(s, bands) {
  const rows = 128 / bands;
  return -Math.expm1(bands * Math.log1p(-(s ** rows)));
}
function medianSimilarity(bands) {
  return (-Math.expm1(Math.log(0.5) / bands)) ** (bands / 128);
}
function routing(reviewPercent, ratio) { return reviewPercent + 100 / ratio; }
function latent(seconds, fps, height, temporal, spatial, channels) {
  const width = {480: 854, 720: 1280, 1080: 1920}[height];
  const frames = fps * seconds;
  const grid = [Math.ceil(frames / temporal), Math.ceil(height / spatial), Math.ceil(width / spatial)];
  const sites = grid.reduce((a, b) => a * b, 1);
  return {width, frames, grid, sites, rgb: frames * height * width * 3, bytes: sites * channels * 2};
}
function displacement(speed, delayMs) { return speed * delayMs; } // m/s × ms → mm
function capacity(workers, keep) {
  const rates = [120, 80, 65, workers * 20 / keep, 100 / keep];
  const raw = Math.min(...rates);
  return {rates, raw, out: raw * keep, hours: 1e6 / raw / 3600, limit: rates.indexOf(raw)};
}
if (typeof module !== "undefined") {
  module.exports = {corpus, candidate, medianSimilarity, routing, latent, displacement, capacity};
  if (require.main === module) {
    const assert = require("node:assert/strict");
    assert.equal(corpus(100,60,85,75,50,4).tokens,4.78125);
    for (const b of [8,16,32,64]) {
      assert.equal(candidate(0,b),0);
      assert.equal(candidate(1,b),1);
      assert.ok(Math.abs(candidate(medianSimilarity(b),b)-0.5)<1e-12);
    }
    assert.equal(routing(25,100),26);
    assert.equal(routing(99,100),100);
    const video = latent(5,24,720,4,8,16);
    assert.deepEqual(video.grid,[30,90,160]);
    assert.equal(video.rgb / video.bytes,24);
    assert.equal(displacement(0.5,60),30);
    assert.equal(capacity(4,1).raw,65);
    assert.equal(capacity(2,0.5).out,32.5);
    console.log({tokensT:4.78125, candidate:candidate(0.8,16), video, hour:capacity(1,1).hours});
  }
}
