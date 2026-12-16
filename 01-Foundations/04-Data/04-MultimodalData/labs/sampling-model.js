// Half-open time windows. All capacities use decimal bytes.
function imageBudget(width, height, patch, merge) {
  const cols = Math.ceil(width / (patch * merge));
  const rows = Math.ceil(height / (patch * merge));
  return {cols, rows, positions: cols * rows, bytes: width * height * 3};
}

function videoBudget(seconds, fps, sampleFPS, height, temporalMerge) {
  const width = height * 16 / 9;
  const frame = imageBudget(width, height, 16, 2);
  const input = seconds * fps;
  const kept = Math.ceil(seconds * Math.min(fps, sampleFPS));
  const groups = Math.ceil(kept / temporalMerge);
  return {input, kept, groups, frame, positions: groups * frame.positions,
    rawBytes: input * frame.bytes, keptBytes: kept * frame.bytes};
}

function offsetError(speed, milliseconds) {
  return speed * Math.abs(milliseconds); // m/s × ms = mm
}

if (typeof module !== 'undefined') {
  module.exports = {imageBudget, videoBudget, offsetError};
  if (require.main === module) {
    const assert = require('node:assert/strict');
    assert.equal(imageBudget(1024, 1024, 16, 2).positions, 1024);
    assert.equal(imageBudget(1025, 1024, 16, 2).positions, 1056);
    const clip = videoBudget(10, 24, 2, 720, 1);
    assert.deepEqual([clip.input, clip.kept, clip.positions, clip.rawBytes, clip.keptBytes],
      [240, 20, 18400, 663552000, 55296000]);
    assert.equal(videoBudget(5, 24, 1, 720, 2).groups, 3);
    assert.equal(offsetError(.9, 40), 36);
    assert.equal(offsetError(.9, -40), 36);
    assert.equal(offsetError(0, 40), 0);
    console.log('Image padding, video grouping, RGB8 byte counts and clock offsets verified.');
  }
}
