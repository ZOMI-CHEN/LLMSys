"use strict";

// Each row stores the hostname split, .com flag, feature mask and teacher score.
const qualityAudit = (() => {
  const data = typeof module === "undefined" ? teacherRows : require("./annotation-features.js");
  const featureCount = 9;
  const hasFeature = (row, index) => Boolean(row[2] & (1 << index));
  const isPositive = row => row[3] >= 3;
  const train = data.filter(row => row[0] !== 0);
  const likelihood = [false, true].map(label => {
    const group = train.filter(row => isPositive(row) === label);
    return Array.from({length: featureCount}, (_, i) =>
      (1 + group.filter(row => hasFeature(row, i)).length) / (group.length + 2));
  });

  function predict(row) {
    const scores = likelihood.map(probs => probs.reduce((sum, prob, i) =>
      sum + Math.log(hasFeature(row, i) ? prob : 1 - prob), Math.log(0.5)));
    return 1 / (1 + Math.exp(scores[0] - scores[1]));
  }
  const rows = data.filter(row => row[0] === 0).map(row => ({
    score: predict(row),
    valid: isPositive(row),
    commercialSuffix: row[1] === 1,
    hasSales: hasFeature(row, 3),
    subjectTerms: hasFeature(row, 6)
  }));
  // Stable ties retain the original dataset order.
  rows.sort((a, b) => Math.abs(a.score - 0.5) - Math.abs(b.score - 0.5));
  const good = rows.filter(row => row.valid).length;
  const slice = rows.filter(row => row.commercialSuffix && row.valid).length;
  const subjectTotal = rows.filter(row => row.subjectTerms && row.valid).length;

  function measure(keep) {
    const accepted = rows.filter(keep);
    const hits = accepted.filter(row => row.valid);
    return {
      frr: 100 * (good - hits.length) / good,
      far: 100 * (accepted.length - hits.length) / (rows.length - good),
      coverage: 100 * accepted.length / rows.length,
      domainRecall: 100 * hits.filter(row => row.commercialSuffix).length / slice,
      subjectHits: hits.filter(row => row.subjectTerms).length
    };
  }

  const curve = Array.from({length: 101}, (_, p) => {
    const reviews = Math.round(rows.length * p / 100);
    return measure((row, i) => i < reviews ? row.valid : row.score >= 0.5);
  });
  return {curve, good, slice, subjectTotal, size: rows.length, rule: measure(row => !row.hasSales)};
})();

if (typeof module !== "undefined" && require.main === module) {
  console.log("valid", qualityAudit.good, "held out", qualityAudit.size,
    "valid .com", qualityAudit.slice, "valid subject slice", qualityAudit.subjectTotal, "rule", qualityAudit.rule);
  for (const p of [0, 25, 50, 70, 100]) console.log(p, qualityAudit.curve[p]);
  console.log("First FRR and FAR ≤ 10%:", qualityAudit.curve.findIndex(m => m.frr <= 10 && m.far <= 10));
}
