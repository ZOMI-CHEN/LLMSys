// Conditional teaching models. METR thresholds are in expert minutes, Horizon v1.1.
const sigmoid = x => 1 / (1 + Math.exp(-x));
const horizons = [
  ["Sonnet 3.5 · 2024-06", 11.395377, 1.671757],
  ["Sonnet 3.5 · 2024-10", 20.522872, 2.595677],
  ["Sonnet 3.7", 60.388937, 12.091790]
];
function horizon(t, t50, t80) {
  const slope = Math.log(4) / Math.log2(t80 / t50);
  return sigmoid(slope * Math.log2(t / t50));
}
function training(t, mix) {
  // Normalize saturation terms to the reference working point (t=8, mix=.30).
  const growth = (rate) => -Math.expm1(-t / rate) / -Math.expm1(-8 / rate);
  return [
    1.7 + .227 * Math.exp((8-t)/3.1),
    25 + (55.5 + 12*(mix-.3))*growth(4),
    35 + (38.3 - 6*(mix-.3))*growth(5),
    40 + 41.8*growth(3.5) - Math.max(0,mix-.3)*Math.max(0,t-4)*2
  ];
}
function delivery(p,k,q) {
  // Rejecting every candidate counts as a failed delivery.
  return q*sampling(p,k)[0];
}
function upper(n) {
  return -Math.expm1(Math.log(.05)/n);
}
function sampling(p,k) {
  return [-Math.expm1(k*Math.log1p(-p)), p**k];
}
function needlePositions(length, depth, count) {
  const spread=Math.min(Math.floor(length/12),Math.floor((length-1)/(count||1)));
  const width=(count-1)*spread;
  const start=Math.max(0,Math.min(length-1-width,Math.round(length*depth-width/2)));
  return Array.from({length:count},(_,i)=>start+i*spread);
}
if(typeof module!=="undefined") module.exports={delivery,upper,horizons,horizon,training,sampling,sigmoid,needlePositions};
