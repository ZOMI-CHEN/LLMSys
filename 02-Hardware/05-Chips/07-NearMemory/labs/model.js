// Each call is one BF16 projection. Decimal TFLOP/s and TB/s, times in us.
function timing(shape, m, reuse, internal, peak, reduce, cache=0) {
  const {k,n} = shape, w = 2*k*n, x = 2*m*k, y = 2*m*n, flop = 2*m*k*n;
  const io = (x+y)/4e6, read = w/(internal*1e6), compute = flop/(peak*1e6);
  const baseRead = (w*(1-cache/100)+x+y)/4e6, baseCompute = flop/1e9;
  const base = 2+Math.max(baseRead,baseCompute);
  const fixed = 6+io+Math.max(read,compute)+reduce;
  const load = w/4e6/reuse, pim = fixed+load;
  const minReuse = base>fixed ? Math.floor((w/4e6)/(base-fixed))+1 : Infinity;
  const remaining = base-pim, budget = remaining+reduce;
  return {remaining,budget,w,x,y,io,read,compute,baseRead,baseCompute,base,load,pim,minReuse,speed:base/pim};
}
