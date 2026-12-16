// One decision, four terminal paths. Success means choosing path B.
export function branch(temperature, draws, gap=2) {
  const logits=[gap,0,-1,-2]
  const w=logits.map(z=>Math.exp((z-Math.max(...logits))/temperature))
  const sum=w.reduce((a,b)=>a+b)
  const p=w.map(x=>x/sum)
  const seen=p.map(x=>-Math.expm1(draws*Math.log1p(-x)))
  return {p,pass:seen[1],coverage:seen.reduce((a,b)=>a+b),
    entropy:-p.reduce((a,x)=>a+x*Math.log(x),0)}
}
