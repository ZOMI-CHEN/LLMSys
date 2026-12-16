// Units: billions of tokens, ZFLOPs, decimal GB. Scores are illustrative.
export function replay(tokens,percent,fixedTotal=false,exact=false) {
  const rho=percent/100, total=fixedTotal?tokens:tokens/(1-rho)
  const [dense,moe]=exact?[50.41660928,39.340422144]:[50,40]
  return {total, fresh:total*(1-rho), old:total*rho,
    dense:0.006*dense*total, moe:0.006*moe*total}
}
export function experts(extra,share) {
  const count=256+extra, assignments=65536*16
  const hot=assignments*share/100/32, cold=assignments*(1-share/100)/(count-32)
  return {count,hot,cold,ratio:Math.max(hot,cold)*count/assignments,
    gb:2*48*extra*(3*6144*2176+6144+1)/1e9}
}
export function filter(p,t,f) {
  const good=p*t/100, bad=(100-p)*f/100
  return {good,bad,precision:good+bad?100*good/(good+bad):null}
}
export const scores=[[82,81,80,81,82,82],[42,78,76,75,77,78],
  [45,46,80,79,80,81],[39,40,45,78,80,81],[35,36,38,49,76,78],[30,32,34,40,47,75]]
export function metrics(t,drop=0) {
  const rows=scores.map((row,j)=>row.map((x,k)=>x-(k===t&&j===0&&t?drop:0)))
  const old=rows.slice(0,t), mean=a=>a.reduce((s,x)=>s+x,0)/a.length
  const loss=old.map((r,j)=>Math.max(0,Math.max(...r.slice(j,t))-r[t]))
  return {rows,acc:mean(rows.slice(0,t+1).map(r=>r[t])),gain:t?rows[t][t]-rows[t][t-1]:null,
    forget:t?mean(loss):null,worst:t?Math.max(...loss):null,bwt:t?mean(old.map((r,j)=>r[t]-r[j])):null}
}

// Exact full-batch updates of a scalar least-squares model.
export function train(rho,isolated,eta,steps){
  let x=0
  return Array.from({length:steps+1},(_,i)=>{
    const old=isolated?0:x
    const row={old:old**2/2,fresh:(1-x)**2/2,x}
    if(i<steps) x-=eta*((1-rho)*(x-1)+rho*old)
    return row
  })
}
