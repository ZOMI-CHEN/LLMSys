// B tokens, billion parameters, ZFLOPs
export function budget(n,r,total,exact){
 const t=total?n:n/(1-r), [d,m]=exact?[50.41660928,39.340422144]:[50,40]
 return [t*(1-r),t*r,t,.006*d*t,.006*m*t]
}
// Fraction q of assignments lands in the first 32 experts, uniform within each partition.
export function route(q,k){
 const hot=4096*k*q/32, cold=4096*k*(1-q)/224
 return [hot,cold,hot/(16*k), (6612268032+48*(1+k)*40108032)/1e9]
}
export function filter(p,f,s){
 const good=p*s,bad=(1-p)*f
 return [good,bad,good/(good+bad)]
}
export const scores=[[82,81,80,81,82,82],[42,78,76,75,77,78],[45,46,80,79,80,81],
 [39,40,45,78,80,81],[35,36,38,49,76,78],[30,32,34,40,47,75]]
export function evaluate(t,drop){
 const a=scores.map(row=>row.slice())
 a[1][5]-=drop
 const seen=a.slice(0,t+1),old=seen.slice(0,t)
 const losses=old.map((r,j)=>Math.max(0,Math.max(...r.slice(j,t))-r[t]))
 return {a,acc:seen.reduce((sum,r)=>sum+r[t],0)/(t+1),
 mean:t?losses.reduce((s,v)=>s+v,0)/t:null,worst:t?Math.max(...losses):null,
 gain:t?a[t][t]-a[t][t-1]:null}
}
