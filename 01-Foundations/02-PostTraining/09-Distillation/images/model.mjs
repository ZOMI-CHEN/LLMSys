// All sizes use decimal units. Run node verify.mjs in this directory.
export const models = [
  ['128K 教学词表',128000],['LLMSys-50B',248320,50.41660928,50.41660928,64],
  ['LLMSys-500B-A40',131072,501.384950784,39.340422144,48],['150K 教学词表',150000]
]
export function soft(z,t){
  const m=Math.max(...z),a=z.map(x=>Math.exp((x-m)/t)),s=a.reduce((x,y)=>x+y)
  return a.map(x=>x/s)
}
export const kl=(p,q)=>p.reduce((s,x,i)=>s+x*Math.log(x/q[i]),0)
export function drift(e,r,n){
  let d=0,sum=0
  for(let i=0;i<n;i++){sum+=d; d=(1-d)*e+d*(1-r)}
  return [1-(1-e)**n,d,n?sum/n:0]
}
export function cost(v,k,n){
  return [2*v*n,6*k*n,4*n]
}
export function budget(i,j,n,m){
  const T=models[i],S=models[j]
  return [2*T[3]*n*m,2*S[3]*n,6*S[3]*n]
}
