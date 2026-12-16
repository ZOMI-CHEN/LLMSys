// LLMSys V1.2. FLOPs count a multiply-add as two operations.
function budget(side=448,fps=2,seconds=60,merge=2,temporal=2,mel=0) {
  const frames=seconds*fps, grid=Math.ceil(side/14), groups=Math.ceil(frames/temporal)
  const visual=groups*Math.ceil(grid/merge)**2, audio=Math.ceil(seconds*mel/2)
  const S=1024+visual+audio, K=Math.min(S,2048)
  const selected=K*(K+1)/2+(S-K)*K, pairs=S*(S+1)/2
  const core=48*40960*selected, score=12*8192*pairs
  const body=75432984576*S+1024*25165824, head=2*6144*131072
  const vit=frames*(2*grid**2*(2147483648+14**2*3*2048)+4*32*2048*grid**4)
  const projector=2*visual*(merge**2*2048+6144)*4096
  return {frames,grid,groups,visual,audio,S,selected,pairs,core,score,body,vit,projector,
    total:body+core+score+head,kv:visual*54/1048576,index:visual*3/1048576,cache:S*57/1048576}
}
function dit(w=1280,frames=120,steps=30,branches=1) {
  const h=w*9/16, grid=[Math.ceil(frames/4),Math.ceil(h/16),Math.ceil(w/16)]
  const n=grid.reduce((a,b)=>a*b), s=n+256, d=6144, loops=steps*branches
  const linear=2*40*13*d*d*s*loops, attention=4*40*d*s*s*loops
  const extra=(4*64*d*n+4*d*d)*loops+2*d*d*256*branches
  return {grid,n,s,linear,attention,loops,total:linear+attention+extra}
}
function mask(kind,v,t) {
  // Visual prefix, except in mixed generation where text brackets an image.
  const cross=kind===0, start=kind===3?Math.floor(t/2):0
  const visual=i=>i>=start&&i<start+v
  const rows=Array.from({length:t+(cross?0:v)},(_,i)=>Array.from({length:t+v},(_,j)=>{
    const q=cross?i+v:i
    if(j>q&&!(kind===3&&visual(j)&&visual(q)))return 0
    return visual(j)?(visual(q)?1:3):2
  }))
  return {rows,count:rows.flat().filter(Boolean).length}
}
function samples(center,width,budget) {
  // One candidate every 50 ms for 4 s. A cheap detector peaks near the transient.
  const candidates=Array.from({length:80},(_,i)=>50*i)
  const uniform=n=>Array.from({length:n},(_,i)=>50*Math.floor(i*80/n))
  const base=uniform(budget/2)
  const extra=candidates.filter(x=>!base.includes(x)).sort((a,b)=>Math.abs(a-center-100)-Math.abs(b-center-100)).slice(0,budget/2)
  return [uniform(budget),base.concat(extra).sort((a,b)=>a-b)].map(times=>({times,hits:times.filter(x=>Math.abs(x-center)<width/2).length}))
}
function revisit(fps,beep,error) {
  // Times in milliseconds relative to 12 s. First new page is visible at 12.235 s.
  const times=Array.from({length:fps/2+1},(_,i)=>1000*i/fps)
  const i=times.findIndex(t=>t>=235)
  const lo=times[i-1]-beep-error,hi=times[i]-beep+error
  return {times,i,lo,hi,answer:hi<=0?'已经切换':lo>=0?'尚未切换':'证据不足',tokens:times.length*128}
}
if(typeof module!=='undefined')module.exports={revisit,budget,dit,mask,samples}
