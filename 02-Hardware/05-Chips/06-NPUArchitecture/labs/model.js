// Shared by the browser and Node. Times use arbitrary, consistent units.
const profiles = [
  ['大矩阵',80,10,8,2], ['混合',50,25,20,5],
  ['带宽受限',20,10,65,5], ['向量受限',20,55,20,5], ['周期算例',8,3,4,0]
];
const ratios = [1,2,4,8,16];

function pipeline(n, load, mac, store, depth=2) {
  // A slot holds the input through compute, or the output from compute start through store.
  const jobs = [];
  for(let i=0;i<n;i++) {
    const prev=jobs[i-1], reuse=jobs[i-depth];
    const a=Math.max(prev?.loaded??0,reuse?.computed??0);
    const b=Math.max(a+load,prev?.computed??0,reuse?.stored??0);
    const c=Math.max(b+mac,prev?.stored??0);
    jobs.push({slot:i%depth,start:a,loaded:a+load,compute:b,computed:b+mac,store:c,stored:c+store});
  }
  const time=jobs[n-1].stored, serial=n*(load+mac+store);
  return {jobs,time,serial,speed:serial/time};
}

function scaling(id,r=1,v=1,bw=1) {
  const [,m,u,d,s]=profiles[id], parts=[m/r,u/v,d/bw,s];
  const total=parts.reduce((a,b)=>a+b), cycle=Math.max(...parts.slice(0,3));
  return {parts,total,cycle,speed:(m+u+d+s)/total,steady:Math.max(m,u,d)/cycle,
          knee:m/Math.max(u/v,d/bw),balance:d/Math.max(m/r,u/v)};
}
if(typeof module!=='undefined') module.exports={profiles,ratios,pipeline,scaling};
