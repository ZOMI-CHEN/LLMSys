// Unit key k=(1,0). Projection onto q=(cos θ,sin θ) scales its update by cos θ.
function revision(angle, rate, count) {
  return {rho:Math.cos(angle*Math.PI/180), u:1-(1-rate)**count};
}

function portStates(angle,rate,count,keep) {
  const {rho,u}=revision(angle,rate,count), sin=Math.sin(angle*Math.PI/180);
  const old=[[1,0],[0,1]];
  let decay=old;
  for(let i=0;i<count;i++)decay=decay.map((row,j)=>row.map((x,k)=>x*keep+Number(j===0&&k===1)));
  return [['初始状态',old],['外积累加',[[1,count],[0,1]]],['衰减后写入',decay],['Delta Rule',[[1-u,u],[0,1]]]]
    .map(([name,S])=>({name,S,near:S[0].map((v,j)=>rho*v+sin*S[1][j])}));
}
if(typeof module!=='undefined')module.exports={revision,portStates};
