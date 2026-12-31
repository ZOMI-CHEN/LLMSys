// Figure 4c: use GPU-facing branches only. Figure 3d: populate FHHL slots.
// Codes 0, 1 and 2 denote same switch, same socket, opposite socket.
function mapping(system, ports) {
  const {gpu,socket,systems} = inputs;
  const [,parents,remote] = systems[system];
  const nic = parents.flatMap(sw => Array(ports).fill(sw));
  const affinity = gpu.map(dst=>nic.map(src=>dst===src?0:socket[src]===socket[dst]?1:2));
  const assigned = gpu.map((sw,i)=>{
    const parent=parents.includes(sw)?sw:parents[remote?1-socket[sw]:socket[sw]];
    return nic.indexOf(parent)+i%ports;
  });
  return [nic,assigned,affinity];
}
function io(system,load,n,demand,ports) {
  const {gpu,socket,caps} = inputs;
  const [nic,assigned] = mapping(system,ports), [,h,r,p] = inputs.loads[load];
  const links = caps.map(()=>Array(8).fill(0));
  for(let i=0;i<n;i++){
    const j=assigned[i], dst=gpu[i], src=nic[j], cpu=socket[dst];
    links[0][i]=1;
    links[1][j]+=r;
    if(dst!==src) links[2][src]+=r;
    const viaHost=dst===src?h:h+r;
    links[3][dst]+=viaHost;
    links[4][cpu]+=viaHost;
    if(socket[src]!==cpu)links[5][cpu]+=r;
    links[6][dst]+=p;
  }
  const bounds=links.map((row,i)=>caps[i]/Math.max(...row));
  const b=Math.min(demand,...bounds);
  return [b,bounds.map(limit=>b/limit)];
}
function rack(height, power, per, reserve, cooling, payload, ports) {
  const limits = [(42-reserve)/height, power/per, cooling/per, payload/107, ports/8].map(Math.floor);
  return [Math.min(...limits), limits];
}
