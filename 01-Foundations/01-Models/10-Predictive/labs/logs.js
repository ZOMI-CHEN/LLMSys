'use strict';
const [rows,changes,example]=document.querySelectorAll('input');
const mode=document.querySelector('select'), results=document.querySelector('#results');
const cols=['模型','输入 Token','现值','旧值+行号','判断','峰值 MiB','预填 ms','单步 ms','正确任务/s'];
const total=arr=>arr.reduce((a,b)=>a+b,0);
function label(el,v){
 el.previousSibling.value=v;
 el.setAttribute('aria-valuetext',v);
}
function tableRow(rs,name){
 const steps=rs.flatMap(x=>x.decode),lens=rs.map(x=>x.tokens);
 const hits=[0,1,2,3].map(i=>rs.filter(x=>x.scores[i]).length);
 const values=[name,[...new Set([Math.min(...lens),Math.max(...lens)])].join('–'),
  ...hits.slice(0,3).map(x=>(100*x/rs.length).toFixed(1)+'%'),
  (Math.max(...rs.map(x=>x.cache))/2**20).toFixed(2),
  (1000*total(rs.map(x=>x.prefill))/rs.length).toFixed(1),
  (1000*total(steps)/steps.length).toFixed(2),
  (hits[3]/total(rs.map(x=>x.seconds))).toFixed(3)];
 return '<tr>'+values.map((v,i)=>'<td data-col="'+cols[i]+'">'+v+'</td>').join('')+'</tr>';
}
const names=['Qwen2.5-0.5B-Instruct-4bit','Qwen3.5-0.8B-4bit'];
const labels=['2.5 · 0.5B','3.5 · 0.8B'];
async function init(){
 const db=await Promise.all(['logs','evidence','format'].map(prefix=>Promise.all(names.map(async name=>{
   const response=await fetch(prefix+'-'+name+'.json');
   if(!response.ok)throw Error(response.status);
   return (await response.json()).records;
 }))));
 function render(){
  const n=[0,48,192,768][rows.value],k=[0,1,4][changes.value];
  label(rows,n||'全部');label(changes,k||'全部');
  const groups=db[mode.selectedIndex].map(rs=>rs.filter(r=>(!n||r.rows===n)&&(!k||r.updates===k)));
  example.max=groups[0].length;label(example,example.value+' / '+example.max);
  results.innerHTML='<table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+groups.map((rs,i)=>tableRow(rs,labels[i])).join('')+'</tbody></table><div id="one"></div>';
  const one=document.querySelector('#one'),i=example.value-1,r=groups[0][i];
  one.innerHTML='<b>'+r.rows+' 行 · 修订 '+r.updates+' 次 · 样本 '+(r.case+1)+'</b><p>现值，旧值，原始行号，超时标记（1 为是）<br>答案　'+r.gold.join(', ')+'</p>';
  groups.forEach((rs,j)=>{
   const row=document.createElement('div');
   row.textContent=labels[j]+'　'+rs[i].answer+'　'+rs[i].tokens+' Token';
   one.append(row);
  });
 }
 document.querySelector('#controls').oninput=render;
 document.querySelector('button').onclick=()=>{rows.value=changes.value=mode.selectedIndex=0;example.value=2;render()};
 render();
}
new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=document.body.offsetHeight+5+'px'}).observe(document.body);
init().catch(e=>results.textContent='载入失败 '+e.message);
