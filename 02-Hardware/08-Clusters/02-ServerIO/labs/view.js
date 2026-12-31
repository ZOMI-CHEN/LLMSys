const $ = s => document.querySelector(s);
const seq = (n,f) => Array.from({length:n},(_,i)=>f(i));
const fmt = x => +x.toFixed(2);
const isIO = !!$('#io');
const colors = ['#0c7467','#a75413','#4267a5','#865299'];
const specs = isIO ? [
  ['system','布置与接收路径',0,inputs.systems.map(x=>x[0])],
  ['load','流量组合',0,inputs.loads.map(x=>x[0])],
  ['n','并发接收端',8,1,8,1,'颗'], ['d','每颗输入需求',32,4,64,4,'GB/s'], ['count','每个网卡分支启用端口',1,1,2,1,'个']
] : [
  ['h','服务器高度',6,4,10,2,'U'], ['power','服务器可用功率',40,0,96,1,'kW'],
  ['per','每台功率',12,4,20,1,'kW'], ['u','其他设备预留',10,0,20,1,'U'],
  ['cool','可移除热量',64,0,96,1,'kW'], ['kg','剩余承重',600,0,1200,1,'kg'],
  ['ports','可用交换端口',48,0,80,1,'个']
];
$('#controls').innerHTML = specs.map(([id,label,v,a,b,step]) =>
  '<label>'+label+(b ? '<output for="'+id+'"></output><input type="range" id="'+id+'" min="'+a+'" max="'+b+'" step="'+step+'" value="'+v+'">'
    : '<select id="'+id+'">'+a.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')+'</select>')+'</label>'
).join('');
function matrix(title, columns, rows, value, maximum, current, footer) {
  const cell = (v,attr='')=>'<div '+attr+'>'+v+'</div>';
  let grid = cell('') + columns.map(x=>cell(x)).join('');
  rows.forEach((label,j)=>{
    grid+=cell(label);
    columns.forEach(x=>{
      const v=value(j,x), t=v/maximum;
      grid+=cell(v,'style="background:hsl(170 42% '+(97-69*t)+'%);color:'+(t>.84?'white':'#072222')+'" class="'+(current(j,x)?'mark':'')+'"');
    });
  });
  $('#heat').innerHTML='<h4>'+title+'</h4><div class="matrix">'+grid+'</div><small>'+footer+'</small>';
}
function plot(title, series, start, end, current, ymax, unit, label, step, selected) {
  const w=Math.floor($('#plot').clientWidth), pad=31, span=w-pad-14;
  const X=x=>pad+span*(x-start)/(end-start), Y=y=>179-160*y/ymax;
  const line=(x,y,u,v,c='#d8e2e4')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'"/>';
  const text=(x,y,t)=>'<text x="'+x+'" y="'+y+'" text-anchor="middle">'+t+'</text>';
  let body = seq(5,i=>line(pad,Y(i*ymax/4),w-14,Y(i*ymax/4))+text(12,Y(i*ymax/4)+4,i*ymax/4)).join('');
  const ticks=step?8:7;
  body+=seq(ticks+1,i=>{const x=start+(end-start)*i/ticks;return text(X(x),197,x)}).join('');
  const order=series.map((_,j)=>j).filter(j=>j!==selected).concat(selected);
  for(const j of order) {
    const fn=series[j][1];
    const path=seq(end-start+1,i=>{
      const x=i+start;
      return i===0?'M'+X(x)+' '+Y(fn(x)):(step?'H'+X(x)+' V':'L'+X(x)+' ')+Y(fn(x));
    }).join(' ');
    body+='<path d="'+path+'" stroke="'+colors[j]+'" stroke-width="'+(j===selected?3:1.8)+'" fill="none" '+(j===selected?'':'stroke-dasharray="5 3"')+'/>';
    if(!step)body+=seq(8,i=>'<circle cx="'+X(i+1)+'" cy="'+Y(fn(i+1))+'" r="3" fill="'+colors[j]+'"/>').join('');
  }
  body+=line(X(current),12,X(current),179,'#ad671d')+
    '<circle cx="'+X(current)+'" cy="'+Y(series[selected][1](current))+'" r="5" fill="'+colors[selected]+'" stroke="white"/>';
  $('#plot').innerHTML='<h4>'+title+'</h4><svg role="slider" tabindex="0" aria-label="'+title+'" aria-valuemin="'+start+'" aria-valuemax="'+end+'" viewBox="0 0 '+w+' 205">'+body+'<g id="cursor"></g></svg>';
  const svg=$('svg');
  let x=current;
  function read(v) {
    x=Math.min(end,Math.max(start,v));
    svg.setAttribute('aria-valuenow',x);
    $('#cursor').innerHTML=x===current?'':line(X(x),12,X(x),179,'#485963');
    const readings=series.map(([,fn])=>fmt(fn(x)));
    $('#tip').innerHTML=(step?x+' kW':label+' '+x)+series.map(([name],j)=>
      '<span class="'+(j===selected?'chosen':'')+'" style="color:'+colors[j]+'">'+
      name+' '+readings[j]+' '+unit+'</span>').join('')+
      (new Set(readings).size<readings.length?'<small>此处有曲线重合，实线为当前配置。</small>':'<small>实线为当前配置。</small>');
    svg.setAttribute('aria-valuetext',$('#tip').innerText);
  }
  svg.onpointermove=e=>read(Math.round(start+(end-start)*(e.clientX-svg.getBoundingClientRect().left-pad)/span));
  svg.onpointerleave=()=>read(current);
  svg.onkeydown=e=>{
    if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();read(x+(e.key==='ArrowLeft'?-1:1))}
  };
  read(current);
}
function drawIO(s,l,n,d,ports) {
  const [nic,assigned,affinity]=mapping(s,ports);
  const [b,u]=io(s,l,n,d,ports), [,h,r,p]=inputs.loads[l];
  const names=['GPU 接收','NIC 端口','NIC 上行','GPU 下行','CPU I/O','跨 CPU','对等接收'];
  const full=names.filter((_,i)=>u[i]>1-1e-9);
  const portList=sw=>nic.map((src,j)=>src===sw?'<em>N'+j+'</em>':'').join('');
  const branch=i=>'<div class="group"><div class="link">S'+i+'</div><div class="lanes">'+
    seq(2,j=>'<b class="'+(i*2+j<n?'':'off')+'">G'+(i*2+j)+'</b>').join('')+
    '</div>'+portList(i)+'</div>';
  const cpu=i=>'<div class="socket"><strong>CPU '+i+' · DRAM</strong><div class="tree">'+
    branch(i*2)+branch(i*2+1)+(s?'<div class="group"><div class="link">E'+i+'</div>'+portList(i+4)+'</div>':'')+'</div></div>';
  $('#map').innerHTML='<div class="sockets">'+cpu(0)+cpu(1)+'</div><div class="peer">GPU 0–7　/　NVLink + NVSwitch</div>'+
    '<small>G 为 GPU，灰色表示未参与接收。N 为启用的单口网卡。S 接 GPU，E 接扩展槽。'+
    (s?'G593 插槽假设装卡，数据经 host 内存中转。':'HGX 参考连接，仅画计算分支。假设同一 S 下可直接传输。')+'</small>';
  const codes=['同','本','跨'];
  const grid='<b></b>'+nic.map((_,j)=>'<b>N'+j+'</b>').join('')+affinity.map((row,i)=>
    '<b class="'+(i>=n?'muted':'')+'">G'+i+'</b>'+row.map((v,j)=>
    '<span class="dist'+v+(i<n&&r&&assigned[i]===j?' mark':'')+'">'+codes[v]+'</span>').join('')).join('');
  $('#affinity').innerHTML='<h4>GPU 与 NIC 亲和性 · '+nic.length+' 个启用端口</h4>'+
    '<div class="affinity" style="--cols:'+nic.length+'">'+grid+'</div><small>同 = 同一交换芯片，本 = 同一 CPU 下的其他分支，跨 = 另一颗 CPU。'+
    (r?'橙框标出当前接收路径。':'host 送数不使用网卡。')+'</small>';
  const sw=nic[assigned[0]],via=s?'E'+(sw-4)+' → DRAM '+inputs.socket[sw]+(s===2?' → CPU 0':'')+' → S0':'S0';
  const route=r?'N'+assigned[0]+' → '+via+' → G0':'DRAM 0 → CPU 0 → S0 → G0';
  $('#result').innerHTML='<strong>每颗 '+fmt(b)+' GB/s　合计 '+fmt(b*n)+' GB/s</strong><br>'+
    (full.length?'达到上限的资源为'+full.join('、'):'所有资源均有余量')+'。每颗接收 32 MB 需要 '+fmt(32/b)+' ms。'+
    '<small>G0 的'+(r?'网络':'host')+'路径　'+route+'</small>';
  matrix('资源利用率（%） · 横轴为并发 GPU 数',seq(8,i=>i+1),names,
    (j,x)=>Math.round(100*io(s,l,x,d,ports)[1][j]),100,(_,x)=>n===x,
    '每类取最忙的资源。单向预算按行依次为 '+inputs.caps.join('、')+' GB/s，均为教学假设。');
  plot('单颗有效输入带宽（GB/s） · 横轴为并发 GPU 数',
    inputs.systems.map(([name],i)=>[name,x=>io(i,l,x,d,ports)[0]]),1,8,n,32,'GB/s','并发数',false,s);
}
function drawRack(h,p,w,u,q,m,t) {
  const run=(height,budget)=>rack(height,budget,w,u,q,m,t)[0];
  const [k,limits]=rack(h,p,w,u,q,m,t);
  const used=[k*h+u,k*w,k*w,k*107,k*8], budgets=[42,p,q,m,t];
  const names=['机位','功率','散热','承重','端口'], units=['U','kW','kW','kg','个'];
  const bound=names.filter((_,j)=>k===limits[j]);
  function block(n,label,cls='') {
    return n?'<div class="server '+cls+'" style="grid-row:span '+n+'">'+label+'</div>':'';
  }
  const bars=names.map((name,i)=>'<div class="bar"><div>'+name+'<span>'+used[i]+' / '+budgets[i]+' '+units[i]+
    '</span></div><i><b class="'+(limits[i]===k?'limit':'')+'" style="width:'+100*used[i]/(budgets[i]||1)+'%"></b></i></div>').join('');
  $('#map').innerHTML='<div class="cabinet"><div class="slots">'+block(u,u<3?'':'预留 '+u+'U','reserve')+
    block(42-u-h*k,'','free')+seq(k,i=>block(h,'Server '+(k-i))).join('')+'</div><div class="bars"><strong>'+k+' 台 · '+k*8+
    ' 颗</strong>'+bars+'</div></div>';
  $('#result').innerHTML='各项最多容纳 <strong>'+limits.join(' / ')+' 台</strong>，限制项为'+bound.join('、')+
    '。<br><small>每台固定 8 颗、107 kg、8 端口。净预算已扣除配套设备。高度变化为等质量、等功率对照。</small>';
  const needed=[(k+1)*h+u,(k+1)*w,(k+1)*w,(k+1)*107,(k+1)*8];
  const missing=needed.map((x,i)=>x>budgets[i]?names[i]+' '+(x-budgets[i])+' '+units[i]:'').filter(Boolean);
  const cap=Math.min(limits[0],...limits.slice(2));
  $('#result').innerHTML+='<div class="short">第 '+(k+1)+' 台还缺 '+missing.join('、')+'。<br>在其余约束下，'+(cap?'功率达到 '+cap*w+' kW 时装满 '+cap*8+' 颗。':'增加功率仍无法部署第一台。')+'</div>';
  const vr=inputs.vr;
  const floors=[[2*vr.shelf_height,'Power × 2','power'],[vr.upper,'Compute × '+vr.upper,''],
    [vr.switch,'Switch × '+vr.switch,'reserve'],[vr.lower,'Compute × '+vr.lower,''],[2*vr.shelf_height,'Power × 2','power']];
  const stack=v=>{
    const count=run(v,p);
    return '<div><b>'+v+'U · '+count*8+' 颗</b><div class="slots">'+block(u,u<4?'':'预留','reserve')+
      block(42-u-v*count,'','free')+seq(count,()=>block(v,v+'U')).join('')+'</div></div>';
  };
  $('#layouts').innerHTML='<h4>同预算的 42U 柜与整柜产品对照</h4><div class="layouts">'+stack(4)+stack(6)+stack(10)+
    '<div><b>DGX VR · '+vr.compute*vr.gpu+' 颗</b><div class="slots fixed">'+floors.map(x=>block(...x)).join('')+'</div></div></div>'+
    '<small>前三列只改机箱高度。末列固定为 DGX Vera Rubin NVL72 的 39 RU 部件小计，不含两台管理交换机及其他结构，不套用前面的预算。</small>';
  const columns=seq(8,i=>12*(i+1));
  const comparison = inputs.heights.map(v=>{
    const count=run(v,p), a=[v*count+u,w*count,w*count,107*count,8*count];
    const cells=a.map((value,j)=>{
      const pct=budgets[j]?Math.round(100*value/budgets[j]):null;
      return '<div style="--used:'+(pct||0)+'%">'+(pct===null?'—':pct+'%')+'</div>';
    }).join('');
    return '<b class="'+(v===h?'mark':'')+'">'+v+'U</b>'+cells;
  });
  $('#compare').innerHTML='<h4>不同机箱高度下的资源占用</h4><div class="compare"><b></b>'+
    names.map(x=>'<b>'+x+'</b>').join('')+comparison.join('')+
    '</div><small>机位含预留区。其余项目只计服务器，净预算为零时显示横线。</small>';
  matrix('可装加速器数（颗） · 横轴为功率预算（kW）',columns,inputs.heights.map(v=>v+'U'),
    (j,x)=>8*run(inputs.heights[j],x),80,(j,x)=>h===inputs.heights[j]&&x===p,
    '保持承重、端口、预留机位和冷却能力不变。橙框仅在当前功率落在采样点时显示。');
  plot('每柜加速器数（颗） · 横轴为功率预算（kW）',
    inputs.heights.map(v=>[v+'U',x=>8*run(v,x)]),0,96,p,80,'颗','kW',true,inputs.heights.indexOf(h));
}
let width;
function render(){
  width=$('main').clientWidth;
  const values=specs.map(([id,,,,,,unit])=>{
    const x=+$('#'+id).value;
    if(unit)$('output[for="'+id+'"]').value=x+' '+unit;
    return x;
  });
  (isIO?drawIO:drawRack)(...values);
}
$('#controls').oninput=render;
$('#reset').onclick=()=>{$('form').reset();render()};
new ResizeObserver(()=>{
  if(width!==$('main').clientWidth)render();
  if(window.frameElement)window.frameElement.style.height=Math.ceil($('main').getBoundingClientRect().height+3)+'px';
}).observe($('main'));
render();
