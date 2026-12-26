'use strict';
(()=>{
  const labels=['固定 EPS','集中式 OCS','分布式 OCS'];
  const params=[
    ['n','节点数',fabric.sizes],['k','预接范围 K',[1,2,3]],
    ['stride','目标偏移',[1,3]],['pattern','通信模式',['TP 环','EP 派发']],
    ['hot','EP 热点权重',0,100,5,'%'],['setup','光路不可用时间',0,40,1,'ms'],
    ['q','每源 EPS 割份额',100,400,25,'Gb/s'],['compute','单卡计算外推',160,1280,80,'ms'],
    ['tokens','全域 token',[4096,8192,16384,32768,65536]]
  ];
  const controls={};
  for(const [key,name,x,y,step,unit] of params){
    const label=document.createElement('label');
    label.textContent=name;
    const el=document.createElement(y?'input':'select');
    if(y){
      el.type='range';el.min=x;el.max=y;el.step=step;
      label.append(document.createElement('span'));
    }else x.forEach((v,i)=>el.add(new Option(v,key==='pattern'?i:v)));
    el.id='top-'+key;controls[key]=el;label.append(el);$('inputs').append(label);
  }
  let failed,cache='',curve;
  function chart(rows,title,id){
    const X=i=>58+306*i/(rows.length-1);
    const max=Math.max(...rows.flatMap(r=>r.slice(1))),Y=y=>159-137*y/max;
    let s='<svg viewBox="0 0 392 198" role="img" aria-label="'+title+'">';
    for(let j=0;j<=4;j++){
      const y=Y(j*max/4);
      s+='<path d="M58 '+y+'H364" stroke="#dce6e8"/><text x="52" y="'+(y+4)+'" text-anchor="end">'+fmt(j*max/4,1)+'</text>';
    }
    rows.forEach((r,i)=>{
      if(i%Math.ceil((rows.length-1)/5)===0 && rows.length-1-i>=Math.ceil((rows.length-1)/5)||i===rows.length-1)
        s+='<text x="'+X(i)+'" y="182" text-anchor="middle">'+fmt(r[0],1)+'</text>';
    });
    for(let j=1;j<=3;j++){
      const points=rows.map((r,i)=>X(i)+','+Y(r[j])).join(' ');
      s+='<polyline points="'+points+'" fill="none" stroke="'+palette[j-1]+'" stroke-dasharray="'+['','8 4','3 3'][j-1]+'" stroke-width="'+(4.8-.8*j)+'"/>';
      rows.forEach((r,i)=>s+='<circle cx="'+X(i)+'" cy="'+Y(r[j])+'" fill="'+palette[j-1]+'" r="'+(5-j)+'"/>');
    }
    return '<div><h4>'+title+'</h4>'+s+'</svg><label>逐点读数<input aria-label="'+title+'" id="'+id+'" type="range" min="0" max="'+(rows.length-1)+'"></label><output class="trace"></output></div>';
  }
  function ring(n,links,bad=[],best=[],k=0){
    const point=(i,r=102)=>[135+r*Math.sin(2*Math.PI*i/n),135-r*Math.cos(2*Math.PI*i/n)];
    const wire=([i,j],stroke,width,dash='')=>'<path d="M'+point(i)+'L'+point(j)+'" stroke="'+stroke+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>';
    let s='<svg viewBox="0 0 270 270" aria-hidden="true">';
    for(let d=1;d<=k;d++)for(let i=0;i<n;i++)s+=wire([i,(i+d)%n],'#b4c3d3',1.4,'3 3');
    links.forEach(e=>s+=wire(e,best.length&&!best.includes(e[0])?'#8294a6':'#078675',2.8));
    for(let i=0;i<n;i++){
      const [x,y]=point(i),[a,b]=point(i,124);
      const color=bad.includes(i)?'#bb3722':best.length&&!best.includes(i)?'#a1adbc':'#223d59';
      s+='<circle cx="'+x+'" cy="'+y+'" r="'+Math.min(9,260/n)+'" fill="'+color+'"/>';
      if(n<=32||i%4===0)s+='<text x="'+a+'" y="'+(b+4)+'" text-anchor="middle">'+i+'</text>';
    }
    return s+'</svg>';
  }
  function isolate(p){
    const {n,k}=p, r=fabric.recover(n,k,failed);
    $('damage').innerHTML='<div>'+ring(n,r.links,failed,r.best,k)+'</div><div><b>最大可组域规模（GPU）</b><p>固定 EPS '+r.gpu[0]+' · 集中式 '+r.gpu[1]+' · 分布式 '+r.gpu[2]+'</p>红色为故障节点，灰色为其余片段。虚线是已铺设的候选边，绿色是最大片段的可用连接。每节点 4 卡，两端允许本地回环。<p>故障节点为 '+(failed.length?failed.join('、'):'无')+'。</p></div>';
    $('nodes').innerHTML=range(n,i=>'<button aria-pressed="'+failed.includes(i)+'" aria-label="切换节点 '+i+' 的故障状态">'+i+'</button>').join('');
  }
  function update(){
    const p={};
    for(const [key,,,,,unit] of params){
      const el=controls[key];p[key]=Number(el.value);
      if(unit){el.previousElementSibling.textContent=p[key]+' '+unit;el.setAttribute('aria-valuetext',p[key]+' '+unit);}
    }
    controls.hot.disabled=!p.pattern;
    const {n,k,stride}=p, r=fabric.run(p,spec);
    const note=p.pattern?'热点实际占比 '+fmt(r.row[stride]*100)+'%，每节点驻留 '+spec.ffn.routed_experts/n+' 个路由专家。':'';
    const key=n+'-'+k;
    if(key!==cache){cache=key;curve=fabric.faults(n,k);}
    failed=failed.filter(i=>i<n);
    const pairs=d=>range(n,i=>[i,(i+d)%n]);
    const cut=range(11,i=>[i*10,...fabric.run({...p,pattern:1,hot:i*10},spec).paths.map(v=>v.cut)]);
    const rows=[cut,range(9,i=>[5*i,...r.paths.map((v,j)=>v.wire+(j?5*i:0))]),
      fabric.sizes.map(x=>[x,...fabric.run({...p,n:x},spec).paths.map(v=>v.eff)]),curve];
    const titles=['EP 热点权重（%）与单向割吞吐（Gb/s）','重构开销（ms）与完成时间（ms）','节点数（对数轴）与扩展效率（%）','故障比例（%）与域内 GPU 数'];
    $('probe').innerHTML='<div class="summary">'+(p.pattern?'EP':'TP')+' · 每个源发送 '+num(r.gb)+' GB。'+note+'每节点一个参与通信的 rank，端口合计 400 Gb/s。下方两图只画光平面，沿编号递增方向发送。</div>'+
      '<div class="row"><div><b>集中式 · 偏移 +'+stride+'</b>'+ring(n,pairs(stride))+'</div><div><b>分布式 · 偏移 +'+r.paths[2].offset+'</b>'+ring(n,pairs(r.paths[2].offset),[],[],k)+'</div></div>'+
      '<small>虚线为预布线，实线为选中光路。固定 EPS 的两口均接分组网，另两种架构各保留一个分组口。两种光路都按一次改接计费，复用时把开销调为零。</small>'+
      '<div class="tiles">'+r.paths.map((v,i)=>'<div class="tile" style="--ink:'+palette[i]+'">'+labels[i]+'<b>'+num(v.ms)+' ms</b>直达命中 '+fmt(100*v.hit)+'%<br>每源 '+num(v.bw)+' Gb/s<br>割吞吐 '+num(v.cut)+' Gb/s<br>效率 '+fmt(v.eff)+'%</div>').join('')+'</div>'+
      '<h4>故障隔离 · 点击编号切换故障</h4><div class="row" id="damage"></div><div id="nodes"></div><button id="clearFault">清除故障</button> <button id="breaks">两处连续故障</button>'+
      '<h4>稳态与故障扫描</h4>'+legend(labels)+'<small>第一图固定扫描 EP，热点受每节点驻留专家数限制。第二、三图随通信模式变化。第四图独立抽样 512 次，EPS 与集中式曲线重合。故障不影响前三图。</small><div class="row charts">'+rows.map((v,i)=>chart(v,titles[i],'point'+i)).join('')+'</div>';
    isolate(p);
    $('nodes').onclick=e=>{
      if(e.target.tagName!=='BUTTON')return;
      const i=Number(e.target.textContent);
      failed=failed.includes(i)?failed.filter(x=>x!==i):failed.concat(i);
      isolate(p);$('nodes').children[i].focus({preventScroll:true});
    };
    $('clearFault').onclick=()=>{failed=[];isolate(p);};
    $('breaks').onclick=()=>{failed=[0,1,n/2,n/2+1];isolate(p);};
    rows.forEach((data,i)=>{
      const el=$('point'+i);
      el.value=[Math.round(p.hot/10),Math.round(p.setup/5),fabric.sizes.indexOf(n),n/4][i];
      el.oninput=()=>{
        const [x,...ys]=data[el.value];
        const msg=fmt(x,3)+['%',' ms',' 节点','%'][i]+' ｜ '+ys.map((v,j)=>labels[j]+' '+fmt(v)).join(' · ');
        el.parentElement.nextElementSibling.textContent=msg;el.setAttribute('aria-valuetext',msg);
      };
      el.oninput();
    });
  }
  $('restore').onclick=()=>{
    for(const [key,v] of Object.entries(fabric.defaults))controls[key].value=v;
    failed=[1];update();
  };
  $('inputs').oninput=update;
  $('dispatch').ontoggle=()=>{if($('dispatch').open)render();};
  $('restore').click();
})();
