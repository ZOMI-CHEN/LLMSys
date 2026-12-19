const $=s=>document.querySelector(s),train=$('main').dataset.page==='train'
const fmt=x=>Number(x.toPrecision(4)).toString()
function bytes(v){
  let u=0
  while(v>=1024&&u<3){v/=1024;u++}
  return fmt(v)+' '+['B','KB','MB','GB'][u]
}
const tags=a=>'<div class="row">'+a.map((t,i)=>'<span class="'+(i%2?'other':'')+'">'+t+'</span>').join('')+'</div>'
const bar=(a,b)=>'<div class="bar"><i style="flex:'+a+'"></i><i style="flex:'+b+'"></i></div>'
// Each branch shows the contribution of the first source token.
function branches(o,a){
  return '<h4>R0 首个 Token · Router → Dispatch → Expert → Combine</h4>'+
    ranks(o.p).map(i=>{
      const experts=a.token.filter(e=>Math.floor(e*o.p/256)===i)
      if(!experts.length)return ''
      const remote=o.split||a.domain(i)!==a.domain(0)
      return '<div class="branch '+(remote?'far':'')+'"><b>R0 ⇄ R'+i+'</b><span>'+experts.map(e=>'E'+e).join(' ')+
        '</span><b>'+(i===0&&!o.split?'本地':bytes(experts.length*o.b*6144)+' / 向')+'</b></div>'
    }).join('')+'<small>绿色为同域，橙色为跨域。分池时同编号 Rank 位于不同设备，域内候选仅按专家池编号筛选。</small>'
}
function heat(m){
  const p=m.length,max=Math.max(1,...m.flat()),idx=ranks(p)
  const unit=max>=2**30?2**30:max>=2**20?2**20:1024
  return '<h4>发送 ↓　接收 →　每格 '+bytes(unit).split(' ')[1]+'</h4><div class="grid" style="grid-template-columns:repeat('+(p+1)+',1fr)"><b></b>'+idx.map(i=>'<b>R'+i+'</b>').join('')+m.map((row,i)=>'<b>R'+i+'</b>'+row.map(v=>'<b title="'+v+' B" style="background:rgba(20,153,133,'+(.04+.53*v/max)+')">'+(v?fmt(v/unit):'·')+'</b>').join('')).join('')+'</div>'
}
let state={}
function build(){
  const pane=$('#controls')
  pane.innerHTML=''
  function add(id,title,values,init=0){
    const cat=typeof values[0]==='string',label=document.createElement('label')
    state[id]??=init
    label.innerHTML=title+(cat?'<select>'+values.map(t=>'<option>'+t+'</option>').join('')+'</select>':'<span class="reading"></span><input type="range" min="0" max="'+(values.length-1)+'">')
    pane.append(label)
    const el=label.lastElementChild
    if(cat)el.selectedIndex=state[id]
    else el.value=state[id]
    el.oninput=()=>{
      state[id]=cat?el.selectedIndex:+el.value
      if(id==='scene')build()
      else render()
    }
    label.read=()=>{
      if(!cat)label.querySelector('span').textContent=values[state[id]]
      return [id,cat?state[id]:values[state[id]]]
    }
  }
  add('scene','模型与切分',train?['500B-A40 · EP','50B · TP','50B · DP','50B · PP','50B · CP']:['50B · P/D','500B-A40 · A/F','Video · DiT'])
  const mode=(train?['EP','TP','DP','PP','CP']:['PD','EP','Video'])[state.scene]
  if(mode==='Video'){
    add('frames','视频帧',[16,32,64,120],3);add('width','宽度 px · 16∶9',[512,768,1024,1280],3)
    add('patch','空间 Patch',[1,2,4],1);add('steps','去噪步数',[1,10,20,30,50],3)
    add('axis','四卡切分轴',['时间','高度','宽度']);add('mask','Attention',['全局','相邻平面 ±1','平面内'])
  }else{
    add('p',mode==='PD'?'TP 规模':mode+' 规模',[2,4,8],1)
    if(mode!=='DP')add('batch',mode==='EP'?'每源 Batch':'Batch',[1,2,4,8,16,32])
    if(train&&mode!=='DP'||mode==='PD')add('n','序列长度',[16,64,256,1024,4096,32768],mode==='PD'?4:1)
    add('dtype',mode==='PD'?'GQA KV 格式':'通信格式',['BF16','FP8'])
    if(mode==='PD'){
      add('step','已处理 Decode 步',[0,1,2,4,8,16,32,64],1);add('split','阶段部署',['同置','P/D 分离'],1)
    }else{
      if(mode==='EP'){
        add('k','Top-k',[1,2,4,8,16],4);add('route','路由',['均衡轮转','热点专家','同域编号限定'])
        if(!train){add('split','模块部署',['同置','A/F 分离'],1);add('layers','执行层数',[1,2,4,8,16,24,48],6)}
      }
      add('group','域容量 · 卡',[1,2,4,8],1);add('stripe','Rank 放置',['连续','交错'])
    }
  }
  add('bw','域间 GB/s',[25,50,100,200,400],2)
  add('alpha','启动 μs',[1,2,5,10,20],2)
  add('window','独立计算 μs',[0,5,20,50,100,500,1000],2)
  function render(){
    const o=Object.fromEntries([...pane.children].map(l=>l.read()))
    o.mode=mode;o.b=2-o.dtype
    let html='',v=0,local=0,repeat=1
    if(mode==='Video'){
      const a=video(o)
      html='<h4>VAE → Patch → T × H × W</h4>'+a.shape.join(' × ')+' = <strong>'+a.n+' Token</strong>'+tags(ranks(4).map(i=>'R'+i+' · '+a.owners.filter(x=>x===i).length+' 个平面'))+'<div class="planes">'+a.owners.map((i,j)=>'<i title="平面 '+j+' · R'+i+'" class="r'+i+'"></i>').join('')+'</div><small>沿切分轴从左到右排列，每格一个平面，颜色区分 R0 至 R3。</small>'+heat(a.m)+'<p>单层 '+bytes(a.layer)+' × 40 层 × '+o.steps+' 步 = <strong>'+bytes(a.total)+'</strong></p><small>只计视频 K、V。四个独立域，每个源平面向每个依赖它的远端发一次。</small>'
      v=Math.max(...a.m.map(sum),...ranks(4).map(i=>sum(a.m.map(r=>r[i]))));repeat=o.steps*40
    }else if(mode==='PD'){
      const a=dense(o)
      html=tags(['Prefill × '+o.n,o.split?'→ KV + GDN →':'原地保留','Decode × '+o.step])+
        '<div class="planes"><i class="r0" style="flex:4"></i>'+ranks(o.step).map(i=>'<i class="r2" title="Decode '+(i+1)+'"></i>').join('')+'</div><small>左端整段 Prefill，右侧每格新增一个 Token，宽度不代表耗时。</small>'+
        'TP 逻辑消息　'+bytes(a.pre)+' → '+bytes(a.dec)+'<br>每卡累计 Ring 发送 '+bytes(a.send)+
        '<h4>交接时的状态</h4>'+bar(a.kv,a.fixed)+'绿色 KV '+bytes(a.kv)+'　橙色 GDN '+bytes(a.fixed)+
        '<p>当前缓存 '+bytes(a.live)+'　跨域迁移 <strong>'+bytes(o.split?a.kv+a.fixed:0)+'</strong></p><small>每层两次 TP 归约。下方只计一次请求批交接，共享一个出口。</small>'
      v=o.split?a.kv+a.fixed:0
    }else{
      o.n=(o.n||1)*(o.batch||1)
      const a=traffic(o),p=o.p
      const label=i=>({TP:'FFN '+30720/p,DP:'副本 '+i,PP:'层 '+i*64/p+'–'+((i+1)*64/p-1),CP:'Q × '+o.n/p,EP:'E'+i*256/p+'–'+((i+1)*256/p-1)})[mode]
      html='<h4>'+(o.split?'Attention 池 → Expert 池':'Rank 与分片')+'</h4>'+tags(ranks(p).map(i=>'D'+a.domain(i)+' · R'+i+' '+label(i)))+
        (mode==='EP'?branches(o,a):'')+
        heat(a.m)+'<small>'+({EP:'Dispatch 含对角线。同置时扣除本地副本，分池时所有副本均跨域。',PP:'一次微批前向，各相邻边各发一次。',CP:'一层 GQA 全环交换，不跳过因果遮挡块。',TP:'一次输出归约，环上各轮累加。',DP:'一次完整 Backbone 梯度归约，环上各轮累加。'})[mode]+'</small>'+
        tags(ranks(p).map(i=>'R'+i+' → '+a.m[i].map((x,j)=>x?(o.split||a.domain(i)!==a.domain(j)?'↗':'')+j:'').filter(Boolean).join(' / ')))+
        '<small>↗ 跨域，D 为域编号。下方绿色为域内发送，橙色为跨域发送。</small>'+bar(a.wire-a.cross,a.cross)+
        '发送 '+bytes(a.wire)+'　跨域 '+bytes(a.cross)+' ('+fmt(100*a.cross/(a.wire||1))+'%)　接收峰均比 '+fmt(a.skew)+'×'
      if(mode==='PP')html+='<small>矩阵累计一个微批经过的边。下方按持续流水估算各边同时传输的负载，单微批端到端还需逐段累加。</small>'
      if(!train){repeat=2*o.layers;html+='<p>Attention → Dispatch → Expert → Combine　× '+o.layers+' 层，共 '+bytes(a.wire*repeat)+'</p>'}
      v=a.cut;local=a.peak
    }
    const transfer=Math.max(v/o.bw,local/400)/1000,start=transfer?o.alpha:0,time=start+transfer
    html+='<h4>单次交换时间线 · μs</h4>启动 '+start+'　传输 '+fmt(transfer)+bar(start,transfer)+
      '独立计算 '+o.window+'　暴露等待 <strong>'+fmt(Math.max(0,time-o.window))+'</strong>'+bar(o.window,Math.max(0,time-o.window))+
      '<small>绿段和橙段按各行总时长归一。域间最忙方向 '+bytes(v)+'，启动与传输等时的域间字节数 '+bytes(o.alpha*o.bw*1000)+'。'+
      (local?'另取每卡 400 GB/s 收发上限，取较慢者。':'')+'一次交换合并为一次启动，收发全双工，计算同时开始。'+(repeat>1?'重复 '+repeat+' 次的串行通信估计 '+fmt(time*repeat/1000)+' ms。':'')+'不计排队和协议开销。</small>'
    if(v){
      const speeds=[25,50,100,200,400],duration=bw=>o.alpha+Math.max(v/bw,local/400)/1000
      html+='<h4>带宽变化下的单次通信时间</h4><small>每行左侧为 GB/s，条长为 μs，橙色为当前工作点。</small>'+
        speeds.map(bw=>'<div class="sample"><b>'+bw+'</b><div><i class="'+(bw===o.bw?'r2':'r0')+'" style="width:'+100*duration(bw)/duration(25)+'%"></i></div><span>'+fmt(duration(bw))+'</span></div>').join('')
    }
    $('#result').innerHTML=html
  }
  render()
}
$('#reset').onclick=()=>{state={};build()}
build()
new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=Math.ceil($('main').getBoundingClientRect().height+6)+'px'}).observe($('main'))
