const $=s=>document.querySelector(s),fmt=n=>n.toLocaleString('en-US',{maximumFractionDigits:3})
const stat=items=>'<div class="stats">'+items.map(([s,n])=>'<div>'+s+'<b>'+fmt(n)+'</b></div>').join('')+'</div>'
const path=(...a)=>'<div class="path">'+a.map(s=>'<span>'+s+'</span>').join(' → ')+'</div>'
const bar=(...a)=>'<div class="bar">'+a.map(v=>'<i style="width:'+100*v+'%"></i>').join('')+'</div>'
const range=(lo,hi,step=1)=>Array.from({length:1+Math.floor((hi-lo)/step)},(_,i)=>lo+i*step)
const colors=['#255fac','#b95813','#08786b']
const methods=['uniform','change','revisit']
const labels=['均匀采样','变化驱动','局部回看']
function plot(lines,lo,hi,max,unit,mark,ticks) {
 const X=x=>42+342*(x-lo)/(hi-lo), Y=y=>159-140*y/max
 const grid=[0,.5,1].map(p=>'<path stroke="#d4dfeb" d="M42 '+Y(p*max)+'h342"/><text x="37" text-anchor="end" y="'+(Y(p*max)+4)+'">'+fmt(p*max)+'</text>').join('')
 const axis=ticks.map(t=>'<text x="'+X(t)+'" y="179" text-anchor="middle">'+t+'</text>').join('')
 const curves=lines.map((line,i)=>{
   const points=line.map(([x,y])=>X(x)+','+Y(y)).join(' ')
   return '<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.5" points="'+points+'"/>'+
   line.map(([x,y])=>'<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="'+(x===mark?5:3)+'" stroke="white" fill="'+colors[i]+'"><title>'+fmt(x)+' · '+fmt(y)+'</title></circle>').join('')
 }).join('')
 return '<svg role="img" aria-label="'+unit+'" style="max-width:600px" viewBox="0 0 410 209" font-size="13" fill="#254052">'+grid+axis+
 '<path stroke="#6f8292" stroke-dasharray="4 4" d="M'+X(mark)+' 10V159"/>'+curves+
 '<text x="210" y="202" text-anchor="middle">'+unit+'</text></svg>'
}
function sweep(w,f,t,m,p,a,g,r,space) {
 const axis=space?[224,336,448,672,896,1120,1344]:[1,2,3,4,5,6,7,8]
 const points=axis.map(z=>budget(space?z:w,space?f:z,t,m,p,a,g,r))
 const first=points[0]
 const lines=['vit','final'].map(k=>points.map((x,i)=>[axis[i],x[k]/first[k]]))
 const max=Math.ceil(Math.max(...lines.flat().map(x=>x[1])))
 return plot(lines,axis[0],axis.at(-1),max,space?'空间边长（px）':'采样率（FPS）',space?w:f,space?[224,448,672,896,1120,1344]:axis)
}
function timeline(clip,series,cost,beep,readings){
 const lanes=series.map((rows,j)=>{
   const {n}=rows.find(r=>r.cost===cost)
   if(j===2)return readings
   const base=j===0?n:Math.floor(n/2)
   const picks=new Set(range(0,base-1).map(i=>Math.floor(i*80/base)))
   for(const t of range(0,79).sort((a,b)=>Math.abs(a-clip.peak)-Math.abs(b-clip.peak))){
     if(picks.size===n)break
     picks.add(t)
   }
   return [...picks]
 })
 return '<small>0–4 秒共用同一时钟。灰虚线为实际翻页，红线为提示音。短竖线表示读取帧，局部回看一行只画裁剪帧。</small>'+
 lanes.map((times,j)=>'<p>'+labels[j]+'</p><div class="track">'+times.map(i=>
   '<span title="'+i*50+' ms · '+(clip.ocr[i][Number(j===2)]||'未读出')+'" style="background:'+colors[j]+';left:'+i*1.25+'%"></span>').join('')+
   '<span style="left:'+clip.switch/40+'%;border-left:2px dashed #444;background:transparent"></span><span style="left:'+beep/40+'%;background:#c62b49"></span></div>').join('')+
   '<div style="display:flex;justify-content:space-between"><small>0 s</small><small>2 s</small><small>4 s</small></div>'
}
const labs={
 revisit:['回看原片能确定先后吗？',[
 ['回看帧率 · FPS',[2,4,10,20,40],3],['提示音相对 12 秒 · ms',range(50,450,10),25],['两路误差之和 · ms',range(0,100,10),0]],
 (fps,beep,error)=>{
 const x=revisit(fps,beep,error),a=x.times[x.i-1],b=x.times[x.i]
 return path('右上角 448 × 224','逐帧读数',x.times.length+' 帧 × 128 行')+
 '<small>在合成原片中，画面在 12.235 秒由 36 切换为 38。下方判定只使用采到的两帧。蓝线为采样，橙色为切换区间，红线为提示音。</small>'+
 '<div class="track" style="margin:18px 4px 0"><em style="left:'+a/5+'%;width:'+(b-a)/5+'%"></em>'+
 x.times.map(t=>'<span style="left:'+t/5+'%" title="'+t+' ms"></span>').join('')+
 '<span style="background:#be3434;width:4px;left:'+beep/5+'%"></span></div>'+
 '<div style="display:flex;justify-content:space-between"><small>12.0 s</small><small>12.5 s</small></div>'+
 stat([['最后的 36 · s',12+a/1000],['最早的 38 · s',12+b/1000],['回看位置数',x.tokens]])+
 '切换时间减去提示音时间，计入误差后为 <b>('+x.lo+', '+x.hi+'] ms</b>。<p>提示音响起时，画面是否已经切换？　<b>'+x.answer+'</b></p>'
 }],
 fusion:['融合位置与注意力可见性',[
 ['结构',['交叉注意力','因果拼接','DeepStack','图像块双向'],1],['视觉位置',range(2,12),2],['文本位置',range(2,12),2]],
 (k,v,t)=>{
 const {rows,count}=mask(k,v,t),n=t+v
 const names=['视觉 K/V 旁路','视觉前缀','视觉前缀','文本 → 图像 → 文本']
 const svg=rows.map((r,i)=>r.map((c,j)=>'<rect x="'+(j*16)+'" y="'+(i*16)+'" width="15" height="15" rx="2" fill="'+['#eff2f6','#5995df','#299788','#eda748'][c]+'"/>').join('')).join('')
 return path('图像 / 音频 → 编码器 → 投影','文本 → Embedding')+
 '<p>'+(k===0?'文本提供 Query，媒体特征提供独立的 Key 和 Value。':'统一序列的每个位置都生成 Query、Key 和 Value。')+'下图用图像代表媒体分支。</p>'+path(names[k],['文本自注意力 + 跨序列读取','统一自注意力','统一自注意力 + 三路残差','块内双向，块间因果'][k],rows.length+' 行输出')+
 '<small>列为 Key，行为 Query，顺序从左到右、从上到下。蓝色为视觉内部，绿色为文本键，橙色为文本读取视觉，灰色为不可见。</small>'+
 '<svg style="max-width:320px" viewBox="0 0 '+16*n+' '+16*rows.length+'">'+svg+'</svg>'+
 stat([['可见对数 / 头',count],['主干位置',rows.length],['额外注入向量',k===2?3*v:0]])+
 ['将文本自注意力和独立交叉注意力的键并排展示。两个算子分别归一化，未计视觉编码。','视觉在前，后续文本可读全部视觉位置。','蓝色位置额外接收三层特征，矩阵形状与因果拼接相同。','中间蓝色方块包含上三角，前段文本仍看不到图像。'][k]
 }],
 sampling:['短事件能否落入采样帧？',[
 ['事件中心 · ms',range(400,3600,50),17],['持续时间 · ms',range(100,700,100),1],['4 秒内帧数',[4,8,12,16,24,32],1]],
 (c,w,n)=>'<small>横轴 0–4 秒。橙色为事件开区间，蓝线为采样。候选帧间隔 50 ms，检测峰值比中心晚 100 ms。</small><p>事件区间 <b>('+(c-w/2)+', '+(c+w/2)+') ms</b></p>'+
 samples(c,w,n).map(({times,hits},i)=>(i?'一半均匀，其余靠近峰值':'均匀采样')+' · 命中 <b>'+hits+' / '+n+'</b><div class="track"><em style="left:'+(c-w/2)/40+'%;width:'+w/40+'%"></em>'+times.map(x=>'<span style="left:'+x/40+'%" title="'+x+' ms"></span>').join('')+'</div>').join('')+
 '<div style="display:flex;justify-content:space-between"><span>0 s</span><span>4 s</span></div>'+path(n+' 帧',Math.ceil(n/2)+' 个时间组',fmt(Math.ceil(n/2)*256)+' 个视觉位置')+'同样的帧数可能留下不同的盲区。这里只统计采样命中，未模拟识别准确率。'],
 meeting:['同一批短片，三种观察策略',[
 ['共同比较点 · 视觉位置',[1536,1792,2048,2304],2],
 ['纵轴指标',['翻页命中率','页码识别正确率','先后判定正确率','证据不足率'],2],
 ['配对短片编号',range(0,39),12],['提示音轨',['提前','推迟'],0]],
 (cost,k,id,track)=>{
 const metric=['hit','ocr','order','abstain'][k]
 const series=methods.map(key=>meeting.rows.filter(x=>x.method===key))
 const lines=series.map(s=>s.map(x=>[x.cost,x[metric]]))
 const c=meeting.clips[id],beep=c.beeps[track],start=Math.floor(beep/500)*10
 const n=series[2].find(x=>x.cost===cost).n
 // Ties to even, matching Python round in meeting.py.
 const round=x=>x%1===.5?2*Math.round((x-.5)/2):Math.round(x)
 const readings=range(0,n-1).map(i=>start+round(i*10/(n-1)))
 const last=Math.max(...readings.filter(i=>c.ocr[i][1]==='36'))*50
 const next=Math.min(...readings.filter(i=>c.ocr[i][1]==='38'))*50
 const valid=Number.isFinite(last)&&Number.isFinite(next)&&last<next
 const answer=!valid?'证据不足':beep>=next?'已经切换':beep<=last?'尚未切换':'证据不足'
 return '<small>纵轴为百分比。每点 80 段，虚线为同预算对照。折线只连接已运行的离散设置。</small>'+
 plot(lines,1536,4096,100,'实际视觉位置数',cost,[1536,2048,2560,3072,3584,4096])+
 series.map((s,i)=>{
  const x=s.find(v=>v.cost===cost)
  return '<p><strong style="color:'+colors[i]+'">● '+labels[i]+'</strong>　'+x.n+(i===2?' 张裁剪图 + 8 帧粗采样':' 帧')+' · 配对均正确 '+x.flips+'/40</p>'+
   stat([['命中 %',x.hit],['页码 %',x.ocr],['先后 %',x.order],['不足 %',x.abstain]])
 }).join('')+
 '<hr><b>局部回看 · 第 '+id+' 组</b><p>源画面在 '+c.switch+' ms 切换。提示音在 '+beep+' ms 响起。</p>'+
 timeline(c,series,cost,beep,readings)+path(...readings.map(i=>i*50+' ms · '+(c.ocr[i][1]||'未读出')))+
 (valid?'切换区间 ('+last+', '+next+'] ms':'缺少可核对的两个读数')+'　<b>'+answer+'</b>'+
 '<p><small>音轨开关只切换本组观测。总体曲线始终包含两条音轨。识别来自 macOS Vision，先后判定来自时间区间。</small></p>'
 }],
 budget:['音视频前缀、回看与 DSA',[
 ['空间边长 · px',[224,336,448,672,896,1120,1344],2],['采样率 · FPS',range(1,8),1],['时长 · s',range(5,180,5),11],['空间 Merge 边长',[1,2,4],1],['时间组 · 帧',[1,2,4],1],['音频 · Mel 帧/s',[0,50,100],2],
 ['N-gram',['W09 · 关闭','只对文本启用'],0],['追加源图 ROI · 张',range(0,11),11]],
 (w,f,t,m,p,a,g,r)=>{
 const x=budget(w,f,t,m,p,a,g,r),{S,visual,audio,grid,groups,frames}=x
 return path(frames+' 帧 × '+grid+'²',groups+' 组 × '+Math.ceil(grid/m)+'²',fmt(visual)+' 视觉位置')+
 '蓝 · 视频 '+fmt(visual)+'　绿 · 文本 1,024　橙 · 音频 '+fmt(audio)+bar(visual/S,1024/S,audio/S)+
 stat([['首轮前缀',S],['新增 ROI 位置',x.extra],['回答前位置',x.final],['常驻 · GiB',x.cache],['主 KV · GiB',x.mainGiB],['索引 · GiB',x.indexGiB],['读主 KV · MiB',54*Math.min(x.final,2048)/1024],['读索引 · MiB',3*x.final/1024],['单步读取 · MiB',x.read]])+
 (x.final>1048576?'<b>已超出 1,048,576 位置，只显示外推值。</b>':'')+
 '<b>首轮 · TFLOPs</b>'+stat([['逐帧 ViT',x.vit/1e12],['投影',x.projector/1e12],['音频与投影',x.audioCost/1e12],['主注意力',x.core/1e12],['评分',x.score/1e12],['文本融合',g*1024*25165824/1e12],['主干合计',x.total/1e12]])+
 '<b>追加 · TFLOPs</b>'+stat([['裁剪图 ViT',x.roiVit/1e12],['投影',x.roiProj/1e12],['增量主干',x.incremental/1e12]])+
 stat([['首个答案分布 · PFLOPs',x.toAnswer/1e15],['再推进 15 步 · TFLOPs',x.decode15/1e12]])+
 '<small>BF16 · 单请求。主干合计含末位输出头，编码、投影另计。每张裁剪图固定 128 行。首个答案分布计入全部已列编码、投影与主干成本。曲线纵轴是相对最左点的倍数，虚线为当前档位。</small>'+
 '<p><b style="color:#255fac">蓝 · 首轮 ViT</b>　<b style="color:#b95813">橙 · 回答前长度与总缓存</b></p>'+
 sweep(w,f,t,m,p,a,g,r,true)+sweep(w,f,t,m,p,a,g,r,false)
 }],
 generation:['两种生成时钟',[
 ['视频宽度 · px',[320,640,960,1280],3],['视频帧数',[1,24,48,72,120],4],['DiT 步数',range(1,50),29],['引导分支',[1,2],0],['每语音帧耗时 · ms',range(10,160,5),10],['首帧前准备 · ms',range(0,800,20),10]],
 (w,f,s,b,ms,init)=>{
 const x=dit(w,f,s,b),sum=x.linear+x.attention,rtf=ms/80
 return path('16∶9 视频',x.grid.join(' × '),'加 256 条件',x.loops+' 次评估')+stat([['联合位置',x.s],['DiT · PFLOPs',x.total/1e15]])+
 '蓝 · 线性层 '+fmt(x.linear/1e15)+'　绿 · 注意力 '+fmt(x.attention/1e15)+' PFLOPs'+bar(x.linear/sum,x.attention/sum)+
 '<small>占比仅比较两项，合计另含输入输出、时间和条件投影。全注意力，未计 VAE。</small><p><b>语音输出 · 4 秒，50 帧</b></p>'+
 stat([['首帧 · ms',init+ms],['稳态 RTF',rtf],['末帧就绪 · ms',init+50*ms]])+
 '每帧服务时间'+bar(ms/160)+'每帧播放预算 80 ms'+bar(.5)+
 '<small>横轴 0–160 ms。'+(rtf>1?'供给落后，立即开播会断续。':rtf===1?'刚好实时，无抖动余量。':'供给快于播放。')+' 串行恒定耗时，首帧前准备只支付一次。</small>'
 }]
}
const [name,spec,render]=labs[location.hash.slice(1)]||labs.budget
$('h3').textContent=name
$('#controls').innerHTML=spec.map(([title,items,i])=>'<label>'+title+(typeof items[0]==='string'?'<select>'+items.map((s,j)=>'<option value="'+j+'">'+s+'</option>').join('')+'</select>':'<output class="reading"></output><input type="range" min="0" max="'+(items.length-1)+'" step="1">')+'</label>').join('')
const controls=[...document.querySelectorAll('input,select')]
function update(){
 const args=controls.map((c,i)=>{
   if(c.tagName==='SELECT')return +c.value
   const value=spec[i][1][c.value]
   c.previousElementSibling.value=value
   c.setAttribute('aria-valuetext',value)
   return value
 })
 $('#result').innerHTML=render(...args)
}
function reset(){controls.forEach((c,i)=>c.value=spec[i][2]);update()}
$('#controls').oninput=update
$('#reset').onclick=reset
reset()
new ResizeObserver(()=>{if(frameElement)frameElement.style.height=Math.ceil($('main').getBoundingClientRect().height+4)+'px'}).observe($('main'))
