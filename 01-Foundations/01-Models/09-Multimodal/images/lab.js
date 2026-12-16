const $=s=>document.querySelector(s),fmt=n=>n.toLocaleString('en-US',{maximumFractionDigits:3})
const stat=items=>'<div class="stats">'+items.map(([s,n])=>'<div>'+s+'<b>'+fmt(n)+'</b></div>').join('')+'</div>'
const path=(...a)=>'<div class="path">'+a.map(s=>'<span>'+s+'</span>').join(' → ')+'</div>'
const bar=(...a)=>'<div class="bar">'+a.map(v=>'<i style="width:'+100*v+'%"></i>').join('')+'</div>'
const range=(lo,hi,step=1)=>Array.from({length:1+Math.floor((hi-lo)/step)},(_,i)=>lo+i*step)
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
 return path(names[k],['文本自注意力 + 跨序列读取','统一自注意力','统一自注意力 + 三路残差','块内双向，块间因果'][k],rows.length+' 行输出')+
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
 budget:['视频输入与 DSA 缓存',[
 ['空间边长 · px',[224,336,448,672,896,1120,1344],2],['采样率 · FPS',[1,2,4,8],1],['时长 · s',range(5,180,5),11],['空间 Merge 边长',[1,2,4],1],['时间组 · 帧',[1,2,4],1],['音频 · Mel 帧/s',[0,50,100],0]],
 (w,f,t,m,p,a)=>{
 const x=budget(w,f,t,m,p,a),{S,visual,audio,grid,groups,frames}=x
 const sizes=[...new Set([224,448,896,1344,w])].sort((i,j)=>i-j),values=sizes.map(r=>budget(r,f,t,m,p,a).visual)
 return path(frames+' 帧 × '+grid+'²',groups+' 组 × '+Math.ceil(grid/m)+'²',fmt(visual)+' 视觉 Token')+
 stat([['总输入 Token',S],['视频主 KV · GiB',x.kv],['视频索引 · GiB',x.index],['全部缓存 · GiB',x.cache]])+
 '蓝 · 视觉 '+(100*visual/S).toFixed(1)+'%　绿 · 文本 1,024　橙 · 音频 '+fmt(audio)+bar(visual/S,1024/S,audio/S)+
 (S>1048576?'<b>超出 1,048,576 位置目标，仅显示外推量。</b>':'')+
 stat([['逐帧 ViT · TFLOPs',x.vit/1e12],['投影 · TFLOPs',x.projector/1e12],['主注意力 · TFLOPs',x.core/1e12],['评分 · TFLOPs',x.score/1e12],['主干合计 · PFLOPs',x.total/1e15]])+
 '<b>边长与视频 Token 数</b><div class="bars">'+sizes.map((r,i)=>(r===w?'● ':'')+r+' px　'+fmt(values[i])+bar(values[i]/values.at(-1))).join('')+'</div><small>BF16，单请求。条长以最大档为 100%。投影在时间均值后进行，Merge 改变投影输入宽度。主干含文本 N-gram 投影与最后一个位置的 logits，不含编码器。</small>'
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
