"use strict";
// Run node labs/world-lab.js --verify from the section directory.
const dt=20, shift=23, end=65, horizon=50;
const modes=["即时重算","同步执行","异步执行"];
const colors=["#157768","#a45b1b","#4157b1"];

// A single worker. Async requests start only at fixed boundaries.
// A late result waits for the next boundary. No queued observations.
function simulate(mode,k,delay,shift=23,end=shift+50){
  const wait=mode===0?0:Math.ceil(delay/dt);
  const events=[],errors=[];
  let active={target:1,at:0}, pos=1,restored=null;
  const period=mode===1?k+wait:mode===2?k*Math.max(1,Math.ceil(wait/k)):k;
  for(let capture=0;capture<=end;capture+=period){
    const due=mode===2?capture+k:null;
    const at=capture+(mode===2?period:wait);
    events.push({capture,ready:capture+(mode===0?0:delay/dt),due,at,
      target:capture<shift?1:1.35,miss:due!==null&&at>due});
  }
  for(let t=0;t<=end;t++){
    const swap=events.find(e=>e.at===t);
    if(swap)active=swap;
    const target=t<shift?1:1.35;
    const error=Math.abs(target-pos);
    errors.push(error<1e-9?0:error);
    if(t>=shift&&error<1e-9&&restored===null)restored=t;
    // Sync holds during inference. Other modes consume absolute targets.
    const hold=mode===1&&t%period<wait;
    if(!hold)pos+=Math.max(-0.07,Math.min(0.07,active.target-pos));
  }
  const first=events.find(e=>e.capture>=shift);
  return {mode,k,events,errors,first,restored,period,age:(first.at-first.capture)*dt,
    recovery:restored===null?null:(restored-shift)*dt};
}

function scan(k,delay){
  const sync=simulate(1,k,delay).period,asyncPeriod=simulate(2,k,delay).period;
  const gcd=(a,b)=>b?gcd(b,a%b):a;
  const count=sync*asyncPeriod/gcd(sync,asyncPeriod);
  return [1,2].map(m=>{
    const values=Array.from({length:count},(_,i)=>simulate(m,k,delay,i+1).recovery);
    return {values,stats:[Math.min(...values),values.reduce((s,x)=>s+x,0)/count,Math.max(...values)]};
  });
}

function draw(canvas,rows,step,shift,end){
  const w=canvas.clientWidth,h=398,scale=window.devicePixelRatio||1;
  canvas.width=w*scale;canvas.height=h*scale;canvas.style.height=h+"px";
  const c=canvas.getContext("2d");
  c.scale(scale,scale);c.font="12px system-ui";
  const x=t=>48+(w-63)*t/end,y=e=>182-e*380;
  function line(a,b,d,e,color,width=1,dash=[]){
    c.beginPath();c.setLineDash(dash);c.strokeStyle=color;c.lineWidth=width;
    c.moveTo(a,b);c.lineTo(d,e);c.stroke();
  }
  function label(s,a,b,color="#34485b"){c.fillStyle=color;c.fillText(s,a,b)}
  label("绝对位置误差",0,15);
  for(const e of [0,.1,.2,.3,.4]){
    label(e.toFixed(1),14,y(e)+4);line(x(0),y(e),x(end),y(e),"#dbe4e8");
  }
  for(let t=0;t<=end;t+=Math.ceil(end/6)){
    line(x(t),y(.4),x(t),308,"#e6ebee");label(t,x(t)-5,326);
  }
  line(x(shift),25,x(shift),308,"#7e8992",1,[3,3]);
  line(x(step),25,x(step),308,"#34485b",1);
  label("异步首个纠偏块 · 控制步",4,351);
  const event=rows[2].first;
  line(x(event.capture),373,x(event.at),373,colors[2],2);
  for(const [key,color,dy] of [["capture","#157768",0],["ready","#a45b1b",0],["due","#c4323d",10],["at","#4157b1",0]]){
    const a=x(event[key]);
    line(a,366+dy,a,374+dy,color,3);
  }
  label("采 "+event.capture+"   就绪 "+event.ready+"   预定 "+event.due+"   生效 "+event.at,4,396);
  for(const r of rows){
    const m=r.mode,color=colors[m],v=222+34*m;
    c.beginPath();c.strokeStyle=color;c.lineWidth=[4,3,2][m];c.setLineDash([[],[9,4],[3,3]][m]);
    r.errors.forEach((e,t)=>{
      if(t===shift)c.lineTo(x(t),y(r.errors[t-1]));
      c.lineTo(x(t),y(e));
    });c.stroke();
    label(["即时","同步","异步"][m],4,v+4,color);
    line(x(0),v,x(end),v,"#c7d3de");
    for(const e of r.events){
      if(m===1){
        c.fillStyle="#cbd5df";c.fillRect(x(e.capture),v-3,x(Math.min(e.at,end))-x(e.capture),6);
      }
      if(e.at<=end){
        c.fillStyle=color;c.beginPath();c.arc(x(e.at),v,3.4,0,Math.PI*2);c.fill();
      }
      if(e.miss)for(let t=e.due;t<e.at&&t<=end;t+=r.k){
        for(const s of [-1,1])line(x(t)-3,v-4*s,x(t)+3,v+4*s,"#c4323d",2);
      }
    }
  }
}
if(typeof document!=="undefined"){
  const $=q=>document.querySelector(q),form=$("form"),canvas=$("canvas");
  function update(){
    const k=+form.elements.k.value,delay=+form.elements.delay.value;
    const phases=scan(k,delay),count=phases[0].values.length;
    form.elements.shift.max=Math.max(130,count);
    const shift=+form.elements.shift.value,end=Math.max(65,shift+50);
    $("#step").max=end;
    const step=+$("#step").value;
    for(const el of document.querySelectorAll("input"))el.previousElementSibling.value=el.value;
    $("#budget").textContent="异步窗口 "+k*dt+" ms　供给余量 "+(k*dt-delay)+" ms　实际请求间隔 "+Math.max(1,Math.ceil(delay/(k*dt)))*k*dt+" ms";
    const rows=modes.map((_,i)=>simulate(i,k,delay,shift,end));
    draw(canvas,rows,step,shift,end);
    const target=step<shift?1:1.35;
    $("#motion").innerHTML='<p>第 '+step+' 步 · 圆点为夹爪，红线为杯子位置</p>'+rows.map((r,i)=>{
      const pos=target-r.errors[step];
      return '<div style="display:flex;align-items:center;gap:12px">'+modes[i]+'<div style="position:relative;flex:1;height:8px;background:#eef2f3"><i style="position:absolute;top:-6px;width:3px;height:20px;background:#c4323d;left:'+(5+(target-1)*250)+'%"></i><i style="position:absolute;border-radius:50%;width:13px;height:13px;top:-3px;left:'+(5+(pos-1)*250)+'%;transform:translateX(-50%);background:'+colors[i]+'"></i></div>'+pos.toFixed(2)+'</div>';
    }).join('');
    const phase=(shift-1)%count,peak=Math.max(...phases.map(p=>p.stats[2]));
    const x=i=>44+462*i/(count-1),y=v=>154-130*v/peak;
    $("#scan").innerHTML='<p>共 '+count+' 个相位 · 当前 '+(phase+1)+' · 最短 / 平均 / 最长</p>'+
      phases.map((p,i)=>'<p style="color:'+colors[i+1]+'">'+modes[i+1]+'　'+p.stats.join(' / ')+' ms</p>').join('')+
      '<svg viewBox="0 0 528 194" width="100%" role="img" aria-label="逐相位恢复时间，毫秒"><g fill="#405365" font-size="15"><text x="4" y="15">ms</text><text x="4" y="33">'+peak+'</text><text x="22" y="156">0</text><text x="44" y="177">1</text><text x="260" y="177">扰动相位</text><text x="487" y="177">'+count+'</text></g><path d="M44 24V154H506M'+x(phase)+' 20V154" fill="none" stroke="#8b9aaa"/>'+
      phases.map((p,i)=>'<polyline fill="none" stroke="'+colors[i+1]+'" stroke-width="1.6" points="'+p.values.map((v,j)=>x(j)+','+y(v)).join(' ')+'"/><circle cx="'+x(phase)+'" cy="'+y(p.values[phase])+'" r="4" fill="'+colors[i+1]+'"/>').join('')+'</svg>';
    $("#metrics").innerHTML=rows.map(r=>{
      const e=r.first;
      return '<article style="border-color:'+colors[r.mode]+'"><b style="color:'+colors[r.mode]+'">'+modes[r.mode]+'</b><strong>恢复 '+r.recovery+' ms</strong>观测年龄 '+r.age+' ms<br>采集 '+e.capture+'　就绪 '+e.ready+'<br>预定 '+(e.due??"—")+'　生效 '+e.at+'<br>第 '+step+' 步误差 '+r.errors[step].toFixed(2)+'</article>';
    }).join("");
  }
  form.elements.shift.oninput=()=>{ $("#step").max=+form.elements.shift.value+50; $("#step").value=form.elements.shift.value; };
  document.addEventListener("input",update);
  form.onreset=()=>{ $("#step").value=shift;setTimeout(update,0); };
  update();
  new ResizeObserver(()=>{
    update();
    if(parent!==window)parent.postMessage({type:"world-lab-height",height:document.body.offsetHeight},"*");
  }).observe(document.body);
}else{
  module.exports={simulate,scan};
  if(require.main===module){
    const assert=require("node:assert/strict");
    // Independent check: wait for acquisition, then inference/handoff and five moves.
    for(let s=1;s<=130;s++){
      for(const [mode,period,lag] of [[1,13,8],[2,10,10]]){
        const next=Math.ceil(s/period)*period;
        assert.equal(simulate(mode,5,160,s).recovery,20*(next-s+lag+5));
      }
    }
    const curves=scan(5,160);
    assert.equal(curves[0].values.length,130);
    assert.deepEqual(curves.map(p=>p.stats),[[260,380,500],[300,390,480]]);
    for(const k of [5,10]){
      const rows=[0,1,2].map(m=>simulate(m,k,160));
      console.table(rows.map(r=>({k,mode:modes[r.mode],...r.first,age:r.age,recovery:r.recovery})));
      assert.deepEqual(rows.map(r=>r.recovery),k===5?[140,320,440]:[240,520,440]);
      assert.equal(rows[2].first.miss,k===5);
      for(let d=0;d<=260;d+=10){
        const r=simulate(2,k,d);
        assert.ok(r.period*2<=horizon&&r.restored<=end);
        assert.ok(r.events.every(e=>e.at>=e.ready&&e.at%k===0));
        assert.equal(r.first.miss,d>k*dt);
        assert.equal(r.restored,r.first.at+5);
        assert.ok(simulate(1,k,d).restored<=end);
      }
    }
    assert.equal(simulate(2,5,100).recovery,240);
    assert.equal(simulate(2,5,110).recovery,440);
  }
}
