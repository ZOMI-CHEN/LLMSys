'use strict';
// Generate editable draw.io plots from the same model as traffic.html and replay.js.
const {simulate,service,training,mix}=require('./model.js');
const assert=require('node:assert/strict');
const fs=require('node:fs'), path=require('node:path');
const dir=process.argv[2] || path.resolve(__dirname,'../images');
fs.mkdirSync(dir,{recursive:true});
const ink='#173650',muted='#4B657B',teal='#00786F',orange='#C05416',grid='#D4E0E9';
const left=96,top=79,width=785,height=289;
const round=x=>+x.toFixed(4);
function plot(name,xlabel,ylabel,xt,yt,series,knee,notes=[]){
  const cells=['<mxCell id="0"/>','<mxCell id="1" parent="0"/>'];
  const X=x=>left+width*(x-xt[0])/(xt.at(-1)-xt[0]);
  const Y=y=>top+height*(yt.at(-1)-y)/(yt.at(-1)-yt[0]);
  function shape(x,y,w,h,style,label=''){
    const id=cells.length;
    cells.push(`<mxCell id="${id}" parent="1" vertex="1" value="${label}" style="html=1;${style}"><mxGeometry x="${round(x-w/2)}" y="${round(y-h/2)}" width="${w}" height="${h}" as="geometry"/></mxCell>`);
    return id;
  }
  const text=(x,y,w,t,c=ink,size=18,bold=0,bg='none')=>shape(x,y,w,32,
    `strokeColor=none;fillColor=${bg};fontFamily=Helvetica;fontStyle=${bold};fontColor=${c};fontSize=${size};`,t);
  const point=(x,y,c='none',d=1,border='none')=>shape(x,y,d,d,`ellipse;strokeColor=${border};strokeWidth=2;fillColor=${c};`);
  function line(a,b,c,w,dash=false){
    const style=`endArrow=none;exitX=0.5;exitY=0.5;entryX=0.5;entryY=0.5;exitPerimeter=0;entryPerimeter=0;strokeColor=${c};strokeWidth=${w};dashed=${+dash};`;
    cells.push(`<mxCell id="${cells.length}" parent="1" edge="1" source="${a}" target="${b}" style="${style}"><mxGeometry relative="1" as="geometry"/></mxCell>`);
  }
  text(143,29,280,ylabel,ink,20,1);
  text(left+width/2,439,630,xlabel,ink,20,1);
  for(const y of yt){
    text(left-42,Y(y),70,y,muted);
    line(point(left,Y(y)),point(left+width,Y(y)),y===yt[0]?muted:grid,1.3);
  }
  line(point(left,top),point(left,top+height),muted,1.3);
  for(const x of xt){
    line(point(X(x),top+height),point(X(x),top+height+6),muted,1.5);
    text(X(x),394,85,name==='strong-scaling'?(2**x).toLocaleString('en-US'):x,muted);
  }
  for(const [i,[label,c,data]] of series.entries()){
    const lx=395+245*i;
    line(point(lx,29),point(lx+42,29),c,4);
    text(lx+145,29,196,label,c,19,1);
    let prev;
    for(const [x,y] of data){
      assert(Number.isFinite(y)&&y>=yt[0]&&y<=yt.at(-1));
      const p=point(X(x),Y(y),c,data.length>15?3:i?9:14);
      if(prev)line(prev,p,c,3.8);
      prev=p;
    }
  }
  if(knee){
    const [x,y,label]=knee;
    line(point(X(x),top+height),point(X(x),Y(y)),ink,2,true);
    point(X(x),Y(y),'#FFFFFF',14,ink);
    text(X(x)+(name==='moe-skew'?24:113),Y(y)-70,194,label,ink,19,1,'#E6F0F7');
  }
  for(const [x,y,t,c] of notes)text(X(x),Y(y),220,t,c,17,1);
  const xml=`<mxfile host="Electron"><diagram id="${name}" name="${name}"><mxGraphModel page="0" math="1" background="#ffffff"><root>${cells.join('')}</root></mxGraphModel></diagram></mxfile>\n`;
  fs.writeFileSync(path.join(dir,name+'.drawio'),xml);
}
const moe=(fab,local=150,skew=0)=>1000*simulate({...mix,work:1,fab,local,skew}).time;
const range=(n,start=0,step=1)=>Array.from({length:n},(_,i)=>start+i*step);
const eq=(a,b)=>assert(Math.abs(a-b)<1e-10);
eq(moe(1),moe(2,67.5));
eq(moe(0,150,100/9),moe(1,150,100/9));
assert(moe(2,60)>moe(1)&&moe(2,90)<moe(1));
assert(moe(0,150,10)>moe(1,150,10)&&moe(0,150,12)<moe(1,150,12));
const capacity=range(61,30,2.5);
plot('moe-relay','Available Scale-Up bandwidth per GPU (GB/s)','Dispatch time (ms)',
  range(6,30,30),range(7,4).map(y=>y/5),[
    ['Rail-Optimized',teal,capacity.map(x=>[x,moe(1,x)])],
    ['Rail-Only',orange,capacity.map(x=>[x,moe(2,x)])]
  ],[67.5,moe(1),'67.5 GB/s']);
const skew=[0,100/9,100/3,50];
plot('moe-skew','Traffic redirected to slot 0 (%)','Dispatch time (ms)',
  range(6,0,10),[1,1.5,2,2.5,3,3.5],[
    ['Clos',orange,skew.map(x=>[x,moe(0,150,x)])],
    ['Rail-Optimized',teal,skew.map(x=>[x,moe(1,150,x)])]
  ],[100/9,moe(0),'11.1%']);
const powers=range(5,10);
eq(training(1024,45).efficiency,1);
assert.equal((100*training(16384,45).efficiency).toFixed(1),'10.9');
plot('strong-scaling','GPU count (log scale)','Efficiency (%)',powers,range(6,0,20),
  [45,22.5].map((r,i)=>[r+' GB/s',i?orange:teal,powers.map(x=>[x,100*training(2**x,r).efficiency])]));
function goodput(fab){
  return range(8,1).flatMap(burst=>{
    const cfg={...mix,work:2,burst,fab};
    const m=service(cfg,simulate(cfg).time);
    return m.stable?[[burst,m.good/m.period]]:[];
  });
}
const clos=goodput(0), rail=goodput(1);
assert.deepEqual(clos.map(v=>v[1]),[20,20,20]);
assert.deepEqual(rail.map(v=>v[1]),[20,40,40,40,40,40,40]);
plot('pd-goodput','Requests per node pair every 100 ms','Goodput (requests/s)',
  range(8,1),range(6,0,10),[['Clos',orange,clos],['Rail-Optimized',teal,rail]],null,
  [[4.4,20,'Unstable from 4',orange],[6.95,34,'Unstable from 8',teal]]);
