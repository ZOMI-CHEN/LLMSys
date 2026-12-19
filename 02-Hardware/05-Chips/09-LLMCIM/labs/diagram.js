// Teaching views only. The two numerical experiments are in lab.html.
const mode=location.search.slice(1);
const $=s=>document.querySelector(s);
const labels={
  cycle:["第 1 拍 · 低位","第 2 拍 · 高位"],
  fusion:["只迁移 Up","迁移 Gate 和 Up","迁移完整 FFN"],
  hybrid:["无符号","两侧均为补码"]
}[mode];
let a=4,b=2,state=0;
const isDigital=(x,y)=>y>=(x>=4?2:6);
const coefficient=(x,y)=>state && ((x===7)!==(y===7)) ? -1 : 1;
function describe(){
  const sign=coefficient(a,b);
  const digital=isDigital(a,b);
  const weight=sign*2**(a+b);
  $("output").textContent="输入位 "+a+"，权重位 "+b+"，"+(digital?"数字域":"模拟域")+
    "。位权为 "+weight+"，该格的计数多 1，最终点积变化 "+(weight>0?"+":"")+weight+"。";
}
function show(i){
  state=i;
  document.querySelectorAll("nav button").forEach((el,j)=>el.setAttribute("aria-pressed",i===j));
  if(mode==="hybrid"){
    $("#bits").querySelectorAll("button").forEach(el=>{
      const [x,y]=el.value.split(",").map(Number);
      el.innerHTML=(coefficient(x,y)<0?"−":"")+"2<sup>"+(x+y)+"</sup>";
    });
    describe();
    return;
  }
  let message;
  if(mode==="cycle"){
    const x=[3,2].map(v=>(v>>i)&1);
    const counts=[0,1].map(j=>[1,3].reduce((sum,w,r)=>sum+x[r]*((w>>j)&1),0));
    const value=(counts[0]+2*counts[1])<<i;
    message="输入 ["+x.join(", ")+"]，两个计数为 "+counts.join(" 和 ")+"。恢复位权后加 "+value+"，累加器从 "+i+" 更新到 "+(i+value)+"。";
  }else{
    const input=sweep.dense.k*2/1024,wide=sweep.dense.n*2/1024;
    const returns=[wide,2*wide,input][i];
    message="橙线标出跨接口的激活。输入只发送一次，"+["返回 Up","分别返回 Gate 和 Up","仅返回 Down"][i]+"。共 "+input+" + "+returns+" = "+(input+returns)+" KiB。";
  }
  $("#body").innerHTML='<img src="../images/'+mode+i+'.png" alt="'+labels[i]+'">';
  $("output").textContent=message;
}
if(mode==="hybrid"){
  $("#body").innerHTML='行对应输入位，列对应权重位。格内显示部分积位权。蓝色为数字域，橙色为模拟域。<div id="bits"></div>';
  const grid=$("#bits");
  for(let x=8;x>=0;x--)for(let y=8;y>=0;y--){
    if(x===8 || y===8){
      const v=document.createElement("b");
      v.textContent=x===8?(y===8?"X/W":"W"+y):"X"+x;
      grid.append(v);
      continue;
    }
    const el=document.createElement("button");
    el.value=[x,y].join(",");
    el.className=isDigital(x,y)?"digital":"analog";
    el.setAttribute("aria-label","输入位 "+x+" 权重位 "+y);
    el.onpointerenter=el.onfocus=el.onclick=()=>{
      const old=grid.querySelector("[aria-current]");
      if(old)old.removeAttribute("aria-current");
      el.setAttribute("aria-current","true");
      a=x;b=y;describe();
    };
    grid.append(el);
  }
  grid.querySelector('[value="4,2"]').click();
}
labels.forEach((label,i)=>{
  const el=document.createElement("button");
  el.textContent=label;el.onclick=()=>show(i);$("nav").append(el);
});
show(0);
new ResizeObserver(()=>{
  if(window.frameElement)window.frameElement.style.height=$("main").offsetHeight+6+"px";
}).observe($("main"));
