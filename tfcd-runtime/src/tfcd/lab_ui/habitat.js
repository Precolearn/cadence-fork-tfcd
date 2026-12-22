"use strict";
const $=id=>document.getElementById(id);
const put=(id,value)=>{$(id).textContent=value;};
const visible=(id,show)=>{$(id).hidden=!show;};
const token=document.querySelector('meta[name="token"]').content;
const motion=window.matchMedia("(prefers-reduced-motion: reduce)");
let memory=null, shown=null, busy=false, playing=false, timer=null, frame=0, problem=false;
function node(parent,tag,attrs={},label){
  const item=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [key,v] of Object.entries(attrs))item.setAttribute(key,String(v));
  if(label!==undefined)item.textContent=label;
  parent.append(item);
  return item;
}
const at=([x,y])=>[300+51*(x-y),185+26*(x+y-4)];
const same=(a,b)=>a[0]===b[0]&&a[1]===b[1];
const leap=(a,b)=>Math.abs(a[0]-b[0])+Math.abs(a[1]-b[1])>1;
const xy=(x,y)=>"translate("+x+" "+y+")";
function board(){
  const ground=$("shelf");
  for(let s=0;s<=8;s++)for(let u=Math.max(0,s-4);u<=Math.min(4,s);u++){
    const [x,y]=at([u,s-u]);
    const g=node(ground,"g",{transform:xy(x,y)});
    node(g,"path",{d:"M-49 0 0 24 49 0V9L0 34-49 9Z",fill:"#113531",stroke:"#0a2926","stroke-width":1.6});
    node(g,"path",{d:"M0 24 49 0V9L0 34Z",fill:"#0b2e2b"});
    node(g,"path",{d:"M-49 0 0-24 49 0 0 24Z",fill:"url(#plate)",stroke:"#4d8076","stroke-width":1.2});
    node(g,"circle",{r:2.6,fill:"#74a89a"});
    if(s-u===4)node(g,"text",{x:-29,y:40,fill:"#9cc5bb","font-size":17,"text-anchor":"middle"},u);
    if(u===4)node(g,"text",{x:29,y:40,fill:"#9cc5bb","font-size":17,"text-anchor":"middle"},s-u);
  }
}
function route(coords,actual){
  const color=actual?"#96ffc3":"#efc486";
  const part=$("lines");
  for(let i=1;i<coords.length;i++){
    const [a,b]=at(coords[i-1]),[x,y]=at(coords[i]);
    if(leap(coords[i-1],coords[i])){
      for(const [cx,cy] of [[a,b],[x,y]])node(part,"circle",{cx,cy,r:12,stroke:color,fill:"none","stroke-width":3,"stroke-dasharray":"5 4"});
    }else{
      node(part,"line",{x1:a,y1:b,x2:x,y2:y,stroke:color,"stroke-width":actual?5:3,"stroke-linecap":"round","stroke-dasharray":actual?"none":"8 7"});
    }
    node(part,"circle",{cx:x,cy:y,r:actual?5:4,fill:color});
  }
}
function pole(coord,index,picked,dx){
  const [x,y]=at(coord);
  const color=index?"#ffce8e":"#adfbc8";
  const g=node($("stations"),"g",{transform:xy(x,y)});
  node(g,"ellipse",{rx:26,ry:12,fill:color,"fill-opacity":.16,stroke:color,"stroke-width":picked?3:1});
  node(g,"path",{d:"M0 0L"+dx+" -15V-43",stroke:color,"stroke-width":2.6,fill:"none"});
  node(g,"circle",{cx:dx,cy:-45,r:17,fill:color,stroke:"#183e38","stroke-width":2});
  node(g,"text",{x:dx,y:-38,fill:"#14332c","text-anchor":"middle","font-weight":750,"font-size":20},index?"乙":"甲");
}
function renderMap(item,animate=false){
  cancelAnimationFrame(frame);
  $("lines").replaceChildren();$("stations").replaceChildren();
  const pet=$("sprout");
  const path=item?item.path:[[2,2]];
  const move=p=>pet.setAttribute("transform",xy(...p));
  if(item){
    route(item.alternative,false);route(path,true);
    const sign=at(item.goals[0])[0]<=at(item.goals[1])[0]?-1:1;
    item.goals.forEach((p,i)=>pole(p,i,i+1===item.side,(i?-1:1)*sign*47));
    const [x,y]=at(path[0]);
    node($("lines"),"circle",{cx:x,cy:y,r:8,fill:"#133b35",stroke:"#99fcc8","stroke-width":3});
  }
  const final=at(path.at(-1));
  $("island").setAttribute("aria-label",item?"模擬路線 "+path.map(p=>p.join("、")).join(" 到 ")+"。抵達"+(item.side===1?"甲":"乙")+"站。":"五乘五棲地，等待探索");
  if(!item||!animate||motion.matches){move(final);return;}
  const start=performance.now(),duration=Math.min(Number($("pace").value)*.73,160*item.keys.length+130);
  function tick(now){
    const t=Math.min(1,Math.max(0,(now-start)/duration))*(path.length-1);
    const i=Math.min(path.length-2,Math.floor(t)),s=t-i;
    const a=path[i],b=path[i+1];
    if(leap(a,b))move(at(s<.5?a:b));
    else{
      const [x,y]=at(a),[u,v]=at(b);
      move([x+(u-x)*s,y+(v-y)*s-6*Math.sin(s*Math.PI)]);
    }
    if(t<path.length-1)frame=requestAnimationFrame(tick);
  }
  move(at(path[0]));frame=requestAnimationFrame(tick);
}
function signal(id,data,lo,hi,color,label){
  const svg=$(id);svg.replaceChildren();
  const from=Number(Math.min(...data)/1000),to=Number(Math.max(...data)/1000);
  svg.setAttribute("aria-label",label+"站，最低 "+from+"，最高 "+to+"。");
  for(let i=0;i<3;i++)node(svg,"path",{d:"M5 "+(13+37*i)+"h190",stroke:"#d3e3dc","stroke-width":1.3,fill:"none"});
  const pts=data.map((v,i)=>[6+188*i/(data.length-1),90-80*(v-lo)/(hi-lo||1)]);
  node(svg,"polyline",{points:pts.map(p=>p.join(",")).join(" "),fill:"none",stroke:color,"stroke-width":2.5,"stroke-linejoin":"round"});
  for(const [cx,cy] of [pts[0],pts.at(-1)])node(svg,"circle",{cx,cy,r:3.4,fill:color});
}
function details(item,animate){
  shown=item;
  visible("intro",!item);visible("details",!!item);
  const room=item?.room||memory.room;
  $("island").closest(".terrain").dataset.room=room;
  put("moment",item?"第 "+item.turn+" 次到站 · "+item.source:"準備出發 · "+memory.source);
  put("world",item?.world||memory.world);
  put("cause",item?.motive||"待觀察");
  put("steps",item?item.keys.length+" 步 · 儲量 "+item.before+" → "+item.after:"尚未移動");
  const past=!!item&&item.turn!==memory.turn;
  visible("latest",past);
  const level=past?item.after:memory.level;
  put("when",past?"當時儲量":"模擬儲量");
  put("fuel",level+" / "+memory.capacity);
  $("resource").value=level;
  renderMap(item,animate);
  if(!item)return;
  const [left,right]=item.values,values=left.concat(right);
  const lo=Math.min(...values),hi=Math.max(...values);
  signal("chartA",left,lo,hi,"#007b59","甲");
  signal("chartB",right,lo,hi,"#b5641e","乙");
  const selected=item.side===1;
  $("a").closest("figure").classList.toggle("picked",selected);
  $("b").closest("figure").classList.toggle("picked",!selected);
  put("a",selected?"已選 · "+item.keys.length+" 步":(item.alternative.length-1)+" 步");
  put("b",selected?(item.alternative.length-1)+" 步":"已選 · "+item.keys.length+" 步");
  put("scale",item.source+" · "+left.length+" 點 · "+(lo/1000).toFixed(3)+" 至 "+(hi/1000).toFixed(3)+" "+item.unit);
  put("before",item.summary+item.decision);
  put("paid","到站後　+"+item.charge+" 點　−"+item.cost+" 點");
  put("result",item.outcome);
  put("hypothesis",(item.recall?"參考記憶 "+item.recall+"。":"")+(item.forecast===1?"當時優先採用":"當時的可能解釋之一")+"「"+item.sample+"」。");
}
function review(){
  const m=memory;
  $("recent").replaceChildren(...m.recent.map(row=>{
    const b=document.createElement("button");
    b.disabled=playing||busy;
    b.className=row.charge===10?"high":row.charge===4?"mid":"low";
    b.setAttribute("aria-pressed",String(shown?.turn===row.turn));
    b.setAttribute("aria-label","回看第 "+row.turn+" 次，補給 "+row.charge+" 點"+(row.switched?"，重新學習":""));
    const s=document.createElement("small");s.textContent="#"+row.turn;
    b.append(s,"+"+row.charge);
    b.onclick=()=>request("recall",{turn:row.turn});
    return b;
  }));
  put("stats","共 "+m.turn+" 次 · 滿額 "+m.hits+" · 平手 "+m.ties+" · 未取得 "+(m.turn-m.hits-m.ties));
  put("trace",m.turn?"共取得 "+m.gained+" 點，花費 "+m.spent+" 點，超出上限 "+m.spill+" 點，休息 "+m.rests+" 次。":"走過的路和看過的曲線會留在本機記憶。");
  put("recall",m.recall?"回想記憶 "+m.recall:"改變解釋 "+m.changes+" 次");
  put("memory",m.support?"目前這組經驗有 "+m.support+" 筆回饋。共有 "+m.count+" 種寫法相容，下一回優先考慮其中 "+m.focus+" 種。":"取得補給之後，才會開始學習。");
  $("ideas").replaceChildren(...m.samples.map(s=>{const p=document.createElement("p");p.textContent=s;return p;}));
  put("book",m.records.length?m.records.map(r=>"記憶 "+r.id+" · 第 "+r.until+" 次前後，累計 "+r.seen+" 筆回饋。"+r.samples[0]+"。").join("　"):"遇到矛盾後，至少有六筆回饋的舊經驗會留待回想。");
}
function sync(){
  const locked=busy||playing||!memory||problem;
  for(const key of ["one","shift","word","compare","latest"])$(key).disabled=locked;
  $("play").disabled=!playing&&(busy||!memory||problem);
  $("play").setAttribute("aria-pressed",String(playing));
  put("play",playing?"暫停探索":memory?.turn?"繼續探索":"開始探索");
  put("motion",problem?"已停止":playing?"探索中":busy?"處理中":"暫停中");
  $("motion").parentElement.classList.toggle("running",playing);
  for(const b of $("recent").querySelectorAll("button"))b.disabled=locked;
}
function paint(m){
  memory=m;
  let message=m.text;
  if(m.event==="open")message=m.turn?"已讀取上次到站紀錄。":"按「開始探索」連續觀察，或試走一回。";
  if(m.event==="fed"&&m.oriented)message+=" 這回先用 "+m.oriented+" 步確認地圖。";
  if(m.event!=="relate")put("narration",message);
  details(m.selected||m.last,m.event==="fed");
  review();
  visible("associate",m.words.length>0);
  const previous=$("word").value;
  $("word").replaceChildren(...m.words.map(key=>new Option(key,key)));
  if(m.words.includes(previous))$("word").value=previous;
  put("wordAnswer",m.event==="relate"?message:"只重看這次的兩條曲線，不影響接下來的選擇。");
}
function pause(){
  playing=false;
  window.clearTimeout(timer);
  sync();
}
async function request(op,args={}){
  if(busy||(!memory&&op!=="open"))return;
  busy=true;sync();
  try{
    const payload={action:"habitat",op,...args};
    if(op!=="open")payload.sha256=memory.sha256;
    const res=await fetch("/api",{method:"POST",headers:{"Content-Type":"application/json","X-Lab":token},body:JSON.stringify(payload)});
    if(!res.ok)throw new Error(res.status===400?"記憶已更新，請重新讀取後再試。":"本回沒有收到確認。請先重新讀取本機記憶。");
    const row=await res.json();
    if(!row.sha256||row.physical_authority!==false)throw new Error("缺少本機紀錄。");
    problem=false;visible("error",false);paint(row);
  }catch(e){
    problem=true;pause();put("problem",e.message);visible("error",true);
  }finally{busy=false;sync();}
}
async function live(){
  if(!playing||document.hidden){pause();return;}
  await request("advance");
  if(playing)timer=window.setTimeout(live,Number($("pace").value));
}
$("play").onclick=()=>{
  if(playing){pause();return;}
  if(!busy&&memory){playing=true;sync();live();}
};
$("one").onclick=()=>request("advance");
$("shift").onclick=()=>request("change");
$("refresh").onclick=()=>request("open");
$("latest").onclick=()=>request("open");
$("word").onchange=()=>put("wordAnswer","按「比較」查看這個詞的判斷。");
$("compare").onclick=()=>{if(shown)request("relate",{turn:shown.turn,word:$("word").value});};
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
window.addEventListener("pagehide",pause);
board();request("open");
