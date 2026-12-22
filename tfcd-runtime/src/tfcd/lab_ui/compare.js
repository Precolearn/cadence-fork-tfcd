"use strict";
const $=id=>document.getElementById(id);
const token=document.querySelector('meta[name="token"]').content;
const controls=Array.from(document.querySelectorAll("button,input,select"));
const labels=["一樣","左","右"];
let memory, current, names, limit, active="起伏", teaching=true, busy=false, auto=false;
let learnSource="chest", testSource="voltage", changed=false;
let playback=0;
const say=(id,s)=>{$(id).textContent=s;};
const visible=(id,show)=>{$(id).hidden=!show;};
function options(select,items){
  select.replaceChildren(...items.map(([key,value])=>new Option(value,key)));
}
function line(where,tag,attrs){
  const e=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [key,v] of Object.entries(attrs))e.setAttribute(key,v);
  where.append(e);
}
function chart(mark,item,lo,hi,review){
  const fmt=n=>review?String(n):(n/1000).toFixed(3);
  const v=item.values, svg=$("chart"+mark), side=mark==="A"?"左":"右";
  say("name"+mark,side+" · "+item.label);
  svg.replaceChildren();
  for(let i=1;i<8;i++)line(svg,"path",{d:"M"+40*i+" 0 v158",class:"grid"});
  for(let i=1;i<4;i++)line(svg,"path",{d:"M0 "+39.5*i+" h320",class:"grid"});
  const positions=v.map((n,j)=>[12+296*j/(v.length-1),142-(n-lo)/(hi-lo)*126]);
  line(svg,"polyline",{points:positions.map(x=>x.join(",")).join(" "),class:"trace"});
  const min=Math.min(...v),max=Math.max(...v);
  for(const value of new Set([min,max])){
    const [cx,cy]=positions[v.indexOf(value)];
    line(svg,"circle",{cx,cy,r:4.7,class:"dot"});
  }
  svg.setAttribute("aria-label",side+"側"+item.label+"，最低 "+fmt(min)+"，最高 "+fmt(max)+"，差 "+fmt(max-min));
  const strong=document.createElement("strong");
  strong.textContent="差 "+fmt(max-min);
  const edges=document.createElement("span");
  edges.className="edges";
  edges.textContent="首 "+fmt(v[0])+" · 末 "+fmt(v.at(-1));
  $("details"+mark).replaceChildren(fmt(min)+" 至 "+fmt(max)+"  ",strong,edges);
}
function present(pair){
  visible("plot",!!pair);
  visible("empty",!pair);
  if(!pair)return;
  const [left,right]=pair.channels,all=left.values.concat(right.values);
  const min=Math.min(...all),max=Math.max(...all);
  const synthetic=pair.review||pair.extension;
  chart("A",left,min,max===min?max+1:max,synthetic);
  chart("B",right,min,max===min?max+1:max,synthetic);
  say("scale",synthetic?(pair.repeated?"重問舊例":"合成曲線")+" · "+left.values.length+" 個整數點 · 同刻度":pair.title+" · 同刻度 "+pair.unit+" · 每 "+pair.interval+"取樣一次");
}
function message(s){
  $("error").querySelector("span").textContent=s;
  visible("error",Boolean(s));
}
async function exchange(data){
  const response=await fetch("/api",{method:"POST",headers:{"Content-Type":"application/json","X-Lab":token},
    body:JSON.stringify({action:"compare",...data})});
  if(!response.ok)throw new Error(response.status===400?"請確認輸入和最新記憶。若其他分頁已教過，請重新讀取。":"沒有收到完整結果。請先重新讀取本機記憶。");
  const answer=await response.json();
  if(answer.physical_authority!==false||!answer.sha256)throw new Error("缺少可核對的回覆。");
  return answer;
}
function sync(){
  for(const element of controls)element.disabled=busy||auto;
  for(const button of $("topics").querySelectorAll("button"))button.disabled=busy||auto;
  if(auto)$("auto").disabled=false;
  if(!busy&&!auto){
    const noQuestion=changed||!current?.question;
    document.querySelectorAll("[data-choice]").forEach(b=>b.disabled=noQuestion);
    $("auto").disabled=noQuestion;
    $("undo").disabled=changed||!current?.last;
    $("start").disabled=!teaching&&($("left").value===$("right").value);
  }
  say("auto",auto?"暫停示範":"連續示範");
}
function sources(){
  const optionsList=names[$("source").value].names.map((v,j)=>[String(j),(j+1)+" · "+v]);
  for(const id of ["left","right"])options($(id),optionsList);
  $("right").selectedIndex=1;
}
function remember(){
  const box=$("topics");
  box.replaceChildren();
  for(const w of Object.keys(memory.words)){
    const b=document.createElement("button");
    b.type="button"; b.textContent=w;
    b.setAttribute("aria-pressed",String(w===active));
    b.disabled=busy||auto;
    b.onclick=()=>{if(!busy&&!auto){$("word").value=w;refresh();}};
    box.append(b);
  }
  if(!box.childElementCount)say("topics","還沒有示範。");
  const other=$("tie").value;
  const choices=Object.keys(memory.words).filter(w=>w!==active);
  options($("tie"),[["","不加條件"],...choices.map(w=>[w,w])]);
  if(choices.includes(other))$("tie").value=other;
}
function paint(data){
  const t=data.topic;
  const trial=data.preview||t;
  const extended=!!trial.capacity;
  const proof=!extended&&(data.preview||t.checks);
  const stage=extended?"新規則 "+(t.extended||0)+" / 18 題":proof?"查證 "+(t.checks||0)+" / 8 題":"";
  const scale=trial.capacity||64;
  current=data;memory=data;changed=false;
  say("lessons",stage||t.count+" / 16 題");
  say("amount",trial.survivors);
  say("capacity",extended?"/ 1,232 種寫法仍可能成立":"/ 64 種解釋仍可能成立");
  $("strip").replaceChildren(...Array.from({length:64},(_,index)=>{
    const s=document.createElement("span");if(index<64*trial.survivors/scale)s.className="remaining";return s;
  }));
  const preview=extended?trial.text:"先放寬到容許兩次不同意，重新檢視「"+active+"」。";
  const warning=extended&&trial.disagreements>0?"最少還有 "+trial.disagreements+" 筆示範與解釋不符。":"";
  say("summary",(data.preview?preview:t.count===0?"還不認識「"+active+"」，等第一個示範。":"「"+active+"」"+t.text)+warning);
  $("rules").replaceChildren(...(trial.survivors===1?[]:trial.readings).map(r=>{
    const item=document.createElement("li");item.textContent=r;return item;
  }));
  if(trial.survivors>4){
    const item=document.createElement("li");item.textContent="另有 "+(trial.survivors-4)+" 種解釋";$("rules").append(item);
  }
  visible("suspect",!data.preview&&(!!t.disputed.length||!t.survivors));
  visible("probe",teaching&&!!data.can_review&&!proof&&!extended);
  visible("extension",teaching&&!!data.can_extend&&!data.preview&&!extended);
  visible("prompt",!!(data.question?.review||data.question?.extension));
  const note=data.question?.repeated?"先前的回答有衝突。重看同一對曲線，左右順序可能不同。":data.question?.parity?"改用偶數個點，檢查排在中央的兩個數值。":extended?"這次測試組合規則。提交後需完成 18 題，整段歷史最多可有三筆不同意。":"這是合成曲線。送出第一個答案後，這個詞會暫停使用，直到查完八題。可手動作答，或使用相同的範例老師。";
  say("prompt",note);
  say("suspect",t.disputed.length?"第 "+t.disputed.join("、")+" 題與所有剩餘解釋不符。":"這個詞暫時不能用。可以撤回最近的示範。");
  visible("history",!!data.last);
  if(data.last)say("last",(data.last.extension?"新規則第 "+t.extended:data.last.review?"查證第 "+t.checks:"第 "+t.count)+" 題 · 選「"+data.last.label+"」 · 每段 "+data.last.size+" 點");
  remember();
  const q=data.question;
  visible("answers",teaching&&!!q);
  visible("why",!!q);
  visible("decision",!teaching&&!!data.answer);
  if(teaching){
    present(q);
    say("count",stage||"已示範 "+t.count+" 次");
    say("task",q?"哪一邊更符合「"+active+"」？":"這一輪已結束");
    if(q){
      const [tie,left,right]=q.split;
      const why=q.extension?"還有分歧時，優先縮小回答後可能剩下的最大集合。沒有分歧時，繼續用不同曲線核對。":q.transformation?"兩段只有「"+q.transformation+"」這個差異。測試現有解釋能否分辨。":q.review?"查證時優先考慮某些解釋認為會打平的題目。":"系統優先選最能減少分歧的兩段。";
      say("explanation",left+" 種解釋選左，"+right+" 種選右，"+tie+" 種選一樣。這題最多還會剩 "+Math.max(...q.after)+" 種解釋。"+why);
    }else{
      say("emptyText",trial.can_ask?"這組訊號已分不出剩下的解釋。試著換一組來源繼續教。":trial.text);
      visible("go",trial.survivors>0&&!data.preview);
    }
  }else if(data.answer){
    present(data.pair);
    say("count","只讀推論");
    say("task","用「"+active+"」比較");
    say("conclusion",data.answer.text);
    say("because",data.answer.evidence.map(x=>"「"+x.word+"」有 "+x.survivors+" 種解釋，可能答案為"+x.options.join("、")+"。").join("")||"先到教詞義模式給幾次示範。");
  }
}
function valid(){
  $("word").value=$("word").value.trim();
  if(!$("configure").reportValidity())return false;
  const w=$("word").value;
  if(teaching&&!Object.hasOwn(memory.words,w)&&Object.keys(memory.words).length>=limit){
    message("比較詞記憶已滿。請先選一個已學過的詞。");return false;
  }
  return true;
}
async function request(op,extra={}){
  if(busy||!memory)return false;
  if(!valid())return false;
  const w=$("word").value;
  busy=true;sync();message("");
  try{
    const data=await exchange({op,sha256:memory.sha256,word:w,source:$("source").value,...extra});
    active=w;
    paint(data);
    return true;
  }catch(error){message(error.message);dirty();return false;}
  finally{busy=false;sync();}
}
function dirty(){
  changed=true;
  visible("decision",false);visible("answers",false);visible("why",false);
  visible("probe",false);visible("prompt",false);visible("extension",false);
  visible("plot",false);visible("empty",true);visible("go",false);
  say("count","");say("task",teaching?"準備新問題":"準備比較");
  say("emptyText",teaching?"按「讓它選題」讀取這個詞的記憶。":"按「比較兩段」查看結果。");
  sync();
}
async function refresh(){
  if(busy||auto)return;
  if(teaching){await request("help");return;}
  const i=Number($("left").value),j=Number($("right").value);
  if(i===j){dirty();message("請選兩段不同的訊號。");return;}
  await request("judge",{i,j,after:$("tie").value===$("word").value?"":$("tie").value});
}
async function setMode(learn){
  if(auto||busy||!memory||!valid())return;
  teaching=learn;
  $("teach").setAttribute("aria-pressed",String(teaching));
  $("apply").setAttribute("aria-pressed",String(!teaching));
  visible("test",!learn);
  say("start",learn?"讓它選題":"比較兩段");
  $("source").value=learn?learnSource:testSource;
  sources();dirty();await refresh();
}
async function submit(label){
  if(changed||busy||!current?.question||!teaching)return false;
  return request(current.question.extension?"extend":current.question.review?"check":"teach",{label,identity:current.question.identity});
}
function guide(values){
  if($("guide").value==="gap")return Math.abs(values.at(-1)-values[0]);
  if($("guide").value==="rises")return values.slice(1).filter((x,i)=>x>values[i]).length;
  return Math.max(...values)-Math.min(...values);
}
async function loop(){
  if(auto){playback++;auto=false;sync();return;}
  if(busy||!current?.question||changed)return;
  const ticket=++playback;
  auto=true;sync();
  let remaining=current.question.extension?18-(current.topic.extended||0):current.question.review?8-(current.topic.checks||0):16-current.topic.count;
  try{
    while(auto&&ticket===playback&&remaining-->0&&current?.question){
      const [a,b]=current.question.channels.map(c=>guide(c.values));
      if(!(await submit(labels[a===b?0:a>b?1:2])))break;
      if(!current.question)break;
      await new Promise(resolve=>window.setTimeout(resolve,480));
    }
  }finally{if(ticket===playback){auto=false;sync();}}
}
async function init(){
  busy=true;sync();message("");
  try{
    memory=await exchange({op:"open"});names=memory.sources;limit=memory.limit;
    options($("source"),Object.entries(names).map(([k,v])=>[k,v.title]));
    if(!Object.hasOwn(memory.words,active)&&Object.keys(memory.words).length>=limit)active=Object.keys(memory.words)[0];
    $("word").value=active;
    busy=false;
    await setMode(true);
  }catch(error){message(error.message);busy=false;sync();}
}
$("reload").onclick=()=>location.reload();
$("configure").onsubmit=e=>{e.preventDefault();refresh();};
$("word").oninput=dirty;
$("source").onchange=()=>{
  if(teaching)learnSource=$("source").value;
  else testSource=$("source").value;
  sources();dirty();refresh();
};
for(const id of ["left","right","tie"])$(id).onchange=()=>{dirty();refresh();};
$("teach").onclick=()=>setMode(true);
$("apply").onclick=()=>setMode(false);
$("go").onclick=()=>{testSource="voltage";setMode(false);};
$("auto").onclick=loop;
$("review").onclick=()=>request("probe");
$("grow").onclick=()=>request("grow");
document.querySelectorAll("[data-choice]").forEach(b=>b.onclick=()=>submit(b.dataset.choice));
$("undo").onclick=async()=>{
  if(!current?.last||auto||busy||changed)return;
  if(await request("undo"))await refresh();
};
document.addEventListener("visibilitychange",()=>{if(document.hidden&&auto){playback++;auto=false;sync();}});
init();
