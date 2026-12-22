"use strict";
const $ = id => document.getElementById(id);
const nonce = document.querySelector('meta[name=token]').content;
const names = ["上行音","下行音","雙響","顫音"];
const showWord = w => w==="∅"?"其他":w||"未確定";
const clips = [tone(0)];
let current=0, state=null, busy=false, audio=null, source=null;
let capture=null, pending=false, timer=null, lost=false, reading=false;
const action = "sound";
const fixed = [...document.querySelectorAll("button,select")];
const tones = [...document.querySelectorAll("[data-tone]")];

function tone(type){
  const samples=new Float32Array(5200);
  for(let i=0;i<samples.length;i++){
    const t=i/8000, k=Math.min(2,Math.floor(t*3/.65));
    const u=(t*3/.65)%1, v=(t*2/.65)%1;
    const f=type===0?[277,440,740][k]:type===1?[940,550,350][k]:type===2?1650:175;
    const angle=2*Math.PI*t*f+(type===3?4*Math.sin(50*t):0);
    const env=type===3?Math.sin(Math.PI*t/.65):type===2?Math.min(1,50*v)*Math.exp(-6*v):Math.sin(Math.PI*u)**.42;
    samples[i]=(.62*Math.sin(angle)+.15*Math.sin(2*angle))*env;
  }
  return {samples,title:names[type],type};
}

function encode(clip){
  const view=new DataView(new ArrayBuffer(clip.samples.length*2));
  clip.samples.forEach((x,i)=>view.setInt16(i*2,Math.round(Math.max(-1,Math.min(1,x))*32767),true));
  let chars="";
  for (const n of new Uint8Array(view.buffer)) chars+=String.fromCharCode(n);
  return btoa(chars);
}

function drawWave(){
  const {samples,title} = clips[current];
  $("now").textContent=title;
  $("duration").textContent=(samples.length/8000).toFixed(2)+" 秒";
  const c=$("waveform"),g=c.getContext("2d"),h=c.height,w=c.width;
  g.clearRect(0,0,w,h);
  g.fillStyle="#20443e";
  for(let i=0;i<=16;i++)g.fillRect(w*i/16,0,1,h);
  for(let i=1;i<4;i++)g.fillRect(0,h*i/4,w,1);
  g.fillStyle="#87e8c2";
  const bars=185;
  for(let i=0;i<bars;i++){
    let peak=0;
    for(let j=Math.floor(samples.length*i/bars);j<samples.length*(i+1)/bars;j++)peak=Math.max(peak,Math.abs(samples[j]));
    const amp=Math.max(1.6,Math.min(.94,peak*1.15)*h/2);
    g.fillRect(1+i*w/bars,h/2-amp,3.6,2*amp);
  }
}
function el(name,attrs,parent){
  const item=document.createElementNS("http://www.w3.org/2000/svg",name);
  for (const [attr,value] of Object.entries(attrs)) item.setAttribute(attr,value);
  parent.append(item);return item;
}
function renderGrid(answer){
  const svg=$("grid");svg.replaceChildren();
  const xy=([x,y])=>[87+59*x,161-33*y];
  const origin=state?.position;
  const path=answer?.path??[];
  for(let i=0;i<5;i++){
    el("path",{d:"M87 "+(29+33*i)+"h236M"+(87+59*i)+" 29v132",stroke:"#c0d7cb","stroke-width":1},svg);
    for(let j=0;j<5;j++){
      const [cx,cy]=xy([i,j]);
      el("circle",{cx,cy,r:3,fill:"#91b7a7"},svg);
    }
  }
  if(!origin)return;
  const [cx,cy]=xy(origin);
  el("circle",{cx,cy,r:14,fill:"#0a8968","fill-opacity":".14"},svg);
  let prev=origin;
  for(const next of path.slice(1)){
    const [x,y]=xy(prev),[u,v]=xy(next), dx=u-x,dy=v-y;
    const d=Math.abs(dx)>60?"M"+x+" "+y+"h"+(-Math.sign(dx)*26)+"M"+u+" "+v+"h"+(Math.sign(dx)*26)
       :Math.abs(dy)>34?"M"+x+" "+y+"v"+(-Math.sign(dy)*19)+"M"+u+" "+v+"v"+(Math.sign(dy)*19)
       :"M"+x+" "+y+"L"+u+" "+v;
    el("path",{d,stroke:"#d86924","stroke-width":4,"stroke-linecap":"round"},svg);
    el("circle",{cx:u,cy:v,r:4,fill:"#c35924"},svg);prev=next;
  }
  if(path.length){
    const [x,y]=xy(prev);el("rect",{x:x-9,y:y-9,rx:3,width:18,height:18,fill:"#933e14"},svg);
  }
  el("circle",{cx,cy,r:7,stroke:"#fff","stroke-width":2,fill:"#087456"},svg);
  svg.setAttribute("aria-label","起點 "+origin+(path.length?"，依序到達 "+path.slice(1).join("、"):"，尚未推演"));
}

function say(text){$("note").textContent=text;}
function failure(text){
  $("error").querySelector("span").textContent=text;
  $("error").hidden=false;
  say(text);
}

function drawAnswer(answer=null){
  renderGrid(answer);
  $("details").hidden=!answer;
  $("details").open=false;
  $("measures").replaceChildren();
  $("moves").textContent="";
  if(!answer){
    $("heard").textContent="尚未試聽";
    $("message").textContent=state?.bytes?"完成選擇後，按上方按鈕試聽。":"先記住一段聲音，再把它和已學過的動作連起來。";
    return;
  }
  $("heard").textContent="聽到「"+answer.heard.map(v=>showWord(v.word)).join("、")+"」";
  $("message").textContent=answer.text;
  if(answer.path.length){
    $("moves").textContent="按鍵 "+answer.keys.join(" → ")+"　路徑 "+answer.path.map(v=>"("+v.join(", ")+")").join(" → ");
  }
  (answer.attempts||answer.heard).forEach((v,j)=>{
    const p=document.createElement("p");
    p.textContent="第 "+(j+1)+" 段，最像「"+showWord(v.first)+"」。距離 "+v.distance.toFixed(2)+"，上限 "+v.limit.toFixed(2)+(v.rival===null?"。":"，次近 "+v.rival.toFixed(2)+"。");
    $("measures").append(p);
  });
  const p=document.createElement("p");
  p.textContent="距離越小越像。若有第二個詞，最近的距離須不大於次近距離的 80%。平手、超出上限或判為「其他」時會拒答。";
  $("measures").append(p);
}
function button(text,handler,parent){
  const b=document.createElement("button");b.textContent=text;
  b.addEventListener("click",handler);parent.append(b);return b;
}
function update(){
  const locked=busy||pending||!!capture||reading;
  const n=clips.length;
  const mode=$("mode").value;
  const valid=mode==="language"?n===3:mode==="repeat"?n===2:true;
  for(const b of fixed)b.disabled=locked;
  $("reload").disabled=locked;
  $("record").disabled=busy||pending||reading||(!capture&&(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder));
  $("record").textContent=capture?"結束錄音":"開始錄音";
  $("record").classList.toggle("recording",!!capture);
  $("mic").textContent=pending?"等候瀏覽器許可":capture?"錄音中…":reading?"解碼中…":$("record").disabled&&!locked?"瀏覽器不支援錄音":"麥克風未啟用";
  $("hear").disabled=locked||!state?.bytes||!valid;
  $("teach").disabled=$("ask").disabled=$("place").disabled=locked||!state;
  $("remove").disabled=locked||n===1;
  $("count").textContent=n+" / 3 段";
  $("pair").textContent="第 "+(current+1)+" 段表示";
  $("modeHint").textContent=mode==="language"?"依序放入動作詞、連接詞、動作詞。需先在主頁教過新語。":mode==="repeat"?"放入同一個詞的兩次不同錄音。兩次最像的詞需一致，且至少一次通過辨認。":"依編號串起動作，教過的組合動作也可以使用。";
  $("hear").textContent=!valid?"請放入 "+(mode==="language"?"3":"2")+" 段":!state?.bytes?"請先教一段聲音":"試聽全部片段";
  $("clips").replaceChildren();
  clips.forEach((v,i)=>{
    const b=button((i+1)+" · "+v.title,()=>pick(i),$("clips"));
    b.disabled=locked;
    b.setAttribute("aria-pressed",i===current);
  });
  if(n<3){
    const b=button("＋ 加一段",()=>{
      clips.push(tone(((clips[current].type??0)+1)%4));
      pick(clips.length-1);
    },$("clips"));
    b.id="add";b.disabled=locked;
  }
  for(const b of tones)b.setAttribute("aria-pressed",Number(b.dataset.tone)===clips[current].type);
  for(const b of $("memory").querySelectorAll("button"))b.disabled=locked;
  drawWave();
}
function stopPlay(){
  if(source){try{source.stop();}catch{} source=null;}
}
function pick(i,clip=null){
  stopPlay();
  if(clip)clips[i]=clip;
  current=i;
  $("error").hidden=true;
  say("目前選擇第 "+(i+1)+" 段。記住只會教這一段，試聽會使用所有片段。");
  drawAnswer();update();
}
function refresh(){
  const old=$("word").value;
  const names=[...state.words,"∅"];
  $("word").replaceChildren(...names.map(w=>new Option(showWord(w)+(Object.hasOwn(state.memory,w)?" · "+state.memory[w]:""),w)));
  if(names.includes(old))$("word").value=old;
  else if(names.includes("右"))$("word").value="右";
  $("syntax").textContent="目前已學的新語句子有 "+state.syntax.length+" 句。"+state.syntax.slice(-3).join("、");
  $("world").value=state.world;
  $("location").textContent=state.title+(state.position?" · ("+state.position.join(", ")+")":"");
  $("ready").textContent=state.ready?"已觀察":"需要重新觀察";
  $("capacity").textContent=Object.keys(state.memory).length+" / 12 個名稱 · "+state.bytes.toLocaleString("zh-TW")+" B";
  $("memory").replaceChildren();
  if(!state.bytes)$("memory").textContent="還沒有示範。";
  for(const [key,n] of Object.entries(state.memory)){
    const name=showWord(key);
    const b=button(name+"　"+n+" / 8　×",()=>{
      if(confirm("從目前記憶移除「"+name+"」的 "+n+" 段聲音特徵？動作、語句與舊版備份不會移除。"))send("forget",{label:key});
    },$("memory"));
    b.setAttribute("aria-label",name+"，"+n+" 份示範，移除聲音");
  }
  drawAnswer(state.answer);
}
async function send(op,fields={}){
  if(busy||pending||capture||reading)return;
  stopPlay();
  busy=true;update();$("error").hidden=true;
  say(op==="place"?"正在探索這個環境…":"正在本機處理…");
  const msg={action,op,...fields};
  if(op!=="view")msg.sha256=state.sha256;
  try{
    const result=await fetch("/sound",{method:"POST",headers:{"Content-Type":"application/json","X-Lab":nonce},body:JSON.stringify(msg)});
    if(!result.ok){
      if(result.status===403)throw Error("本機服務已重新啟動，請重新整理此頁。");
      if(result.status===503)throw Error("記憶沒有完成寫入。請重新啟動實驗室再讀取。");
      throw Error(op==="repeat"?"需要兩次不同的錄音。也請檢查音量與記憶版本。":"請確認音量、詞數與本機記憶版本，再重新讀取。");
    }
    state=await result.json();
    if(state.selected!==null)current=state.selected;
    refresh();
    say(state.message||(state.answer?"試聽完成，只做推演。":state.bytes?"已讀取上次的聲音記憶。":"已放入上行音。先選「右」，再按「記住這一段」。"));
  }catch(err){drawAnswer();failure(err.message||"無法連線到本機服務。");}
  finally{busy=false;update();}
}
for(const b of tones)b.onclick=()=>pick(current,tone(Number(b.dataset.tone)));
$("remove").onclick=()=>{clips.splice(current,1);pick(Math.min(current,clips.length-1));};
$("reload").onclick=()=>send("view");
$("teach").onclick=()=>send("teach",{audio:encode(clips[current]),label:$("word").value});
$("ask").onclick=()=>send("ask",{clips:clips.map(encode)});
$("place").onclick=()=>send("place",{world:$("world").value});
$("world").onchange=()=>send("place",{world:$("world").value});
$("mode").onchange=()=>{drawAnswer();update();};
$("hear").onclick=()=>{
  const mode=$("mode").value, frames=clips.map(encode);
  if(mode==="repeat")send("repeat",{clips:frames});
  else send("hear",{mode,clips:frames});
};

$("play").onclick=async()=>{
  try{
    stopPlay();
    audio??=new AudioContext();
    await audio.resume();
    const {samples}=clips[current];
    const buffer=audio.createBuffer(1,samples.length,8000);
    buffer.copyToChannel(samples,0);
    const gain=audio.createGain();gain.gain.value=.25;
    source=audio.createBufferSource();
    source.buffer=buffer;source.connect(gain);gain.connect(audio.destination);
    source.onended=()=>gain.disconnect();
    source.start();
  }catch{failure("無法播放。請檢查瀏覽器的音訊支援。");}
};
async function readSound(blob,title){
  if(lost)return;
  reading=true;
  update();
  try{
    if(!blob.size||blob.size>1000000)throw Error("請選擇小於或等於 1 MB 的音檔。");
    const decoder=new OfflineAudioContext(1,1,8000);
    const raw=await decoder.decodeAudioData(await blob.arrayBuffer());
    if(raw.sampleRate!==8000||raw.length<640||raw.length>24000)throw Error("每段需要 0.08 到 3 秒。");
    const samples=new Float32Array(raw.length);
    for(let c=0;c<raw.numberOfChannels;c++){
      const data=raw.getChannelData(c);
      for(let i=0;i<raw.length;i++)samples[i]+=data[i]/raw.numberOfChannels;
    }
    let sum=0,square=0;
    for(const x of samples){sum+=x;square+=x*x;}
    if(square/samples.length-(sum/samples.length)**2<1e-7)throw Error("聲音太小，請再試一次。");
    if(!lost)pick(current,{samples,title,type:null});
  }catch(err){failure(err instanceof DOMException?"無法讀取音訊，請改用短 WAV 音檔。":err.message);}
  finally{reading=false;update();}
}
$("browse").onclick=()=>$("file").click();
$("file").onchange=()=>{
  const f=$("file").files[0];$("file").value="";
  if(f)readSound(f,"音檔");
};
function closeTracks(stream){stream.getTracks().forEach(track=>track.stop());}
function finishRecording(){
  clearTimeout(timer);
  if(!capture)return;
  const live=capture;
  try{if(live.state!=="inactive")live.stop();}
  finally{closeTracks(live.stream);}
}
$("record").onclick=async()=>{
  if(capture){finishRecording();return;}
  stopPlay();
  pending=true;update();
  let stream;
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:true,video:false});
    if(lost||document.hidden){closeTracks(stream);return;}
    const recorder=new MediaRecorder(stream);
    const chunks=[];
    let failed=false;
    recorder.ondataavailable=e=>{if(!lost&&e.data.size)chunks.push(e.data);};
    recorder.onerror=()=>{failed=true;finishRecording();failure("錄音中斷，未送出片段。");};
    recorder.onstop=()=>{
      closeTracks(stream);clearTimeout(timer);capture=null;
      if(!lost&&!failed)readSound(new Blob(chunks,{type:recorder.mimeType}),"錄音");
      else update();
    };
    recorder.start();
    capture=recorder;
    timer=setTimeout(finishRecording,2400);
  }catch{
    if(stream)closeTracks(stream);
    capture=null;
    failure("未取得錄音或裝置無法使用。也可以選擇本機音檔或上方的合成音。");
  }finally{pending=false;update();}
};
document.addEventListener("visibilitychange",()=>{if(document.hidden){stopPlay();finishRecording();}});
window.addEventListener("pagehide",()=>{
  lost=true;stopPlay();finishRecording();
  if(audio)audio.close().catch(()=>{});
  for(const clip of clips)clip.samples.fill(0);
  clips.splice(0,clips.length,tone(0));current=0;
});
window.addEventListener("pageshow",event=>{
  if(event.persisted)location.reload();
});
update();send("view");
