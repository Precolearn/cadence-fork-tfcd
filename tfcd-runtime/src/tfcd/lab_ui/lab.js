'use strict';
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name=token]').content;
const labels = {
  track: ['環形座標', '越過邊界會從另一側出現。'],
  tanks: ['水位刻度', '兩個水槽各有 0 至 4 五個刻度。'],
  gear: ['分段機構', '觀察第二軸如何影響第一軸的方向。']
};
let view, trial, pending = false;
const fmt = n => n.toLocaleString('zh-TW');
const node = (tag, text) => { const el=document.createElement(tag); el.textContent=text; return el; };
function draw(tag, parent, attrs, text) {
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
  if (text!==undefined) el.textContent=text;
  parent.append(el); return el;
}
const pos = ([x,y])=>[90+90*x,46+56*(4-y)];
function line(g,from,to,color,width,dash='none') {
  const [x1,y1]=pos(from),[x2,y2]=pos(to);
  const attr={stroke:color,'stroke-linecap':'round','stroke-width':width,'stroke-dasharray':dash};
  if (Math.abs(x1-x2)>90 || Math.abs(y1-y2)>56) {
    const dx=Math.sign(x1-x2)*24,dy=Math.sign(y1-y2)*16;
    draw('line',g,{x1,y1,x2:x1+dx,y2:y1+dy,...attr});
    draw('line',g,{x1:x2-dx,y1:y2-dy,x2,y2,...attr});
  } else draw('line',g,{x1,y1,x2,y2,...attr});
}
function grid() {
  const g=$('grid');
  for (let i=0;i<5;i++){
    const [x,y]=pos([i,i]);
    draw('line',g,{x1:x,x2:x,y1:46,y2:270,stroke:'#365b58'});
    draw('line',g,{x1:90,x2:450,y1:y,y2:y,stroke:'#365b58'});
    draw('text',g,{x,y:305,'text-anchor':'middle'},i);
    draw('text',g,{x:50,y:y+5,'text-anchor':'middle'},i);
  }
  for (let i=0;i<5;i++) for(let j=0;j<5;j++){
    const [cx,cy]=pos([i,j]);
    draw('circle',g,{cx,cy,r:5,fill:'#1a3d3b',stroke:'#68968e','stroke-width':1.6});
  }
  draw('text',g,{x:475,y:305},'X');
  draw('text',g,{x:45,y:22},'Y');
}
function route(path,blocked) {
  const g=$('future'); g.replaceChildren();
  if(blocked){
    const [x,y]=pos(blocked);
    draw('circle',g,{cx:x,cy:y,r:14,fill:'#642a26',stroke:'#ffb8a8','stroke-width':2});
    draw('path',g,{d:'M'+(x-6)+' '+(y-6)+'l12 12m0-12l-12 12',stroke:'#ffb8a8','stroke-width':2.2});
  }
  for(let i=1;i<path.length;i++){
    line(g,path[i-1],path[i],'#ffbd70',3,'6 6');
    const [cx,cy]=pos(path[i]);
    draw('circle',g,{cx,cy,r:11,fill:'#ffc782',stroke:'#123432','stroke-width':1.5});
    draw('text',g,{x:cx,y:cy+5,'text-anchor':'middle',class:'path-step'},i);
  }
}
function render(v) {
  view=v;
  const select=$('ink-name'), chosen=select.value;
  const names=[...Object.keys(v.routines),...Object.keys(v.words)];
  select.replaceChildren(...names.map(w=>new Option(w,w)));
  if(names.includes(chosen))select.value=chosen;
  else if(names.includes('右'))select.value='右';
  const signs=Object.entries(v.signs);
  $('ink-count').textContent='已教 '+signs.length+' / 16 個詞'+(signs.length?' · '+signs.map(([w,n])=>w+' × '+n).join('、'):'');
  $('title').textContent=v.title;
  document.querySelectorAll('[data-name]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.name===v.name));
  $('ready').textContent=v.ready?'介入已確認 · 可推演':'證據不足 · 暫停推演';
  $('ready').classList.toggle('wait',!v.ready);
  $('tick').textContent='STEP '+fmt(v.tick);
  $('position').textContent='('+v.position.join(', ')+')';
  $('plot').setAttribute('aria-label',v.title+'，目前位置 '+v.position.join('、'));
  $('agent').setAttribute('transform','translate('+pos(v.position).join(' ')+')');
  $('scene').textContent=labels[v.name][0];
  $('description').textContent=labels[v.name][1];
  $('language').textContent=v.model?'本機小模型':'唯讀查詢';
  $('budget').textContent='僅在模擬中移動。本輪還能走 '+v.trial_budget+' 步，命名後可跨環境試用。';
  $('grammar').textContent=v.sentences.length?'已教 '+v.sentences.length+' 句。只計示範過的詞，還有 '+v.interpretations+' 種相容解釋。':'尚未配對句子。兩種解釋會走出不同路徑時，我會先拒答。';
  $('prepare-cue').hidden=Object.hasOwn(v.routines,'跳躍');
  $('cue-info').textContent=Object.hasOwn(v.routines,'跳躍')?'已教過「跳躍」。可切換環境後回來試第一組。':'先在環形軌道準備一條「跳躍」路徑，再按地圖下的「走一次模擬路徑」。';
  $('batch').textContent='TX '+v.generation+'  /  '+fmt(v.memory_bytes)+' B';
  $('trail').replaceChildren();
  v.history.forEach((r,i)=>{
    const layer=draw('g',$('trail'),{opacity:.12+.85*(i+1)/v.history.length});
    line(layer,r[2],r[4],'#61afa3',4);
    const [cx,cy]=pos(r[4]);
    draw('circle',layer,{cx,cy,r:5,fill:'#9ad6c6'});
  });
  const entries=[
    ['有效規則',v.rules.filter(r=>r.active).length+' / 4'],
    ['方向詞',Object.keys(v.words).length],
    ['空白觀測',fmt(v.stats.blanks)],
    ['持續投入步數',fmt(v.stats.confirmed)],
    ['已撤回規則',fmt(v.withdrawals)]
  ];
  $('facts').replaceChildren(...entries.map(([label,value])=>{
    const d=node('div',label);d.className='fact';d.append(node('strong',value));return d;
  }));
  $('rules').replaceChildren(...v.rules.map(r=>{
    const d=document.createElement('div');d.append(node('b','K'+r.key),node('span',r.active?r.rule:'待確認'),node('small',r.train+' 個訓練起點 · '+r.held+' 個檢查起點'));return d;
  }));
  $('hash').textContent='SHA-256  '+v.evidence_sha256;
  $('lessons').replaceChildren(...Object.entries(v.routines).flatMap(([word,r])=>{
    const b=node('button','如果 '+word+' · '+r.steps+' 步');
    b.title=r.world+' 第 '+r.tick+' 步完成，來源交易 '+r.receipt;
    b.onclick=()=>ask('如果 '+word);
    const recall=node('button','回想 '+word);
    recall.onclick=()=>ask('回想 '+word);
    return [b,recall];
  }));
}
function say(text,mine=false,stamp='') {
  const d=node('div',text);d.className='message'+(mine?' mine':'');
  if(stamp){const s=node('span',stamp);s.className='stamp';d.append(s);}
  const m=$('messages');m.append(d);
  while(m.children.length>32)m.firstElementChild.remove();
  m.scrollTop=m.scrollHeight;
}
async function run(data) {
  if(pending)return;
  pending=true;
  const controls=document.querySelectorAll('button,input,select');
  controls.forEach(b=>b.disabled=true);
  $('notice').textContent=['train','cycle','devices'].includes(data.action)?'正在探索並驗證新規則…':data.action==='walk'?'正在核對實際位移…':'正在讀取記憶…';
  $('notice').hidden=false;
  try {
    const resp=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Lab':token},body:JSON.stringify(data)});
    if(data.action==='interview' && resp.status===400){
      cancelQuestion('請確認詞數、詞性與已教的詞相容。每個詞用一至十二個中文字或英文字母，不可重複。');return;
    }
    if(data.action==='stroke' && resp.status===400){
      $('ink-result').textContent='筆畫太短或記憶已更新，請重新整理後再畫一次。';
      return;
    }
    if(data.action==='walk' && resp.status===400){
      say(data.sentence?'未寫入。請確認路徑仍有效、新語有三個詞、示範有二到四步、沒有重教或違反已學規則。':'路徑已失效或名稱無法使用。請重新推演，改用未使用過的中英文名稱，最多 12 字、16 組，也可留空。');
      return;
    }
    if(data.action==='respond' && resp.status===400){
      $('response').textContent='記憶可能已在其他頁面更新。請重新整理並再次確認。';
      return;
    }
    if(!resp.ok)throw Error('request');
    const {view:v,answer:a,replay,ground,field,mesh,interview}=await resp.json();
    if(interview){showQuestion(interview,v);return;}
    if(mesh){showMesh(mesh);return;}
    if(replay){sensing(replay);return;}
    if(ground){grounding(ground);return;}
    if(field){classroom(field);return;}
    const same=view?.generation===v.generation;
    if(view&&!same&&questionText)cancelQuestion('記憶已更新。按「讓它出題」繼續。');
    if(view && !same && a?.kind!=='stroke' && points.length){
      $('ink-result').textContent='記憶或環境已更新。想看這一筆在此地的效果，請按「重新辨認」。';
    }
    if(!same || a?.kind!=='why'){
      trial=a?.trial;
      $('trial').hidden=!trial;
      $('label').value='';
      $('sentence').value='';
    }
    render(v);
    if(a) {
      if(a.kind==='stroke')$('ink-result').textContent=a.text+(a.distance===undefined?'':' 形狀距離 '+a.distance.toFixed(3)+'。');
      else if(a.kind==='response'||data.text==='上次感應')$('response').textContent=a.text;
      else if(a.kind==='devices')devices(a,data.kind,data.ask);
      else if(a.kind==='walk' && data.label && Object.hasOwn(v.routines,data.label.trim().toLowerCase()))$('ink-name').value=data.label.trim().toLowerCase();
      if(a.kind==='walk' && data.label.trim()==='跳躍' && !$('react').hidden){
        $('response').textContent=a.text;
        $('react').scrollIntoView({block:'center'});
      }
      if(!same||a.path.length||a.kind!=='why')route(a.path,a.blocked);
      const source=['sensor','ground'].includes(a.kind)?a.source+' · '+(a.sha256||'尚未讀入').slice(0,10):'TX '+v.generation+' · '+v.evidence_sha256.slice(0,10);
      say(a.text,false,source+(a.simulator_checked?' · 已由模擬器核對':''));
    } else {
      route([]);
      if(data.action==='view')say('我會從按鍵前後的變化學習。你可以指定一個目標，或問我「如果 右 上」。');
      say((data.reverse?'已反轉規則。':'')+v.title+'最近一輪探索共 '+fmt(v.stats.moves+v.stats.blanks)+' 步。'+(v.ready?'已取得當次介入證據，可以推演。':'規則或介入證據還不完整，請再次探索。'),false,'TX '+v.generation+' · '+v.stats.probes+' 步微探測');
    }
  } catch {
    trial=undefined;$('trial').hidden=true;
    $('ready').textContent='連線中斷 · 狀態未確認';
    $('ready').classList.add('wait');
    say('無法取得可信的狀態。請確認本機服務仍在執行，重新整理頁面後再試。');
  } finally {
    $('notice').hidden=true;pending=false;controls.forEach(b=>b.disabled=false);
  }
}
function ask(q) {
  if(!pending && q.trim()){say(q.trim(),true);$('q').value='';run({action:'ask',text:q.trim()}).then(()=>$('q').focus({preventScroll:true}));}
}
let lessons=-1;
function classroom(d){
  lessons=d.lessons;
  $('react').hidden=lessons!==18;
  $('response').textContent='';
  $('classroom').hidden=false;
  $('field-step').hidden=lessons===18;
  $('field-all').hidden=lessons===18;
  $('field-reset').hidden=lessons===0;
  $('field-step').textContent='取得第 '+(lessons+1)+' 個答案';
  const segments=[];
  for(let i=0;i<18;i++){
    const s=node('span','');
    if(i<lessons)s.className=d.history[i].change==='new'?'fresh':'again';
    if(i===lessons)s.className='now';
    segments.push(s);
  }
  $('rail').replaceChildren(...segments);
  const q=d.upcoming,last=d.history.at(-1);
  $('asked').textContent=q?'第 '+q.round+' 輪，我想問第 '+q.index+' 段的動作叫什麼？':'已詢問 18 次，完成 180 段觀察。';
  const question=q?(q.guess?'看起來像「'+q.guess+'」，但仍值得確認。':'還不確定這段的名稱。'):'';
  const previous=last?'上一題選了第 '+last.index+' 段。資料集回答「'+last.word+'」，'+(last.change==='new'?'新學到一個詞。':'已更新這個詞的範例。'):'';
  $('choice').textContent=question+previous;
  $('field-words').textContent=lessons?'已學 '+d.words.length+' 個名稱，保留 '+d.slots+' 個原型。'+d.words.join('、'):'尚未寫入任何名稱。';
  const box=$('scoreboard');box.replaceChildren();
  if(!d.tests.length)box.append(node('span','取得第一個答案後，會用另一批片段測試。'));
  for(const t of d.tests){
    const row=node('div','');
    const chart=document.createElementNS('http://www.w3.org/2000/svg','svg');
    chart.setAttribute('viewBox','0 0 360 8');chart.setAttribute('aria-hidden','true');
    draw('rect',chart,{width:360,height:8,fill:'#dbe5e1'});
    draw('rect',chart,{width:t.accepted*2,height:8,fill:'#08775b'});
    draw('rect',chart,{x:t.accepted*2,width:t.wrong*2,height:8,fill:'#d8793e'});
    row.append(node('b',t.sensor),node('span','答對 '+t.accepted+' · 答錯 '+t.wrong+' · 拒答 '+t.refused),chart);
    box.append(row);
  }
  $('field-hash').textContent=fmt(d.bytes)+' B · SHA-256 '+d.sha256;
}
$('field-step').onclick=()=>run({action:'field',lessons:Math.min(18,lessons+1)});
$('field-all').onclick=()=>run({action:'field',lessons:18});
$('field-reset').onclick=()=>run({action:'field',lessons:0});
$('prepare-cue').onclick=async()=>{
  if(pending)return;
  const q='如果 右 上';
  say(q,true);await run({action:'ask',text:q});
  if(trial){
    $('label').value='跳躍';
    $('trial').scrollIntoView({block:'center'});
    $('label').focus({preventScroll:true});
  }else $('reason').scrollIntoView({block:'center'});
};
$('respond').onclick=()=>run({action:'respond',pair:Number($('pair').value),sha256:view.evidence_sha256});
$('remember-cue').onclick=()=>ask('上次感應');
$('pair').onchange=()=>{$('response').textContent='';};
function devices(a,kind,ask){
  $('comparison').hidden=false;
  $('coverage').replaceChildren();
  for(const d of [a.left,a.right]){
    if(!d.after)continue;
    const row=document.createElement('div'),v=d.before.edges,w=d.after.edges;
    const label=node('span',(d.source?'第一台':'第二台')+' · '+d.after.vertices+' 個狀態');
    const chart=document.createElementNS('http://www.w3.org/2000/svg','svg');
    chart.setAttribute('viewBox','0 0 384 10');chart.setAttribute('aria-hidden','true');
    draw('rect',chart,{width:384,height:10,fill:'#edf1eb'});
    draw('rect',chart,{width:2*v,height:10,fill:'#c56d26'});
    draw('rect',chart,{x:2*v,width:2*(w-v),height:10,fill:'#11806a'});
    row.append(label,chart,node('span',v+' + '+(w-v)+' 條 · 已複驗 '+d.after.repeated+' 條'));
    $('coverage').append(row);
  }
  const d=a.right, hint=d.asked!==undefined;
  $('matching').textContent=({paired:'相同結構',altered:'改變結構',symmetric:'對稱結構'}[kind])+
    (d.hypotheses===undefined?'':' · '+d.hypotheses+' 種整體對應')+
    (hint?' → 問一次後剩 '+d.remaining+' 種':ask?' · 未使用提示':' · 無提示');
  $('ruling').textContent=a.text;
  $('local-steps').textContent=(d.keys?.length?'第二台試走 '+d.keys.map(k=>'K'+k).join(' → ')+'。':'')+
    (hint?'只請模擬教師提供非目標的對應，無須確定整張圖的每個位置。':'')+
    ' 這次的兩張圖已在獨立試驗結束後釋放。';
  $('device-hash').textContent='第一台的記憶雜湊 '+a.left.sha256;
}
document.querySelectorAll('[data-test]').forEach(b=>b.onclick=()=>{
  const ask=b.dataset.test==='hint';
  run({action:'devices',kind:ask?'symmetric':b.dataset.test,ask});
});
function sensing(data){
  const labels=['#00705c','#934d0c','#5d48ac'];
  function show(k) {
    const clip=data.series[k];
    const g=$('scope');g.replaceChildren();
    const extent=Math.max(1.5,Math.ceil(2*Math.max(...clip.flat().map(Math.abs)))/2);
    const py=y=>78-65*y/extent;
    for(const y of [-extent,0,extent]){
      draw('line',g,{x1:49,y1:py(y),x2:625,y2:py(y),stroke:'#c8d8d1'});
      draw('text',g,{x:42,y:py(y)+4,'text-anchor':'end',fill:'#40655a'},y);
    }
    for(let i=0;i<=6;i++)draw('text',g,{x:49+90*i,y:169,fill:'#40655a'},i+'s');
    labels.forEach((stroke,j)=>draw('polyline',g,{fill:'none',stroke,'stroke-width':1.8,
      points:clip.map((row,i)=>(49+1.8*i)+','+py(row[j])).join(' ')}));
    const rows=data.rows.filter(r=>r.clip===k+1);
    $('reference').textContent='資料集標記 · '+rows[0].reference;
    $('outcomes').replaceChildren(...rows.map((r,j)=>{
      const el=node('div',''),match=r.activity===r.reference;
      el.append(node('span',((128+j*64)/50).toFixed(2)+' 秒'),node('span',r.activity),node('strong',match?'相符':'不符'));
      if(!match)el.className='wrong';return el;
    }));
    Array.from($('clips').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===k));
  }
  $('sensor').hidden=false;
  $('clips').replaceChildren(...data.series.map((_,i)=>{
    const b=node('button','片段 '+(i+1));b.onclick=()=>show(i);return b;
  }));
  $('accuracy').textContent='每窗 128 筆、每次移動 64 筆。這六段共 '+data.rows.length+' 窗，'+data.correct+' 窗符合標記。可問「感測活動統計」。';
  $('signal-hash').textContent='感測摘要 SHA-256  '+data.sha256;
  show(0);
}
function grounding(data){
  $('bodies').hidden=false;
  $('votes').replaceChildren(...data.rows.map(r=>{
    const d=node('div',r.body);
    const result=node('strong',r.word||'暫不判定');
    if(r.word && r.word!==data.reference)result.className='miss';
    d.append(result,node('small','候選 '+r.first+'、'+r.second+' · 分差 '+r.gap.toFixed(3)));
    return d;
  }));
  const a=data.adaptive;
  $('body-label').textContent='第 '+data.segment+' 段標記為「'+data.reference+'」。三處平均的結果為「'+(data.full.word||'暫不判定')+'」。若依分差逐次追加，會計算 '+a.used.length+' 處，'+(a.word?'判定為「'+a.word+'」。':'仍暫不判定。');
  $('body-source').textContent='模型 SHA-256  '+data.model;
}
for(let j=1;j<=19;j++)$('pick').add(new Option('第 '+j+' 段',String(j)));
$('pick').onchange=()=>{$('bodies').hidden=true;};
$('compare').onclick=()=>run({action:'ground',segment:Number($('pick').value)});
document.querySelectorAll('.questions button').forEach(b=>b.onclick=()=>{
  ask(b.textContent);
  $('messages').scrollIntoView({block:'center',behavior:'instant'});
});
$('replay').onclick=()=>run({action:'replay'});
$('cycle').onclick=()=>run({action:'cycle'});
$('form').onsubmit=e=>{e.preventDefault();ask($('q').value);};
$('walk').onsubmit=e=>{e.preventDefault();if(trial)run({action:'walk',trial,label:$('label').value,sentence:$('sentence').value});};
document.querySelectorAll('[data-phrase]').forEach(b=>b.onclick=async()=>{
  if(pending)return;
  const q='如果 '+b.dataset.actions;
  say(q,true);
  await run({action:'ask',text:q});
  if(trial){
    $('sentence').value=b.dataset.phrase;
    $('trial').scrollIntoView({block:'center'});
    $('sentence').focus({preventScroll:true});
  }else $('reason').scrollIntoView({block:'center'});
});
$('phrase-ask').onclick=()=>{ask('新語 (雨 接 星) 接 霞');$('reason').scrollIntoView({block:'center'});};
$('phrase-list').onclick=()=>{ask('新語');$('reason').scrollIntoView({block:'center'});};
let questionText='';
const sampleWords=new Map([['霞','右'],['雨','左'],['星','上'],['風','下']]);
function cancelQuestion(text=''){
  questionText='';
  $('challenge').textContent=text;
  $('demonstration').hidden=true;
}
function showQuestion(result,v){
  cancelQuestion();
  if(v.evidence_sha256!==view.evidence_sha256){cancelQuestion('記憶已更新，請重新整理頁面。');return;}
  const q=result.question;
  if(!q){
    cancelQuestion(result.possibilities===1?'範圍內只剩一套解釋。可試著組一個新句子。':result.overloaded?'有些問題可能超出記憶上限。先減少詞數。':'這組詞目前無法再區分其餘解釋。可以補充不同方向的動作詞。');
    return;
  }
  questionText=q.sentence;
  $('challenge').textContent='「'+questionText+'」要怎麼走？連同上方還沒示範的詞，共有 '+fmt(result.possibilities)+' 套解釋。示範若符合規則，最多會剩 '+fmt(q.worst)+' 套。';
  $('directions').value='';
  const [a,op,b]=questionText.split(' ');
  $('sample-meaning').hidden=!sampleWords.has(a)||!sampleWords.has(b)||!['接','換','疊'].includes(op);
  $('demonstration').hidden=false;
}
for(const id of ['nouns','joins'])$(id).oninput=()=>cancelQuestion();
$('pool').onsubmit=e=>{
  e.preventDefault();
  if(!pending)run({action:'interview',nouns:$('nouns').value,joins:$('joins').value});
};
$('sample-meaning').onclick=()=>{
  const [a,op,b]=questionText.split(' ');
  $('directions').value=(op==='接'?[a,b]:op==='換'?[b,a]:[a,b,a]).map(w=>sampleWords.get(w)).join(' ');
};
$('show-meaning').onsubmit=async e=>{
  e.preventDefault();
  if(pending||!questionText)return;
  const steps=$('directions').value.trim().split(/\s+/);
  if(steps.length<2||steps.length>4||steps.some(s=>!['上','下','左','右'].includes(s))){
    $('challenge').textContent='「'+questionText+'」需要兩到四個方向，用空格分開。';return;
  }
  const label=questionText;
  await run({action:'ask',text:'如果 '+steps.join(' ')});
  if(trial&&questionText===label){
    $('sentence').value=label;
    $('trial').scrollIntoView({block:'center'});
    $('sentence').focus({preventScroll:true});
  }else $('reason').scrollIntoView({block:'center'});
};
document.querySelectorAll('.examples button').forEach(b=>b.onclick=()=>ask(b.textContent));
document.querySelectorAll('[data-name]').forEach(b=>b.onclick=()=>{if(b.dataset.name!==view?.name)run({action:'train',name:b.dataset.name,reverse:false});});
$('train').onclick=()=>run({action:'train',name:view?.name||'track',reverse:false});
$('flip').onclick=()=>run({action:'train',name:view?.name||'track',reverse:true});
const pad=$('pad');
let points=[], pointer=null;
function showStroke(){
  $('mesh').hidden=true;
  panel=null;
  $('ink').setAttribute('points',points.map(p=>p.join(',')).join(' '));
  const tip=points.at(-1)||[-10,-10];
  $('tip').setAttribute('cx',tip[0]);
  $('tip').setAttribute('cy',tip[1]);
  $('ink-prompt').setAttribute('visibility',points.length?'hidden':'visible');
}
function addPoint(x,y){
  const p=[Math.max(0,Math.min(480,Math.round(x))),Math.max(0,Math.min(216,Math.round(y)))];
  const prev=points.at(-1);
  if(!prev||prev[0]!==p[0]||prev[1]!==p[1])points.push(p);
  if(points.length>256)points=points.filter((p,i)=>i%2===0);
  showStroke();
}
function fromPointer(e){
  const matrix=pad.getScreenCTM();
  if(!matrix)return;
  const xy=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse());
  addPoint(xy.x,xy.y);
}
function readStroke(teach=''){
  if(!view||pending||pointer!==null)return;
  if(points.length<2){$('ink-result').textContent='請先畫一條線。';return;}
  run({action:'stroke',line:points,teach,sha256:view.evidence_sha256});
}
pad.onpointerdown=e=>{
  if(pending||e.button!==0||pointer!==null)return;
  pointer=e.pointerId;pad.setPointerCapture(pointer);
  points=[];fromPointer(e);
};
pad.onpointermove=e=>{if(e.pointerId===pointer)fromPointer(e);};
pad.onpointerup=e=>{
  if(e.pointerId!==pointer)return;
  fromPointer(e);pointer=null;readStroke();
};
pad.onpointercancel=pad.onlostpointercapture=e=>{
  if(e.pointerId===pointer){pointer=null;points=[];showStroke();}
};
pad.onkeydown=e=>{
  if(pending||pointer!==null)return;
  if(e.key==='Enter'){e.preventDefault();readStroke();return;}
  if(e.key==='Escape'){points=[];showStroke();return;}
  const move={ArrowLeft:[-24,0],ArrowRight:[24,0],ArrowUp:[0,-24],ArrowDown:[0,24]}[e.key];
  if(!move)return;
  e.preventDefault();
  if(!points.length)addPoint(240,108);
  const [x,y]=points.at(-1);addPoint(x+move[0],y+move[1]);
};
$('ink-again').onclick=()=>readStroke();
let panel=null;
function showMesh(data){
  const slider=$('mesh-step');
  const pos=panel?Number(slider.value):data.frames.length;
  panel=data;
  slider.max=String(data.frames.length);
  slider.value=String(pos);
  $('mesh').hidden=false;
  drawStep();
  $('mesh').scrollIntoView({block:'nearest'});
}
function drawStep(){
  if(!panel)return;
  const n=Number($('mesh-step').value), f=panel.frames[n-1], size=panel.side;
  const canvas=$('field-grid'), ctx=canvas.getContext('2d'), span=canvas.width/size;
  ctx.fillStyle='#0c2c29';ctx.fillRect(0,0,canvas.width,canvas.height);
  function tile(i,col){
    ctx.fillStyle=col;
    ctx.fillRect((i%size)*span+1,Math.floor(i/size)*span+1,span-2,span-2);
  }
  for(let i=0;i<size*size;i++)tile(i,'#193d39');
  for(const a of panel.frames.slice(0,n))tile(a.cell,'#347664');
  for(const [i,d] of f.activity)tile(i,d>=1e-5?'#9bf3c1':'#4ac496');
  tile(f.cell,'#ffb261');
  const count=f.activity.filter(([i])=>i!==f.cell).length;
  $('mesh-idx').textContent=n+' / '+panel.frames.length;
  $('mesh-read').textContent='第 '+(Math.floor(f.cell/size)+1)+' 列，第 '+(1+f.cell%size)+' 欄。另有 '+count+' 格改變，這一步在 '+f.rounds+' 輪後停止。';
  $('mesh-local').textContent=fmt(f.total)+' 次';
  $('mesh-whole').textContent=fmt(f.full)+' 次';
  $('mesh-note').textContent='目前有 '+fmt(f.edges)+' 條有向連線。至此少算 '+(100*(1-f.total/f.full)).toFixed(2)+'%。';
}
function inspectGrid(){
  if(pending||pointer!==null)return;
  if(points.length<2){$('ink-result').textContent='先在畫板畫一筆，再觀察分區。';return;}
  run({action:'mesh',line:points,mode:$('wiring').value});
}
$('ink-mesh').onclick=inspectGrid;
$('wiring').onchange=inspectGrid;
$('mesh-step').oninput=drawStep;
$('ink-clear').onclick=()=>{points=[];showStroke();$('ink-result').textContent='畫板已清空，已教過的筆形仍保留。';};
$('ink-teach').onclick=()=>{
  if(!$('ink-name').value){$('ink-result').textContent='尚未學到動作，請先探索環形軌道。';return;}
  readStroke($('ink-name').value);
};
grid();
run({action:'view'});
