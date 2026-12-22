'use strict';
const $ = id => document.getElementById(id);
const nonce = document.querySelector('meta[name=token]').content;
const steps = [...document.querySelectorAll('.steps li')];
let state, sha, live, locked = false;
const labels = ['岫','汐','霖','鈴'];
const settings = {same:'接線相容',changed:'暗中換線',late:'第 13 步加上負載'};
function svg(tag,parent,attrs,text) {
  const element = document.createElementNS('http://www.w3.org/2000/svg',tag);
  for (const [k,v] of Object.entries(attrs)) element.setAttribute(k,String(v));
  if (text!==undefined) element.textContent=text;
  parent.append(element);
  return element;
}
function chart(id,title,curve,detail=null) {
  const holder=$(id);
  holder.replaceChildren();
  const w=Math.max(305,Math.min(710,holder.clientWidth||470)), h=w>500?275:222;
  const L=55, R=w-13, T=18, B=h-38;
  const values=detail?[...curve,...detail.lower,...detail.upper,...(detail.observed||[])]:curve;
  const low=Math.min(0,...values), high=Math.max(0,...values), extent=Math.max(.01,high-low);
  const min=low-.07*extent, max=high+.07*extent;
  const x=i=>L+(R-L)*i/40, y=v=>T+(max-v)*(B-T)/(max-min);
  const root=svg('svg',holder,{viewBox:'0 0 '+w+' '+h,role:'img','aria-label':title});
  const notation={fill:'#4b6b61','font-size':13,'font-family':'Consolas, monospace'};
  for (let i=0;i<=4;i++) {
    const v=min+(max-min)*i/4;
    svg('path',root,{d:'M'+L+' '+y(v)+'H'+R,stroke:'#dce6df'});
    svg('text',root,{...notation,x:L-9,y:y(v)+4,'text-anchor':'end'},v.toFixed(extent<.2?3:2));
    svg('text',root,{...notation,x:x(i*10),y:B+22,'text-anchor':'middle'},i===4?'4s':i);
  }
  svg('path',root,{d:'M'+L+' '+y(0)+'H'+R,stroke:'#95aa9f','stroke-dasharray':'4 4'});
  const points=arr=>arr.map((v,i)=>x(i)+','+y(v));
  if (detail) {
    svg('polygon',root,{points:[...points(detail.upper),...points(detail.lower).reverse()].join(' '),fill:'#ade6d3'});
    for (const row of [detail.upper,detail.lower]) svg('polyline',root,{points:points(row).join(' '),fill:'none',stroke:'#72b69f','stroke-width':1});
    svg('path',root,{d:'M'+x(12)+' '+T+'V'+B,stroke:'#738b84','stroke-dasharray':'3 4'});
    svg('text',root,{...notation,x:x(12),y:T-5,'text-anchor':'middle'},'1.2s');
  }
  svg('polyline',root,{fill:'none',stroke:'#00735a','stroke-width':2.6,'stroke-linejoin':'round',points:points(curve).join(' ')});
  if (detail?.observed) {
    svg('polyline',root,{fill:'none',stroke:'#b44915','stroke-width':2.15,'stroke-dasharray':'6 4','stroke-linejoin':'round',points:points(detail.observed).join(' ')});
    if (detail.first_dispute!=null) {
      const i=detail.first_dispute;
      svg('circle',root,{cx:x(i),cy:y(detail.observed[i]),r:5,fill:'#ad3d0e',stroke:'white','stroke-width':1.8});
    }
  }
  if (detail) {
    const i=Number($('frame').value);
    svg('path',root,{d:'M'+x(i)+' '+T+'V'+B,stroke:'#153a34','stroke-width':1});
    svg('circle',root,{cx:x(i),cy:y(curve[i]),r:4.6,fill:'#00735a',stroke:'white','stroke-width':1.6});
    $('values').textContent='第 '+i+' 步 · '+(i/10).toFixed(1)+' 秒　預測 '+curve[i].toFixed(4)+' V'+
        (detail.observed?'　量測 '+detail.observed[i].toFixed(4)+' V':'')+
        '　範圍 '+detail.lower[i].toFixed(4)+' ～ '+detail.upper[i].toFixed(4)+' V';
  }
}
function plots(){
  if (!state?.stage) return;
  if (state.stage<3) chart('sample-graph',$('learning-title').textContent,state.calibrated||state.measured);
  if($('notebook').open){
    chart('passive','原驅動的速度，單位公尺每秒',state.measured);
    if(state.calibrated)chart('active','參考力試驗的速度，單位公尺每秒',state.calibrated);
  }
  if (live) chart('predicted','四秒內的電壓預測，使用下方滑桿逐步檢視',live.central,live);
}
function graph(data) {
  live=data;
  const tested=!!data?.observed;
  $('forecast-graph').hidden=!data;
  $('empty').hidden=!!data;
  $('check').hidden=!data||tested;
  $('observed').hidden=!tested;
  $('result').classList.toggle('conflict',data?.first_dispute!=null);
  if(!data){$('result').textContent='';return;}
  $('frame').value=String(data.first_dispute??40);
  $('test-name').textContent='「'+data.words+'」 · '+(tested?settings[data.setting]:'在接線相容的假設下');
  let msg='已固定預測。請選擇一個條件，檢查實際模擬量測。';
  if(tested) {
    if(data.first_dispute!=null) {
      msg=(data.early==null?'前 12 步都符合。':'')+'第 '+data.first_dispute+' 步超出範圍，已撤回這次推測。';
    } else msg='這 40 步都在預測範圍內。換線或加負載，檢查它何時發現差異。';
    msg+=' 後 28 步的均方根誤差為 '+data.rmse.toFixed(5)+' V。';
  }
  $('result').textContent=msg;
  plots();
}
function controls(){
  for(const [id,other] of [['first','second'],['second','first']]){
    for(const el of $(id).options)el.disabled=el.value===$(other).value;
  }
}
function choices(first,second){
  for(const [id,v] of [['first',first],['second',second]]){
    $(id).replaceChildren(...labels.map(x=>new Option(x,x)));
    $(id).value=v;
  }
  controls();
}
function describe(d){
  state=d;
  const stage=d.stage;
  $('proof').textContent=stage?'已保存 '+d.steps+' 步 · 最近測試 '+d.recent+' 次':'還沒有滑車量測';
  steps.forEach((el,i)=>{
    if(i===stage)el.setAttribute('aria-current','step');
    else el.removeAttribute('aria-current');
    el.classList.toggle('done',i<stage);
  });
  $('learn').hidden=stage>=3;
  $('apparatus').hidden=stage!==0;
  $('learning-graph').hidden=stage===0||stage>=3;
  $('concepts').hidden=$('transfer').hidden=stage!==3;
  $('notebook').hidden=stage===0;
  if(!stage)return;
  $('additional').hidden=!d.calibrated;
  $('chosen').textContent='自選量測 · '+d.choice;
  $('rates').textContent='測得驅動延遲 '+d.delays.join(' 或 ')+' 步。一次取樣間隔為 0.1 秒，速度單位為公尺每秒。';
  const interval=pair=>pair[0].toFixed(3)+' 至 '+pair[1].toFixed(3);
  $('ranges').textContent=d.parameters?'質量 '+interval(d.parameters[0])+' kg，推力增益 '+interval(d.parameters[1])+' N／指令，阻力係數 '+interval(d.parameters[2])+' N·s/m。':'還不能判斷質量或推力增益。';
  if(stage===1){
    $('tag').textContent='02 / 補一次量測';
    $('heading').textContent='速度相同，質量可能差一倍';
    $('explain').textContent='驅動延遲約 '+d.delays.join(' 或 ')+' 步。若質量、阻力係數和推力同時加倍，速度曲線仍然一樣。讓它從 '+d.options+' 種試驗選一次，看看能否分辨。';
    $('advance').textContent='讓它選一次試驗 →';
    $('learning-title').textContent='只施加原驅動 · 共 4 秒';
    $('cost').textContent='每種試驗都有相同的輸入平方和，這裡沒有量焦耳。';
  } else if(stage===2){
    $('tag').textContent='03 / 建立詞義';
    $('heading').textContent=d.parameters?'質量為 '+interval(d.parameters[0])+' kg':'尚未辨認質量';
    $('explain').textContent='它選了「'+d.choice+'」，加入獨立的已知參考力。接下來分別示範四個單詞，觀察每個詞改變了什麼。';
    $('learning-title').textContent=d.choice+' · 共 4 秒';
    $('advance').textContent='學四個詞並觀察電路 →';
    $('cost').textContent='每個詞和基準電路各量兩次，共 400 步。';
  } else {
    $('meaning').replaceChildren();
    for (const term of d.words){
      const tr=document.createElement('tr');
      for(const cell of [term.word,term.from_name||'待確認',term.to_name||'待確認',term.value||'—']){
        const td=document.createElement('td');td.textContent=cell;tr.append(td);
      }
      $('meaning').append(tr);
    }
  }
  plots();
}
async function run(op,values={}){
  if(locked)return;
  locked=true;
  $('error').hidden=true;
  document.querySelectorAll('form button,form select,#advance').forEach(el=>el.disabled=true);
  const payload={action:'physics',op,...values};
  if(op!=='view')payload.sha256=sha;
  try{
    const req=await fetch('/api',{method:'POST',headers:{'X-Lab':nonce,'Content-Type':'application/json'},body:JSON.stringify(payload)});
    if(!req.ok)throw Error('invalid experiment');
    const d=await req.json();
    sha=d.sha256;
    describe(d.physics);
    if(state.stage===3){
      const reading=d.preview||state.last;
      if(op==='next'||op==='view'){
        const pair=reading?.words||'霖鈴';
        choices(pair[0],pair[1]);
      }
      graph(reading);
    }
    $('notice').textContent=op==='next'?(state.stage===3?'學完四個詞。':$('heading').textContent):'已讀取實驗。';
  }catch{
    $('error').hidden=false;
    $('error').scrollIntoView({block:'nearest'});
  }finally{
    document.querySelectorAll('form button,form select,#advance').forEach(el=>el.disabled=false);
    locked=false;
    if($('error').hidden){
      if(op==='predict')$('condition').focus();
      if(op==='check')$('frame').focus();
      if(op==='next'&&state.stage<3)$('advance').focus({preventScroll:true});
      if(op==='next'&&state.stage===3)$('what').focus();
    }
  }
}
$('advance').onclick=()=>run('next');
$('predict').onsubmit=e=>{
  e.preventDefault();
  run('predict',{words:$('first').value+$('second').value});
};
$('check').onsubmit=e=>{
  e.preventDefault();
  if(live&&!live.observed)run('check',{words:live.words,ticket:live.ticket,setting:$('condition').value});
};
for(const id of ['first','second'])$(id).onchange=()=>{controls();graph(null);};
$('reload').onclick=()=>location.reload();
$('frame').oninput=plots;
$('notebook').ontoggle=plots;
window.addEventListener('resize',()=>requestAnimationFrame(plots));
run('view');
