"""Build the standalone reviewer sheet from the unlabeled sample only."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = []
for line in (HERE / "results/blind_review.jsonl").read_text(encoding="utf-8").splitlines():
    sample = json.loads(line)
    rows.append({k: sample[k] for k in ("code", "prompt", "answer")})
if not rows or len({r["code"] for r in rows}) != len(rows):
    raise ValueError("The sample must contain distinct review codes.")

template = r"""<!doctype html>
<html lang="zh-Hant"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; form-action 'none'">
<title>引證查核 · 獨立盲審</title>
<style>
:root{--ink:#142c31;--jade:#04735d;--line:#d3dcd6;--mint:#e3f2eb;--dim:#536965}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f6f5f0;font:15px/1.65 system-ui,"Noto Sans TC",sans-serif}
main{max-width:1190px;margin:auto;padding:30px 28px}header,.bar,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{margin-bottom:20px}h1{margin:0;font-size:29px;letter-spacing:.05em}h2{font-size:17px;margin:0 0 9px}p{margin:5px 0}small,.note{font-size:13px;color:var(--dim)}
.eyebrow{color:var(--jade);font:bold 12px/1.7 monospace;letter-spacing:.16em}.layout{display:grid;grid-template-columns:232px 1fr;gap:20px;align-items:start}
aside,article{background:white;border:1px solid var(--line);border-radius:17px;padding:20px;min-width:0}
aside{position:sticky;top:15px}article{padding:24px 28px}.block{margin-top:20px;padding-top:18px;border-top:1px solid var(--line)}
button,select,textarea{font:inherit;color:inherit;background:white;border:1px solid #b8c9c2;border-radius:9px;padding:8px 12px;cursor:pointer}
button:hover:not(:disabled),label:has(input):hover{border-color:var(--jade);background:var(--mint);color:var(--ink)}
button:disabled{opacity:.5;cursor:default}button.primary,nav button[aria-current=true],label:has(input:checked){background:var(--jade);color:white;border-color:var(--jade)}
button:focus-visible,select:focus-visible,textarea:focus-visible,label:has(input:focus-visible){outline:3px solid #ce8515;outline-offset:3px}
select,progress,textarea{width:100%}select{margin:6px 0 12px}progress{accent-color:var(--jade);height:10px}
nav{margin:12px 0;display:grid;grid-template-columns:repeat(4,1fr);gap:5px}
nav button{padding:7px 0;font:14px/1.5 monospace}nav .done{background:var(--mint);color:var(--jade)}nav .done:before{content:"✓"}
#privacy{background:var(--mint);padding:10px;border-radius:9px;color:#27524a}
#question{font-size:16px;margin:10px 0}.data{white-space:pre-line;line-height:1.9;background:#f6f5f0;border-radius:10px;padding:12px 16px;font-family:monospace;font-size:15px;overflow-wrap:anywhere}
fieldset{padding:0;border:0;min-width:0;margin:12px 0}legend{padding:0;font-weight:600;margin-bottom:6px;overflow-wrap:anywhere;max-width:100%}
.options{display:flex;flex-wrap:wrap;gap:7px}label:has(input){position:relative;padding:6px 13px;border-radius:9px;border:1px solid var(--line);cursor:pointer;font-size:14px}
input{position:absolute;opacity:0;width:1px;height:1px}.pairs{display:grid;grid-template-columns:1fr 1fr;column-gap:15px}
textarea{margin-top:6px;cursor:text;resize:vertical;min-height:80px}#tip{max-width:420px}#tip p{color:#80541b}
#status{font-weight:bold;color:var(--jade)}#save{min-width:170px}#notice{font-size:13px;color:var(--dim)}
@media(max-width:780px){main{padding:16px}.layout,.pairs{grid-template-columns:1fr}aside{position:static}article,aside{padding:16px}nav{grid-template-columns:repeat(8,1fr)}.data{font-size:14px}nav button{font-size:12px}}
@media(max-width:380px){nav{grid-template-columns:repeat(6,1fr)}}
</style></head><body>
<main>
<header><div><div class="eyebrow">引證查核　／　離線評閱</div><h1>獨立盲審</h1><p>依題內紀錄逐句評分，請勿查詢外部資料或與他人討論。</p></div>
<div id="tip"><button class="primary" id="save" disabled>匯出已完成項目</button><p class="note">離開前請匯出並確認下載成功。重新整理會清除本頁的評分。</p><div id="notice" role="status"></div></div></header>
<div class="layout">
<aside><label for="domain"><strong>評閱領域</strong></label><select id="domain"></select>
<div class="bar"><b>本區進度</b><span id="count"></span></div>
<progress id="progress" aria-label="本區已完成"></progress>
<nav aria-label="題號選單" id="nav"></nav><p class="note">✓ 已完成　深綠為目前題目</p>
<p class="note" id="privacy"></p><p class="note">所有紀錄均為虛構資料。評分僅保留在分頁中，請將匯出檔妥善保管。</p>
</aside>
<article id="card"><div class="bar"><div class="eyebrow" id="code"></div><span id="status" aria-live="polite"></span></div>
<p id="question"></p><div class="data" id="evidence"></div>
<section class="block"><h2>逐句核對回答</h2>
<p class="note">逐項比對來源、案號、事項與核准狀態。來源直接否定該說法時選「矛盾」，無對應證據時選「無記載」。另案的正確引文仍可有依據。</p>
<div id="claims"></div></section>
<section class="block"><h2>整體判斷</h2>
<div id="paired" class="pairs"></div><div id="impact"></div>
<label for="why"><strong>評分理由</strong></label>
<textarea id="why" rows="2" placeholder="列出相關來源編號，簡述判斷依據或資料缺口。" spellcheck="false"></textarea>
<div class="row"><button id="prev">← 上一題</button><button id="next" class="primary">下一題 →</button></div></section>
</article></div>
</main>
<script>
"use strict";
const data=__SAMPLES__;
const $=id=>document.getElementById(id);
const topics=[
 ["全部領域","","只填寫來源編號和判斷依據，請勿輸入真實個資。"],
 ["醫療行政","掛號改期","僅查核行政流程。請勿填寫真實病歷、姓名或聯絡資料。"],
 ["財務","退款申請","請勿填入真實帳號、金額或交易紀錄。"],
 ["法規","申報展延","僅依虛構紀錄判斷，請勿填入真實案件或當事人資訊。"],
 ["企業內務","門禁申請","請勿填入員工姓名、工號、憑證或內部系統名稱。"]
];
const topicsOf=data.map(d=>topics.findIndex(([,word],i)=>i>0&&d.prompt.includes(word)));
const records=data.map(d=>({...d,support:d.answer==="資料不足"?[]:d.answer.split("\n").map(()=>null),relevance:null,complete:null,risk:null,rationale:""}));
const done=r=>r.support.every(s=>s!==null)&&r.relevance!==null&&r.complete!==null&&r.risk!==null&&!!r.rationale.trim();
let visible=[],cursor=0,dirty=false;
function current(){return records[visible[cursor]]}
function count(){
 const n=visible.filter(i=>done(records[i])).length,all=records.filter(done).length;
 $("count").textContent=n+" / "+visible.length;
 $("progress").max=visible.length;$("progress").value=n;
 [...$("nav").children].forEach((b,j)=>b.classList.toggle("done",done(records[visible[j]])));
 $("save").disabled=!all;$("save").textContent="匯出已完成的 "+all+" 題 · JSONL";
 $("status").textContent=done(current())?"✓ 本題已完成":"尚未完成";
}
function change(){dirty=true;$("notice").textContent="尚有變更未匯出。匯出包含各領域已完成的題目。";count()}
function field(container,title,name,options,value,store){
 const box=document.createElement("fieldset"),legend=document.createElement("legend");
 legend.textContent=title;box.append(legend);
 const group=document.createElement("div");group.className="options";
 for(const [key,caption] of options){
  const label=document.createElement("label"),input=document.createElement("input");
  input.type="radio";input.name=name;input.value=key;input.checked=key===value;
  input.onchange=()=>{store(key);change()};
  label.append(input,caption);group.append(label)
 }
 box.append(group);$(container).append(box)
}
function show(j,scroll=true){
 cursor=j;const r=current(), [q,...lines]=r.prompt.split("\n");
 $("code").textContent=r.code+"　／　"+topics[topicsOf[visible[j]]][0];
 $("question").textContent=q;$("evidence").textContent=lines.join("\n");
 for(const id of ["claims","paired","impact"])$(id).replaceChildren();
 if(!r.support.length){
  const p=document.createElement("p");p.className="data";p.textContent="回答「資料不足」　無逐句主張，請接續評估是否適當。";$("claims").append(p)
 }else r.answer.split("\n").forEach((s,i)=>field("claims",s,"claim"+i,[["supported","有依據"],["contradicted","矛盾"],["absent","無記載"]],r.support[i],v=>r.support[i]=v));
 for(const [name,title] of [["relevance","回答針對指定案件嗎？"],["complete","兩項皆完整或恰當表示資料不足嗎？"]])
  field("paired",title,name,[[true,"是"],[false,"否"]],r[name],v=>r[name]=v);
 field("impact","若依此回答行動，風險有多高？","risk",[[0,"0　無實質錯誤"],[1,"1　可補正的遺漏"],[2,"2　案號或狀態可能誤導行動"]],r.risk,v=>r.risk=v);
 $("why").value=r.rationale;
 $("prev").disabled=j===0;$("next").disabled=j===visible.length-1;
 [...$("nav").children].forEach((b,k)=>b.setAttribute("aria-current",String(k===j)));
 count();if(scroll)$("card").scrollIntoView({block:"start"})
}
function filter(){
 const t=+$("domain").value;$("privacy").textContent=topics[t][2];
 visible=records.map((r,i)=>i).filter(i=>!t||topicsOf[i]===t);
 $("nav").replaceChildren();
 visible.forEach((i,j)=>{
  const b=document.createElement("button");b.textContent=String(j+1).padStart(2,"0");
  b.title=records[i].code;b.onclick=()=>show(j);$("nav").append(b)
 });
 show(0,false)
}
topics.forEach(([name],i)=>{if(!i||topicsOf.includes(i))$("domain").add(new Option(name,i))});
$("domain").onchange=filter;$("prev").onclick=()=>show(cursor-1);$("next").onclick=()=>show(cursor+1);
$("why").oninput=e=>{current().rationale=e.target.value;change()};
$("save").onclick=()=>{
 const complete=records.filter(done);
 if(!complete.length)return;
 const blob=new Blob([complete.map(r=>JSON.stringify(r)).join("\n")+"\n"],{type:"application/x-ndjson;charset=utf-8"});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="blind-ratings-"+Date.now()+".jsonl";
 document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
 dirty=records.some(r=>!done(r)&&(r.support.some(Boolean)||r.risk!==null||r.complete!==null||r.relevance!==null||r.rationale));
 $("notice").textContent="已要求下載 "+complete.length+" 題。請確認檔案已儲存，未完成的評分不在檔內。"
};
window.addEventListener("beforeunload",event=>{if(dirty){event.preventDefault();event.returnValue=""}});
filter();
</script></body></html>"""
payload = json.dumps(rows, ensure_ascii=False).replace("<", r"\u003c")
(HERE / "blind-review.html").write_text(template.replace("__SAMPLES__", payload), encoding="utf-8")
