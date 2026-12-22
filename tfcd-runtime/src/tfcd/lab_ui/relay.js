"use strict";
const $ = (id) => document.getElementById(id);
const nonce = document.querySelector("meta[name=token]").content;
const put = (id, v) => ($(id).textContent = v);
const show = (id, on) => ($(id).hidden = !on);
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const fmt = (n) => n.toLocaleString("zh-TW");
const directions = { observed: "實測", inferred: "推測", open: "初探" };
let sha,
  state,
  token,
  busy = false,
  stale = false,
  fatal = false;

function invalidate() {
  token = null;
  show("routes", false);
  show("approval", false);
}
function lock() {
  const p = state?.panel;
  for (const x of document.querySelectorAll("form *:is(button,select,input),button,#amount,#size"))
    x.disabled = busy || fatal || (stale && x.id !== "refresh");
  if (!busy && !stale && !fatal && p) {
    $("probe").disabled = p.known + p.extra === 32 || p.remaining === 0;
    $("verify").disabled = p.known === 32 || p.remaining === 0;
  }
}
function sampling() {
  const p = state?.panel;
  const ready = !!(p?.extra && p.known + p.extra === 32 && p.remaining);
  show("challenge", ready);
  if (!ready) return;
  const n = Math.min(Number($("size").value), p.extra);
  const steps = Math.min(Number($("amount").value), p.remaining);
  put(
    "odds",
    "先從 " +
      p.extra +
      " 個推測格中等機率抽 " +
      n +
      " 格，再找最短路線。可走到任何顯示值，超過 " +
      steps +
      " 步就不按，遇到矛盾即停。若恰好錯一格，單看抽籤，錯格漏抽的機率為 " +
      (p.extra - n) +
      "/" +
      p.extra +
      "。",
  );
}
function receipt(r) {
  show("receipt", !!r);
  if (!r) return;
  const cells = r.selected.map((i) => Math.floor(i / 4) + "／" + (i % 4)).join("、");
  put(
    "receipt",
    "抽到的顯示值／按鍵為 " +
      cells +
      "。" +
      (r.needed == null ? "無可用路線。" : "原定 " + r.needed + " 步。") +
      "實際查到抽中 " +
      r.visited.length +
      " 格，沿途另查 " +
      (r.checked.length - r.visited.length) +
      " 格。",
  );
}
function matrix(p) {
  const body = $("cells");
  body.replaceChildren();
  for (let i = 0; i < 8; i++) {
    const tr = node("tr", undefined, p?.at === i ? "here" : "");
    const th = node("th", p?.at === i ? "› " + i : i);
    th.scope = "row";
    tr.append(th);
    for (let k = 0; k < 4; k++) {
      const a = 4 * i + k;
      const v = p?.projection[a] ?? null;
      const cls = v === null ? "blank" : p.observed[a] === null ? "infer" : "fact";
      const cell = node("td", v ?? "·", cls);
      const origin = cls === "fact" ? "實測" : cls === "infer" ? "推測" : "尚未確定";
      cell.setAttribute("aria-label", origin + (v === null ? "" : " " + v));
      tr.append(cell);
    }
    body.append(tr);
  }
}
function presses(p) {
  const body = $("presses");
  body.replaceChildren();
  show("log", p.recent.length);
  show("empty", !p.recent.length);
  p.recent
    .slice()
    .reverse()
    .forEach((c, i) => {
      const tr = node("tr", undefined, c.surprise ? "bad" : "");
      for (const v of [p.cost - i, c.origin, c.key, directions[c.source], c.predicted ?? "—", c.observed])
        tr.append(node("td", v));
      body.append(tr);
    });
}
function render(s, op) {
  const p = s.panel;
  put("rules", s.examples.length);
  put("cost", fmt(s.used));
  put("readout", p?.at ?? "—");
  put("facts", p?.known ?? 0);
  put("loans", p?.extra ?? 0);
  put("missing", p ? 32 - p.known - p.extra : 32);
  put("device", p ? p.label + " · " + p.seed : "等待接上新機");
  matrix(p);
  show("connect", s.examples.length);
  show("erase", s.examples.length);
  show("learn", !s.examples.length);
  for (const id of ["controls", "claim", "after"]) show(id, p);
  if (!$("design").options.length) {
    for (const [key, title] of Object.entries(s.labels)) $("design").add(new Option(title, key));
  }
  $("history").replaceChildren(...s.examples.map((v) => node("span", v.title + " · " + v.cost + " 步")));
  put(
    "hint",
    s.examples.length
      ? "每種規則都在一台模擬器上試過所有 32 格。"
      : "從三台模擬器開始。程式會找最近還沒按過的鍵，直到每一格都試過。",
  );
  if (!p) return;
  if (op === "open" || op === "begin") {
    $("design").value = Object.entries(s.labels).find(([, v]) => v === p.label)[0];
    $("seed").value = (p.seed + 1) % 1000000;
  }
  const reached = p.known + p.extra === 32;
  put(
    "identity",
    p.count
      ? "仍有 " +
          fmt(p.count) +
          " 種編碼對應，符合的舊裝置有" +
          p.families.map((i) => s.examples[i].title).join("、") +
          "。"
      : "沒有一台舊裝置可以解釋全部實測。",
  );
  $("identity").classList.toggle("alert", !p.count);
  const message =
    p.known === 32
      ? "所有結果都已經按過。"
      : reached
        ? "已能填出整張表。新規則仍可能使未查的格子出錯。"
        : "仍有格子無法確定，可繼續探查。";
  put("status", message + "這台已按 " + p.cost + " 次，可再記錄 " + p.remaining + " 次。");
  const q = p.probe;
  put(
    "nextProbe",
    q
      ? "下一組按鍵為 " +
          q.keys.join(" → ") +
          "。" +
          (q.eliminated ? "至少能排除 " + fmt(q.eliminated) + " 種對應。" : "目前以實測補足證據。")
      : p.remaining
        ? "沒有需要補查的按鍵。"
        : "這台的紀錄已滿，可以接上新機。",
  );
  show("newRule", p.available);
  presses(p);
  put(
    "words",
    s.names.length
      ? "可用名稱有「" + s.names.join("」、「") + "」。已有 " + s.words + " 筆句型示範。"
      : "請先到自主研習，替一段觀察到的順序取名。要查重複或連接的句子，還需要先從示範學習句型。",
  );
  if (!$("query").value && s.names.length) $("query").value = s.names[0] + (s.words ? "三次" : "");
}

function routes(q, accepted) {
  const out = $("options");
  out.replaceChildren();
  show("routes", true);
  put("decision", q.text);
  show("approval", accepted);
  for (const [key, label] of [
    ["measured", "只用實測"],
    ["inferred", "加入一致推測"],
  ]) {
    const p = q[key];
    if (!p) continue;
    const chosen = q.selected === (key === "measured" ? "observed" : "inferred");
    const box = node("div", undefined, chosen ? "picks" : "");
    box.append(node("strong", label + (chosen ? " · 試走方案" : "")));
    if (!p.keys.length) {
      const meanings = {
        impossible: "按目前的表無路。",
        unknown: "證據還不夠。",
        budget: "超過 24 步。",
      };
      box.append(node("p", meanings[p.status] || "無可用路線。"));
    } else {
      box.append(node("p", "共 " + p.keys.length + " 步，含 " + p.approach + " 步就位。"));
      box.append(node("span", "按鍵　" + p.keys.join(" ")), node("span", "顯示　" + p.states.join(" ")));
      if (key === "inferred" && q.borrowed.length) {
        box.append(node("p", "尚未試過的是第 " + q.borrowed.join("、") + " 步。", "neg"));
      }
    }
    out.append(box);
  }
  $("accept").textContent = q.selected === "inferred" ? "確認試走推測路線" : "確認試走實測路線";
}
async function call(op, body = {}) {
  if (busy || fatal || (stale && op !== "open")) return;
  busy = true;
  invalidate();
  lock();
  $("feedback").classList.remove("error");
  try {
    const payload = { action: "relay", op, ...body };
    if (op !== "open") payload.sha256 = sha;
    const res = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Lab": nonce },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      fatal = res.status >= 500;
      throw new Error(
        fatal ? "無法確定存檔位置，請關閉實驗室再開啟。" : "請先重讀最新記憶，再核對輸入和可用操作。",
      );
    }
    const d = await res.json();
    if (d.physical_authority !== false) throw new Error("無法確認為模擬操作。");
    stale = false;
    sha = d.sha256;
    state = d.relay;
    render(state, op);
    sampling();
    receipt(d.sample);
    if (d.proposal) {
      token = d.token || null;
      routes(d.proposal, !!token);
    }
    let msg = d.text || (state.examples.length ? "換機筆記已載入。" : "從學習三台舊裝置開始。");
    if (d.experiment?.steps.length) {
      const last = d.experiment.steps.at(-1);
      if (last.surprise) msg += " 最後一鍵預期 " + last.predicted + "，看到 " + last.observed + "。";
    }
    put("news", msg);
    put("lastNote", msg);
    $("feedback").classList.toggle("error", ["changed", "rejected"].includes(d.experiment?.reason));
  } catch (e) {
    stale = true;
    $("feedback").classList.add("error");
    put("news", e.message);
    put("lastNote", e.message);
    $("feedback").scrollIntoView({ block: "center" });
  } finally {
    busy = false;
    lock();
  }
}
$("learn").onclick = () => call("learn");
$("begin").onsubmit = (e) => {
  e.preventDefault();
  if (
    state.panel &&
    state.panel.cost > 0 &&
    !confirm("換機會結束這台的練習，尚未收下的按鍵表將不再保留。要繼續嗎？")
  )
    return;
  call("begin", { design: $("design").value, seed: Number($("seed").value) });
};
$("refresh").onclick = () => call("open");
$("probe").onclick = () => call("survey", { limit: Number($("amount").value) });
$("verify").onclick = () => call("verify", { limit: Number($("amount").value) });
$("size").onchange = $("amount").onchange = sampling;
$("sample").onclick = () =>
  call("sample", { size: Number($("size").value), limit: Number($("amount").value) });
$("adopt").onclick = () => call("adopt");
for (let n = 0; n < 8; n++) $("avoid").add(new Option(String(n), String(n)));
$("plan").oninput = invalidate;
$("plan").onsubmit = (e) => {
  e.preventDefault();
  call("plan", {
    query: $("query").value.trim(),
    avoid: $("avoid").value === "" ? null : Number($("avoid").value),
  });
};
$("cancel").onclick = () => call("cancel", { token });
$("accept").onclick = async () => {
  await call("accept", { token });
  $("lastNote").scrollIntoView({ block: "nearest" });
};
$("erase").onclick = () => {
  const words = prompt("只移除這本換機筆記。若確定，請輸入「清除換機筆記」。");
  if (words === "清除換機筆記") call("erase", { words });
};
call("open");
