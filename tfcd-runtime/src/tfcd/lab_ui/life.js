"use strict";
const $ = (id) => document.getElementById(id);
const all = (selector) => Array.from(document.querySelectorAll(selector));
const token = document.querySelector("meta[name=token]").content;
const fmt = (x) => x.toLocaleString("zh-TW"),
  put = (id, t) => {
    $(id).textContent = t;
  };
const node = (type, text, style) => {
  const n = document.createElement(type);
  if (text !== undefined) n.textContent = text;
  if (style) n.className = style;
  return n;
};
const row = () => data.streams.at(-1);
const numberOfTrials = () => Object.values(data.rooms).reduce((n, v) => n + v.total, 0);
const percent = (x, n) => (n ? ((100 * x) / n).toFixed(1) + "%" : "—");
const devices = { dial: "轉盤", lights: "燈組", tank: "水槽" };
const decisions = {
  done: "已完成",
  unknown: "證據不足",
  changed: "預期不符，已停下",
  impossible: "無路可走",
  budget: "額度不足",
};
const updateLabel = { proposed: "提出", enabled: "採用", suspended: "暫停", withdrawn: "撤回" };
let data,
  sha,
  room = "dial",
  selection = "",
  saved = false,
  run = false,
  busy = false,
  broken = false,
  proposal = null,
  action = 0;
const latest = () => data.trials.find((t) => t.room === room);
const title = (k) => data.words.find((v) => v.rule === k)?.title || k;
function viewport() {
  const box = $("plot");
  if (!data || !box.clientWidth) return;
  const tight = box.clientWidth < 430;
  const width = Math.max(273, Math.floor(box.clientWidth));
  const h = tight ? 156 : 166;
  const g = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  for (const [k, v] of Object.entries({ viewBox: "0 0 " + width + " " + h, role: "img" }))
    g.setAttribute(k, v);
  const svg = (tag, style, attrs, t) => {
    const n = document.createElementNS(g.namespaceURI, tag);
    n.setAttribute("class", style);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (t !== undefined) n.textContent = t;
    g.append(n);
    return n;
  };
  const current = row(),
    meter = current.kind === "electric";
  const channels = meter
    ? ["廚房", "洗衣區", tight ? "熱水空調" : "熱水與空調"]
    : ["軀幹", "手臂", "腿部"];
  const offset = meter ? (tight ? 73 : 94) : 55;
  const capacity = Math.max(4, Math.min(13, Math.floor((width - offset) / 34) - 1));
  const step = (width - offset) / (capacity + 1);
  const recent = data.history.slice(-capacity);
  const forecast = data.prediction;
  const labels = recent.map((p) => p.value + "（" + data.legend[p.value] + "）");
  g.setAttribute(
    "aria-label",
    recent.length
      ? "最近確認的狀態依序為 " + labels.join("、") + (forecast ? "。推測下一個為 " + forecast.guess : "")
      : "左側是三路感測訊號。尚未輸入資料。",
  );
  const center = (i) => offset + step * (i + 0.5);
  const field = step * 0.8;
  const y = (i) => 46 + i * 32;
  const tail = capacity - 1;
  svg("text", "axis", { x: 0, y: 17 }, "狀態");
  for (let i = 0; i < 3; i++) {
    svg("text", "", { x: 0, y: y(i) + 5 }, channels[i]);
    svg("path", "grid", { d: "M" + offset + " " + y(i) + "h" + (width - offset) });
  }
  for (let i = 0; i <= capacity; i++) {
    const future = i === capacity;
    const item = recent[i - capacity + recent.length];
    const value = future ? forecast?.guess : item?.value;
    const x = center(i);
    if (future || (i === tail && item))
      svg("rect", future ? "guess" : "fill", {
        x: x - field / 2,
        y: 2,
        width: field,
        height: 127,
        rx: 9,
      });
    svg("text", "digit", { x, y: 20, "text-anchor": "middle" }, value ?? (future ? "?" : "·"));
    for (let j = 0; j < 3; j++) {
      const high = (value ?? 0) & (1 << j);
      const isMiss = item && item.predicted !== null && item.predicted !== item.value;
      const style = high ? (isMiss ? "miss" : "hit") : "idle";
      const r = high ? Math.min(8, step * 0.24) : value === undefined ? 2.2 : 3;
      const d = svg("circle", style, { cx: x, cy: y(j), r });
      if (value !== undefined) {
        const tip = document.createElementNS(g.namespaceURI, "title");
        tip.textContent =
          (future ? "推測" : fmt(item.at) + " " + current.unit) +
          " · " +
          value +
          "　" +
          data.legend[value] +
          (future || item.predicted === null ? "" : "　先前預測 " + item.predicted);
        d.append(tip);
      }
    }
    if (item && item.predicted !== null && item.predicted !== item.value)
      svg("circle", "miss", { cx: x, cy: 126, r: 3 });
  }
  const cap = (x, code, align) => svg("text", "axis", { x, y: 151, "text-anchor": align }, code);
  cap(offset, "較早", "start");
  cap(center(tail) - 3, "最近", "middle");
  cap(width - 2, "推測", "end");
  box.replaceChildren(g);
}
function forecastView() {
  const p = data.prediction,
    s = row().stats,
    box = $("forecast");
  box.replaceChildren();
  put(
    "outcome",
    s.scored
      ? "本段猜中 " + fmt(s.hits) + "／" + fmt(s.scored) + "（" + percent(s.hits, s.scored) + "）"
      : "有後續變化才計分",
  );
  if (!p) {
    const intro = node("div", undefined, "empty");
    intro.append(
      node("b", "等候連續兩次相同的觀察"),
      node("p", "先確認三路訊號的組合，再預測下一次會換成哪一組。資料中斷時重新確認。"),
    );
    box.append(intro);
    put("mode", "尚未預測");
    return;
  }
  put("mode", p.active ? "比較多種預測" : "關係推理休息中");
  const top = node("div", undefined, "large");
  top.append(node("span", p.guess, "number"), node("span", p.options[0].text));
  box.append(top);
  for (const o of p.options.slice(0, 3)) {
    const meter = node("progress");
    meter.max = 1;
    meter.value = o.share;
    meter.setAttribute("aria-label", "代號 " + o.id + "　" + o.text);
    const v = node("div", undefined, "option");
    v.append(node("b", o.id), meter, node("b", percent(o.share, 1)));
    box.append(v);
  }
  box.append(node("p", "前三個候選的預測比重，不含發生時間。", "small"));
  if (p.expected) box.append(node("p", "目前還在檢查 " + title(p.expected) + " 是否延續。", "small"));
}
function experiment() {
  const r = data.rooms[room],
    t = latest();
  all("[data-room]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.room === room)));
  put("credit", "自主額度 " + data.credit + "／" + data.capacity + " 步");
  const list = $("indicators");
  list.replaceChildren();
  for (const [key, v] of [
    ["目前顯示", r.here],
    ["已知按鍵", r.known + "／32"],
    ["走完", r.done + "／" + r.total],
    ["重學", r.revisions],
  ]) {
    const n = node("span", key + " ");
    n.append(node("b", v));
    list.append(n);
  }
  const trip = $("trip");
  trip.replaceChildren();
  put("miss", "");
  if (!t) {
    put("recent", r.total ? "最近 12 次沒有這台的紀錄" : "這台還沒試過。");
    put("narrative", "沒有預先提供按鍵表。程式要找到值得驗證的規律，再靠實際按鍵學會控制。");
  } else {
    const order = t.words.map(title).join(" 再 ");
    put(
      "recent",
      "第 " +
        fmt(t.tick) +
        " 步　" +
        (t.auto ? "自主" : "手動") +
        " · " +
        order +
        (t.avoid !== null ? " 避開 " + t.avoid : "") +
        "　" +
        decisions[t.decision],
    );
    t.seen.forEach((v, i) => {
      if (i) trip.append(node("span", t.keys[i - 1], "key"));
      const miss = i && t.expected[i - 1] !== null && t.expected[i - 1] !== v;
      const color = miss ? "bad" : t.begin === null || i < t.begin ? "setup" : "";
      const digit = node("span", v, "screen " + color);
      digit.title = i
        ? "按 " + t.keys[i - 1] + "　預計 " + (t.expected[i - 1] ?? "未知") + "　看到 " + v
        : "起點 " + v;
      trip.append(digit);
      if (miss)
        put(
          "miss",
          "按鍵 " +
            t.keys[i - 1] +
            " 預期顯示 " +
            t.expected[i - 1] +
            "，看到 " +
            v +
            "。已停下並重建這份表。",
        );
    });
    put("narrative", t.text);
  }
  const table = node("table"),
    hdr = node("tr");
  table.setAttribute("aria-label", r.name + "已學會的 32 個按鍵結果");
  hdr.append(node("th", "起點"));
  for (let i = 0; i < 8; i++) hdr.append(node("th", i));
  table.append(hdr);
  for (let k = 0; k < 4; k++) {
    const tr = node("tr");
    tr.append(node("th", "鍵 " + (k + 1)));
    for (let i = 0; i < 8; i++) {
      const v = r.cells[4 * i + k];
      tr.append(node("td", v ?? "—", v === null ? "blank" : r.here === i ? "hit" : ""));
    }
    table.append(tr);
  }
  $("grid").replaceChildren(table);
  put("play", "在" + r.name + "試走");
  put("shift", "改接" + r.name + "的按鍵");
}
function sequence(a) {
  const names = [];
  return a
    .map((v) => {
      if (!names.includes(v)) names.push(v);
      return String.fromCharCode(65 + names.indexOf(v));
    })
    .join("");
}
function describeGoal() {
  const main = $("first").value;
  if (!main) return "";
  const next = $("second").value;
  const avoid = $("avoid").value;
  const q =
    "在" +
    devices[room] +
    "先" +
    title(main) +
    (next ? "再" + title(next) : "") +
    (avoid ? "避開" + avoid : "");
  put("combine", q + "。" + (next ? "兩段共用一個狀態，第二段重新判斷字母。" : ""));
  return q;
}
function wordPage() {
  $("traceMode").querySelector('option[value="picked"]').textContent = selection
    ? "目前所選　" + title(selection)
    : "目前選的規律";
  if ($("traceMode").value === "picked") clearTraceResults();
  const p = data.words.find((w) => w.rule === selection);
  if (!p) return;
  all("[data-word]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.word === selection)));
  put(
    "ruleTitle",
    p.title + (p.title === p.rule ? "" : "　" + p.rule) + "　·　" + (p.active ? "目前可用" : "舊紀錄"),
  );
  put("page", p.text);
  $("samples").replaceChildren(
    ...p.samples.map((a) => {
      const wrong = sequence(a) !== p.rule;
      return node("span", (wrong ? "反例　" : "") + a.join(" › "), wrong ? "wrong" : "");
    }),
  );
  $("teach").hidden = p.title !== p.rule;
  $("forget").hidden = !$("teach").hidden;
  put(
    "namesHelp",
    p.title === p.rule
      ? "漢字、小寫英文或數字，最多 12 字。避開連接詞和問句。"
      : "已記住這個名稱。忘記名稱不會移除按鍵表。",
  );
  put("forget", "忘記「" + p.title + "」這個名稱");
  $("first").value = p.rule;
  describeGoal();
}
function notebook() {
  suggestions();
  const list = $("words"),
    pick = $("second").value;
  list.replaceChildren();
  put("archive", "保留 " + data.words.length + " 種　已命名 " + data.names.length + "／12");
  const available = data.words.length > 0;
  $("practice").hidden = !available;
  if (!available)
    list.append(
      node(
        "p",
        data.live
          ? "目前還沒留下通過後續驗證的規律。可以先在「查找過去」查 ABA 或 ABC。"
          : "暫時還沒有通過後續驗證的規律。從空白起步，第一次通常要讀到穿戴資料第 798 秒。",
        "small",
      ),
    );
  if (!data.words.some((v) => v.rule === selection)) selection = data.words[0]?.rule ?? "";
  $("first").replaceChildren();
  $("second").replaceChildren(new Option("不接續", ""));
  for (const p of data.words) {
    const btn = node("button", p.title);
    btn.dataset.word = p.rule;
    btn.append(node("span", p.active ? "採用中" : "舊例", p.active ? "active" : ""));
    list.append(btn);
    for (const id of ["first", "second"]) $(id).append(new Option(p.title, p.rule));
  }
  if (data.words.some((v) => v.rule === pick)) $("second").value = pick;
  wordPage();
  const records = data.events.slice().reverse();
  const panel = $("events");
  panel.replaceChildren();
  if (!records.length) panel.append(node("p", "這段資料還沒有規律更新。"));
  for (const item of records) {
    const evidence = item.tested
      ? "最近 " + item.tested + " 例符合 " + item.correct + " 次"
      : "等待以後的例子";
    panel.append(
      node(
        "p",
        fmt(item.at) +
          " " +
          row().unit +
          "　" +
          updateLabel[item.event] +
          " " +
          item.name +
          "　" +
          evidence +
          "。觀察為 " +
          item.example.join(" → ") +
          "（" +
          item.actual +
          "）。",
      ),
    );
  }
}
function render() {
  $("timeline").hidden = !data.live;
  const x = row(),
    p = data.prediction;
  put("total", fmt(data.changes));
  put("known", x.active.length);
  put("tested", fmt(numberOfTrials()));
  put("stream", x.name);
  put("cursor", fmt(x.at) + (x.length ? "／" + fmt(x.length) : "") + " " + x.unit);
  put("channelTitle", p ? "現在是 " + p.mask + "　" + data.legend[p.mask] : "還沒有確認的狀態");
  put("plotKey", data.history.length ? "大點為達標，橘點表示首選猜錯" : "每欄是一個已確認的狀態");
  put(
    "focus",
    data.done ? "這次研習已結束" : data.plan ? "已選定下一個試驗" : data.live ? "本機串流" : "下一步",
  );
  put(
    "purpose",
    data.live ? "從上次完整的一秒接續。請用同一個目錄重新啟動 tfcd-life --listen。" : data.next,
  );
  put(
    "overview",
    data.live
      ? "已在本機記住的個人觀測。沒有開啟感測器。"
      : "看它發現一種順序，自己選擇目標，再試著做出來。",
  );
  $("progress").hidden = !x.length;
  $("progress").value = x.length ? x.at / x.length : 0;
  $("sources").replaceChildren(
    ...data.streams.map((s) =>
      node(
        "p",
        s.name +
          "　已讀 " +
          fmt(s.at) +
          " " +
          s.unit +
          "，確認 " +
          fmt(s.total) +
          " 個狀態。提出 " +
          fmt(s.stats.proposed) +
          " 次，撤回 " +
          fmt(s.stats.withdrawn) +
          " 次。額外推理休息 " +
          fmt(s.stats.skipped) +
          " 次。首選猜中 " +
          fmt(s.stats.hits) +
          "／" +
          fmt(s.stats.scored) +
          "。",
      ),
    ),
  );
  viewport();
  forecastView();
  experiment();
  notebook();
  put("state", saved ? "已存檔　·　第 " + fmt(data.clock) + " 步" : "從空白開始");
}
function lock() {
  const ready = !busy && !run && !broken && !!data;
  all("button,input,select").forEach((b) => (b.disabled = !ready));
  $("refresh").disabled = busy || run;
  $("start").disabled = !run && (!ready || data.live || data.done);
  $("next").disabled = $("limit").disabled = !ready || data.live || data.done;
  $("clear").disabled = !ready || !saved;
  $("rehearse").disabled = !ready || !proposal;
  $("drop").disabled = !ready || !proposal;
  $("traceFormat").disabled = !ready || timeline?.other_bytes == null;
  $("start").setAttribute("aria-pressed", String(run));
  $("switch").firstElementChild.setAttribute(
    "d",
    run ? "M5 4h3v12H5z M12 4h3v12h-3z" : "M5 3 17 10 5 17Z",
  );
  put(
    "startLabel",
    run
      ? "暫停"
      : data?.live
        ? "等候串流"
        : data?.done
          ? "已讀完"
          : data?.clock
            ? "繼續研習"
            : "開始研習",
  );
}
function halt() {
  run = false;
  action++;
  lock();
}
async function call(op, fields = {}) {
  if (busy || (broken && op !== "open")) return false;
  forgetOffer();
  busy = true;
  lock();
  $("notice").hidden = true;
  try {
    const body = { action: "life", op, ...fields };
    delete body.preview;
    if (body.action === "chronicle") body.format_sizes = true;
    if (!["open", "say"].includes(op)) body.sha256 = sha;
    const res = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Lab": token },
      body: JSON.stringify(body),
      cache: "no-store",
    });
    if (!res.ok) {
      if (res.status === 503) throw new Error("存檔狀態不確定，請先關閉實驗室再重開，核對已保存的位置。");
      if (op === "remember") throw new Error("名稱可能重複、過長或含有保留字。請重讀，再換個名字。");
      throw new Error("這次操作未完成。請重讀最新記憶，並核對輸入和保留的名稱。");
    }
    const result = await res.json();
    if (result.physical_authority !== false) throw new Error("無法確認為模擬操作。");
    const was = sha,
      old = data?.trials[0]?.tick;
    if (fields.action === "chronicle") {
      sha = result.sha256;
      broken = false;
      showTrace(result);
      put("state", "已存檔　·　第 " + fmt(data.clock) + " 步");
      return true;
    }
    if (op === "open" || op === "clear" || sha !== result.sha256) resetTrace();
    data = result.life;
    sha = result.sha256;
    saved = result.saved;
    broken = false;
    if (op === "clear") {
      $("sentence").value = "";
      selection = "";
      room = "dial";
      $("question").value = $("name").value = "";
      $("avoid").value = "";
    }
    if (data.trials.length && (old !== data.trials[0].tick || op === "open")) room = data.trials[0].room;
    if (sha !== was || op === "open") {
      if (op !== "say") {
        put("reply", "可以問已看過的規律、上一次失誤，或試著組合兩個學過的詞。");
        put("ticket", "");
      }
      put("preview", "");
    }
    render();
    if (fields.action === "recall") showRecall(result);
    else if (result.text) {
      put("reply", result.text);
      put("ticket", "第 " + fmt(data.clock) + " 步");
      if (op === "try" || fields.preview) put("preview", result.text);
    }
    return true;
  } catch (err) {
    halt();
    broken = true;
    put(
      "notice",
      err instanceof TypeError
        ? "無法確認操作結果。請確認本機實驗室仍開著，再按重讀，避免重複執行。"
        : err.message,
    );
    $("notice").hidden = false;
    if (["recall", "chronicle"].includes(fields.action)) $("notice").scrollIntoView({ block: "center" });
    put("state", "需要重讀");
    return false;
  } finally {
    busy = false;
    lock();
  }
}
async function learn() {
  if (run) {
    halt();
    return;
  }
  const id = ++action,
    mode = $("limit").value,
    initial = numberOfTrials(),
    base = row().kind;
  run = true;
  lock();
  const amount = mode === "end" ? 32 : 1;
  let count = 0;
  while (run && action === id && !document.hidden && !data.live && !data.done) {
    const success = amount === 1 ? await call("advance") : await call("run", { steps: amount });
    if (!success || action !== id || !run || data.done) break;
    if (data.trials[0]?.decision === "changed" && data.trials[0].tick === data.clock) break;
    if (mode === "transfer" && row().kind !== base) break;
    if (Number.isFinite(Number(mode)) && numberOfTrials() - initial >= Number(mode)) break;
    count += amount;
    await new Promise((done) => setTimeout(done, mode === "end" ? 55 : count <= 8 ? 350 : 110));
  }
  if (action === id) halt();
}
async function ask(q, focus = false) {
  if (!q.trim()) return;
  const ok = await call("say", { text: q, room });
  if (ok && focus) $("questions").scrollIntoView({ block: "nearest" });
}
$("start").onclick = learn;
$("refresh").onclick = () => call("open");
$("next").onclick = () => call("advance");
$("chat").onsubmit = (e) => {
  e.preventDefault();
  ask($("question").value);
};
all("[data-q]").forEach((b) => (b.onclick = () => ask(b.dataset.q, b.closest(".prediction") !== null)));
$("words").onclick = (e) => {
  const b = e.target.closest("button[data-word]");
  if (!b || busy || run) return;
  selection = b.dataset.word;
  $("name").value = "";
  put("preview", "");
  wordPage();
};
for (const b of all("[data-room]"))
  b.onclick = () => {
    room = b.dataset.room;
    experiment();
    describeGoal();
    put("preview", "");
  };
$("teach").onsubmit = async (e) => {
  e.preventDefault();
  if (await call("remember", { word: $("name").value.trim(), rule: selection })) {
    $("name").value = "";
    put("preview", "已記住「" + title(selection) + "」。可以問它的意思，或用名稱試走。");
  }
};
$("forget").onclick = () => {
  const word = title(selection);
  if (confirm("忘記「" + word + "」這個名稱？其他記憶會保留。")) call("forget", { word });
};
$("shift").onclick = () => {
  if (confirm("改接" + devices[room] + "的四個模擬按鍵？學習程式不會收到通知，下一次可能試錯。"))
    call("shift", { room });
};
$("clear").onclick = () => {
  if (
    confirm("刪除這份自主研習的觀察、延長記憶、預測、按鍵紀錄和名稱？這個操作無法復原，其他實驗會保留。")
  )
    call("clear", { confirm: "清除自主研習" });
};
$("avoid").append(new Option("不限制", ""));
for (let i = 0; i < 8; i++) $("avoid").append(new Option(String(i), String(i)));
$("first").onchange = () => {
  selection = $("first").value;
  $("name").value = "";
  wordPage();
  put("preview", "");
};
for (const id of ["second", "avoid"])
  $(id).onchange = () => {
    describeGoal();
    put("preview", "");
  };
$("imagine").onclick = () => call("say", { text: "如果" + describeGoal(), room, preview: true });
$("play").onclick = () => call("try", { text: describeGoal(), room });
document.addEventListener("visibilitychange", () => {
  if (document.hidden && run) halt();
});
window.addEventListener("pagehide", halt);
function forgetOffer() {
  proposal = null;
  $("rehearse").hidden = true;
  $("drop").hidden = true;
  $("rehearse").disabled = true;
  $("response").hidden = true;
  $("found").replaceChildren();
  $("connections").replaceChildren();
  $("planList").replaceChildren();
  put("summary", "");
  put("estimated", "");
}
function suggestions() {
  const host = $("suggest");
  host.replaceChildren();
  if (!data.names.length) {
    host.append(node("p", "還沒替順序命名。先從上方「學到的順序」選一個例子。", "small"));
    return;
  }
  const w = data.names.includes("交替") ? "交替" : data.names[0];
  const more = data.names.find((name) => name !== w);
  const candidates = [w, w + "兩次", w + "三次"];
  if (more) candidates.push(w + "接" + more, w + "之前先" + more);
  for (const term of candidates) {
    const b = node("button", term);
    b.type = "button";
    b.onclick = () => {
      $("sentence").value = term;
      $("find").requestSubmit();
    };
    host.append(b);
  }
}
function band(label, states) {
  const section = node("div", undefined, "band");
  section.append(node("span", label, "small"));
  const line = node("div", undefined, "chips");
  for (const x of states) line.append(node("b", String(x)));
  section.append(line);
  return section;
}
function showRecall(result) {
  const a = result.recall,
    summary = $("summary");
  $("response").hidden = false;
  $("simulation").hidden = true;
  if (!a) {
    summary.textContent = result.text;
    if (result.observed) $("found").append(band(result.done ? "已走完" : "已停下", result.observed));
    return;
  }
  const whatIf = result.hypothetical ? "假設拿掉「" + result.removed + "」。已存示範不變。" : "";
  if (!a.words) {
    summary.textContent = whatIf + a.text;
    for (const opt of a.options) $("found").append(node("p", opt.join(" → ")));
    return;
  }
  summary.textContent = whatIf + a.words.join(" → ");
  for (const h of a.traces) {
    const area = node("article");
    const cut = h.limited ? "最近 " + h.events + " 個確認狀態" : "前 " + fmt(h.through) + " " + h.unit;
    area.append(
      node("h3", h.title + "　" + fmt(h.total) + " 段"),
      node("p", cut + "，其中 " + fmt(h.separate) + " 段互不重疊。", "small"),
    );
    if (h.last) {
      area.append(
        band("最近一段　" + fmt(h.last.start) + "–" + fmt(h.last.end) + " " + h.unit, h.last.values),
      );
    } else area.append(node("p", "在這段範圍內尚未找到。"));
    $("found").append(area);
  }
  const sim = a.simulation;
  $("simulation").hidden = false;
  put("estimated", sim.text);
  if (sim.keys) {
    $("planList").append(band("預計按鍵", sim.keys), band("預計顯示", sim.states));
    proposal = result.token || null;
    $("rehearse").hidden = !proposal;
    $("drop").hidden = !proposal;
    put("rehearse", "確認在" + sim.title + "試走");
  }
  const reasons = $("connections");
  for (const w of a.basis)
    reasons.append(
      node(
        "p",
        "「" +
          w.name +
          "」取自 " +
          w.rule +
          "，留下於第 " +
          fmt(w.at) +
          (w.kind === "electric" ? " 分鐘" : " 秒") +
          (w.active ? "。" : "。這是舊紀錄，目前沒有用來預測。"),
      ),
    );
  for (const r of a.patterns) {
    reasons.append(
      node(
        "p",
        r.name + "　" + r.orders.join(" 或 ") + "。示範包括「" + r.witness.join("」、「") + "」。",
      ),
    );
    if (!result.hypothetical) {
      for (const part of r.demonstrations) {
        const b = node("button", "暫時拿掉「" + part.sentence + "」");
        b.onclick = () =>
          call("without", {
            action: "recall",
            text: a.sentence,
            room: a.room,
            avoid: a.avoid,
            tick: part.tick,
          });
        reasons.append(b);
      }
    }
  }
}
for (let i = 0; i < 8; i++) $("exclude").append(new Option(String(i), String(i)));
$("find").oninput = forgetOffer;
$("find").onsubmit = (e) => {
  e.preventDefault();
  const q = $("sentence").value.trim().replace(/\s/gu, "");
  if (!/^[一-鿿a-zA-Z0-9]{1,32}$/u.test(q)) {
    forgetOffer();
    $("response").hidden = false;
    $("simulation").hidden = true;
    put("summary", "請用漢字、英文或數字組合已學的名稱。");
    return;
  }
  call("find", {
    action: "recall",
    text: q,
    room: $("scene").value,
    avoid: $("exclude").value === "" ? null : Number($("exclude").value),
  });
};
$("rehearse").onclick = () => {
  if (proposal) call("accept", { action: "recall", token: proposal });
};
$("drop").onclick = () => {
  if (proposal) call("cancel", { action: "recall", token: proposal });
};
let timeline = null;
function clearTraceResults() {
  put("traceResult", "");
  $("traceDetails").replaceChildren();
}
function updateTraceChoice() {
  const input = $("traceMode").value === "name";
  $("traceNameLabel").hidden = !input;
  $("traceName").required = input;
  clearTraceResults();
}
function resetTrace() {
  timeline = null;
  $("tracePanel").hidden = true;
  $("traceRead").hidden = false;
  $("traceFind").reset();
  put(
    "traceStatus",
    "預設只查最近 16 個確認狀態。延長記憶會額外保留狀態、分段和時間順序，可能透露個人活動。",
  );
  put("traceBytes", "");
  updateTraceChoice();
}
function showTrace(res) {
  const q = res.result;
  timeline = res.chronicle;
  $("tracePanel").hidden = false;
  $("traceRead").hidden = true;
  put(
    "traceBytes",
    timeline.enabled ? fmt(timeline.used) + " / " + fmt(timeline.capacity) + " 位元組" : "近期紀錄",
  );
  put("traceStatus", timeline.text);
  for (const key of ["traceLo", "traceHi"]) $(key).max = Math.max(1, timeline.seconds);
  put("traceToggle", timeline.enabled ? "關閉並清除延長部分" : "開啟延長記憶");
  $("traceToggle").className = timeline.enabled ? "caution" : "";
  $("traceFormat").hidden = $("traceHelp").hidden = !timeline.enabled;
  put("traceFormat", timeline.compact ? "切回逐筆儲存" : "改用分頁壓縮");
  const alternate = timeline.compact ? "逐筆儲存" : "分頁壓縮";
  const needed = timeline.other_bytes;
  put(
    "traceHelp",
    needed == null
      ? alternate + "放不下可查的 " + fmt(timeline.kept) + " 筆，已保留原格式。仍可查詢。"
      : "改用" +
          alternate +
          "會占用 " +
          fmt(needed) +
          " 位元組，保留全部 " +
          fmt(timeline.kept) +
          " 筆。" +
          (timeline.compact
            ? "之後容量不足時會逐筆淘汰。"
            : "之後滿了會整頁淘汰，每頁 256 筆。舊版無法讀取新格式。"),
  );
  clearTraceResults();
  if (!q) return;
  put("traceResult", q.text);
  if (!q.first) return;
  const box = $("traceDetails");
  for (const [label, entry] of [
    ["最早", q.first],
    ["最近", q.last],
  ]) {
    if (label === "最近" && q.total === 1) break;
    box.append(band(label + "一段　" + fmt(entry.start) + "–" + fmt(entry.end) + " 秒", entry.values));
  }
  const count = q.following.reduce((n, x) => n + x, 0);
  if (!count) return;
  const plot = node("article");
  plot.append(
    node("h3", "同段內下一個狀態"),
    node("p", "有後續的 " + fmt(count) + " 次。只統計歷史，無法推斷原因。", "small"),
  );
  q.following.forEach((v, i) => {
    if (!v) return;
    const group = node("div", undefined, "followRow");
    const bar = node("meter");
    bar.max = count;
    bar.value = v;
    bar.setAttribute("aria-label", "狀態 " + i + " 佔比");
    group.append(node("span", i + "　" + data.legend[i]), bar, node("b", fmt(v) + " 次"));
    plot.append(group);
  });
  box.append(plot);
}
$("traceRead").onclick = () => call("show", { action: "chronicle" });
$("traceFormat").onclick = () => {
  if (!timeline?.enabled || timeline.other_bytes == null) return;
  call(timeline.compact ? "rows" : "compact", { action: "chronicle" });
};
$("traceToggle").onclick = () => {
  if (!timeline) return;
  if (timeline.enabled) {
    if (confirm("從這份記憶刪除延長部分？最近最多 16 個確認狀態和學習結果會保留。這不會清除其他副本。"))
      call("disable", { action: "chronicle", confirm: "清除延長記憶" });
  } else if (confirm("從最近保留的狀態起，額外記錄活動組合、分段和順序時間？這些摘要可能涉及個人隱私。"))
    call("enable", { action: "chronicle" });
};
$("traceMode").onchange = updateTraceChoice;
$("traceFind").oninput = clearTraceResults;
$("traceFind").onsubmit = (e) => {
  e.preventDefault();
  if (!timeline) return;
  const since = $("traceLo").value === "" ? null : Number($("traceLo").value);
  const until = $("traceHi").value === "" ? null : Number($("traceHi").value);
  const mode = $("traceMode").value;
  const text =
    mode === "name" ? $("traceName").value.replace(/\s/gu, "") : mode === "picked" ? selection : mode;
  clearTraceResults();
  if (
    (since !== null || until !== null) &&
    (!timeline.seconds || (since ?? 1) > (until ?? timeline.seconds))
  )
    return put("traceResult", "請核對查詢時間的起點和終點。");
  if (!text && mode === "picked") return put("traceResult", "請先在「學到的順序」選一個規律。");
  if (!/^[一-鿿a-zA-Z0-9]{1,32}$/u.test(text))
    return put("traceResult", "請用漢字、英文或數字組合學過的名稱。");
  call(mode === "name" ? "ask" : "rule", { action: "chronicle", text, since, until });
};
window.addEventListener("resize", viewport);
call("open");
