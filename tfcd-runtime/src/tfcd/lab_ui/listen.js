"use strict";

const $ = (id) => document.getElementById(id);
const put = (id, value) => {
  $(id).textContent = String(value);
};
const show = (id, v) => {
  $(id).hidden = !v;
};
const fmt = (n) => n.toLocaleString("zh-TW");
const mask = (n) => (n == null ? "—" : String(n));
const key = document.querySelector('meta[name="token"]').content;
const names = ["軀幹", "手臂", "腿部"];
const label = (n) =>
  n === null
    ? "等待確認"
    : n === 0
      ? "三處都靜止"
      : names.filter((_, j) => n & (1 << j)).join("、") + "活動";
const create = (tag, text) => {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
};
const svg = (g, name, attrs, text = "") => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.textContent = text;
  g.append(el);
  return el;
};
let state = null,
  digest = "",
  busy = true,
  sending = false,
  stop = false,
  session = null,
  jobs = [],
  first = true,
  selected = null;
function say(text) {
  put("info", text);
}
function warn(s = "") {
  put("notice", s);
  show("notice", !!s);
}
function draw(s) {
  const g = $("tracks"),
    events = s.entries;
  g.replaceChildren();
  names.forEach((name, r) => {
    const y = 35 + 50 * r;
    svg(g, "text", { x: 14, y: y + 6 }, name);
    svg(g, "line", { x1: 71, x2: 562, y1: y, y2: y, stroke: "#315956", "stroke-width": 1 });
    for (let i = 0; i < 16; i++) {
      const x = 82 + i * 31;
      svg(g, "circle", { cx: x, cy: y, r: 2.4, fill: "#4a716e", stroke: "none" });
    }
  });
  for (let i = 0; i < events.length; i++) {
    const e = events[i],
      x = 82 + i * 31,
      last = i === events.length - 1;
    if (last)
      svg(g, "rect", {
        x: x - 14,
        y: 9,
        width: 28,
        height: 182,
        rx: 8,
        fill: "#214e4b",
        stroke: "#568781",
        "stroke-width": 1,
      });
    if (e.first)
      svg(g, "path", {
        d: "M" + (x - 15) + " 14v140",
        stroke: "#f9c77d",
        "stroke-dasharray": "3 4",
        "stroke-width": 1.6,
      });
    const col = svg(g, "g", {});
    svg(col, "title", {}, "第 " + fmt(e.at) + " 個感測秒，狀態 " + e.value + "，" + label(e.value));
    names.forEach((_, r) => {
      const y = 35 + r * 50,
        on = Boolean(e.value & (1 << r));
      if (i && !e.first) {
        const prev = events[i - 1].value & (1 << r);
        if (prev && on)
          svg(col, "path", { d: "M" + (x - 22) + " " + y + "h13", stroke: "#75ecc3", "stroke-width": 3 });
      }
      if (on)
        svg(col, "rect", {
          x: x - 9,
          y: y - 11,
          width: 18,
          height: 22,
          fill: "#75ecc3",
          stroke: "none",
          rx: 5,
        });
      else
        svg(col, "circle", {
          cx: x,
          cy: y,
          r: 4,
          stroke: "#9dbab4",
          fill: "#103737",
          "stroke-width": 1.5,
        });
    });
    svg(col, "text", { x, y: 181, "text-anchor": "middle", class: "val" }, String(e.value));
  }
  if (!events.length)
    svg(g, "text", { x: 314, y: 181, "text-anchor": "middle", class: "muted" }, "等待兩次相同讀數");
  $("history").setAttribute(
    "aria-label",
    events.length
      ? events
          .map((e) => "第 " + e.at + " 個感測秒" + (e.first ? "，分段" : "") + "，" + label(e.value))
          .join("。")
      : "尚無確認狀態",
  );
}
function forecast(t) {
  const enabled = t.enabled && !state.public;
  put("evidence", enabled ? fmt(t.completed) + " 個完整間隔" : "尚未啟用");
  show("enableWrap", !enabled && !state.public);
  show("errors", enabled && t.risk > 0);
  show("prediction", !!t.forecast);
  put("explain", t.text);
  if (enabled) {
    put(
      "shape",
      "保留 " +
        fmt(t.used) +
        " 個已結束間隔。累計新增 " +
        fmt(t.added) +
        " 個分支，撤回 " +
        fmt(t.retired) +
        " 個，現有 " +
        t.branches +
        " 個。",
    );
    put(
      "scored",
      "同一批 " +
        fmt(t.risk) +
        " 個可變化位置，誤差愈小愈好。只算已結束的等待，包含 " +
        fmt(t.censored) +
        " 個截尾間隔的已觀察部分。表中只使用起點線索和已等長度。上方即時回答另排除下一格不可能確認的情形。",
    );
    const body = $("models");
    body.replaceChildren();
    for (const item of t.metrics) {
      const tr = create("tr", "");
      tr.append(create("td", item.name), create("td", item.mean == null ? "—" : item.mean.toFixed(5)));
      body.append(tr);
    }
  }
  if (!t.forecast) return;
  const f = t.forecast;
  const percent = (v, dp = 0) => {
    const rounded = ((100 * v) / t.unit).toFixed(dp);
    if (Number(rounded) === 100) return dp ? ">99.9%" : ">99%";
    if (v > 0 && Number(rounded) === 0) return dp ? "<0.1%" : "<1%";
    return rounded + "%";
  };
  put("why", t.why);
  put("chance", percent(f.probability, 1));
  put("median", f.median === null ? ">512 秒" : fmt(f.median) + " 秒");
  const bars = $("bars");
  bars.replaceChildren();
  for (const p of f.points) {
    const item = create("li", "");
    item.setAttribute("aria-label", p.seconds + " 個感測秒內 " + percent(p.chance, 1));
    item.append(create("b", percent(p.chance)));
    const graph = svg(item, "svg", {
      viewBox: "0 0 28 80",
      "aria-hidden": "true",
      preserveAspectRatio: "none",
    });
    svg(graph, "rect", { x: 0, y: 0, width: 28, height: 80, rx: 4, fill: "#ebf2ee" });
    const h = (80 * p.chance) / t.unit;
    svg(graph, "rect", {
      x: 0,
      y: 80 - h,
      width: 28,
      height: h,
      rx: Math.min(4, h / 2),
      fill: "#16795f",
    });
    item.append(create("span", p.seconds + "s"));
    bars.append(item);
  }
}
function lock() {
  const unavailable = busy || !state || state.public;
  const held = state?.active || state?.device?.active || false;
  for (const e of document.querySelectorAll("button,input,select")) {
    e.disabled = unavailable || held;
  }
  $("read").disabled = busy;
  show("pause", sending);
  show("play", !sending);
  $("pause").disabled = stop || !sending;
  show("dismiss", !!state?.active && !sending);
  $("dismiss").disabled = busy;
  if (!state || state.public) return;
  const over = state.example > 0 && state.saved >= state.example;
  $("play").disabled = busy || held || over || (!state.example && !selected);
  $("archiveOption").disabled = busy || held || !!state.chronicle;
  $("timeOption").disabled = busy || held || !!state.timing.enabled;
  $("clear").disabled = busy || held || (!state.saved && !state.chronicle && !state.timing.enabled);
  show("eraseTime", !!state.timing.enabled);
}
function display(s) {
  state = s;
  const demo = !!s.example;
  show("blocked", s.public);
  const live = !!s.device?.active;
  show("inputs", !s.public && !live);
  show("live", live);
  document.body.classList.toggle("live", live);
  for (const a of document.querySelectorAll('a[href^="/"]')) {
    a.inert = live;
    a.setAttribute("aria-disabled", String(live));
  }
  if (s.device) {
    const d = s.device;
    jobs = d.lessons;
    put("arrived", fmt(d.observed) + " 秒");
    put("dirty", fmt(d.uncommitted) + " 秒");
    put("writes", fmt(d.commits) + " 次");
    put("practised", fmt(d.steps) + " 步");
    put(
      "heartbeat",
      "最近完整秒回報時共讀到 " +
        fmt(d.frames) +
        " 筆，因切段或時間中斷捨棄 " +
        fmt(d.discarded) +
        " 筆。" +
        (d.format === "edge"
          ? "已收 " + fmt(d.batches) + " 批。感測端最多另有 11 個未送出的完整秒。"
          : d.format === "brief"
            ? "每個完整秒都會送出。暫存中的秒尚未寫入記憶。"
            : ""),
    );
  }
  show("localFile", !demo);
  show("skipBox", s.saved > 0);
  show("publicClip", demo);
  put("scopeName", s.public ? "公開資料研習" : demo ? "範例記憶" : "本機記憶");
  put(
    "summary",
    s.public
      ? "切換至感測入口可保留這份進度。"
      : demo
        ? "重播一段公開穿戴紀錄，觀察它如何學會預測與試走。"
        : "接收穿戴訊號，從經驗估計下一次改變。",
  );
  put(
    "sourceTitle",
    live ? "感測管線" : s.public ? "已使用公開資料" : demo ? "穿戴紀錄範例" : "本機資料",
  );
  put(
    "sourceKind",
    live
      ? s.device.format === "edge"
        ? "TFCDE001"
        : s.device.format === "brief"
          ? "TFCDB001"
          : s.device.format === "packed"
            ? "TFCDI001"
            : "JSONL"
      : s.public
        ? ""
        : demo
          ? "MHEALTH 01"
          : "25 Hz",
  );
  if (first) {
    $("practice").checked = demo;
    $("archiveOption").checked = demo;
    $("timeOption").checked = demo;
    first = false;
  }
  if (s.chronicle) $("archiveOption").checked = true;
  if (s.timing.enabled) $("timeOption").checked = true;
  put("archiveLabel", s.chronicle ? "已啟用延長記憶" : "多留一段可查詢的活動經驗");
  put("timeLabel", s.timing.enabled ? "已啟用時間預測" : "從下一次確認開始學習等待時間");
  put("play", demo ? (s.saved >= s.example ? "已播完" : s.saved ? "接續範例" : "開始範例") : "開始接收");
  if (demo) {
    $("progress").value = Math.min(1, s.saved / s.example);
    put("position", fmt(s.saved) + " / " + fmt(s.example) + " 秒");
  }
  if (!sending) {
    put("transfer", s.active ? "有暫收中的連線" : s.saved ? "進度已存" : "等候開始");
    if (!demo && !selected) {
      put("position", "");
      $("progress").value = 0;
    }
  }
  put("lamp", live ? "接收中 · 只讀" : s.active ? "接收中" : s.saved ? "已存檔" : "未接收");
  put("seconds", fmt(s.saved));
  put("events", fmt(s.changes));
  put("next", mask(s.likely));
  put("station", s.stable === null ? "等待兩次相同讀數" : label(s.stable));
  put(
    "sensorLine",
    s.seen === null
      ? "先收滿 25 筆。連續兩個相同的新狀態才確認。"
      : "最近讀數 " +
          mask(s.seen) +
          "，已確認狀態 " +
          mask(s.stable) +
          "。" +
          (s.seen !== s.stable ? "再看到一次 " + s.seen + " 就能確認。" : "再次改變至少要兩個感測秒。"),
  );
  draw(s);
  forecast(s.timing);
  const rules = $("rules");
  rules.replaceChildren();
  for (const e of [...s.pages].reverse()) {
    const page = create("span", e.rule);
    page.title = "第 " + fmt(e.at) + " 個感測秒";
    rules.append(page);
  }
  put(
    "learning",
    s.pages.length
      ? "最近符合條件的順序。相同字母代表相同狀態。可在自主學習頁命名或試走。"
      : "確認不同的活動狀態後會尋找重複順序。還沒有可用的規律。",
  );
  const list = $("actions");
  list.replaceChildren();
  const tasks = [...jobs];
  if (s.prior_trial && !tasks.some((j) => j.text === s.prior_trial))
    tasks.push({ title: "上一次試走", text: s.prior_trial });
  for (const job of tasks.slice(-3).reverse()) {
    const item = create("li", "");
    item.append(create("strong", job.title), document.createTextNode(job.text));
    list.append(item);
  }
  put(
    "stored",
    "目前存檔內容 " +
      fmt(s.size) +
      " 位元組。" +
      (s.chronicle
        ? "延長記憶保留 " +
          fmt(s.chronicle.retained) +
          " 次確認，已淘汰 " +
          fmt(s.chronicle.discarded) +
          " 次，事件佔 " +
          fmt(s.chronicle.used) +
          " / 4,096 位元組。"
        : "沒有開啟延長記憶。"),
  );
  put("through", s.through_ns === "-1" ? "尚無" : s.through_ns);
  put("checksum", s.sha256);
  put("archive", s.chronicle ? "清除延長記憶" : "開啟延長記憶");
  lock();
}

async function post(payload) {
  const path = payload.action === "inertial" ? "/inertial" : "/api";
  const r = await fetch(path, {
    method: "POST",
    credentials: "omit",
    cache: "no-store",
    headers: { "Content-Type": "application/json", "X-Lab": key },
    body: JSON.stringify(payload),
  });
  if (!r.ok)
    throw new Error(
      r.status === 400
        ? "資料格式、時間順序或記憶版本不符。請重讀記憶並核對重送位置。"
        : "本機服務未完成請求。請保留檔案，檢查服務後重讀記憶。",
    );
  const result = await r.json();
  if (typeof result.sha256 !== "string") throw new Error("未收到記憶摘要，請先重讀進度。");
  digest = result.sha256;
  return result;
}
let watching = false,
  closed = false;
async function follow() {
  if (watching || !state?.device?.active || closed) return;
  watching = true;
  try {
    while (state?.device?.active && !closed) {
      const prior = state.device.epoch;
      const s = await post({ action: "inertial", op: "watch", epoch: prior });
      if (closed) return;
      if (!state?.device?.active || state.device.epoch > prior) continue;
      if (s.device?.epoch === prior && s.device?.active) continue;
      display(s);
      if (s.device && !s.device.active) {
        say("本輪管線已結束，還有 " + fmt(s.device.pending) + " 筆未滿一秒。請保留已存位置後的資料。");
        if (s.device.failed) warn("管線未正常結束，請先核對已存位置。");
      }
    }
  } catch {
    if (!closed) warn("暫時無法取得管線進度。請確認服務仍在執行，再重讀記憶。");
  } finally {
    watching = false;
  }
}
async function load() {
  const s = await post({ action: "inertial", op: "open" });
  display(s);
  if (s.active) say("已有暫收中的連線。若原先頁面已關閉，可中止舊暫收再重送。");
  else if (s.device?.active) follow();
  else if (s.device) say("本輪管線已結束，還有 " + fmt(s.device.pending) + " 筆未滿一秒。");
  else if (s.example && s.saved >= s.example) say("範例播完了。可去「自主學習」查看試走過程。");
  else if (s.example) say("這次選取的練習與記憶選項會在開始重播時生效。");
  else say("檔案由瀏覽器分批讀取，只在此電腦上學習與存檔。");
}
async function exclusive(work) {
  if (busy) return;
  busy = true;
  warn();
  lock();
  try {
    await work();
  } catch (e) {
    const message = e instanceof Error ? e.message : "本機操作中斷。";
    try {
      await load();
    } catch {
      state = null;
    }
    warn(message + " 若先前已存部分整秒，進度不會回退。");
  } finally {
    busy = false;
    lock();
  }
}
async function change(action, op, confirm) {
  return post({ action, op, sha256: digest, ...(confirm ? { confirm } : {}) });
}
function erase(action, op, word, detail) {
  if (window.prompt(detail + "\n若確定，請輸入「" + word + "」。") !== word) return;
  exclusive(async () => {
    await change(action, op, word);
    if (action === "life") {
      jobs = [];
      $("timeOption").checked = $("archiveOption").checked = false;
      $("skip").checked = false;
    }
    if (action === "timing") $("timeOption").checked = false;
    if (action === "chronicle") $("archiveOption").checked = false;
    await load();
    say(word + "已完成。");
  });
}
async function select() {
  const file = $("pick").files[0];
  selected = null;
  $("skip").checked = false;
  $("progress").value = 0;
  put("position", "");
  put("selected", "可讀 JSONL 或 TFCDI001。只在按下接收後送至本機。");
  if (!file) return;
  if (!file.size) throw new Error("所選檔案是空的。");
  const head = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  const packed = new TextDecoder().decode(head) === "TFCDI001";
  if (packed && (file.size < 36 || (file.size - 8) % 28))
    throw new Error("原生封包長度不完整，請檢查檔案。");
  selected = { file, format: packed ? "packed" : "jsonl" };
  put("selected", (packed ? "原生封包" : "JSONL") + " · " + fmt(file.size) + " 位元組。尚未送出。");
}
function encode(data) {
  let str = "";
  for (let n = 0; n < data.length; n += 8192) str += String.fromCharCode(...data.subarray(n, n + 8192));
  return btoa(str);
}
function reader(file, packed, step) {
  let pos = 0,
    buffer = new Uint8Array(0);
  return async () => {
    let block;
    if (packed) {
      const n = step * 700 + (pos === 0 ? 8 : 0);
      block = new Uint8Array(await file.slice(pos, pos + n).arrayBuffer());
    } else {
      if (buffer.length < 65536 && pos + buffer.length < file.size) {
        buffer = new Uint8Array(await file.slice(pos, pos + 196608).arrayBuffer());
      }
      let lines = 0,
        end = 0;
      for (let i = 0; i < buffer.length; i++)
        if (buffer[i] === 10) {
          end = i + 1;
          if (++lines === step * 25) break;
        }
      if (lines < step * 25 && pos + buffer.length === file.size) end = buffer.length;
      if (!end) throw new Error("沒有找到完整的 JSONL 資料行，請檢查換行。");
      block = buffer.subarray(0, end);
      buffer = buffer.subarray(end);
    }
    if (!block.length) throw new Error("檔案長度已變更，請重新選取。");
    pos += block.length;
    return { payload: { data: encode(block), final: pos === file.size }, pos };
  };
}
function request(op, extra = {}) {
  return {
    action: "inertial",
    op,
    sha256: digest,
    serial: session.serial,
    index: session.index,
    ...extra,
  };
}
function recap(p, finished, cancelled = false) {
  if (!p) return;
  put("transfer", "已讀 " + fmt(p.frames) + " 筆" + (p.skipped ? "，略過 " + fmt(p.skipped) : ""));
  let note =
    (cancelled ? "已停止。" : finished ? "接收結束。" : "") +
    "本輪已存 " +
    fmt(p.complete) +
    " 秒，確認 " +
    fmt(p.changes) +
    " 次，練習 " +
    p.steps +
    " 步。";
  if (p.discarded) note += "間隔或分段捨棄 " + fmt(p.discarded) + " 筆。";
  if (p.pending || p.cut)
    note +=
      (p.pending ? "尚有 " + p.pending + " 筆未滿一秒。" : "") +
      (p.cut ? "有一個未套用的分段。" : "") +
      (finished ? "這部分未存，請從上次已存時間之後補送。" : "");
  if (state?.example && state.saved === state.example) note += "可去自主學習查看試走。";
  say(note);
}
async function play() {
  const demo = !!state.example;
  const resend = !demo && $("skip").checked && state.saved > 0;
  const step = Number($("pace").value);
  const practice = $("practice").checked ? 48 : 0;
  const enableTime = $("timeOption").checked && !state.timing.enabled;
  const enableLog = $("archiveOption").checked && !state.chronicle;
  const format = demo ? "example" : selected.format;
  const readBlock = demo ? null : reader(selected.file, format === "packed", step);
  try {
    sending = true;
    stop = false;
    lock();
    jobs = [];
    say("正在準備本機接收。");
    if (enableTime) await change("timing", "enable");
    if (enableLog) await change("chronicle", "enable");
    const begin = await post({
      action: "inertial",
      op: "begin",
      sha256: digest,
      format,
      resend,
      practice,
    });
    session = { serial: begin.serial, index: 0 };
    display(begin);
    while (session && !stop) {
      const when = performance.now();
      const part = readBlock ? await readBlock() : { payload: { seconds: step } };
      if (stop) break;
      const s = await post(request("feed", part.payload));
      session.index = s.sequence;
      if (s.done) session = null;
      jobs.push(...s.lessons);
      jobs = jobs.slice(-3);
      display(s);
      if (!demo) {
        $("progress").value = part.pos / selected.file.size;
        put("position", Math.floor((100 * part.pos) / selected.file.size) + "%");
      }
      recap(s.progress, s.done);
      if (s.done) break;
      await new Promise((resolve) =>
        setTimeout(
          resolve,
          Math.max(0, (step === 1 ? 1000 : step === 12 ? 110 : 0) - (performance.now() - when)),
        ),
      );
    }
    if (session) {
      const s = await post(request("cancel"));
      session = null;
      display(s);
      recap(s.progress, true, true);
    }
  } finally {
    if (session) {
      try {
        await post(request("cancel"));
      } catch {}
    }
    session = null;
    sending = false;
    stop = false;
  }
}
$("read").onclick = () => exclusive(load);
$("pick").onchange = () => exclusive(select);
$("pause").onclick = () => {
  stop = true;
  lock();
  say("等目前這一批完成後停止。");
};
$("play").onclick = () => exclusive(play);
$("enableTime").onclick = () =>
  exclusive(async () => {
    await change("timing", "enable");
    await load();
    say("已開啟，從下一個確認狀態開始記錄等待時間。");
  });
$("archive").onclick = () => {
  if (state.chronicle)
    erase(
      "chronicle",
      "disable",
      "清除延長記憶",
      "移除這份記憶的延長部分，近期紀錄、規律和時間預測會保留。",
    );
  else
    exclusive(async () => {
      await change("chronicle", "enable");
      await load();
      say("已啟用延長記憶，從仍保有時間的近期紀錄開始。");
    });
};
$("eraseTime").onclick = () =>
  erase("timing", "disable", "清除時間預測", "移除等待間隔、分支和計分，保留其他學習紀錄。");
$("clear").onclick = () =>
  erase(
    "life",
    "clear",
    "清除自主研習",
    "清除這份記憶的自主研習、接收位置、延長記憶和等待統計。其他實驗及其試走紀錄仍保留。",
  );
$("dismiss").onclick = () =>
  erase("inertial", "dismiss", "停止暫收", "停止舊視窗接收。已存的整秒會保留，未滿一秒的部分須重送。");
window.addEventListener("pageshow", (e) => {
  if (e.persisted) {
    closed = false;
    exclusive(load);
  }
});
window.addEventListener("pagehide", () => {
  closed = true;
  if (!session) return;
  stop = true;
  fetch("/inertial", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Lab": key },
    credentials: "omit",
    keepalive: true,
    body: JSON.stringify(request("cancel")),
  }).catch(() => {});
});
lock();
busy = false;
exclusive(load);
