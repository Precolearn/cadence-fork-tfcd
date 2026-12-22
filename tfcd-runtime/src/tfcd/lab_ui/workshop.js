"use strict";
const $ = (id) => document.getElementById(id);
const setText = (id, value) => {
  $(id).textContent = value;
};
const token = document.querySelector('meta[name="token"]').content;
const rooms = Array.from($("rooms").querySelectorAll("button"));
const kind = {
  name: "辨認名稱",
  local: "區分規則",
  split: "比對其他工坊",
  review: "回頭驗證",
  revisit: "重查舊反例",
  make: "到站製作",
};
let book = null,
  selected = null,
  busy = false,
  playing = false,
  stopAfter = null,
  timer = null,
  failed = false,
  answered = null,
  displayedTick = null;
const ports = [],
  keys = [];
const num = (n) => n.toLocaleString("zh-TW");
const point = ([x, y]) => [86 + x * 98, 328 - y * 67];
const title = (key) => book.rooms.find((v) => v.place === key).label;
const format = (path) => path.map((x) => "(" + x.join(", ") + ")").join(" → ");
function add(parent, tag, label, style) {
  const item = document.createElement(tag);
  if (label !== undefined) item.textContent = label;
  if (style) item.className = style;
  parent.append(item);
  return item;
}
function svg(parent, tag, attrs, label) {
  const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) item.setAttribute(k, v);
  if (label !== undefined) item.textContent = label;
  parent.append(item);
  return item;
}
function prepare() {
  for (let i = 0; i < 5; i++) {
    let [x, y] = point([i, i]);
    svg($("grid"), "path", {
      d: "M" + x + " 60V328M86 " + y + "H478",
      stroke: "#487a73",
      "stroke-width": 1.5,
      "stroke-opacity": 0.63,
    });
    for (let j = 0; j < 5; j++) {
      [x, y] = point([i, j]);
      svg($("grid"), "circle", {
        cx: x,
        cy: y,
        r: 4,
        fill: "#68a095",
        stroke: "#20504e",
        "stroke-width": 2,
      });
    }
  }
  for (let i = 0; i < 8; i++) {
    const node = svg($("ports"), "g", { class: "port", role: "button", tabindex: 0 });
    svg(node, "rect", { x: -50, y: -23, width: 100, height: 46, rx: 13 });
    svg(node, "circle", { class: "lamp", cx: -30, cy: 0, r: 13, "stroke-width": 1.5 });
    svg(node, "text", { x: -30, y: 5, class: "num" }, i + 1);
    const label = svg(node, "text", { x: 14, y: 6, class: "label" }, "？");
    ports.push({ node, label });
    node.addEventListener("click", () => pick(i, true));
    node.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        pick(i, true);
      }
    });
    const key = add($("switches"), "button");
    key.type = "button";
    keys.push({ key, label: add(key, "span"), note: add(key, "small") });
    key.onclick = () => pick(i, false);
  }
}

function controls() {
  const lock = busy || failed || !book,
    manual = lock || playing;
  $("play").disabled = lock && !playing;
  setText("playLabel", playing ? "暫停自學" : book?.turn ? "繼續自學" : "開始自學");
  $("playShape").setAttribute("d", playing ? "M5 4H10V20H5ZM14 4H19V20H14Z" : "M6 4 20 12 6 20Z");
  $("finish").disabled = $("one").disabled = $("shift").disabled = $("bias").disabled = manual;
  $("send").disabled = lock;
  const sameQuestion =
    answered && answered.generation === book?.generation && answered.q === $("words").value.trim();
  $("verify").disabled = manual || !answered?.can || !sameQuestion;
  if (answered?.supported)
    setText(
      "charge",
      !sameQuestion
        ? "題目或記憶已更新，請先重新提問。"
        : !answered.can
          ? "先完成手上這件，再提問。"
          : "最多試八次，結果會寫入記憶。",
    );
  $("read").disabled = busy;
  $("follow").disabled = selected === null;
  for (const r of rooms) r.disabled = manual || !book?.changeable || r.dataset.key === book?.place;
  for (const e of $("examples").children) e.disabled = lock;
  for (const k of keys) k.key.disabled = failed || !book;
  const canOrder = book?.learned && book.changeable;
  $("request").disabled = manual || !canOrder;
  setText(
    "restriction",
    !book?.learned
      ? "先確認這一室的八條規則。"
      : !book.changeable
        ? "完成這件後可再指定或換室。"
        : manual
          ? "暫停時可指定成品。"
          : "指定後按「做到一件」。",
  );
  setText(
    "activity",
    failed
      ? "需重新讀取"
      : playing
        ? stopAfter !== null
          ? "完成後暫停"
          : "自學中"
        : busy
          ? "處理中"
          : book?.turn
            ? "已暫停"
            : "等待開始",
  );
  document.body.classList.toggle("running", playing);
}
function pause() {
  clearTimeout(timer);
  timer = null;
  playing = false;
  stopAfter = null;
  controls();
}
async function send(op, data = {}) {
  if (busy) return false;
  busy = true;
  controls();
  const request = { action: "workshop", op, ...data };
  if (op !== "open" && op !== "ask") request.sha256 = book.sha256;
  const controller = new AbortController(),
    timeout = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch("/api", {
      method: "POST",
      headers: { "X-Lab": token, "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal: controller.signal,
    });
    if (!response.ok)
      throw new Error(
        response.status === 400 ? "記憶可能已更新，或這項操作目前無法執行。" : "本機服務未完成要求。",
      );
    const record = await response.json();
    if (record.workshop.physical_authority !== false) throw new Error("這一頁只支援模擬。");
    const prior = book?.place;
    book = record.workshop;
    if (prior !== book.place) {
      selected = null;
      $("proof").open = false;
    }
    failed = false;
    $("issue").hidden = true;
    if (stopAfter !== null && book.task >= stopAfter) {
      pause();
      setText("announce", "已做完一件，自學暫停。");
    }
    render(record, op, data.q);
    return true;
  } catch (e) {
    failed = true;
    pause();
    setText(
      "error",
      (e.name === "AbortError" || e instanceof TypeError ? "未能確認寫入結果。" : e.message) +
        " 請先重新讀取記錄。",
    );
    $("issue").hidden = false;
    return false;
  } finally {
    clearTimeout(timeout);
    busy = false;
    controls();
  }
}
async function tick() {
  if (!playing || document.hidden) {
    pause();
    return;
  }
  if ((await send("advance")) && playing) timer = setTimeout(tick, Number($("speed").value));
}
function start(one) {
  if (playing) {
    pause();
    return;
  }
  if (!book || busy || failed || document.hidden) return;
  selected = null;
  playing = true;
  stopAfter = one ? book.task + 1 : null;
  controls();
  tick();
}
function pick(i, scroll) {
  if (!book || failed) return;
  pause();
  selected = i;
  drawPorts();
  details();
  examples();
  controls();
  if (scroll) {
    $("ledger").scrollIntoView({ block: "nearest" });
    keys[i].key.focus({ preventScroll: true });
  }
}
function drawPorts() {
  const path = $("trail");
  path.replaceChildren();
  const last = book.history.find((e) => e.room === book.place && e.path.length);
  const matches = last && book.movement && last.path.at(-1).every((x, i) => x === book.movement[i]);
  if (matches)
    for (let j = 1; j < last.path.length; j++) {
      let [x, y] = point(last.path[j - 1]),
        [a, b] = point(last.path[j]);
      let d = "M" + x + " " + y + "L" + a + " " + b;
      if (Math.abs(a - x) > 98 || Math.abs(b - y) > 67) {
        const dx = Math.sign(x - a) * 72,
          dy = Math.sign(y - b) * 48;
        d = "M" + x + " " + y + "l" + dx + " " + dy + "M" + a + " " + b + "l" + -dx + " " + -dy;
      }
      svg(path, "path", { d, class: "leg" });
    }
  for (const s of book.ports) {
    const { node, label } = ports[s.key],
      [x, y] = point(s.point);
    const pin = selected === s.key;
    node.setAttribute("transform", "translate(" + x + " " + y + ")");
    node.setAttribute(
      "class",
      "port" +
        (s.candidates === 1 ? " known" : "") +
        (s.key === book.next ? " next" : "") +
        (pin ? " selected" : ""),
    );
    node.setAttribute(
      "aria-label",
      "第 " +
        (s.key + 1) +
        " 站，" +
        (s.name || "尚未辨認") +
        (s.key === book.next ? "，下一站" : "") +
        "，查看觀測依據",
    );
    node.setAttribute("aria-pressed", String(pin));
    label.textContent = s.name || "？";
  }
  let [x, y] = book.movement ? point(book.movement) : [282, 194];
  const onPad = book.movement && book.ports.some((s) => s.point.every((x, i) => x === book.movement[i]));
  if (onPad) {
    if (book.movement[0] === 0) x += 75;
    else if (book.movement[0] === 4) x -= 75;
    else y += book.movement[1] === 0 ? -46 : 58;
    const [a, b] = point(book.movement);
    const sx = Math.sign(x - a),
      sy = Math.sign(y - b);
    svg(path, "line", {
      x1: a + sx * 51,
      y1: b + sy * 24,
      x2: x,
      y2: y,
      stroke: "#defdc6",
      "stroke-width": 3,
    });
  }
  $("herb").setAttribute("transform", "translate(" + x + " " + y + ")");
  $("herb").setAttribute("opacity", book.movement ? 1 : 0.62);
  setText(
    "position",
    book.movement ? "位置 " + format([book.movement]) + (book.ready ? "" : " · 待核對") : "尚未定位",
  );
}
function details() {
  const id = selected ?? book.next;
  for (const p of book.ports) {
    const tab = keys[p.key];
    tab.key.setAttribute("aria-pressed", String(p.key === id));
    tab.label.textContent = p.key + 1 + " · " + (p.name || "？");
    tab.note.textContent =
      p.lamp === null ? "未觀測" : p.candidates === 1 ? "已確認" : p.candidates + " 種可能";
  }
  const s = book.ports[id];
  setText(
    "chosen",
    id + 1 + " 號站" + (s.name ? " · " + s.name : "") + (s.mark ? " 〔" + s.mark + "〕" : ""),
  );
  setText("version", s.epoch ? "已修正 " + s.epoch + " 次" : "");
  setText(
    "conditions",
    s.lamp === null
      ? "先試給它全部材料，看看會亮起哪盞燈。"
      : s.candidates === 1
        ? "條件為「" + s.condition + "」。"
        : s.condition + "，還要再試。",
  );
  setText(
    "skill",
    s.skill?.length
      ? "成功的做法　" + s.skill.map((i) => book.labels[i]).join(" → ")
      : s.trips
        ? "先前的做法已撤回。"
        : "尚未記住這件成品的做法。",
  );
  setText("request", s.name ? "指定製作「" + s.name + "」" : "指定成品");
  const list = $("observations");
  list.replaceChildren();
  $("proof").hidden = !s.evidence?.length;
  if (s.evidence?.length) {
    setText("proofLabel", "查看 " + s.evidence.length + " 筆改變判斷的觀測");
    for (const trial of s.evidence) {
      const row = add(list, "li");
      add(row, "small", "第 " + num(trial.tick) + " 步　");
      add(row, "span", trial.inputs.map((i) => book.labels[i]).join("、") || "空白");
      add(row, "b", trial.yes ? "　亮起" : "　沒亮");
    }
  }
}
function examples() {
  const p = book.ports[selected ?? book.next];
  const names = book.ports.filter((x) => x.name && x.key !== p.key);
  const list = ["你學到什麼", "為什麼改變"];
  if (p.name) {
    list.push("如何取得" + p.name, p.name + "的依據");
    if (names.length) list.push("如果沒有" + names[0].name + "還能做" + p.name + "嗎");
    list.push(p.name + "在" + (book.place === "track" ? "水庭" : "光學室") + "叫什麼");
  } else list.push("為什麼", "剛才做了什麼", "成本");
  if ($("examples").dataset.examples === list.join("|")) return;
  $("examples").dataset.examples = list.join("|");
  $("examples").replaceChildren();
  for (const q of list) {
    const b = add($("examples"), "button", q);
    b.type = "button";
    b.onclick = () => ask(q);
  }
}
function renderLog() {
  const log = $("entries"),
    latest = book.history[0];
  if (displayedTick === latest?.tick && log.childNodes.length) return;
  if (!latest) {
    log.textContent = "開始自學後，這裡會留下每一回的觀察。";
    displayedTick = undefined;
    return;
  }
  if (!displayedTick) log.replaceChildren();
  const oldNodes = new Map([...log.children].map((item) => [item.dataset.tick, item]));
  const fresh = [];
  for (const row of book.history) {
    const id = String(row.tick);
    if (oldNodes.has(id)) {
      oldNodes.delete(id);
      continue;
    }
    const wrapper = document.createElement("details");
    wrapper.dataset.tick = id;
    if (row.conflict) wrapper.className = "warn";
    const line = add(wrapper, "summary");
    add(line, "small", title(row.room) + " · " + num(row.tick));
    add(line, row.delivered || row.conflict ? "strong" : "span", row.text);
    if (row.path.length)
      add(wrapper, "p", "實際路線　" + format(row.path) + "　" + row.keys.map((k) => "K" + k).join(" "));
    if (row.before) add(wrapper, "p", "本地候選 " + row.before + " → " + row.after);
    add(wrapper, "p", "觀測前的記憶摘要　" + row.previous);
    wrapper.addEventListener("toggle", () => {
      if (wrapper.open) pause();
    });
    fresh.push(wrapper);
  }
  for (const stale of oldNodes.values()) stale.remove();
  log.prepend(...fresh);
  if (!log.querySelector("details[open]")) log.scrollTop = 0;
  displayedTick = latest.tick;
}
function ask(q) {
  if (busy || failed || !book || !q.trim()) return;
  pause();
  $("words").value = q;
  send("ask", { q });
}
function render(response, op, question) {
  const zone = book.rooms.find((v) => v.place === book.place),
    e = book.history[0];
  const sum = (key) => book.rooms.reduce((s, x) => s + x[key], 0);
  for (const [j, r] of rooms.entries()) {
    const d = book.rooms[j];
    r.setAttribute("aria-pressed", String(d.place === book.place));
    r.querySelector("span").textContent = d.learned + " / 8";
    r.setAttribute("aria-label", d.label + "，已確認 " + d.learned + " 條，完成 " + d.completed + " 件");
  }
  setText("zone", zone.label + " · " + zone.world);
  setText("turn", "第 " + num(book.turn) + " 回");
  setText("mode", kind[book.phase] + " · " + (book.next + 1) + " 號站");
  setText("forecast", book.expected);
  const chain = $("chain");
  chain.hidden = !book.order.length;
  chain.replaceChildren();
  for (const [i, lamp] of book.order.entries()) {
    const item = add(
      chain,
      "li",
      (i < book.offset ? "✓ " : "") + book.labels[lamp],
      i < book.offset ? "done" : i === book.offset ? "current" : "",
    );
    if (i === book.offset) item.setAttribute("aria-current", "step");
  }
  const text =
    book.matches === null
      ? ""
      : book.matches === 0
        ? "目前沒有可沿用的整體配對。"
        : "和光學室仍有 " + book.matches + " 種配對。";
  setText(
    "mapping",
    text + (book.requested !== null ? " 已指定「" + book.labels[book.requested] + "」。" : ""),
  );
  const trial = book.phase !== "make";
  setText("stockTitle", trial ? "試驗輸入" : "持有材料");
  const tray = $("tray");
  tray.replaceChildren();
  const materials = trial
    ? book.labels.map((_, j) => j).filter((i) => book.argument & (1 << i))
    : book.stock;
  if (!materials.length || book.phase === "name")
    add(tray, "span", book.phase === "name" ? "全部輸入 · 只看結果" : trial ? "不放材料" : "空白", "raw");
  else for (const i of materials) add(tray, "span", book.labels[i]);
  setText(
    "past",
    response.pending
      ? "仍在重新核對移動方式，尚未操作。"
      : e
        ? e.text
        : "按「開始自學」，看它如何分辨八個站。你也可以按「做到一件」，讓它完成後自己停下。",
  );
  $("echo").classList.toggle("warn", Boolean(e?.conflict));
  setText(
    "motion",
    response.oriented
      ? "這回另做了 " + num(response.oriented) + " 次移動觀測。"
      : e
        ? title(e.room) + " · 第 " + num(e.tick) + " 步"
        : "試驗不會拿到材料。",
  );
  setText("known", sum("learned") + " / 24");
  setText("made", num(book.task));
  setText("saved", sum("skills"));
  $("bias").checked = book.focus;
  if (op === "change")
    setText("hint", "已改變" + zone.label + "的一個站。它不知道哪一站改了，複查或出發時可能發現。");
  else if (op === "goal") setText("hint", "已指定目標。按「做到一件」開始製作。");
  else if (op === "focus")
    setText(
      "hint",
      book.focus ? "每四次複查會優先用一次檢驗曾改變的條件。" : "已改為輪流核對各站的條件。",
    );
  else if (e?.conflict) setText("hint", "發現反例。問它「為什麼改變」，或到站點筆記看新證據。");
  else if (op === "select" || op === "open" || e?.delivered)
    setText("hint", "仍需在當下檢查材料和路線。工坊的舊規則可能失效。");
  if (response.answer) {
    answered = {
      generation: response.answer.generation,
      q: question,
      can: response.can_verify,
      supported: response.verifiable,
      source: response.answer.source,
    };
    setText("reply", response.answer.text);
    $("testNow").hidden = !response.verifiable;
    const checks = response.answer.inputs ?? [];
    $("recorded").hidden = checks.length === 0;
    $("recorded").open = checks.some((r) => r.changed);
    $("checks").replaceChildren();
    setText("trialCount", "查看 " + checks.length + " 筆當場試驗");
    for (const trial of checks) {
      const row = add($("checks"), "li");
      add(row, "small", "第 " + num(trial.tick) + " 步　");
      add(
        row,
        "span",
        (trial.inputs.join("、") || "空白") + " → " + trial.target + (trial.yes ? "亮起" : "沒亮"),
      );
      if (trial.changed) add(row, "strong", "　推翻舊解釋");
    }
    if (checks.some((r) => r.changed)) setText("hint", "驗證時發現反例，相關做法已停用。");
  }
  if (answered)
    setText(
      "asked",
      answered.q +
        " · " +
        answered.source +
        " · 記錄 " +
        num(answered.generation) +
        (answered.generation !== book.generation ? "（之後已有更新）" : ""),
    );
  setText(
    "counts",
    "獨立試驗 " +
      num(book.measurements) +
      " 次，出發檢查 " +
      num(book.checks) +
      " 次，實際到站操作 " +
      num(book.operations) +
      " 次，移動 " +
      num(book.steps) +
      " 步。用過舊做法 " +
      num(sum("recalled")) +
      " 次，撤回 " +
      num(sum("removed")) +
      " 套。",
  );
  setText(
    "receipt",
    "第 " +
      num(book.generation) +
      " 版 · 全部記憶 " +
      num(book.bytes) +
      " 位元組 · SHA-256 " +
      book.sha256,
  );
  drawPorts();
  details();
  renderLog();
  examples();
}
prepare();
$("play").onclick = () => start(false);
$("finish").onclick = () => start(true);
$("one").onclick = () => send("advance");
$("read").onclick = () => send("open");
$("request").onclick = () => send("goal", { lamp: book.ports[selected ?? book.next].lamp });
$("shift").onclick = () => send("change");
$("bias").onchange = () => send("focus", { enabled: $("bias").checked });
$("follow").onclick = () => {
  selected = null;
  drawPorts();
  details();
  examples();
  controls();
};
$("proof").addEventListener("toggle", () => {
  if ($("proof").open) pause();
});
$("words").addEventListener("focus", pause);
$("words").addEventListener("input", controls);
$("verify").onclick = () => {
  if (answered && answered.generation === book?.generation) send("verify", { q: answered.q });
};
$("speak").onsubmit = (e) => {
  e.preventDefault();
  ask($("words").value.trim());
};
for (const r of rooms) r.onclick = () => send("select", { place: r.dataset.key });
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
window.addEventListener("pagehide", pause);
window.addEventListener("pageshow", (event) => {
  if (event.persisted) send("open");
});
send("open");
