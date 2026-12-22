"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="token"]').content;
const show = (id, ok = true) => {
  $(id).hidden = !ok;
  if (!ok && (id === "pairAnswer" || id === "found")) {
    $(id).replaceChildren();
    $(id).removeAttribute("tabindex");
  }
};
const put = (id, text) => {
  $(id).textContent = text;
};
const buttons = (id, fn) => {
  $(id).onclick = fn;
};
const format = (n) => n.toLocaleString("zh-TW");
const position = (c) => "ABCDEF"[c % 6] + (Math.floor(c / 6) + 1);
const hues = ["黃", "綠", "紅", "藍"];
const colors = ["#f9cf76", "#7ae7af", "#fc9185", "#8abfff"];
const forms = ["方塊", "圓柱", "圓盤"];
const describe = (t) => hues[t[3]] + "色" + forms[t[2]] + " · 大小 " + t[1];
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const build = (tag, cls = "", text = "") => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.textContent = text;
  return e;
};
const shape = (tag, attrs) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
const modes = ["learn", "try", "order", "find"];
let data = null,
  mode = "learn",
  selected = null,
  step = 0,
  timer = 0,
  busy = false,
  played = false;
function pause() {
  if (timer) clearInterval(timer);
  timer = 0;
  put("pause", "繼續");
  const track = boardNow()?.trial;
  put("roomPlay", track && step >= track.frames.length - 1 ? "重播" : "繼續");
}
function reset() {
  pause();
  played = false;
  step = 0;
  show("playback", false);
  show("result", false);
}
function freeze(on) {
  busy = on;
  $("work").setAttribute("aria-busy", String(on));
  for (const item of document.querySelectorAll("main button,main input,main select")) {
    if (item.id === "refresh") continue;
    if (on) {
      item.dataset.blocked = item.disabled ? "yes" : "no";
      item.disabled = true;
    } else {
      item.disabled = item.dataset.blocked === "yes";
    }
  }
}
function option(target, key, label) {
  const opt = build("option", "", label);
  opt.value = key;
  target.append(opt);
}
function makePiece(t) {
  const [, level, what, hue] = t;
  const art = shape("svg", { viewBox: "0 0 64 64", "aria-hidden": "true", class: "piece" });
  const span = 14 + 3.3 * level;
  const g = shape("g", { fill: colors[hue], transform: "translate(32 32)" });
  if (what === 0) {
    const w = span * 0.88;
    g.append(shape("rect", { x: -w, y: -w, width: w * 2, height: w * 2, rx: 3 }));
  } else if (what === 1) {
    const w = span * 0.81,
      h = span * 0.72,
      r = span * 0.25;
    g.append(
      shape("path", {
        d: "M" + -w + " " + -h + "V" + h + " a" + w + " " + r + " 0 0 0 " + w * 2 + " 0V" + -h + "Z",
      }),
    );
    g.append(shape("ellipse", { cx: 0, cy: -h, rx: w, ry: r }));
    g.append(shape("ellipse", { cx: 0, cy: -h, rx: w, ry: r, fill: "#ffffff", opacity: ".3" }));
  } else g.append(shape("circle", { r: span }));
  const label = shape("text", { x: 0, y: what === 1 ? 9 : 6, "text-anchor": "middle" });
  label.textContent = level;
  g.append(label);
  art.append(g);
  return art;
}
function arrow(face) {
  const svg = shape("svg", { viewBox: "0 0 40 40", "aria-hidden": "true", class: "pointer" });
  svg.append(
    shape("path", { d: "M3 4 37 20 3 36 12 20Z", transform: "rotate(" + face * 90 + " 20 20)" }),
  );
  return svg;
}
function current() {
  const s = data.scene;
  if (mode === "find") return data.memory;
  if (mode === "try") return s.practice;
  return s.proposed || s.last;
}
function hints() {
  const text = $("word").value.trim();
  return data.memory.names.find((v) => v.word === text);
}
function pointAt(cell) {
  selected = cell;
  for (const b of $("diagram").querySelectorAll("button")) {
    b.classList.toggle("chosen", +b.dataset.cell === cell);
    b.setAttribute("aria-pressed", String(+b.dataset.cell === cell));
  }
  showInfo();
  if (mode === "find") eventInfo();
}
function showInfo() {
  const info = current();
  const t = info.tiles.find((v) => v[0] === selected);
  if (t) put("objectInfo", position(t[0]) + " · " + describe(t));
  else
    put(
      "objectInfo",
      mode === "find" ? "點選一個物件，查看對應的確認紀錄。" : "數字表示大小等級，點一下物件可看特徵。",
    );
}
function draw() {
  if (mode === "order") return drawOrder();
  const s = current();
  if (!s) return;
  const find = mode === "find";
  const practice = mode === "try";
  const trial = practice ? s : find ? data.answer : null;
  const sample = practice && step > 0 ? s.steps[step - 1] : null;
  const loc = sample ? sample[0] : s.origin;
  const direction = sample ? sample[1] : s.facing;
  const path = new Set(practice ? s.steps.slice(0, step).map((x) => x[0]) : []);
  const pair = find && data.series?.status === "ok";
  const goals = find && !data.answer && !pair ? hints()?.choices || [] : trial?.choices || [];
  const objects = new Map(s.tiles.map((t) => [sample && t[0] === s.focus ? sample[3] : t[0], t]));
  const focus = sample ? sample[3] : trial?.focus;
  const grid = $("diagram");
  const frag = document.createDocumentFragment();
  put(
    "sceneTitle",
    practice ? "新句試走" : find ? "從時間到位置" : data.scene.proposed ? "待請教的場景" : "最後一次示範",
  );
  put("sourceTag", find ? s.events.length + " 筆轉換" : "6 × 6");
  put(
    "focusLabel",
    pair
      ? "編號為回看順序"
      : find && !data.answer
        ? "可分辨的例子"
        : practice || find
          ? "符合描述"
          : "選取物件",
  );
  put("coordinates", position(loc) + " · " + ["東", "南", "西", "北"][direction]);
  for (const letter of ["", "A", "B", "C", "D", "E", "F"]) frag.append(build("span", "axis", letter));
  for (let i = 0; i < 36; i++) {
    if (i % 6 === 0) frag.append(build("span", "axis", String(i / 6 + 1)));
    const t = objects.get(i);
    const cell = build(t ? "button" : "div", "cell");
    if (path.has(i)) cell.classList.add("pass");
    const ordinal = find && data.series?.status === "ok" ? data.series.sequence.indexOf(i) : -1;
    if (ordinal >= 0) {
      cell.classList.add("target");
      cell.append(build("span", "sequenceNumber", String(ordinal + 1)));
    } else if (i === focus) cell.classList.add("target");
    else if (goals.includes(i)) cell.classList.add("candidate");
    if (t) {
      const label =
        position(i) +
        " · " +
        describe(t) +
        (ordinal >= 0 ? " · 第 " + (ordinal + 1) + " 件" : i === focus ? " · 選中目標" : "");
      cell.setAttribute("aria-label", label);
      cell.title = label;
      cell.dataset.cell = t[0];
      cell.classList.toggle("chosen", t[0] === selected);
      cell.setAttribute("aria-pressed", String(t[0] === selected));
      cell.append(makePiece(t));
      cell.onclick = () => pointAt(t[0]);
    } else cell.setAttribute("aria-hidden", "true");
    if (i === loc) cell.append(arrow(direction));
    frag.append(cell);
  }
  grid.replaceChildren(frag);
  showInfo();
}
function learn() {
  const s = data.scene,
    c = s.proposed;
  put("lessonTitle", c ? "想請老師示範這句" : "已經讀完這組示範");
  put("nextTitle", c ? "下一個問題" : "本機課程");
  put("request", c ? c.words.join(" ") : "");
  put(
    "principle",
    c
      ? "它先看畫面和詞，估算哪個例子能排除最多種解釋。請教後，才看老師怎麼走。"
      : "用沒示範過的句子試走，或換到自己的紀錄，指給它看一個新詞。",
  );
  put("fraction", s.learned + " / " + s.maximum + " 例");
  put("estimate", c ? "預估可排除 " + c.gain + " 種解釋" : "本組已完成");
  $("meter").value = s.learned;
  for (const id of ["many", "single"]) $(id).disabled = !c;
  put("many", c ? "自選 " + Math.min(s.maximum - s.learned, 32) + " 例" : "已學完");
  show("studyHint", !!c);
  show("latest", !!s.last);
  if (s.last) {
    put("lastWords", s.last.words.join(" "));
    put("lastActions", s.last.demonstration.join(" → "));
  }
}

function explain(host, name, text) {
  const li = build("li");
  const label = build("b", "", name);
  label.lang = "en";
  li.append(label, build("span", "", text));
  host.append(li);
}
function exercise() {
  const s = data.scene,
    q = s.practice;
  put("exerciseNumber", "開發練習 " + (q.index + 1) + " / " + q.count);
  put("sentence", q.words.join(" "));
  let note = q.reason;
  if (q.status === "plan")
    note = "選擇 " + position(q.focus) + "，預計用 " + q.steps.length + " 個動作完成。";
  else if (q.status === "ambiguous") note += " 候選為 " + q.choices.map(position).join("、") + "。";
  put("verdict", note);
  const list = $("reason");
  list.replaceChildren();
  for (const w of q.words) {
    const observed = s.words.find((x) => x.word === w);
    if (!observed?.count) explain(list, w, "還沒有示範");
    else if (observed.roles.length)
      explain(list, w, observed.roles.join("、") + (observed.count === 1 ? "（只有一例）" : ""));
  }
  $("run").disabled = !q.steps.length;
  $("extra").disabled = !s.proposed;
  put("extra", s.proposed ? "再學 " + Math.min(8, s.maximum - s.learned) + " 例" : "示範已讀完");
  put("run", "試走並核對");
}
function playFrame(n) {
  const q = data.scene.practice;
  step = Math.max(0, Math.min(q.steps.length, n));
  $("stepper").value = step;
  put(
    "step",
    step
      ? "第 " + step + " / " + q.steps.length + " 步 · " + data.scene.action_names[q.steps[step - 1][2]]
      : "起點",
  );
  draw();
  if (step === q.steps.length) {
    pause();
    put("pause", "重播");
    played = true;
  }
  if (played && q.check) {
    const ok = q.check.exact;
    show("result");
    $("result").classList.toggle("warn", !ok);
    put(
      "result",
      ok
        ? "完整吻合。預測的 " + q.steps.length + " 個動作都和示範相同。"
        : "第 " +
            (q.check.correct + 1) +
            " 步開始不同。預測「" +
            q.check.actual +
            "」，示範「" +
            q.check.expected +
            "」。",
    );
  }
}
function startPlay() {
  pause();
  const q = data.scene.practice;
  if (!q.check || !q.steps.length) return;
  show("playback");
  $("stepper").max = q.steps.length;
  if (step === q.steps.length) step = 0;
  if (reduced.matches && !played) {
    playFrame(q.steps.length);
    return;
  }
  playFrame(step);
  put("pause", "暫停");
  timer = setInterval(() => playFrame(step + 1), Math.max(145, Math.min(480, 9500 / q.steps.length)));
}
function statusText(n) {
  if (n.status === "conflict") return "示例衝突，暫停使用";
  if (n.status === "ambiguous") return "還可能指顏色或形狀";
  return n.form !== null
    ? forms[n.form] + " · " + (n.form + 1) + " 路改變"
    : hues[n.hue] + "色 · " + hueText(n.hue);
}
function hueText(h) {
  const flags = data.memory.source === "electric" ? ["第二路", "第三路"] : ["手臂", "腿部"];
  return ["兩路都未標記", flags[0] + "有標記", flags[1] + "有標記", "兩路都有標記"][h];
}
function eventInfo() {
  const m = data.memory;
  const i = m.tiles.findIndex((t) => t[0] === selected);
  $("teach").disabled = i < 0 || !m.remaining;
  if (i < 0) {
    put("eventTitle", "先選一個物件");
    put("transition", "每件物件都對應同一段內的兩次相鄰確認。");
    return;
  }
  const e = m.events[i],
    tile = m.tiles[i];
  put(
    "eventTitle",
    position(selected) + " · 第 " + format(e.before) + " 到 " + format(e.after) + " " + m.unit,
  );
  put(
    "transition",
    "狀態 " +
      e.previous +
      " → " +
      e.current +
      "。" +
      e.changed +
      " 路改變（" +
      forms[tile[2]] +
      "），" +
      hueText(tile[3]) +
      "（" +
      hues[tile[3]] +
      "色）。確認相隔 " +
      e.duration +
      " " +
      m.unit +
      "，第 " +
      e.band +
      " 級。",
  );
}
function suggest() {
  const clue = hints();
  let text = "同一個名字要指至少兩例，才可能辨認它指形狀或顏色。";
  if (clue?.status === "ambiguous") {
    text = clue.choices.length
      ? "若也符合這個名字，可再指 " + clue.choices.map(position).join("、") + "。這些例子能分開兩種解釋。"
      : "現有物件還不能區分這兩種解釋。";
  } else if (clue) text = statusText(clue) + "。";
  const m = data.memory;
  if (!m.available && !clue) text = "這份練習簿已用滿 " + m.limit + " 個名字。仍可補充已有的名字。";
  if (!m.remaining) text = "已用完本機個人指物紀錄的容量。";
  $("teach").disabled = selected === null || !m.remaining || (!m.available && !clue);
  put("suggestion", text);
}
function otherTerm(preferred = "") {
  const second = $("another");
  second.replaceChildren();
  option(second, "", "不限其他條件");
  for (const item of data.memory.names) {
    if (item.word !== $("term").value) option(second, item.word, item.word);
  }
  second.disabled = second.options.length === 1;
  if ([...second.options].some((opt) => opt.value === preferred)) second.value = preferred;
}
function proof(answer) {
  const m = data.memory;
  const label = answer.names.map((n) => "「" + n + "」").join("與");
  const explain = answer.unresolved.length
    ? "請先確認 " + answer.unresolved.join("、") + " 的意思，或撤回有衝突的指認。"
    : "符合" + label + "的有 " + answer.matches.length + " 件。";
  const rank = (cell) => m.tiles.find((t) => t[0] === cell)[1];
  const candidates = answer.matches
    .map((cell) => position(cell) + " 第 " + rank(cell) + " 級")
    .join("、");
  const relation =
    answer.relative === 0
      ? "尚未學會比較。"
      : "目前解讀為取" + (answer.relative < 0 ? "最低" : "最高") + "級。";
  const evidence = build(
    "p",
    "",
    explain + (candidates ? " " + candidates + "。" : "") + " " + answer.term + " " + relation,
  );
  $("found").append(evidence);
}
function lookupEvidence(host, part) {
  const d = part.detail;
  if (!d) return;
  const choices = d.coarse.map(position).join("、");
  const card = build("section", "readings");
  const title = part.names.join("、") + " · " + choices + " 同級";
  card.append(build("strong", "", title));
  const units = data.memory.unit;
  const maximum = Math.max(1, ...d.reads.map((entry) => entry[1]));
  for (const [cell, value] of d.reads) {
    const item = build("div", "durationRow");
    const result = cell === part.focus;
    const bar = shape("svg", {
      viewBox: "0 0 100 6",
      preserveAspectRatio: "none",
      "aria-hidden": "true",
    });
    bar.append(
      shape("rect", {
        x: 0,
        y: 0,
        width: (100 * value) / maximum,
        height: 6,
        rx: 2,
        fill: result ? "#087357" : "#769587",
      }),
    );
    item.append(
      build("span", "", position(cell)),
      bar,
      build("span", "", format(value) + " " + units + (result ? " · 選中" : "")),
    );
    card.append(item);
  }
  const reason = {
    constant: "第一級只能相隔 2 " + units + "，不必回查。仍有同長的紀錄。",
    early: "已有兩筆都到達這一級的極值，無法唯一選出。",
    tie: "實際間隔也並列，沒有唯一答案。",
    unsupported: "比較方式還不夠明確。",
    budget: "查閱次數用完，先不選。",
    precise: "依實際間隔選出" + (part.big ? "最長" : "最短") + "的一筆。",
  };
  card.append(build("div", "readSummary", "查閱 " + d.reads.length + " 筆。" + (reason[d.reason] || "")));
  host.append(card);
}
function offerDetail(host, pair) {
  const button = build("button", "seeDetail", pair ? "回查間隔並排序" : "比較實際間隔");
  button.type = "button";
  button.onclick = () => (pair ? askSeries(true) : searchEvent(true));
  host.append(button);
}
function memory() {
  pairSettings();
  pairResult();
  const m = data.memory;
  const source = $("source");
  source.replaceChildren();
  for (const [key, label] of Object.entries(data.sources)) option(source, key, label);
  source.value = m.source;
  const what =
    m.source === "sample" ? "公開 MHEALTH 摘錄，與個人記憶分開。" : "只取這份記憶裡最近的同段轉換。";
  put("memoryHint", what + "形狀表示有幾路改變，顏色表示後兩路的狀態，大小表示兩次確認的間隔級別。");
  put("bands", "確認間隔按 2、4、8 " + m.unit + " 分成四級。同級並列時，可另查實際間隔。");
  if (!m.tiles.some((x) => x[0] === selected)) selected = m.tiles[0]?.[0] ?? null;
  eventInfo();
  suggest();
  const names = $("terms");
  const term = $("term"),
    old = term.value;
  term.replaceChildren();
  names.replaceChildren();
  for (const item of m.names) {
    const row = build("div", "definition");
    const desc = build("div");
    desc.append(
      build("b", "", item.word),
      build("span", "", item.count + " 例"),
      build("p", "", statusText(item)),
    );
    const undo = build("button", "link", "撤回一例");
    undo.setAttribute("aria-label", "撤回「" + item.word + "」最近一次指認");
    undo.onclick = () => request("undo", { word: item.word });
    row.append(desc, undo);
    names.append(row);
    option(term, item.word, item.word);
  }
  if (!m.names.length) option(term, "", "還沒有新詞");
  else if (data.answer) term.value = data.answer.names[0];
  else if (hints()) term.value = hints().word;
  else if (m.names.some((x) => x.word === old)) term.value = old;
  otherTerm(data.answer?.names[1] || $("another").value);
  $("seek").disabled = term.disabled = !m.names.length;
  const answer = data.answer;
  show("found", !!answer);
  if (answer) {
    const ok = answer.status === "plan",
      p = answer.focus;
    const event = m.events[m.tiles.findIndex((x) => x[0] === p)];
    let note = answer.reason;
    if (ok && event) {
      note =
        position(p) +
        " · 第 " +
        format(event.after) +
        " " +
        m.unit +
        "，前後相隔 " +
        event.duration +
        " " +
        m.unit +
        "。格內走 " +
        answer.steps.length +
        " 步。";
      if (answer.matches.length === 1) note += " 只有一件符合，無法用這題區分大小。";
    } else if (answer.status === "ambiguous")
      note += " 同級候選為 " + answer.choices.map(position).join("、") + "。";
    else if (answer.status === "unknown" && data.scene.learned === 0)
      note += " 請先到「自選示範」學習舊詞。";
    put("found", note);
    proof(answer);
    lookupEvidence($("found"), answer);
    if (answer.status === "ambiguous" && !answer.detail && !answer.unresolved.length)
      offerDetail($("found"), false);
    $("found").classList.toggle("warn", !ok);
  }
}

function vocabulary() {
  const s = data.scene;
  put("dictCount", s.ready + " / " + s.words.length + " 詞");
  const list = $("lexicon");
  list.replaceChildren();
  for (const w of s.words) {
    const row = build("div"),
      label = build("div", "row");
    const term = build("b", "", w.word);
    term.lang = "en";
    label.append(term, build("span", "", w.count + " 例"));
    row.append(
      label,
      build("p", "", w.roles.length ? w.roles.join("、") : w.count ? "尚未找到單獨的規則" : "尚未示範"),
    );
    if (w.ranks.length && w.low + w.high)
      row.append(build("small", "", "同型同色的對照中，較小 " + w.low + " 次，較大 " + w.high + " 次。"));
    list.append(row);
  }
}
function render() {
  reset();
  if (!data) return;
  show("waiting", false);
  for (const x of modes) {
    const id = "mode" + x[0].toUpperCase() + x.slice(1);
    $(id).setAttribute("aria-pressed", String(x === mode));
    show(x + "Panel", x === mode);
  }
  const s = data.scene;
  put("seen", format(s.learned));
  put("vocab", s.ready + " / " + s.words.length);
  put("memorySize", format(s.saved));
  put(
    "privacy",
    "課程內容已存 " +
      format(data.stored_bytes) +
      " 位元組。指物教學另記名字和兩項特徵。還可指認 " +
      data.memory.remaining +
      " 次，撤回會保留修正紀錄。",
  );
  if (mode === "learn") learn();
  if (mode === "try") exercise();
  if (mode === "order") orderDesk();
  if (mode === "find") memory();
  else {
    show("pairAnswer", false);
    show("found", false);
  }
  vocabulary();
  draw();
}
function switchMode(next) {
  if (busy || !data) return;
  if (mode !== next) selected = null;
  mode = next;
  put("status", "");
  render();
}
function feedback(op, prior) {
  const s = data.scene;
  if (op === "study") {
    const n = s.learned - (prior?.scene.learned || 0);
    put(
      "status",
      "已主動選擇 " + n + " 例，從示範動作更新記憶。" + (mode === "try" ? "目前這句沒教過。" : ""),
    );
  } else if (op === "explore") {
    put(
      "status",
      "新增 " +
        (data.rooms.learned - prior.rooms.learned) +
        " 次經驗。已保存先後順序和顏色詞的學習進度。",
    );
  } else if (op === "journey") {
    const n = data.journey.learned - prior.journey.learned;
    const recent = data.journey.past.at(-1);
    put(
      "status",
      "新增 " +
        n +
        " 回合。" +
        (n === data.journey.budget
          ? "本輪額度用完，可繼續探索。"
          : recent?.withheld
            ? "這次有新預測，但依近期經驗暫不用它。"
            : "已保存變動環境的進度。"),
    );
  } else if (op === "point") {
    const h = hints();
    put(
      "status",
      h ? "「" + h.word + "」已收到 " + h.count + " 次指認。" + statusText(h) + "。" : "指認已存。",
    );
  } else if (op === "undo") put("status", "已撤回最近一例，依其餘證據重新判斷。");
  else if (op === "open")
    put("status", s.learned ? "已接續上次的學習進度。" : "可從「自選 32 例」開始。");
  else put("status", "");
}
async function request(op, extra = {}) {
  if (busy) return;
  const prior = data;
  const payload = { action: "scene", op };
  if (op !== "open") {
    if (!data) return;
    Object.assign(
      payload,
      { version: data.version, index: data.scene.practice.index, source: data.memory.source },
      extra,
    );
  }
  reset();
  show("error", false);
  freeze(true);
  let received = null,
    ok = false;
  try {
    const reply = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Lab": token },
      body: JSON.stringify(payload),
    });
    if (!reply.ok) throw Error(String(reply.status));
    received = await reply.json();
    if (
      !received?.scene ||
      !received.rooms ||
      !received.journey ||
      !received.version ||
      !received.memory ||
      received.physical_authority !== false
    )
      throw Error("invalid");
    ok = true;
  } catch (e) {
    const message =
      e.message === "400"
        ? "資料或記憶位置已變動。請重讀，確認操作內容後再試。"
        : e.message === "503"
          ? "暫時無法讀取，請先結束感測接收並檢查本機服務。"
          : "沒有收到可核對的答覆。請重讀記憶，程式不會自動重送。";
    put("issue", message);
    show("error");
  } finally {
    freeze(false);
  }
  if (!ok) {
    if (data) $("source").value = data.memory.source;
    return;
  }
  data = received;
  review = null;
  if (prior?.memory.source !== data.memory.source) {
    $("word").value = "";
    $("term").value = "";
    $("another").value = "";
    selected = null;
  }
  if (op === "point" || op === "undo") $("another").value = "";
  if (op === "study" && extra.count === 32 && mode !== "find") mode = "try";
  if (op !== "point" && op !== "undo" && op !== "find") selected = null;
  if (op === "find" || op === "refine") selected = data.answer.focus;
  if (data.series?.status === "ok") selected = data.series.sequence[0];
  render();
  feedback(op, prior);
  if (
    ["refine", "refine_sequence", "journey_detail", "pursue", "verify_order", "reassess"].includes(op)
  ) {
    const output = $(op === "refine" ? "found" : "pairAnswer");
    output.tabIndex = -1;
    output.focus({ preventScroll: true });
    output.scrollIntoView({ block: "nearest" });
  }
  if (op === "check") startPlay();
  if (op === "inspect" && !reduced.matches) replayOrder();
}
for (const name of modes) buttons("mode" + name[0].toUpperCase() + name.slice(1), () => switchMode(name));
buttons("many", () => request("study", { count: 32 }));
buttons("single", () => request("study", { count: 1 }));
buttons("extra", () => request("study", { count: 8 }));
buttons("prev", () =>
  request("select", {
    index: (data.scene.practice.index + data.scene.practice.count - 1) % data.scene.practice.count,
  }),
);
buttons("next", () =>
  request("select", { index: (data.scene.practice.index + 1) % data.scene.practice.count }),
);
buttons("refresh", () => request("open"));
buttons("run", () => request("check"));
buttons("pause", () => (timer ? pause() : startPlay()));
$("stepper").oninput = (e) => {
  pause();
  playFrame(+e.target.value);
};
$("source").onchange = (e) => request("select", { source: e.target.value });
function clearAnswer() {
  if (data) {
    data.answer = null;
    data.series = null;
    show("pairAnswer", false);
    show("found", false);
    draw();
  }
}
$("word").oninput = () => {
  suggest();
  clearAnswer();
};
$("term").onchange = () => {
  otherTerm($("another").value);
  clearAnswer();
};
$("another").onchange = clearAnswer;
$("order").onchange = clearAnswer;
$("point").onsubmit = (e) => {
  e.preventDefault();
  const word = $("word").value.trim();
  if (!/^[一-鿿a-zA-Z0-9]{1,12}$/.test(word)) {
    put("suggestion", "請用 1 到 12 個中文字、英文字母或數字。");
    return;
  }
  request("point", { cell: selected, word });
};
function searchEvent(exact) {
  request(exact ? "refine" : "find", {
    names: [$("term").value, $("another").value].filter(Boolean),
    big: $("order").value === "big",
  });
}
$("search").onsubmit = (e) => {
  e.preventDefault();
  searchEvent(false);
};
const doorPaint = ["#ff9b92", "#8cc6ff", "#f6d075", "#84dab1", "#d6adff", "#cad2d8"];
const doorLabel = ["紅", "藍", "黃", "綠", "紫", "灰"];
const moves = { [-1]: "察看起點", 0: "左轉", 1: "右轉", 2: "前進", 5: "開門" };
function doorIcon(code, open) {
  const icon = shape("svg", { viewBox: "0 0 56 56", class: "doorIcon", "aria-hidden": "true" });
  const pigment = doorPaint[code];
  icon.append(
    shape("path", {
      d: "M10 48V9H46V48 M6 48H50",
      stroke: pigment,
      "stroke-width": 3,
      fill: "none",
      "stroke-linejoin": "round",
    }),
  );
  icon.append(shape("path", { d: open ? "M15 13L24 18V51L15 45Z" : "M15 13H41V45H15Z", fill: pigment }));
  icon.append(shape("circle", { cx: open ? 21 : 36, cy: 29, r: 2, fill: "#12383a" }));
  const text = shape("text", {
    x: open ? 34 : 26,
    y: 34,
    fill: open ? pigment : "#153737",
    "text-anchor": "middle",
  });
  text.textContent = doorLabel[code];
  icon.append(text);
  return icon;
}
const policy = {
  current: "以目前最有支持的解釋選路",
  latest: "保留最近一次的穩定解釋",
  prediction: "把上次的變化再套用一次",
  whole: "試用曾經學過的整套解釋",
  both: "重組熟悉的顏色和語序",
  row: "先沿用過去的顏色對應",
};
let changing = false,
  review = null;
function orderBook() {
  return changing ? data?.journey : data?.rooms;
}
function reviewed() {
  const past = data?.journey?.past;
  return changing && past?.length ? past.find((v) => v.number === review) || past.at(-1) : null;
}
function boardNow() {
  return reviewed() || orderBook();
}
function setCourse(useChanges) {
  if (busy || !data) return;
  if (changing !== useChanges) data.series = null;
  changing = useChanges;
  review = null;
  $("pairCourse").value = changing ? "changing" : "basic";
}
function openTask() {
  switchMode("find");
  $("pairPanel").open = true;
  $("pairPanel").scrollIntoView({ block: "nearest" });
  $("joint").focus({ preventScroll: true });
}
function scoreLine(r, item) {
  const record = r.totals;
  show("recentSteps", !!item);
  const locked = r.learned >= r.limit;
  for (const key of ["seekChange", "takeOne", "seekPrediction"]) $(key).disabled = locked;
  put(
    "roomOffer",
    locked
      ? "已到達本機保存的回合上限。"
      : item
        ? "下方詞義顯示目前的判斷。回看不會改動記憶。"
        : "顏色詞和先後方向可能改變。先找一個能連續解釋兩次嘗試的規則。",
  );
  if (!item) return;
  const list = $("turns");
  list.replaceChildren();
  for (const turn of [...r.past].reverse()) {
    const tags = [turn.trial.outcome === "hit" ? "成功" : "失敗"];
    if (turn.source === "prediction") tags.push("預測");
    if (turn.withheld) tags.push("暫停");
    if (turn.changed) tags.push("新解釋");
    if (turn.reported !== null && turn.reported !== (turn.trial.outcome === "hit")) tags.push("錯報");
    option(list, turn.number, "第 " + format(turn.number) + " 回 · " + tags.join(" · "));
  }
  list.value = String(item.number);
  const truth = item.trial.outcome === "hit";
  const error = item.reported !== null && truth !== item.reported;
  const result =
    item.reported === null
      ? "沒有收到成敗訊號"
      : error
        ? "錯報了「" + (item.reported ? "成功" : "失敗") + "」"
        : "回報與結果相符";
  const observation =
    item.agrees === null
      ? item.changed
        ? "記住一個新的穩定解釋。"
        : "還沒有記入新的解釋。"
      : item.agrees
        ? "新的解釋與先前預測吻合。"
        : "新的解釋與先前預測不同。";
  put("whyAct", (item.withheld ? "先不採用預測，" : "") + policy[item.source]);
  $("thisFeedback").classList.toggle("fault", error);
  put("thisFeedback", "實際" + (truth ? "成功" : "失敗") + "，" + result + "。" + observation);
  const q = item.choice;
  const ratio = q.pairs
    ? "在 " + format(q.pairs) + " 對解釋中，有 " + format(q.separates) + " 對會預期不同的開門順序。"
    : "只剩一種解釋時，依提出次序試走。";
  put(
    "whyQuestion",
    (q.requested ? "先找含指定連接詞的句子。" : item.focus ? "這批沒有指定連接詞。" : "") +
      ratio +
      " 這是從詞推算的差異，還沒有看房間。",
  );
  const offers = $("offered");
  offers.replaceChildren();
  for (const [n, label] of item.candidates.entries()) {
    const row = build("li", n === q.position ? "chosen" : "");
    const en = build("span", "", label);
    en.lang = "en";
    if (n === q.position) row.append(build("b", "", "選用 · "));
    row.append(en);
    offers.append(row);
  }
  const hit = (ok, all) => (all ? format(ok) + " / " + format(all) : "尚無");
  put("realHits", hit(record.correct, record.used));
  put("selfCheck", hit(record.matches, record.checks));
  put("onHold", format(record.withheld) + " 次");
  const signed = r.score > 0 ? "+" + r.score : r.score;
  put(
    "trustScore",
    "累計收到 " +
      format(record.faults) +
      " 次錯報。依後續解釋調整的分數為 " +
      signed +
      "，" +
      (r.score < 0 ? "暫時不靠預測決定走法。" : "只在仍有多種解釋且符合證據時才可採用預測。") +
      "吻合不保證走對。",
  );
}
function drawOrder() {
  const r = boardNow(),
    t = r.trial;
  const f = t ? t.frames[step] : r.first;
  const opened = f.opened;
  const known = new Set(f.seen);
  const doors = new Map(r.doors);
  const walk = new Set(t ? t.frames.slice(0, step + 1).map((x) => x.at) : [f.at]);
  const frag = document.createDocumentFragment();
  put("sceneTitle", "從局部視野找門");
  put("sourceTag", known.size + " / 36 格已見");
  put("coordinates", position(f.at) + " · " + ["東", "南", "西", "北"][f.face]);
  put("focusLabel", "已開的門");
  for (const letter of ["", "A", "B", "C", "D", "E", "F"]) frag.append(build("span", "axis", letter));
  for (let i = 0; i < 36; i++) {
    if (i % 6 === 0) frag.append(build("span", "axis", String(i / 6 + 1)));
    const dot = build("div", "cell");
    let label = position(i) + " · ";
    if (!known.has(i)) {
      dot.classList.add("unknownCell");
      label += "未見";
    } else if (doors.has(i)) {
      const d = doors.get(i),
        on = opened.includes(d);
      label += doorLabel[d] + "門" + (on ? "已開" : "未開");
      dot.append(doorIcon(d, on));
      if (on) dot.classList.add("target");
    } else if (i < 6 || i >= 30 || i % 6 === 0 || i % 6 === 5) {
      label += "牆";
      dot.classList.add("wallCell");
    } else {
      label += "地板";
      if (walk.has(i)) dot.classList.add("pass");
    }
    if (i === f.at) {
      dot.append(arrow(f.face));
      label += " · 在這裡";
    }
    dot.setAttribute("role", "img");
    dot.setAttribute("aria-label", label);
    dot.title = label;
    frag.append(dot);
  }
  $("diagram").replaceChildren(frag);
  const info = opened.length
    ? "已打開 " + opened.map((v) => doorLabel[v] + "門").join(" → ")
    : "斜線表示還沒有看過。";
  put("objectInfo", moves[f.action] + " · " + info);
  $("roomFrame").value = step;
  if (t) put("roomStep", step + " / " + (t.frames.length - 1) + " 步 · " + moves[f.action]);
}
function replayOrder() {
  const t = boardNow()?.trial;
  if (!t || busy || mode !== "order") return;
  if (timer) {
    pause();
    return;
  }
  if (step >= t.frames.length - 1) step = 0;
  drawOrder();
  put("roomPlay", "暫停");
  timer = setInterval(() => {
    if (busy || mode !== "order" || step >= t.frames.length - 1) {
      pause();
      return;
    }
    ++step;
    drawOrder();
    if (step === t.frames.length - 1) pause();
  }, 425);
}
function orderDesk() {
  const r = orderBook(),
    shown = boardNow(),
    t = shown.trial,
    exercise = !changing && r.practice !== null;
  $("basicPath").setAttribute("aria-pressed", String(!changing));
  $("changePath").setAttribute("aria-pressed", String(changing));
  show("fixedButtons", !changing);
  show("fixedNote", !changing);
  show("changingNote", changing);
  show("changingButtons", changing);
  put(
    "roomHeading",
    changing
      ? r.learned
        ? "第 " + format(shown.number) + " 回 · " + (shown.number === r.learned ? "最新" : "回看")
        : "初次探索"
      : exercise
        ? "凍結題 " + (r.practice + 1) + " / " + r.count
        : r.learned
          ? "剛完成第 " + r.learned + " 次"
          : "第一個房間",
  );
  put("roomWords", shown.words);
  put(
    "roomScore",
    (changing ? "累計成功 " : "訓練成功 ") +
      format(changing ? r.totals.hits : r.hits) +
      " / " +
      format(r.learned),
  );
  let note = "它只看見前方。先讓它試一次，看看轉身能找到哪些門。";
  if (t) {
    const heads = t.selected.map((d) => doorLabel[d] + "門").join(" → ");
    const result = t.outcome === "hit" ? "任務成功" : t.outcome === "miss" ? "這次沒成功" : "沒完成操作";
    note = result + "。" + (heads ? "嘗試 " + heads + "。" : "") + "先轉身 " + t.scans + " 次。";
    if (changing)
      note += "當時最佳解釋 " + format(t.hypotheses) + " → " + format(shown.remaining) + " 種。";
    else if (exercise) note += " 這一題不更新記憶。";
    else if (t.hypotheses !== r.remaining)
      note += "可能解釋從 " + format(t.hypotheses) + " 種變成 " + format(r.remaining) + " 種。";
    else if (r.remaining === 1) note += "這次的結果符合已學到的規則。";
    else if (r.learned === 1) note += "先記下這次嘗試，等另一句來比對。";
    else note += "這次沒能排除更多解釋。";
    step = t.frames.length - 1;
    $("roomFrame").max = step;
    put("roomPlay", "重播");
  }
  put("roomResult", note);
  show("roomTrack", !!t);
  if (changing) scoreLine(r, reviewed());
  else {
    const left = r.limit - r.learned;
    $("roomNext").disabled = $("roomMany").disabled = !left;
    put("roomMany", left ? "試走 " + Math.min(32, left) + " 次" : "完成練習");
    put("roomCheck", exercise ? "下一題" : "凍結測試");
    put(
      "roomOffer",
      left ? "下次訓練 · " + r.available : "已走完 64 個訓練房間。可繼續測試，或去查感測記憶。",
    );
  }
  put("worldTitle", changing ? "目前的解釋" : "還有幾種解釋");
  put(
    "worldCount",
    changing
      ? "最佳 " + format(r.remaining) + " · 相差一分 " + format(r.near)
      : format(r.remaining) + " 種",
  );
  const chart = $("worldCurve");
  chart.replaceChildren();
  for (const [i, v] of r.sizes.entries()) {
    const bar = build("span");
    bar.title = "第 " + (i + r.learned - r.sizes.length + 1) + " 次 · " + format(v) + " 種";
    const svg = shape("svg", { viewBox: "0 0 8 50", preserveAspectRatio: "none", "aria-hidden": "true" });
    const h = 3 + (47 * Math.log2(v)) / Math.log2(2880);
    svg.append(
      shape("rect", {
        x: 0,
        y: 50 - h,
        width: 8,
        height: h,
        rx: 1,
        fill: v === 1 ? "#287a60" : "#358077",
      }),
    );
    bar.append(svg);
    chart.append(bar);
  }
  chart.setAttribute(
    "aria-label",
    "最佳解釋數，對數刻度。從 " + format(r.sizes[0]) + " 種到 " + format(r.remaining) + " 種。",
  );
  const links = $("directionList");
  links.replaceChildren();
  for (const link of r.links) {
    const item = build("div", "row");
    const title = build("b", "", link.text);
    title.lang = "en";
    item.append(
      title,
      build(
        "span",
        "",
        directionText(link.reverse) + ("checked" in link ? " · 複查" + directionText(link.checked) : ""),
      ),
    );
    if (changing ? r.learned && shown.link === r.links.indexOf(link) : link.current)
      item.classList.add("activeLink");
    links.append(item);
  }
  const terms = $("doorColors");
  terms.replaceChildren();
  for (const u of r.colors) {
    const c = build(
      "span",
      "",
      u.name +
        " · " +
        (u.options.length === 1 ? doorLabel[u.options[0]] + "門" : u.options.length + " 種可能"),
    );
    terms.append(c);
  }
  put("orderSize", "順序記憶 " + format(r.saved) + " 位元組");
}
function pairSettings() {
  const m = data.memory,
    sample = m.source === "sample",
    preset = $("pairPreset");
  preset.options[0].disabled = !sample;
  if (!sample) preset.value = "personal";
  const demo = preset.value === "demo";
  const names = m.names.map((x) => x.word);
  for (const side of ["A", "B"]) {
    const name = $("name" + side),
      rank = $("rank" + side),
      old = name.value;
    name.replaceChildren();
    if (demo) {
      option(name, "", side === "A" ? "晨星" : "晚風");
    } else {
      for (const x of names) option(name, x, x);
      if (!names.length) option(name, "", "先指認名字");
      else name.value = names.includes(old) ? old : side === "A" ? names[0] : names.at(-1);
    }
    name.disabled = demo || !names.length;
    rank.disabled = !demo && !names.length;
  }
  $("orderSeek").disabled = !demo && !names.length;
  $("pursue").disabled = $("orderSeek").disabled;
  $("verifyOrder").disabled = $("orderSeek").disabled || data.journey.learned >= data.journey.limit;
  $("deepOrder").disabled = $("verifyOrder").disabled;
  $("pairCourse").value = changing ? "changing" : "basic";
  show("pursueBox", changing);
  put(
    "pairHint",
    demo
      ? "可以更換間隔與連接詞。試把「晚風」設為較長，觀察同級時如何補查。"
      : "請挑選上下兩個名稱與間隔，再用中間的連接詞查找。",
  );
  put(
    "pairInfo",
    demo
      ? "「晨星」由 B1、B4 示範，「晚風」由 E1、E4 示範。臨時指認只用在本次查詢。"
      : names.length
        ? "每個描述都要指向唯一一筆。同級可補查，仍並列或指向同一筆就不排序。"
        : "可以在下方指認名字，或先選「內建穿戴範例」試試看。",
  );
  const demand = orderBook().links[+$("joint").value];
  const checked = "checked" in demand;
  const need = (checked ? demand.checked : demand.reverse) === null;
  put(
    "freshHint",
    checked
      ? "已複查 " + demand.text + "，再次查詢會沿用，到下一次環境試走為止。"
      : "舊語序可能已過期。若環境有變，可先複查。",
  );
  show("verifyOrder", !demand.extended);
  put("verifyOrder", checked ? "用複查結果查找" : "用新房間複查");
  put("deepOrder", demand.extended ? "用進階結果查找" : "進階複查");
  show("needDoor", need);
  show("needScene", !changing && data.scene.learned < 32);
  show("pairGo", need || (!changing && data.scene.learned < 32));
}
function directionText(flag) {
  return flag === null ? "方向未定" : flag ? "先右句，再左句" : "先左句，再右句";
}
function showBalance(host, check) {
  const n = check.steps.length;
  const pane = build("section", "evidenceScan");
  pane.setAttribute("aria-label", "逐回查看相容的方向");
  const title = build("b");
  const labels = build("div", "directions");
  const before = build("span", "forwardCount"),
    after = build("span", "backwardCount");
  labels.append(before, after);
  const bars = shape("svg", {
    viewBox: "0 0 " + n * 16 + " 38",
    preserveAspectRatio: "none",
    "aria-hidden": "true",
  });
  const rail = build("input");
  rail.type = "range";
  rail.min = 1;
  rail.max = n;
  rail.value = n;
  rail.setAttribute("aria-label", "選擇要回看的複查回合");
  const effect = build("div", "outcome");
  const fixed = build("div", "alternative");
  const smooth =
    check.dwell === null
      ? "在允許的變化下還沒有唯一方向。"
      : check.dwell === 0
        ? "若方向最多變一次，這些紀錄顯示它已經變過，因此能確認最後的順序。"
        : "若最多變一次，至少還要假設最後 " + check.dwell + " 回都維持同一方向。";
  const note = build("p", "note", smooth + "若答覆前可任意再變，兩個方向都可能。");
  for (const [i, part] of check.history.entries()) {
    const x = i * 16 + 1,
      height = part.forward + part.backward;
    if (!height) {
      bars.append(shape("rect", { x, y: 1, width: 14, height: 32, fill: "#9ca9a4" }));
      continue;
    }
    const v = (32 * part.forward) / height;
    bars.append(
      shape("rect", { x, y: 1, width: 14, height: v, fill: "#086a55" }),
      shape("rect", { x, y: 1 + v, width: 14, height: 32 - v, fill: "#76529c" }),
    );
  }
  const mark = shape("rect", { y: 35, width: 14, height: 3, fill: "#182f29" });
  bars.append(mark);
  const paint = () => {
    const t = +rail.value,
      b = check.history[t - 1],
      a = check.steps[t - 1];
    const state =
      t <= check.horizon
        ? "前 8 回先收集證據"
        : b.forward && b.backward
          ? "兩者都可能"
          : b.forward
            ? "只能先左句"
            : b.backward
              ? "只能先右句"
              : "已無相容解釋";
    title.textContent = "第 " + t + "／" + n + " 回 · " + state;
    mark.setAttribute("x", (t - 1) * 16 + 1);
    before.textContent = "先左句 " + format(b.forward);
    after.textContent = "先右句 " + format(b.backward);
    rail.setAttribute(
      "aria-valuetext",
      title.textContent + "，" + before.textContent + "，" + after.textContent,
    );
    const bad = a.reported !== null && a.reported !== a.actual;
    effect.textContent =
      "選第 " +
      a.choice +
      " 句，走了 " +
      a.actions +
      " 步。" +
      (a.reported === null
        ? "沒有回報。"
        : (a.reported ? "收到成功回報。" : "收到失敗回報。") +
          (bad ? "實際結果相反。" : "實際結果相符。"));
    effect.classList.toggle("reversal", bad);
    fixed.textContent =
      "同一批證據若只容許固定方向，" +
      (b.fixed
        ? "剩 " + format(b.fixed) + " 種解釋，" + directionText(b.guess) + "。"
        : "已無相容解釋。");
  };
  rail.oninput = paint;
  paint();
  pane.append(
    title,
    labels,
    bars,
    rail,
    build("span", "scanCaption", "拖動滑桿回看。每欄顯示當時支持兩個方向的解釋各占多少，不能當成機率。"),
    effect,
    fixed,
    note,
  );
  host.append(pane);
}
function showInspection(host, check) {
  const value = check.steps.at(-1).remaining;
  const changed = check.direction !== null && check.prior !== null && check.direction !== check.prior;
  host.append(
    build(
      "div",
      changed ? "reversal" : "",
      "原經驗「" + directionText(check.prior) + "」→ 複查「" + directionText(check.direction) + "」。",
    ),
    build(
      "div",
      "",
      changed
        ? "兩者不符。這次按新證據回看。"
        : check.direction === null
          ? "新證據不足，先不套用舊方向。"
          : "這次依複查的方向回看。",
    ),
  );
  const list = build("ol");
  if (check.history) showBalance(host, check);
  const details = build("details", "inspection");
  const wrong = check.steps.filter((s) => s.reported !== null && s.reported !== s.actual).length;
  details.append(
    build(
      "summary",
      "",
      "複查 " + check.steps.length + " 回，誤報 " + wrong + " 回，剩 " + format(value) + " 種解釋",
    ),
  );
  details.append(
    build(
      "p",
      "note",
      check.history
        ? "前 8 回的任一回結束時，順序最多可變一次。誤報可分兩段，每段最多 3 回。" +
            (check.changed_at
              ? "模擬器在第 " + check.changed_at + " 回結束後反轉順序。"
              : "模擬器沒有反轉順序。") +
            "學習者看不到變動時間和實際結果。"
        : "每次先看四句，選一句進房間。這組固定規則，容許一段最多三次連續誤報。實際結果只供你核對。",
    ),
  );
  for (const row of check.steps) {
    const item = build("li");
    const words = build("div", "", row.words);
    words.lang = "en";
    const report = row.reported === null ? "無回報" : row.reported ? "報成功" : "報失敗";
    const fault = row.reported !== null && row.reported !== row.actual;
    item.append(
      words,
      build(
        "div",
        fault ? "reversal" : "",
        "選第 " +
          row.choice +
          " 句 · " +
          row.actions +
          " 步 · " +
          (row.actual ? "成功" : "未成功") +
          " · " +
          report +
          " · 剩 " +
          format(row.remaining) +
          " 種",
      ),
    );
    list.append(item);
  }
  details.append(list);
  host.append(details);
}
function pairResult() {
  const a = data.series,
    host = $("pairAnswer");
  show("pairAnswer", !!a);
  if (!a) return;
  $("pairPanel").open = true;
  host.replaceChildren();
  const ok = a.status === "ok";
  host.classList.toggle("warn", !ok);
  if (a.changing) {
    const story = a.checking
      ? "新增示範 " + a.added + " 例，新增複查 " + a.extra + " 回。"
      : a.pursued
        ? a.added || a.tried
          ? "請教 " + a.added + " 例，試走 " + a.tried + " 回。"
          : "未新增練習。"
        : "只查現有記憶。";
    host.append(build("div", "originNote", "環境變動 · " + story));
    if (a.inspection) showInspection(host, a.inspection);
    else if (!a.checking && ok)
      host.append(build("div", "originNote", "沿用試走經驗。尚未複查目前的語序。"));
  }
  if (!ok) {
    const why = {
      unknown: a.inspection
        ? "目前無法確認語序。"
        : a.checking
          ? "這次沒有進入複查。先確認兩段描述和指認。"
          : "還不知道這個連接詞的方向。先讓它試走幾次。",
      unresolved: "有一段無法唯一確認，先不排序。",
      same: "兩個描述都指到同一件事，無法分出先後。",
      overlap: "兩段時間重疊，無法分出先後。",
    };
    host.append(build("b", "", why[a.status]));
    for (const p of a.parts) {
      if (p.status !== "plan")
        host.append(
          build(
            "div",
            "",
            p.names.join("、") +
              " · " +
              p.reason +
              (p.status === "ambiguous" && !p.detail
                ? " 同級有 " + p.choices.map(position).join("、") + "。"
                : ""),
          ),
        );
      lookupEvidence(host, p);
    }
    if (
      a.status === "unresolved" &&
      a.parts.some((p) => p.status === "ambiguous") &&
      a.parts.every((p) => !p.detail && !p.unresolved.length && ["ambiguous", "plan"].includes(p.status))
    )
      offerDetail(host, true);
    return;
  }
  const seq = a.sequence.map((at, i) => {
    const p = a.parts.find((q) => q.focus === at);
    return (
      p.names.join("、") +
      " " +
      position(at) +
      "（第 " +
      format(a.times[i]) +
      " " +
      data.memory.unit +
      "）"
    );
  });
  host.append(build("b", "", "依句意，先回看 " + seq[0] + "，再回看 " + seq[1] + "。"));
  host.append(
    build(
      "div",
      "",
      a.chronological ? "這也符合紀錄發生的先後。" : "這是倒著回看。紀錄中較早發生的是 " + seq[1] + "。",
    ),
  );
  for (const p of a.parts) lookupEvidence(host, p);
}
function dropSeries() {
  if (!data || busy) return;
  data.series = null;
  show("pairAnswer", false);
  pairSettings();
  draw();
}
buttons("roomMany", () => request("explore", { count: 32 }));
buttons("roomNext", () => request("explore", { count: 1 }));
buttons("roomCheck", () =>
  request("inspect", { exercise: ((data.rooms.practice ?? -1) + 1) % data.rooms.count }),
);
buttons("roomPlay", replayOrder);
$("roomFrame").oninput = (e) => {
  pause();
  step = +e.target.value;
  drawOrder();
};
buttons("roomRecall", openTask);
buttons("bringGoal", () => {
  setCourse(true);
  openTask();
});
for (const id of ["basicPath", "changePath"])
  buttons(id, () => {
    setCourse(id === "changePath");
    put("status", "");
    render();
  });
$("pairCourse").onchange = () => {
  setCourse($("pairCourse").value === "changing");
  dropSeries();
};
buttons("seekChange", () => request("journey", { goal: "learn" }));
buttons("seekPrediction", () => request("journey", { goal: "forecast" }));
buttons("takeOne", () => request("journey", { goal: "one" }));
$("turns").onchange = () => {
  review = +$("turns").value;
  put("status", "");
  render();
};
buttons("pursue", () => askSeries(false, true));
buttons("verifyOrder", () => askSeries(true, false, "verify_order"));
buttons("deepOrder", () => askSeries(true, false, "reassess"));
buttons("needDoor", () => switchMode("order"));
buttons("needScene", () => request("study", { count: 32 }));
for (const id of ["nameA", "nameB", "rankA", "rankB", "joint"]) $(id).onchange = dropSeries;
$("pairPreset").onchange = () => {
  if ($("pairPreset").value === "demo") {
    $("rankA").value = "big";
    $("rankB").value = "small";
  }
  dropSeries();
};
function askSeries(exact, study = false, check = "") {
  const example = $("pairPreset").value === "demo";
  const queries = example
    ? ["A", "B"].map((x) => $("rank" + x).value === "big")
    : ["A", "B"].map((x) => ({ names: [$("name" + x).value], big: $("rank" + x).value === "big" }));
  const action = check
    ? check
    : study
      ? "pursue"
      : changing
        ? exact
          ? "journey_detail"
          : "journey_sequence"
        : exact
          ? "refine_sequence"
          : "sequence";
  request(action, { example, link: +$("joint").value, queries });
}
$("pairForm").onsubmit = (e) => {
  e.preventDefault();
  askSeries(false);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
request("open");
