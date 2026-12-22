"use strict";
const $ = (id) => document.getElementById(id),
  all = (selector) => Array.from(document.querySelectorAll(selector));
const nonce = document.querySelector("meta[name=token]").content;
const n = (tag, value, style) => {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (style) node.className = style;
  return node;
};
const put = (id, value) => {
  $(id).textContent = value;
};
const control = (name, fn, style) => {
  const b = n("button", name, style);
  b.type = "button";
  b.addEventListener("click", fn);
  return b;
};
const labels = {
  unknown: "等待示範",
  derived: "推導出句意",
  seen: "看過這句",
  ambiguous: "需要分辨",
  overlap: "詞形重疊",
  conflict: "示範衝突",
  limit: "超出範圍",
};
const sources = {
  personal: "自行示範",
  tutor: "內建教師",
  memory: "已有路徑",
  trial: "試走",
  miss: "偏差停步",
};
const arrows = { 右: "→", 左: "←", 上: "↑", 下: "↓", "·": "·" };
const arrowText = (s) => Array.from(s, (x) => arrows[x]).join(" ");
function pathcode(s) {
  const p = n("div", undefined, "pathcode");
  p.setAttribute("role", "img");
  p.setAttribute("aria-label", s);
  for (const c of s) p.append(n("span", arrows[c]));
  return p;
}

let book,
  meaning,
  sha,
  preview,
  record,
  script = "",
  running = false,
  busy = false,
  error = false,
  minus = false;
let current = 0;
const world = () => $("room").value;
const active = () => book && world() === book.active && book.ready;
const written = () => $("phrase").value.toLowerCase().replace(/\s/g, "");
const valid = (s) => /^[一-鿿a-zA-Z0-9]{1,32}$/u.test(s);
const match = () => meaning && meaning.sentence === written() && !minus;
const available = (goal) => active() && goal && book.budget >= goal.length;
function update() {
  const waiting = busy || running || error || !book;
  for (const b of all("button,input,select")) b.disabled = waiting;
  $("reload").disabled = busy || running || error;
  $("start").disabled = running ? false : waiting || !book.next || !valid(written());
  $("start").textContent = running
    ? "暫停學習"
    : book?.next
      ? match() && meaning.can_plan
        ? "繼續自選教學"
        : "開始學習"
      : "教學已暫停";
  $("step").disabled = waiting || !book.next;
  $("ask").disabled = waiting || !valid(written());
  $("go").disabled = waiting || !preview;
  $("approval").hidden = !preview;
  $("plan").disabled = waiting || !match() || !meaning.can_plan || !available(meaning.moves);
  $("show").disabled =
    waiting ||
    !valid($("utter").value.replace(/\s/g, "")) ||
    !available(script) ||
    book.lessons.length >= book.limit;
  $("erase").disabled = waiting || !script;
  $("attach").disabled =
    waiting ||
    !valid($("utter").value.replace(/\s/g, "")) ||
    !book.borrowed.length ||
    book.lessons.length >= book.limit;
  for (const a of all("[data-dir]")) a.disabled = waiting || script.length >= 16;
  if (!book) return;
  put("readiness", active() ? book.worlds[book.active] + " · 還能試 " + book.budget + " 步" : "需要探索");
  const target = book.worlds[world()];
  let help = "先查句意，再核對這次會用到的按鍵。";
  if (!active()) help = "先在「" + target + "」重新探索。系統會依觀察結果學習按鍵，位置也會改變。";
  else if (!book.budget || (match() && meaning.can_plan && !available(meaning.moves)))
    help = "剩餘步數不夠。請重新探索「" + target + "」。";
  else if (minus) help = "目前是假設結果。請重新查句意，再決定是否試走。";
  else if (match() && !meaning.can_plan) help = "還無法根據這句安排動作。可以繼續教，或換一句話。";
  else if (match()) help = "按「只做推演」預覽按鍵和路徑。確認後才會在模擬器試走。";
  put("recommend", help);
}
function failure(message) {
  $("notice").hidden = false;
  put("notice", message);
  $("notice").scrollIntoView({ block: "nearest" });
}
function pause() {
  running = false;
  current++;
  update();
}
async function request(op, args = {}) {
  const body = { action: "utter", op, ...args };
  if (!["open", "read", "minus"].includes(op)) body.sha256 = sha;
  const r = await fetch("/api", {
    method: "POST",
    headers: { "X-Lab": nonce, "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
  });
  if (r.status === 503) {
    error = true;
    throw new Error("寫入狀態不確定。請關閉研究室後重開，再核對紀錄。");
  }
  if (!r.ok) {
    if (["plan", "show"].includes(op))
      throw new Error("沒有可用的路徑。請確認示範是否重複、步數夠不夠，或換到環形軌道重新探索。");
    throw new Error("未完成操作。請重新讀取，核對版本及短句內容再試。");
  }
  const out = await r.json();
  if (out.physical_authority !== false || !out.book) {
    error = true;
    throw new Error("未確認模擬環境，已停下。");
  }
  if (sha !== out.sha256) {
    meaning = null;
    preview = null;
    record = null;
    minus = false;
  }
  book = out.book;
  sha = out.sha256;
  if (out.record) record = out.record;
  if (out.preview) preview = out.preview;
  if (out.meaning) {
    meaning = out.meaning;
    minus = op === "minus";
  }
  return out;
}
async function query() {
  if (valid(written())) await request("read", { text: written() });
  else {
    meaning = null;
    minus = false;
  }
}
async function perform(task) {
  if (busy || error) return;
  busy = true;
  update();
  $("notice").hidden = true;
  try {
    await task();
  } catch (e) {
    preview = null;
    running = false;
    current++;
    failure(e.message);
  } finally {
    busy = false;
    draw();
    update();
  }
}
function displayTree(node, container, notes) {
  const branch = n("div", undefined, "branch");
  const cell = n("div", node.text, "node" + (node.parts.length ? "" : " leaf"));
  cell.append(n("strong", arrowText(node.moves)));
  branch.append(cell);
  if (node.parts.length) {
    const words = n("div", undefined, "tokens");
    const rule = node.rule;
    notes.append(
      n(
        "p",
        rule.name +
          "　→　" +
          rule.orders.join(" 或 ") +
          "，來自 " +
          rule.support +
          " 組動作。例句有「" +
          rule.witness.slice(0, 2).join("」、「") +
          "」。",
      ),
    );
    for (const part of node.parts) displayTree(part, words, notes);
    branch.append(words);
  }
  container.append(branch);
}
function drawMeaning() {
  const area = $("diagram"),
    notes = $("proofList");
  area.replaceChildren();
  notes.replaceChildren();
  $("proof").hidden = true;
  const m = meaning && meaning.sentence === written() ? meaning : null;
  $("state").classList.toggle("maybe", !!m && !m.moves);
  put("state", m ? (minus ? "暫時拿掉後 · " : "") + labels[m.status] : "等待查詢");
  if (!m) {
    put("explanation", "輸入最多 32 個中文字、英文字母或數字。空白會略過。");
    return;
  }
  put("explanation", m.text + (minus ? " 這是假設結果，已存的示範不變。" : ""));
  if (m.tree) {
    displayTree(m.tree, area, notes);
    $("proof").hidden = !notes.childElementCount;
  } else if (m.moves) {
    area.append(pathcode(m.moves), n("div", "直接回想已走過的路徑", "mark"));
  } else if (m.alternatives.length) {
    m.alternatives.forEach((v, i) => {
      const r = n("div", undefined, "route");
      r.append(n("span", "讀法 " + (i + 1)), pathcode(v));
      area.append(r);
    });
    if (m.total > m.alternatives.length) area.append(n("div", "共有 " + m.total + " 種可能", "mark"));
  } else {
    const letters = n("div", undefined, "glyphs");
    const marks = Array(m.sentence.length).fill(false);
    for (const { word } of book.atoms) {
      for (let j = m.sentence.indexOf(word); j >= 0; j = m.sentence.indexOf(word, j + 1))
        marks.fill(true, j, j + word.length);
    }
    Array.from(m.sentence).forEach((s, i) => letters.append(n("span", s, marks[i] ? "known" : "")));
    area.append(
      letters,
      n("p", marks.some(Boolean) ? "亮色字有對應示範，整句仍需確認" : "尚無足夠證據", "mark"),
    );
  }
}
function plot(path, planned) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 160 160");
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    path?.length
      ? (planned ? "預計" : "已觀察") + "位置 " + path.map((q) => q.join(",")).join(" 往 ")
      : "環境尚未探索",
  );
  function add(tag, props) {
    const s = document.createElementNS(svg.namespaceURI, tag);
    for (const [k, v] of Object.entries(props)) s.setAttribute(k, v);
    svg.append(s);
    return s;
  }
  const point = ([x, y]) => [16 + x * 32, 144 - y * 32];
  for (let i = 0; i < 5; i++) {
    const xy = 16 + 32 * i;
    add("path", { d: "M16 " + xy + "H144 M" + xy + " 16V144", stroke: "#c9d9cd", fill: "none" });
    for (let j = 0; j < 5; j++) add("circle", { cx: xy, cy: 16 + j * 32, r: 2.8, fill: "#8ea99b" });
  }
  if (path?.length) {
    const [x, y] = point(path[0]);
    add("circle", { cx: x, cy: y, r: 8, stroke: "#11664e", "stroke-width": 2, fill: "white" });
    const paint = planned ? "#a35413" : "#11664e";
    const stroke = {
      stroke: paint,
      "stroke-width": 3.5,
      "stroke-linecap": "round",
      "stroke-dasharray": planned ? "4 5" : "none",
    };
    for (let i = 1; i < path.length; i++) {
      const [a, b] = point(path[i - 1]),
        [c, d] = point(path[i]);
      if (Math.abs(c - a) > 32 || Math.abs(d - b) > 32) {
        const u = Math.sign(a - c) * 12,
          v = Math.sign(b - d) * 12;
        add("path", {
          d: "M" + a + " " + b + "l" + u + " " + v + " M" + c + " " + d + "l" + -u + " " + -v,
          ...stroke,
        });
      } else add("line", { x1: a, y1: b, x2: c, y2: d, ...stroke });
    }
    const [u, v] = point(path.at(-1));
    add("circle", { cx: u, cy: v, r: 8.5, fill: paint, stroke: "#fff", "stroke-width": 2 });
  }
  $("map").replaceChildren(svg);
}

function showScene() {
  const here = book.active === world(),
    p = preview || record;
  const scene = $("scene");
  scene.replaceChildren();
  if (!p || p.world !== world()) {
    plot(here && book.position ? [book.position] : null, false);
    if (here && book.position) scene.append(n("b", "目前位置　(" + book.position.join(", ") + ")"));
    else scene.append(n("span", "還沒有這次探索的位置紀錄。", "muted"));
    return;
  }
  plot(p.path, !!preview);
  const caption = preview
    ? "預計"
    : p.source === "miss"
      ? "觀察到偏差，已停下"
      : sources[p.source] + " · 已完成";
  scene.append(n("b", caption + "　「" + p.sentence + "」"));
  scene.append(pathcode(p.moves || p.observed));
  if (p.keys.length) scene.append(n("div", "按鍵　" + p.keys.join("、")));
  scene.append(n("div", "位置　" + p.path.map((t) => "(" + t.join(", ") + ")").join(" → "), "muted"));
  if (p.source === "miss")
    scene.append(n("p", "預期 " + p.goal + "，已走出 " + p.observed + "。這一筆沒有教給語言模型。"));
  if (preview) put("go", p.role === "trial" ? "確認試走" : "走完並記住示範");
}
function openWord(text) {
  $("phrase").value = text;
  preview = null;
  perform(async () => {
    await query();
    $("title").scrollIntoView({ block: "center" });
  });
}
function drawStudy() {
  const last = book.lessons[0];
  const current = book.next || last?.sentence || "—";
  put("topic", current);
  put("stage", book.next ? "我想請教" : "最近一次示範");
  const a = $("movement");
  a.replaceChildren();
  if (last)
    a.append(
      n(
        "span",
        (book.next ? "剛學了「" + last.sentence + "」" : "看到的位移") + " " + arrowText(last.observed),
      ),
    );
  else a.append(n("span", "尚未留下示範"));
  let p = "它自己選題，再向模擬教師學。讀懂目標句或問完題庫就停。";
  if (book.conflicts.length)
    p = "這些句子有矛盾示範，請先核對「" + book.conflicts.join("」、「") + "」。";
  else if (book.personal) p = "已有個人示範。教師暫停，你可以繼續教自己的句子。";
  else if (!book.next) p = "題庫中的短句都有解讀了。可以換環境試走，或親自教它新詞。";
  else if (running) p = "正在觀察環形軌道，切到其他頁會暫停。已送出的這一步會先完成。";
  else if (match() && meaning.can_plan) p = "目前已有解讀。可以到下方換環境試走，或讓它繼續學其他句型。";
  else if (meaning?.status === "ambiguous") p = "還有多種讀法。再看幾個用法不同的例子，可能有助於分辨。";
  put("studyInfo", p);
}
function drawArchive() {
  const atoms = $("atoms");
  atoms.replaceChildren();
  for (const item of book.atoms)
    atoms.append(control(item.word + "　" + arrowText(item.moves), () => openWord(item.word)));
  if (book.conflicts.length) atoms.append(n("p", "已暫停套用有矛盾的練習簿。請核對下方示範。"));
  else if (!book.atoms.length) atoms.append(n("p", "等它走出第一段路，這裡會留下詞和位移。"));
  const list = $("rules");
  list.replaceChildren();
  for (const f of book.frames) {
    const row = n("div", undefined, "item"),
      a = n("div", undefined, "detail");
    a.append(
      n("strong", f.name + "　→　" + f.orders.join(" 或 ")),
      n("small", f.support + " 組不同動作　·　例句「" + f.witness[0] + "」"),
    );
    row.append(
      a,
      control("看例句", () => openWord(f.witness[0]), "text"),
    );
    list.append(row);
  }
  const hint = book.scope.map(([x, y]) => "「" + x + "」包住「" + y + "」").join("、");
  put(
    "ties",
    hint
      ? "已觀察到的組合順序　" + hint + "。"
      : book.waiting.length
        ? "還需要不同的示範來確認 " + book.waiting.map((v) => v.name).join("、") + "。"
        : "甲、乙代表不同位置上的片段。輸出寫作「乙甲」時，先做後段。",
  );
  const narrate = (p, print) => {
    const row = n("div", undefined, "item");
    const txt = n("div", undefined, "detail");
    txt.append(
      n("strong", p.sentence + "　" + arrowText(p.observed)),
      n(
        "small",
        p.world_name +
          " · " +
          sources[p.source] +
          (p.label ? "「" + p.label + "」" : "") +
          " · 第 " +
          p.tick +
          " 步",
      ),
    );
    row.append(txt);
    const controls = n("div", undefined, "inline");
    controls.append(control("查句意", () => openWord(p.sentence)));
    if (print) {
      controls.append(
        control("暫時拿掉", () =>
          perform(async () => {
            if (!valid(written())) throw new Error("請先輸入要重新解讀的句子。");
            preview = null;
            await request("minus", { text: written(), tick: p.tick });
            $("title").scrollIntoView({ block: "center" });
          }),
        ),
      );
      controls.append(
        control(
          "移除",
          () => {
            if (confirm("移除第 " + p.tick + " 步「" + p.sentence + "」的示範？已走過的步數不變。"))
              perform(async () => {
                await request("remove", { tick: p.tick });
                await query();
              });
          },
          "danger",
        ),
      );
    } else
      controls.append(
        control("看路徑", () => {
          record = p;
          preview = null;
          $("room").value = p.world;
          showScene();
          update();
          $("practice").scrollIntoView({ block: "center" });
        }),
      );
    row.append(controls);
    return row;
  };
  put("stored", book.lessons.length + " / " + book.limit + " 筆");
  $("lessons").replaceChildren(...book.lessons.map((p) => narrate(p, true)));
  $("trials").replaceChildren(...book.log.map((p) => narrate(p, false)));
  if (!book.log.length) $("trials").append(n("p", "目前沒有試走紀錄。"));
  $("borrow").hidden = !book.borrowed.length;
  const value = $("old").value;
  $("old").replaceChildren(...book.borrowed.map((v) => new Option(v.name + " · " + v.world, v.name)));
  if (book.borrowed.some((q) => q.name === value)) $("old").value = value;
}
function draw() {
  if (!book) return;
  put("nStudy", book.lessons.length);
  put("nUnits", book.conflicts.length ? "—" : book.atoms.length);
  put("nRules", book.conflicts.length ? "—" : book.frames.length);
  put("revision", "記憶版本 " + sha.slice(0, 12) + " · 僅在本機保存");
  drawMeaning();
  drawStudy();
  showScene();
  drawArchive();
  $("directions").replaceChildren(script ? pathcode(script) : n("span", "最多 16 步"));
}
function reload() {
  perform(async () => {
    preview = null;
    record = null;
    await request("open");
    $("room").value = book.active;
    await query();
  });
}
$("reload").onclick = reload;
$("question").onsubmit = (e) => {
  e.preventDefault();
  preview = null;
  perform(query);
};
for (const b of all("#chips button")) b.onclick = () => openWord(b.textContent);
$("phrase").oninput = () => {
  preview = null;
  meaning = null;
  minus = false;
  if (book) {
    drawMeaning();
    showScene();
    drawStudy();
  }
  update();
};
async function learnStep() {
  preview = null;
  const info = await request("study");
  $("room").value = book.active;
  await query();
  if (
    info.status === "miss" ||
    info.status === "complete" ||
    (info.status === "calibrated" && !book.ready)
  )
    running = false;
}
$("step").onclick = () => perform(learnStep);
$("start").onclick = async () => {
  if (running) {
    pause();
    drawStudy();
    return;
  }
  if (busy || document.hidden || error || !book.next) return;
  const id = ++current;
  const full = match() && meaning.can_plan;
  running = true;
  update();
  for (let k = 0; k < 72 && running && id === current && !document.hidden; k++) {
    await perform(learnStep);
    if (!book.next || (!full && match() && meaning.can_plan)) break;
    if (running) await new Promise((done) => setTimeout(done, 420));
  }
  if (id === current) {
    pause();
    drawStudy();
  }
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    pause();
    if (book) drawStudy();
  }
});
window.addEventListener("pagehide", pause);
$("room").onchange = () => {
  preview = null;
  record = null;
  showScene();
  update();
};
$("explore").onclick = () =>
  perform(async () => {
    await request("explore", { world: world() });
    await query();
  });
$("plan").onclick = () => perform(() => request("plan", { text: written() }));
$("cancel").onclick = () => {
  preview = null;
  showScene();
  update();
};
$("go").onclick = () =>
  perform(async () => {
    if (!preview) return;
    const p = preview;
    const final = await request("accept", { token: p.token });
    if (p.role === "personal" && final.status !== "miss") {
      script = "";
      $("utter").value = "";
      $("phrase").value = p.sentence;
    }
    await query();
  });
function edit(s) {
  script = s;
  preview = null;
  if (book) {
    $("directions").replaceChildren(s ? pathcode(s) : n("span", "最多 16 步"));
    showScene();
  }
  update();
}
for (const b of all("[data-dir]")) b.onclick = () => edit((script + b.dataset.dir).slice(0, 16));
$("erase").onclick = () => edit(script.slice(0, -1));
$("utter").oninput = () => edit(script);
$("show").onclick = () =>
  perform(async () => {
    await request("show", { text: $("utter").value, goals: script });
    $("practice").scrollIntoView({ block: "center" });
  });
$("attach").onclick = () =>
  perform(async () => {
    const text = $("utter").value;
    await request("reuse", { text, label: $("old").value });
    $("phrase").value = text;
    $("utter").value = "";
    script = "";
    await query();
    $("title").scrollIntoView({ block: "center" });
  });
$("clear").onclick = () => {
  if (confirm("清除句子示範及本頁試走紀錄？其他實驗保留。"))
    perform(async () => {
      await request("clear", { confirm: "清除句子示範" });
      await query();
    });
};
reload();
