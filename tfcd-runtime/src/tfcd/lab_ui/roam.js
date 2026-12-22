"use strict";
const $ = (id) => document.getElementById(id),
  text = (id, value) => {
    $(id).textContent = value;
  };
const token = document.querySelector("meta[name=token]").content;
const make = (tag, label, cls = "") => {
  const el = document.createElement(tag);
  el.textContent = label;
  el.className = cls;
  return el;
};
const bool = (id, on) => $(id).setAttribute("aria-pressed", String(on));
const little = window.matchMedia("(max-width:540px)");
let generation = 0,
  data = null,
  busy = false,
  automatic = false,
  limit = 0,
  turns = 0,
  lost = false,
  mode = "card",
  preview = null,
  edit = null,
  selected = null;
const current = () => data.focus.word;
const chosen = () => data.recent.find((row) => row.tick === selected) || data.recent[0];
function note(message) {
  text("alert", message);
  $("alert").hidden = !message;
}
function create(tag, attrs, parent, label = null) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (label !== null) e.textContent = label;
  parent.append(e);
  return e;
}
function graphic(w, h, alt) {
  const mount = $("illustration");
  mount.replaceChildren();
  return create("svg", { viewBox: "0 0 " + w + " " + h, role: "img", "aria-label": alt }, mount);
}
function label(parent, x, y, value, size = 14, cls = "", align = "middle") {
  return create("text", { x, y, class: cls, "text-anchor": align, "font-size": size }, parent, value);
}
function line(parent, x1, y1, x2, y2, cls) {
  create("line", { x1, x2, y1, y2, class: cls }, parent);
}
function marker(parent, c, x, y, r) {
  const group = create("g", { class: "s" + c }, parent);
  create("circle", { cx: x, cy: y, r, class: "node" }, group);
  label(group, x, y + r * 0.37, c, r * 1.15, "letter");
}
function critter(parent, x, y) {
  const g = create("g", { transform: "translate(" + x + " " + y + ")" }, parent);
  create(
    "path",
    { d: "M-18 13Q-26-8-10-15L-14-23 0-17 14-23 11-14Q26-5 18 13L10 18H-10Z", class: "bot" },
    g,
  );
  create("path", { d: "M-12 15v6M12 15v6M-21 2l-5-4M21 2l5-4M-3 7q3 4 6 0", class: "bot" }, g);
  for (const a of [-8, 8]) create("circle", { cx: a, cy: 0, r: 3, class: "eye" }, g);
}
function plot(q) {
  const chars = Array.from(q.key),
    count = chars.length;
  const w = little.matches ? 310 : 560,
    h = little.matches ? 145 : 160,
    y = h * 0.57;
  const r = Math.min(little.matches ? 22 : 26, w / (2.94 * count));
  const step = Math.min(w / count, little.matches ? 99 : 145),
    origin = (w - step * (count - 1)) / 2;
  const x = (i) => origin + i * step;
  const svg = graphic(
    w,
    h,
    chars.map((c, i) => q.seconds[i] + " 秒，" + c + " 為" + q.titles[i]).join("。"),
  );
  const latest = new Map();
  chars.forEach((c, i) => {
    if (i) line(svg, x(i - 1) + r + 4, y, x(i) - r - 4, y, "dash");
    if (latest.has(c)) {
      const j = latest.get(c),
        span = i - j;
      const altitude = y - r - 18 - (span - 2) * 7;
      const dy = y - r - 3;
      create(
        "path",
        {
          d:
            "M" +
            x(j) +
            " " +
            dy +
            " C" +
            x(j) +
            " " +
            altitude +
            " " +
            x(i) +
            " " +
            altitude +
            " " +
            x(i) +
            " " +
            dy,
          class: "thread s" + c,
        },
        svg,
      );
    }
    latest.set(c, i);
  });
  const seen = new Set();
  chars.forEach((c, i) => {
    marker(svg, c, x(i), y, r);
    label(svg, x(i), y + r + 27, q.seconds[i] + "s", little.matches ? 11 : 15, "dim");
    if (seen.has(c)) return;
    const item = make("span", "", "s" + c);
    item.append(make("b", c), q.titles[i]);
    $("states").append(item);
    seen.add(c);
  });
}
const point = (p) => "(" + p.join(", ") + ")";
function plotJourney(row) {
  const compact = little.matches,
    w = compact ? 312 : 560,
    h = compact ? 161 : 181;
  const svg = graphic(w, h, row.text + " 實際停在" + point(row.seen.at(-1)));
  const dx = compact ? 31 : 37,
    x = (p) => 20 + dx * p[0],
    y = (p) => h - 18 - dx * p[1];
  const last = row.seen.at(-1);
  for (let i = 0; i < 5; i++)
    for (let j = 0; j < 5; j++) {
      const p = [i, j];
      create("circle", { cx: x(p), cy: y(p), r: 2.65, class: "dot" }, svg);
    }
  row.seen.slice(1).forEach((p, i) => {
    const a = row.seen[i];
    const wrap = Math.abs(a[0] - p[0]) + Math.abs(a[1] - p[1]) > 1;
    line(
      svg,
      x(a),
      y(a),
      x(p),
      y(p),
      i === row.seen.length - 2 && !row.ok ? "mark" : wrap ? "dash" : "thread sA",
    );
  });
  const shown = new Set();
  row.seen.forEach((p, i) => {
    if (!row.ok && i === row.seen.length - 1) {
      create("circle", { cx: x(p), cy: y(p), r: 13, class: "mark" }, svg);
    } else if (!shown.has(row.key[i])) {
      marker(svg, row.key[i], x(p), y(p), 10);
      shown.add(row.key[i]);
    }
  });
  if (row.ok)
    create("circle", { cx: x(last), cy: y(last), r: 14, class: "thread s" + row.key.at(-1) }, svg);
  const mid = compact ? 239 : 395;
  critter(svg, mid, h * 0.29);
  label(svg, mid, h * 0.64, row.ok ? row.key : "STOP", compact ? 20 : 27);
  label(svg, mid, h * 0.84, point(last), compact ? 14 : 18, "dim");
  const keys = row.keys.slice(0, row.seen.length - 1);
  const item = make("span", "已執行按鍵 " + keys.join(" → ") + "　共 " + keys.length + " 步");
  $("states").append(item);
}
function show() {
  const word = current(),
    row = chosen(),
    q = preview || data.question || data.examples.at(-1);
  if (!row || (mode === "card" && q)) mode = "card";
  else mode = "path";
  bool("seeTrail", mode === "path");
  bool("seeCard", mode === "card");
  $("states").replaceChildren();
  if (mode === "path") {
    text("source", row.place + " · " + (row.ok ? "已完成" : "已停止"));
    text("headline", row.goal);
    text(
      "detail",
      row.ok
        ? row.new
          ? "試出一種教學沒用過的順序。"
          : "用教學看過的順序重新規劃。"
        : "第 " + (row.seen.length - 1) + " 步不符預測，已撤銷試走資格。",
    );
    plotJourney(row);
    text(
      "legend",
      row.seen.map(point).join(" → ") + "。" + (row.ok ? "外環是終點。" : "紅色是實際停止位置。"),
    );
  } else if (q) {
    const recalled = !!preview || !data.question;
    text(
      "source",
      recalled ? "公開活動 · 回顧" : q.checking ? "公開活動 · 交叉核對" : "公開活動 · 自選題",
    );
    text(
      "headline",
      recalled
        ? q.key + "　" + (q.answer ? "符合" : "不符合") + "「" + word + "」"
        : q.key + " 符合「" + word + "」嗎？",
    );
    text(
      "detail",
      recalled
        ? "這是已保存的回答。可以在頁底核對與修改。"
        : q.yes + " 種解釋預期符合，" + q.no + " 種預期不符合。",
    );
    plot(q);
    text("legend", "MHEALTH 第 " + q.person + " 人　·　秒數是狀態確認時間。同一字母表示同一種活動狀態。");
  } else {
    text("source", "本機記憶");
    text("headline", "請選一個詞");
    text("detail", "");
    $("illustration").replaceChildren();
    text("legend", "");
  }
}
function chooseList(id, items, preferred) {
  const input = $(id),
    v = preferred ?? input.value;
  input.replaceChildren(...items.map(([key, label]) => new Option(label, key)));
  if (items.some(([key]) => key === v)) input.value = v;
}
function addButton(root, title, action, pressed, cls = "") {
  const button = make("button", title, cls);
  button.type = "button";
  if (pressed !== null) button.setAttribute("aria-pressed", String(pressed));
  button.onclick = action;
  $(root).append(button);
  return button;
}
function selectedCopy() {
  return data.personal.find((p) => p.key.length === Number($("copy").value));
}
function controls() {
  const hold = busy || automatic || !data || lost;
  document
    .querySelectorAll("main button,main input,main select")
    .forEach((node) => (node.disabled = hold));
  $("run").disabled = !automatic && (busy || !data || lost);
  bool("run", automatic);
  text("run", automatic ? "暫停" : "開始自學");
  $("reload").disabled = automatic || busy;
  if (!data || hold) return;
  const focus = data.focus,
    second = $("second").value;
  const q = data.question;
  const maxed = data.words.length >= data.max_words;
  const chosenSample = selectedCopy();
  const ready = focus.ready && (!second || data.words.find((w) => w.word === second)?.ready);
  const available = !!q && !preview && mode === "card" && (!maxed || focus.examples > 0);
  $("navAdd").disabled = maxed;
  $("teacher").disabled = !available || !focus.machine;
  $("yes").disabled = $("no").disabled = !available;
  $("seeCard").disabled = !q && !focus.examples;
  $("seeTrail").disabled = !data.recent.length;
  $("logic").disabled = !second;
  $("ax").disabled = $("ay").disabled = !$("avoid").checked;
  const match = chosenSample
    ? chosenSample.matches === null
      ? "未確定"
      : chosenSample.matches
        ? "符合"
        : "不符合"
    : "";
  text(
    "personal",
    chosenSample
      ? "本機 " + chosenSample.key + " " + match + "「" + current() + "」。試走紀錄會保留這個順序。"
      : data.personal.length
        ? "可以選擇最近觀測的重複順序。"
        : "想照自己的順序走，先到「我的觀測」累積至少三次穩定狀態。",
  );
  $("go").disabled = !ready || !!(chosenSample && chosenSample.matches !== true);
  text(
    "why",
    ready
      ? chosenSample && chosenSample.matches !== true
        ? "請選一個確定符合的順序。"
        : "規劃 2 至 6 步，逐步核對。"
      : "先取得沒有矛盾的正例與反例。",
  );
}
function closeEdit() {
  edit = null;
  $("proposal").hidden = true;
}
function seeTop() {
  $("headline").scrollIntoView({ block: "center" });
}
function lists() {
  $("trails").replaceChildren();
  text("historyCount", data.completed + " / " + data.attempts + " 次完成");
  if (!data.recent.length)
    $("trails").append(make("p", "還沒有試走。選「開始自學」可讓它先學一個詞，再換到模擬器。"));
  for (const r of data.recent) {
    const button = addButton(
      "trails",
      "",
      () => {
        selected = r.tick;
        mode = "path";
        preview = null;
        closeEdit();
        show();
        lists();
        controls();
        seeTop();
      },
      mode === "path" && r === chosen(),
      r.ok ? "" : "warn",
    );
    button.append(
      make("b", "#" + r.tick),
      make("span", r.place + " · " + r.goal),
      make("b", r.key),
      make("em", r.ok ? "完成 " + r.keys.length + " 步" : "第 " + (r.seen.length - 1) + " 步停止"),
    );
  }
  $("lessons").replaceChildren();
  data.examples.forEach((item, i) => {
    const button = addButton(
      "lessons",
      "",
      () => {
        edit = item;
        preview = item;
        mode = "card";
        show();
        lists();
        controls();
        $("proposal").hidden = false;
        text(
          "revision",
          "第 " +
            (i + 1) +
            " 筆 " +
            item.key +
            "，" +
            item.seconds.map((t, j) => t + " 秒 " + item.titles[j]).join("、") +
            "。原答「" +
            (item.answer ? "符合" : "不符合") +
            "」。更動會移除後續引用這個詞的試走及相關舊統計。",
        );
        $("proposal").scrollIntoView({ block: "nearest" });
      },
      edit === item,
      item.conflict ? "warn" : "",
    );
    button.append(
      make("span", String(i + 1)),
      make("b", item.key),
      make("span", item.answer ? "符合" : "不符合"),
      make(
        "em",
        item.restore ? "可核對" : item.conflict ? "有矛盾" : item.teacher === "manual" ? "手動" : "示範",
      ),
    );
  });
}
function render(switched) {
  const f = data.focus,
    word = current();
  text("wordCount", data.words.length + " / " + data.max_words);
  text("samples", data.lessons);
  text("trips", data.completed);
  text("version", "記憶 #" + data.clock + "　·　" + data.sha256.slice(0, 12));
  text("term", word);
  text("lead", word);
  $("terms").replaceChildren();
  const all = new Set([...data.words.map((x) => x.word), ...data.open_words, word]);
  for (const w of all) {
    const known = data.words.some((x) => x.word === w);
    const b = addButton(
      "terms",
      w,
      () => request("read", { word: w }),
      w === word,
      known ? "" : "template",
    );
    if (!known) b.title = "尚未教學";
  }
  $("learned").max = data.max_examples;
  $("learned").value = f.examples;
  $("level").classList.toggle("warn", !f.possible);
  const phase = !f.possible
    ? "請核對"
    : f.resolved
      ? "已辨明"
      : !f.examples
        ? "未開始"
        : data.question?.checking
          ? "交叉核對"
          : data.question
            ? "學習中"
            : "仍有歧義";
  text("level", phase + " · " + f.examples + " / " + data.max_examples + " 題");
  text("summary", data.summary);
  text(
    "tip",
    !data.question
      ? "沒有可繼續的題目。可以試走、核對教學或選另一詞。"
      : !f.machine
        ? "由你回答。相同字母的活動狀態相同。"
        : "用腳本示範，或親自回答。手動回答後，這個詞就由你續教。",
  );
  $("response").hidden = !data.question;
  $("teacher").hidden = !f.machine;
  $("explanations").hidden = !f.examples || !data.candidates.length;
  $("options").replaceChildren(...data.candidates.map((s) => make("li", s)));
  if (f.reviewed > data.candidates.length)
    $("options").append(make("li", "另有 " + (f.reviewed - data.candidates.length) + " 種"));
  chooseList(
    "second",
    [["", "只用這個詞"], ...data.words.filter((v) => v.word !== word).map((v) => [v.word, v.word])],
    switched ? "" : undefined,
  );
  chooseList("world", [
    ["auto", "自行選擇"],
    ...data.worlds.map((e) => [e.key, e.name + (e.live ? " · 已確認" : "")]),
  ]);
  chooseList(
    "copy",
    [["0", "自己找路"], ...data.personal.map((v) => [String(v.key.length), "我的 " + v.key])],
    switched ? "0" : undefined,
  );
  if (switched) {
    $("confirmation").setCustomValidity("");
    $("confirmation").value = "";
    $("query").value = "";
    $("logic").value = "and";
    $("explanations").open = false;
    $("forgetBox").open = false;
    $("addition").hidden = true;
    $("navAdd").setAttribute("aria-expanded", "false");
    $("custom").value = "";
  }
  $("evidence").hidden = !f.examples;
  text("evidenceLabel", "核對與修改「" + word + "」的 " + f.examples + " 筆教學");
  text("warning", "輸入「" + word + "」會移除該詞、引用它的試走和統計。舊備份仍可能保留內容。");
  const reply = data.answer;
  text(
    "reply",
    reply || "目前問的是「" + word + "」。可以問它怎麼學、在哪裡走過，或用字母給它一個新順序。",
  );
  if (reply) $("query").value = "";
  show();
  lists();
  controls();
}
function message(event) {
  if (!event) return "可從腳本自學，也可以親自回答。";
  if (event.kind === "forgot") return "已移除「" + event.word + "」和引用它的試走。";
  if (event.kind === "example" || event.kind === "label" || event.kind === "revise") {
    const source = event.kind === "example" ? "示範者" : event.kind === "label" ? "你" : "修改後";
    return event.answer === null
      ? "已移除 " + event.key + " 的回答。"
      : source +
          "判定 " +
          event.key +
          (event.answer ? " 符合" : " 不符合") +
          "「" +
          event.word +
          "」。完全相符 " +
          event.before +
          " → " +
          event.after +
          " 種。";
  }
  if (event.kind === "mismatch") return "實際位置與預測不符。已停止，下一次會重新觀察。";
  if (event.kind === "unreachable") return "條件相容，但從目前位置找不到合規路徑。請檢查禁區與步數。";
  if (event.kind === "incompatible") return "這個範圍內，沒有所有候選解釋都同意的順序。";
  if (event.kind === "uncertain") return "還沒有足夠的環境證據，這次不走。";
  const observed = event.steps ? "先觀測 " + event.steps + " 次，" : "沿用本輪環境證據，";
  return observed + "完成 " + event.key + "。" + (event.repeated ? "這個任務先前走過此順序。" : "");
}
function halt(reason) {
  automatic = false;
  if (reason) text("feedback", reason);
  controls();
}
async function request(op, extra = {}) {
  if (busy || (lost && op !== "open")) return null;
  busy = true;
  controls();
  note("");
  const old = data?.focus.word;
  let payload = { action: "pattern", op, ...extra };
  if (op !== "open") payload.sha256 = data.sha256;
  try {
    const r = await fetch("/api", {
      method: "POST",
      cache: "no-store",
      headers: { "Content-Type": "application/json", "X-Lab": token },
      body: JSON.stringify(payload),
    });
    if (!r.ok) {
      if (r.status === 400 || r.status === 409) {
        const hint =
          op === "advance"
            ? "找不到可續教的示範，或記憶已在其他分頁變更。"
            : op === "travel"
              ? "請檢查兩個詞和個人觀測能否同時符合。"
              : "這一步沒有獲准，請檢查輸入。";
        throw Error(hint + " 重新讀取記憶後再試。");
      }
      throw Error("實驗室沒有完成請求。請重讀確認狀態。");
    }
    const next = await r.json();
    if (next.physical_authority !== false || !next.focus || !next.sha256)
      throw Error("內容無法核對。請重讀。");
    data = next;
    lost = false;
    closeEdit();
    preview = null;
    if (op !== "say") {
      selected = null;
      mode = data.event?.tick !== undefined || (!data.question && data.recent.length) ? "path" : "card";
    }
    render(old !== current() || op === "open" || op === "forget");
    if (op !== "say") text("feedback", message(data.event));
    return data;
  } catch (e) {
    lost = true;
    automatic = false;
    note(e.message.includes("。") ? e.message : "連線暫停。請確認本機實驗室仍在執行，再按「重讀」。");
    text("feedback", "已暫停。請先核對記憶。");
    return null;
  } finally {
    busy = false;
    controls();
  }
}
async function auto() {
  if (automatic) {
    halt("已暫停，已送出的一步仍會完成。");
    return;
  }
  const episode = ++generation;
  automatic = true;
  turns = 0;
  limit = data.attempts + Number($("distance").value);
  controls();
  while (
    episode === generation &&
    automatic &&
    data.attempts < limit &&
    turns < 145 &&
    !document.hidden
  ) {
    turns += 1;
    const page = await request("advance");
    if (!page || !automatic) return;
    if (!["example", "travel"].includes(page.event.kind)) {
      halt();
      return;
    }
    if (page.attempts >= limit) break;
    await new Promise((resolve) => setTimeout(resolve, page.event.kind === "travel" ? 1100 : 400));
  }
  if (episode === generation && automatic)
    halt((data.attempts >= limit ? "這輪結束。" : "已暫停。") + message(data.event));
}
$("run").onclick = auto;
$("once").onclick = () => request("advance");
$("reload").onclick = () => request("open");
$("teacher").onclick = () => request("example", { word: current() });
$("yes").onclick = () => request("label", { word: current(), key: data.question.key, answer: true });
$("no").onclick = () => request("label", { word: current(), key: data.question.key, answer: false });
$("seeCard").onclick = () => {
  mode = "card";
  preview = null;
  closeEdit();
  show();
  lists();
  controls();
};
$("seeTrail").onclick = () => {
  mode = "path";
  preview = null;
  closeEdit();
  show();
  lists();
  controls();
};
$("navAdd").onclick = () => {
  const form = $("addition");
  form.hidden = !form.hidden;
  $("navAdd").setAttribute("aria-expanded", String(!form.hidden));
  if (!form.hidden) $("custom").focus();
};
$("addition").onsubmit = (e) => {
  e.preventDefault();
  request("read", { word: $("custom").value });
};
$("planner").onsubmit = async (e) => {
  e.preventDefault();
  const second = $("second").value;
  const result = await request("travel", {
    word: current(),
    second,
    negate: !!second && $("logic").value === "not",
    world: $("world").value,
    copy: Number($("copy").value),
    avoid: $("avoid").checked ? [Number($("ax").value), Number($("ay").value)] : null,
  });
  if (result) seeTop();
  else $("alert").scrollIntoView({ block: "nearest" });
};
for (const id of ["ax", "ay"])
  chooseList(
    id,
    [0, 1, 2, 3, 4].map((i) => [String(i), String(i)]),
  );
for (const id of ["second", "copy", "avoid"]) $(id).onchange = controls;
for (const title of ["意思", "第1筆", "拿掉第1筆呢", "我的觀測", "在哪裡試過", "能走嗎"]) {
  addButton("prompts", title, () => request("say", { word: current(), text: title }), null);
}
$("ask").onsubmit = (e) => {
  e.preventDefault();
  if ($("query").value.trim()) request("say", { word: current(), text: $("query").value });
};
$("cancel").onclick = () => {
  closeEdit();
  preview = null;
  mode = "card";
  show();
  lists();
  controls();
};
async function revise(answer) {
  if (edit) {
    const response = await request("revise", { key: edit.key, word: current(), answer });
    if (response) seeTop();
    else $("alert").scrollIntoView({ block: "nearest" });
  }
}
$("drop").onclick = () => revise(null);
$("flip").onclick = () => revise(!edit.answer);
$("removal").onsubmit = async (e) => {
  e.preventDefault();
  const confirmation = $("confirmation").value;
  if (confirmation !== current()) {
    $("confirmation").setCustomValidity("請輸入完整的詞名");
    $("confirmation").reportValidity();
    return;
  }
  await request("forget", { word: current(), confirmation });
  $("evidence").open = false;
  window.scrollTo(0, 0);
};
$("confirmation").oninput = () => $("confirmation").setCustomValidity("");
document.addEventListener("visibilitychange", () => {
  if (automatic && document.hidden) halt("已離開頁面，自學暫停。");
});
little.addEventListener("change", () => {
  if (data) show();
});
window.addEventListener("pageshow", (event) => {
  if (event.persisted) request("open");
});
request("open");
