"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector("meta[name=token]").content;
const format = (t) => t || "暫不命名";
const colors = ["#73e2bf", "#ffc77c", "#92caff"];
let state = null,
  busy = false,
  playing = false,
  timer = 0,
  selection = "",
  cursor = 0,
  broken = false,
  session = 0,
  observed = 0,
  learned = 0;
const make = (tag, text, cls = "") => {
  const a = document.createElement(tag);
  a.textContent = text;
  a.className = cls;
  return a;
};
const choice = (word, value) => new Option(word, String(value));
function action(parent, label, on, cls = "") {
  const b = make("button", label, cls);
  b.type = "button";
  b.addEventListener("click", on);
  parent.append(b);
  return b;
}
function vector(parent, tag, data, content = "") {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(data)) el.setAttribute(k, v);
  el.textContent = content;
  parent.append(el);
  return el;
}
function field() {
  return $("source").value === "all"
    ? Array.from({ length: Math.floor(state.length / 20) }, (_, i) => i * 20)
    : state.practice;
}
function lock() {
  const stop = busy || broken || playing || !state;
  for (const el of document.querySelectorAll("button,select,input")) {
    if (["reload", "play", "center", "tree"].includes(el.id)) continue;
    el.disabled = stop || el.dataset.off === "1";
  }
  $("play").disabled = (!state || busy || broken) && !playing;
  $("play").setAttribute("aria-pressed", String(playing));
  $("playText").textContent = playing ? "暫停學習" : "自動學習";
  if (!state) return;
  const seq = field(),
    n = seq.indexOf(state.start);
  $("place").textContent = n + 1 + " / " + seq.length;
  $("prev").disabled = stop || n <= 0;
  $("next").disabled = stop || n < 0 || n >= seq.length - 1;
  $("learn").disabled = stop || Boolean(state.latest?.op === "reveal" && !state.latest.reference);
}
function halt() {
  clearTimeout(timer);
  session++;
  playing = false;
  lock();
}
function show(text) {
  $("feedback").textContent = text || "";
  $("feedback").hidden = !text;
}
async function fetchState(op, extra = {}, jump = null) {
  if (busy) return false;
  busy = true;
  lock();
  const subject = jump || state;
  const r = { action: "motion", op, person: subject.person, start: subject.start, ...extra };
  if (op !== "look") r.sha256 = state.sha256;
  const ac = new AbortController();
  const limit = setTimeout(() => ac.abort(), 12000);
  try {
    const resp = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Lab": token },
      body: JSON.stringify(r),
      signal: ac.signal,
    });
    if (!resp.ok)
      throw Error(
        resp.status === 400
          ? "記憶已更新、詞彙已滿，或資料不足。請重新讀取後確認。"
          : "本機服務未完成操作。請確認服務仍在執行。",
      );
    const incoming = await resp.json();
    if (incoming.physical_authority !== false) throw Error("權限不符，操作已停止。");
    state = incoming;
    broken = false;
    $("problem").hidden = true;
    render();
    return true;
  } catch (error) {
    broken = true;
    halt();
    $("problem").hidden = false;
    $("message").textContent =
      error.name === "AbortError" ? "等候本機回應逾時。重新讀取以確認記憶狀態。" : error.message;
    return false;
  } finally {
    clearTimeout(limit);
    busy = false;
    lock();
  }
}
function go(person, start) {
  $("word").value = "";
  if (!playing) $("auto").hidden = true;
  return fetchState("look", {}, { person, start });
}
function autoNote(notes = "") {
  $("auto").hidden = false;
  $("auto").textContent =
    (playing ? "逐段學習中" : "已暫停") +
    "　看過 " +
    observed +
    " 段，新增 " +
    learned +
    " 個示範。" +
    notes;
}
function stop(note = "") {
  halt();
  autoNote(note);
}
function run() {
  playing = true;
  const id = ++session;
  observed = learned = 0;
  lock();
  autoNote("先送出預測，再向資料集提問。已教過的秒數會跳過。");
  const live = () => playing && session === id;
  const later = (f, ms) => {
    if (live()) timer = setTimeout(f, ms);
  };
  async function advance() {
    if (!live()) return;
    const order = field(),
      i = order.indexOf(state.start);
    if (i < 0 || i + 1 >= order.length) {
      stop("已讀到這位參與者的最後一段。");
      return;
    }
    if (await go(state.person, order[i + 1])) later(ask, 650);
  }
  async function ask() {
    if (!live()) return;
    observed++;
    if (state.taught) {
      autoNote("已教過，保留原有名稱。");
      later(advance, 700);
      return;
    }
    const slot = state.query.slot;
    if (!(await fetchState("reveal", { slot })) || !live()) return;
    if (!state.latest.reference) {
      autoNote("沒有單一標記，本段不教。");
      later(advance, 380);
      return;
    }
    if (await fetchState("teach", { slot, word: null })) {
      learned++;
      autoNote(live() ? "先看下一段再問一次。" : "已保留送出中的示範。");
      later(advance, 1200);
    }
  }
  later(ask, 650);
}
const x = (i) => 76 + i * (412 / 19);
function draw() {
  const g = $("waves");
  g.replaceChildren();
  const cap = Math.max(1, ...state.series.flatMap((s) => s.levels));
  const mark = state.query.slot;
  vector(g, "rect", {
    x: x(mark) - 10,
    y: 1,
    width: 20,
    height: 196,
    rx: 6,
    fill: "#ffc77c",
    opacity: 0.1,
  });
  vector(g, "path", {
    d: "M" + x(mark) + " 1v196",
    stroke: "#f6ca7d",
    "stroke-width": 1.25,
    "stroke-dasharray": "4 4",
  });
  for (let j = 0; j < 3; j++) {
    const c = colors[j],
      y = 62 + j * 65;
    const points = state.series.map((s, i) => [x(i), y - (s.levels[j] * 53) / cap]);
    const path = "M" + points.map((p) => p.join(" ")).join(" L");
    vector(g, "text", { x: 6, y: y - 18, fill: c }, ["軀幹", "手臂", "腿部"][j]);
    vector(g, "path", { d: "M76 " + y + "H488", stroke: "#43665f" });
    vector(g, "path", { d: path + "L488 " + y + "H76Z", fill: c, opacity: 0.1 });
    vector(g, "path", {
      d: path,
      fill: "none",
      stroke: c,
      "stroke-width": 2.5,
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
    });
    vector(g, "circle", {
      cx: x(mark),
      cy: points[mark][1],
      r: 4,
      fill: colors[j],
      stroke: "#0f3333",
      "stroke-width": 1.2,
    });
    vector(g, "text", {
      id: "reading" + j,
      x: 592,
      y: y - 18,
      fill: c,
      "text-anchor": "end",
      class: "chart-value",
    });
  }
  for (const i of [0, 4, 9, 14, 19])
    vector(
      g,
      "text",
      { x: x(i), y: 219, fill: "#bfd4d1", "text-anchor": "middle" },
      String(state.start + 1 + i),
    );
  vector(g, "path", { id: "at", stroke: "#f6fffa", opacity: 0.75, "stroke-width": 1.6 });
  inspect(mark);
}
function inspect(i) {
  if (!state) return;
  cursor = Math.max(0, Math.min(19, i));
  const s = state.series[cursor],
    sec = state.start + 1 + cursor;
  $("at").setAttribute("d", "M" + x(cursor) + " 0v196");
  $("at").setAttribute("opacity", cursor === state.query.slot ? "0" : ".75");
  s.levels.forEach((v, j) => ($("reading" + j).textContent = v.toFixed(2) + "×"));
  $("reading").firstElementChild.textContent =
    "第 " + sec + " 秒　" + format(state.support[cursor].answer) + "　" + s.first + " 比 " + s.second;
  $("plot").setAttribute("aria-valuenow", String(cursor + 1));
  $("plot").setAttribute(
    "aria-valuetext",
    $("reading").firstElementChild.textContent +
      "。軀幹、手臂、腿部各為步行的 " +
      s.levels.map((v) => v.toFixed(2)).join("、") +
      " 倍",
  );
}
function trace() {
  const chosen = state.reason.paths[Number($("tree").value)];
  $("rules").replaceChildren();
  for (const { description, value, limit, lower, unit } of chosen.rules) {
    const item = make(
      "li",
      description +
        "　" +
        (value / unit).toFixed(4) +
        (lower ? " ≤ " : " > ") +
        (limit / unit).toFixed(4),
    );
    item.title = value + (lower ? " ≤ " : " > ") + limit + "，共同分母 " + unit;
    $("rules").append(item);
  }
  $("rules").append(make("li", "投給「" + chosen.word + "」。"));
}
function question() {
  const q = state.query,
    second = state.start + q.slot + 1;
  const item = state.series[q.slot];
  $("ask").textContent = "第 " + second + " 秒，這是什麼動作？";
  const support = state.support[q.slot];
  $("prediction").textContent = format(support.answer);
  $("agree").textContent = item.word
    ? "猜測「" + item.word + "」 " + item.first + " / 9 票"
    : "最高票相同";
  $("advice").textContent = support.note;
  $("advice").dataset.accepted = String(Boolean(support.answer));
  const lesson = support.lesson;
  const evidence = lesson
    ? "最接近的同名示範在第 " +
      lesson.person +
      " 人第 " +
      (lesson.second + 1) +
      " 秒，距離 " +
      support.nearest +
      "。"
    : "沒有可引用的同名示範。";
  $("basis").textContent = !item.word
    ? "先等最高票分出勝負。"
    : evidence + (support.rival == null ? "沒有異名例。" : "最近的異名距離是 " + support.rival + "。");
  $("votes").replaceChildren();
  for (const row of state.reason.votes) {
    const bar = make("div", "", "ribbon"),
      name = make("span", row.word);
    name.title = row.word;
    bar.append(name);
    const units = vector(bar, "svg", {
      viewBox: "0 0 180 9",
      preserveAspectRatio: "none",
      "aria-hidden": true,
    });
    for (let i = 0; i < 9; i++)
      vector(units, "rect", {
        x: 20 * i,
        y: 0,
        width: 17,
        height: 9,
        rx: 2.4,
        fill: i >= row.count ? "#e7eee9" : row.count === item.first ? "#168665" : "#8aa9a1",
      });
    bar.append(make("span", row.count + " 票"));
    $("votes").append(bar);
  }
  $("why").textContent = state.taught
    ? "這一秒曾教過「" + state.taught + "」。重教會取代這筆記憶。"
    : (q.votes === 0
        ? "有不同的詞並列第一。"
        : q.votes <= 2
          ? "前兩名只差 " + q.votes + " 票。"
          : "提問還考慮動作是否重複出現。") +
      (state.count ? " 我會優先問和已學示範有差異的片段。" : " 我會找和同一段其他秒相近的例子。");
  $("omit").replaceChildren(
    ...state.reason.missing.map((r) => make("li", "少了" + r.site + "　" + format(r.word))),
  );
  $("formula").textContent =
    "與最接近的本地示範距離 " +
    q.novelty +
    "，與這段最相似的四筆平均距離 " +
    q.spread +
    "，前兩名票差 " +
    q.votes +
    "。這一秒在整段的提問分數最高（" +
    q.score +
    "）。" +
    "距離由活動量和方向計算，沒有本地示範時第一項記 0。同分取較早一秒。";
  $("tree").replaceChildren(
    ...state.reason.paths.map((p, i) => choice("樹 " + p.index + " · " + p.word, i)),
  );
  $("tree").value = String(
    Math.max(
      0,
      state.reason.paths.findIndex((p) => p.word === state.reason.votes[0].word),
    ),
  );
  trace();
}
function review() {
  const r = state.latest;
  if (!r) return show("");
  const title = "第 " + (r.second + 1) + " 秒";
  switch (r.op) {
    case "reveal":
      return show(
        title +
          "　" +
          (r.reference ? "資料標記是「" + r.reference + "」。" : "沒有單一標記。可以自行命名或跳過。") +
          " 此次只查看，沒有更新記憶。",
      );
    case "teach":
      return show(
        title +
          "　原先猜測「" +
          format(r.before) +
          "」 → 教「" +
          r.word +
          "」 → 同一秒重猜「" +
          format(r.after) +
          "」。這是複習。下一段才是新的觀察。",
      );
    case "forget":
      return show("已移除「" + r.word + "」的本地示範與連結。來源資料不變。");
    case "bind":
      return show("已記住你指定的連結。可以查看各工坊的對應物，或當場驗證做法。");
    case "unlink":
      return show("已解除連結，保留動作示範。");
    case "verify":
      return show(
        r.room + "「" + r.product + "」 · " + r.proof.inputs.length + " 次當場試驗。" + r.proof.text,
      );
  }
}
function memories() {
  if (!state.words.some((e) => e.word === selection)) selection = state.history[0]?.word || "";
  $("summary").textContent =
    state.count + " 個動作示範 · " + state.words.length + " 個本地詞 · " + state.nodes + " 個分岔";
  $("words").replaceChildren();
  $("lesson").hidden = !selection;
  if (!selection) {
    $("words").append(make("p", "先選「用資料標記教我」，或輸入自己的詞。下次開啟時還記得。"));
    return;
  }
  for (const entry of state.words) {
    const b = action($("words"), entry.word + " · " + entry.n, () => {
      selection = entry.word;
      memories();
      lock();
      $("words").querySelector('[aria-pressed="true"]').focus();
    });
    b.setAttribute("aria-pressed", String(selection === entry.word));
  }
  const last = state.history.find((e) => e.word === selection);
  $("details").textContent = last
    ? "最近一次 · 第 " +
      last.person +
      " 人，第 " +
      (last.second + 1) +
      " 秒，" +
      (last.public ? "採用資料標記" : "由你命名")
    : "最近六次教學沒有這個詞。";
  $("askHint").textContent = "回主頁可問「動作詞 " + selection + "？」";
  $("product").replaceChildren(
    ...state.products.map((p, i) => choice(p.room + " · " + p.word + "（" + p.trips + " 次）", i)),
  );
  $("product").parentElement.parentElement.hidden = !state.products.length;
  const tie = state.links.find((e) => e.word === selection),
    area = $("association");
  area.hidden = !tie;
  area.replaceChildren();
  $("bind").textContent = tie ? "更改連結" : "記住連結";
  if (tie) {
    const title = make("div", "", "line");
    title.append(make("strong", "「" + tie.word + "」 → " + tie.room + " · " + tie.product));
    action(title, "解除連結", () => fetchState("unlink", { word: selection }));
    area.append(title);
    if (tie.live) {
      const i = state.products.findIndex((p) => p.room === tie.room && p.word === tie.product);
      if (i !== -1) $("product").value = i;
      for (const match of tie.rows) {
        const item = make("div", "", "line match");
        item.append(
          make(
            "span",
            match.room +
              "  ·  " +
              (match.names.length === 1
                ? match.names[0] + "　" + match.text
                : match.names.length
                  ? "尚有多種對應（" + match.names.join("、") + "）"
                  : "暫時沒有已核對的對應。"),
          ),
        );
        if (match.names.length === 1) {
          const button = action(item, "當場驗證", async () => {
            if (await fetchState("verify", { word: selection, place: match.place }))
              $("feedback").scrollIntoView({ block: "nearest" });
          });
          button.setAttribute("aria-label", "在" + match.room + "當場驗證" + match.names[0]);
          if (!state.can_verify) button.dataset.off = "1";
        }
        area.append(item);
      }
      if (!state.can_verify) area.append(make("p", "先回工坊完成手上的製作，再驗證。"));
    } else area.append(make("p", "原做法已撤回。等工坊重新做出成品，再用這個連結。"));
  }
}
function render() {
  $("subject").value = state.person;
  $("range").textContent = "第 " + (state.start + 1) + "–" + (state.start + 20) + " 秒";
  $("pointer").textContent = "提問 · " + (state.start + state.query.slot + 1) + " 秒";
  $("sourceText").textContent =
    $("source").value === "course"
      ? "練習片段取自有標記的活動中段，用來示範操作。切換到完整時間線可按原順序回放，包含過渡和未標示的時段。"
      : "完整時間線從第一秒依序分段，尾端不足 20 秒不提問。沒有單一標記時，資料集不會教名稱。";
  if (state.latest?.op === "teach") {
    selection = state.latest.word;
    $("word").value = "";
  } else if (!state.latest) {
    const guess = state.series[state.query.slot].word;
    if (state.links.some((e) => e.word === guess)) selection = guess;
  }
  draw();
  question();
  review();
  memories();
}
$("plot").onkeydown = (e) => {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
  e.preventDefault();
  inspect(e.key === "Home" ? 0 : e.key === "End" ? 19 : cursor + (e.key === "ArrowLeft" ? -1 : 1));
};
function point(e) {
  const box = $("waves").getBoundingClientRect();
  inspect(Math.round(((((e.clientX - box.left) / box.width) * 600 - 76) * 19) / 412));
}
$("plot").onpointermove = point;
$("plot").onpointerdown = point;
$("center").onclick = () => state && inspect(state.query.slot);
$("tree").onchange = trace;
$("play").onclick = () => (playing ? stop("已送出的示範仍會完成。") : run());
$("next").onclick = () => go(state.person, field()[field().indexOf(state.start) + 1]);
$("prev").onclick = () => go(state.person, field()[field().indexOf(state.start) - 1]);
$("source").onchange = () => go(state.person, field()[0]);
$("subject").onchange = async () => {
  const person = Number($("subject").value);
  if ((await go(person, 0)) && $("source").value === "course") await go(person, state.practice[0]);
};
$("reveal").onclick = () => fetchState("reveal", { slot: state.query.slot });
async function teach(word) {
  if (state.taught && !confirm("取代這一秒原先教的「" + state.taught + "」？")) return;
  await fetchState("teach", { slot: state.query.slot, word });
}
$("learn").onclick = () => teach(null);
$("naming").onsubmit = (e) => {
  e.preventDefault();
  if (!busy && !playing && state) teach($("word").value.trim());
};
$("bind").onclick = () => {
  const p = state.products[Number($("product").value)];
  if (p) fetchState("bind", { place: p.place, goal: p.goal, word: selection });
};
$("forget").onclick = () => {
  if (confirm("要忘記「" + selection + "」的所有本地示範和連結嗎？來源示範會保留。"))
    fetchState("forget", { word: selection });
};
$("reload").onclick = () => location.reload();
document.addEventListener("visibilitychange", () => {
  if (document.hidden && playing) stop("分頁隱藏時停止自動學習。");
});
window.addEventListener("pagehide", halt);
go(1, 768);
