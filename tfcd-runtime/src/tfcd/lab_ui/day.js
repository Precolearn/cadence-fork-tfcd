"use strict";
const $ = (s) => document.getElementById(s),
  token = document.querySelector("meta[name=token]").content;
let state = null,
  busy = false,
  failed = false,
  playing = false,
  timer = null,
  generation = 0;
const notes = {
  open: "待回答",
  public: "公開標記",
  custom: "你教的",
  passed: "略過",
  absent: "無單一標記",
  changed: "詞典已更新",
  protected: "保留原名",
};
const put = (name, text) => {
  $(name).textContent = text;
};
const words = ["torso", "arm", "leg"],
  colors = ["#6fe8c0", "#ffc678", "#a7c9ff"];
const showName = (name) => name || "暫不命名";
const clock = (s) => String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
function make(tag, text, cls = "") {
  const result = document.createElement(tag);
  result.textContent = text;
  result.className = cls;
  return result;
}
function vector(tag, data = {}, text = "") {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(data)) el.setAttribute(name, String(value));
  el.textContent = text;
  $("chart").append(el);
  return el;
}
function x(i) {
  return 44 + (565 * i) / Math.max(1, state.series.length - 1);
}
function inspect() {
  const i = Number($("sec").value) - 1,
    s = state.series[i],
    second = state.plot_stop - state.series.length + 1 + i;
  if (!s) return;
  $("pointer").setAttribute("transform", "translate(" + x(i) + ",0)");
  put("at", "第 " + second + " 秒");
  words.forEach((k, j) => put(k, s[j].toFixed(2) + "×"));
  $("sec").setAttribute(
    "aria-valuetext",
    "第 " + second + " 秒，軀幹、手臂與腿部分別為步行的 " + s.map((a) => a.toFixed(2)).join("、") + " 倍",
  );
  $("minus").disabled = i === 0;
  $("plus").disabled = i === state.series.length - 1;
}
function plot() {
  const values = state.series,
    n = values.length,
    stop = state.plot_stop;
  const higher = Math.max(...values.flat(), 0.05);
  const max = [0.1, 0.2, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 140].find((t) => t >= higher) || higher;
  const y = (v) => 198 - (v * 182) / max;
  const label = (a, b, t, anchor = "start") =>
    vector(
      "text",
      {
        x: a,
        y: b,
        "font-size": 16,
        "font-family": "Consolas, monospace",
        fill: "#c2dcd4",
        "text-anchor": anchor,
      },
      t,
    );
  $("chart").replaceChildren();
  $("chart").setAttribute(
    "aria-label",
    "第 " +
      state.plot_person +
      " 人第 " +
      (stop - n + 1) +
      " 至 " +
      stop +
      " 秒三處活動幅度，可用下方滑桿逐秒檢視。",
  );
  if (state.entry)
    vector("rect", { x: x(n - 5) - 4, y: 8, width: 617 - x(n - 5), height: 190, rx: 5, fill: "#2c5750" });
  for (const v of [0, max / 2, max]) {
    vector("path", {
      d: "M44 " + y(v) + "H609",
      stroke: "#396361",
      "stroke-width": 1,
      "stroke-dasharray": v ? "3 6" : "0",
    });
    label(37, y(v) + 5, String(+v.toFixed(2)), "end");
  }
  for (const k of [0, Math.floor((n - 1) / 2), n - 1])
    label(x(k), 224, clock(stop - n + 1 + k), k === 0 ? "start" : k === n - 1 ? "end" : "middle");
  colors.forEach((c, j) => {
    const d = "M" + values.map((row, i) => x(i).toFixed(1) + " " + y(row[j]).toFixed(1)).join("L");
    vector("path", { d, stroke: c, "stroke-width": 2.2, fill: "none" });
  });
  vector("path", { id: "pointer", d: "M0 10V199", stroke: "white", "stroke-width": 1.6 });
  $("sec").max = n;
  $("sec").value = n;
  inspect();
  put(
    "source",
    (state.preview ? "未學習的預覽" : "第 " + state.plot_person + " 人") +
      "　" +
      clock(stop - n + 1) +
      "–" +
      clock(stop),
  );
  put(
    "caption",
    state.preview
      ? "預覽前 60 秒。開始觀察後，每滿一分鐘就能多問一次。"
      : "淺綠區是最後五秒。三處曲線共用左邊刻度，拖曳滑桿可逐秒檢查。",
  );
}
function listHistory() {
  const selected = state.entry?.tick;
  const take = state.history.filter((r) => !$("filter").checked || r.word || r.result === "open");
  const target = $("items");
  const scroll = target.scrollTop;
  target.replaceChildren();
  for (const r of take) {
    const button = make("button", "");
    button.type = "button";
    button.setAttribute("aria-current", String(r.tick === selected));
    button.append(
      make("span", "第 " + r.person + " 人 " + clock(r.stop)),
      make("span", r.word || notes[r.result]),
      make("small", r.word ? notes[r.result] : "第 " + r.cycle + " 輪"),
    );
    button.addEventListener("click", () => {
      pause();
      send("read", { tick: r.tick });
    });
    target.append(button);
  }
  if (!take.length)
    target.append(
      make(
        "p",
        state.history.length ? "目前沒有符合的紀錄。" : "開始觀察後，可以從這裡回到剛才的那一秒。",
      ),
    );
  target.scrollTop = scroll;
  put("count", "顯示 " + take.length + " 筆，最多保留 32 次提問。");
}
function controls() {
  const locked = !state || busy || failed;
  const pending = Boolean(state?.pending);
  const done = state?.finished && !pending;
  $("refresh").disabled = busy || playing;
  $("ask").hidden = $("go").hidden = $("until").hidden = done;
  $("again").hidden = !done;
  $("again").disabled = locked;
  $("ask").disabled = locked || playing || pending;
  $("until").disabled = locked || playing || pending;
  $("go").disabled = !playing && (locked || pending);
  put("go", playing ? "暫停" : "自主學習");
  $("go").setAttribute("aria-pressed", String(playing));
  document
    .querySelectorAll(
      "#teach button,#teach input,#waiting,#talk input,#talk button,.shortcuts button,#words button,#items button",
    )
    .forEach((b) => (b.disabled = locked || playing));
}
function render() {
  const s = state,
    e = s.entry;
  const insight = s.outlook;
  $("outlook").hidden = insight.seconds === 0;
  put("anticipation", insight.statement);
  put("stable", "第 " + insight.person + " 人第 " + insight.stop + " 秒");
  put("currentPattern", "最近確認的組合為" + insight.current_text + "。");
  put("signalReason", insight.reason);
  put("signalPrevious", insight.previous);
  const strip = $("recentMasks");
  strip.replaceChildren();
  strip.setAttribute("aria-label", "最近確認的組合依序為" + insight.recent.map((r) => r.name).join("，"));
  for (const m of insight.recent) {
    const col = make("span", "");
    col.title = "累計第 " + m.second + " 秒，" + m.name;
    if (m.start) col.className = "separate";
    for (let n = 0; n < 3; n++) col.append(make("i", "", m.mask & (1 << n) ? "on" : ""));
    strip.append(col);
  }
  put("learned", Object.keys(s.words).length);
  put("samples", s.lessons);
  put("duration", clock(s.elapsed) + " / " + clock(s.total));
  put(
    "who",
    "第 " +
      s.cycle +
      " 輪　" +
      (s.finished ? "已看完" : "第 " + s.person + " 人，已讀 " + s.stop + " 秒"),
  );
  $("progress").value = s.elapsed;
  $("progress").max = s.total;
  put(
    "credit",
    "這位已問 " + s.spent + " 次，保留 " + s.credit + " 次機會。" + (s.pending ? "請先回答或跳過。" : ""),
  );
  put("version", "本機記憶　" + s.sha256.slice(0, 16));
  $("teach").hidden = !s.pending || s.pending !== e?.tick;
  $("waiting").hidden = !s.pending || s.pending === e?.tick;
  $("steps").hidden = $("details").hidden = !e;
  put("tag", e ? (e.revision ? "猜測被修正" : notes[e.result]) : "準備觀察");
  $("tag").dataset.tone = e?.revision ? "changed" : "normal";
  put("time", e ? "第 " + e.person + " 人 · 第 " + e.stop + " 秒" : "");
  if (!e) {
    put("thought", s.cycle > 1 ? "新一輪還沒有提問" : "我還沒有提問");
    put("context", "按「看一段，問我」親自教我，或選「自主學習」讓我問資料標記。");
    put("basis", "我會等到有提問機會，再找出值得請教的動作。");
  } else {
    put(
      "thought",
      e.result === "open" ? "這一段該叫什麼？" : e.word ? "記住了「" + e.word + "」" : notes[e.result],
    );
    put("context", e.response);
    put("first", e.observed.guess || "沒有唯一猜測");
    put("last", showName(e.now.accepted));
    put("basis", "當時" + e.observed.text + (e.replay ? " 現在的詞典含同一秒的示範，屬於複習。" : ""));
    put("reason", e.reason);
    put("evidence", e.observed.evidence);
    put("after", e.word ? e.after.text + e.after.evidence : "本次沒有採用新的示範。");
  }
  $("words").replaceChildren();
  for (const [name, count] of Object.entries(s.words)) {
    const b = make("button", name + " · " + count);
    b.addEventListener("click", () => discuss("回想" + name));
    $("words").append(b);
  }
  if (!s.lessons) $("words").append(make("p", "尚未教過動作。"));
  plot();
  listHistory();
  controls();
}
function pause() {
  generation++;
  playing = false;
  clearTimeout(timer);
  controls();
}
function note(text, cls = "") {
  const chat = $("chat");
  if (!chat.dataset.active) {
    chat.replaceChildren();
    chat.dataset.active = "1";
  }
  chat.append(make("p", text, cls));
  while (chat.children.length > 20) chat.firstElementChild.remove();
  chat.scrollTop = chat.scrollHeight;
}
async function send(op, extra = {}) {
  if (busy || (failed && op !== "open")) return false;
  const data = { action: "diary", op, ...extra };
  if (op !== "open") data.sha256 = state.sha256;
  const sequence = new AbortController();
  const timeout = setTimeout(() => sequence.abort(), 12000);
  busy = true;
  controls();
  try {
    const r = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Lab": token },
      body: JSON.stringify(data),
      signal: sequence.signal,
    });
    if (!r.ok)
      throw Error(
        r.status === 400
          ? "這一筆可能已更新，或已達詞數上限。請按「重新讀取」再確認。"
          : "未收到完整回覆。請先重新讀取，核對目前的進度。",
      );
    const result = await r.json();
    if (result.physical_authority !== false || !result.sha256) throw Error("回覆格式有誤，已停止。");
    const previous = state?.entry?.tick;
    state = result;
    if (!state.pending || previous !== state.pending) $("word").value = "";
    failed = false;
    $("warning").hidden = true;
    render();
    if (op === "say") {
      note(extra.text, "user");
      note(state.answer);
    } else if (op === "open" && previous) {
      $("chat").replaceChildren(make("p", "已讀取目前記憶。追問時會使用所選的那一筆。", "notice"));
    } else if (op === "read" && state.entry && state.entry.tick !== previous) {
      note("已選擇" + state.entry.at + "。請接著問。", "notice");
    }
    return true;
  } catch (e) {
    pause();
    failed = true;
    $("warning").hidden = false;
    put(
      "warning",
      e.name === "AbortError"
        ? "等候時間過長。請重新讀取後再操作。"
        : e instanceof TypeError
          ? "無法連到本機服務。請確認實驗室仍開著，再重新讀取。"
          : e.message,
    );
    return false;
  } finally {
    clearTimeout(timeout);
    busy = false;
    controls();
  }
}
async function discuss(text) {
  const q = text.trim();
  if (!q || busy || playing || !state) return;
  const ok = await send("say", { tick: state.entry?.tick ?? null, text: q });
  if (ok) $("q").value = "";
}
async function advance(id) {
  if (!playing || id !== generation || document.hidden) {
    pause();
    return;
  }
  const ok = await send("study");
  if (id !== generation || !playing) return;
  if (!ok || state.finished || state.pending) {
    pause();
    return;
  }
  const e = state.entry,
    stop = $("until").value;
  if (state.new_question && ((stop === "teach" && e?.word) || (stop === "change" && e?.revision))) {
    pause();
    return;
  }
  timer = setTimeout(() => advance(id), stop === "all" ? 370 : 580);
}
$("go").addEventListener("click", () => {
  if (playing) {
    pause();
    return;
  }
  if (busy || !state || state.pending || state.finished || failed) return;
  playing = true;
  advance(++generation);
});
$("ask").onclick = () => send("pause");
$("refresh").onclick = () => send("open");
$("again").onclick = async () => {
  if (await send("again")) note("已回到第一人。先前的示範仍在，重看的訊號屬於複習。", "notice");
};
$("waiting").onclick = () => send("read", { tick: state.pending });
$("public").onclick = () => send("public", { tick: state.pending });
$("skip").onclick = () => send("passed", { tick: state.pending });
$("newWord").onsubmit = (e) => {
  e.preventDefault();
  send("custom", { tick: state.pending, word: $("word").value.trim() });
};
$("talk").onsubmit = (e) => {
  e.preventDefault();
  discuss($("q").value);
};
for (const b of document.querySelectorAll(".shortcuts button")) b.onclick = () => discuss(b.textContent);
$("filter").onchange = () => {
  if (state) {
    listHistory();
    controls();
  }
};
$("sec").oninput = () => {
  if (state) inspect();
};
$("minus").onclick = () => {
  if (state) {
    $("sec").stepDown();
    inspect();
  }
};
$("plus").onclick = () => {
  if (state) {
    $("sec").stepUp();
    inspect();
  }
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
window.addEventListener("pagehide", pause);
controls();
send("open");
