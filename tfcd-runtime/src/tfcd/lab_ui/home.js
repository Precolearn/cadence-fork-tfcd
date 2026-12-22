"use strict";
const $ = (id) => document.getElementById(id),
  put = (id, s) => ($(id).textContent = s),
  all = (q) => Array.from(document.querySelectorAll(q));
const labKey = document.querySelector('meta[name="token"]').content,
  abc = ["A", "B", "C"];
const el = (tag, s = "", cls = "") => {
  const node = document.createElement(tag);
  node.textContent = s;
  node.className = cls;
  return node;
};
const fmt = (n) => n.toLocaleString("zh-TW");
let h = null,
  digest = "",
  preview = null,
  busy = true,
  broken = false,
  auto = false,
  pause = false,
  round = 0,
  playing = null,
  chosen = null;
let lastFill = "",
  inputChanged = false;

const say = (s, bad = false) => {
  put("feedback", s);
  $("feedback").classList.toggle("alert", bad);
};
function freeze() {
  $("startAuto").hidden = auto;
  $("stopAuto").hidden = !auto;
  for (const node of all("input,button,select"))
    node.disabled = node.id === "stopAuto" ? pause : busy || auto || (broken && node.id !== "load");
  if (!h || busy || auto || broken) return;
  $("accept").disabled = !preview;
  $("startAuto").disabled = $("once").disabled = h.next.terminal;
  $("lastTask").disabled = !h.history.length;
  $("verify").disabled = !h.light.options.length;
  $("position").disabled = !playing || !Number($("position").max);
  $("prev").disabled = !playing || Number($("position").value) <= 0;
  $("next").disabled = !playing || Number($("position").value) >= Number($("position").max);
}
function svg(parent, tag, attrs, label = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  node.textContent = label;
  parent.append(node);
  return node;
}
function shine(values, key = "") {
  const lamps = $("lamps");
  lamps.replaceChildren();
  abc.forEach((label, i) => {
    const v = values[i];
    const mode = v === "1" ? "on" : v === "0" ? "off" : "unknown";
    const g = svg(lamps, "g", {
      transform: "translate(" + (103 + i * 171) + " 75)",
      class: "bulb " + mode + (label === key ? " mark" : ""),
    });
    for (const [r, cls] of [
      [49, "halo"],
      [42, "rim"],
      [34, "core"],
    ])
      svg(g, "circle", { r, class: cls });
    svg(g, "text", { x: 0, y: 10, class: "value" }, v);
    svg(g, "text", { x: 0, y: -51, class: "label" }, label);
  });
  $("panel").setAttribute(
    "aria-label",
    abc.map((c, j) => c + (values[j] === "1" ? " 亮" : values[j] === "0" ? " 熄" : " 未知")).join("、") +
      (key ? "。這步按 " + key : ""),
  );
}
function showAt() {
  if (!playing) return;
  const j = Number($("position").value),
    p = playing,
    reference = p.expected.states[j];
  const read = p.actual?.[j];
  const key = j ? p.expected.keys[j - 1] : "";
  shine(read ?? reference, key);
  put("observed", read !== undefined ? "實測　" + read : "預測　" + reference);
  put("expected", read !== undefined ? "預測　" + reference : "尚未試走");
  $("expected").classList.toggle("alert", read !== undefined && read !== reference);
  put("location", j + " / " + (p.expected.states.length - 1));
  const action = key ? "第 " + j + " 步按 " + key + "，金圈標出這次按鍵。" : "先還原起點，尚未按鍵。";
  const mark =
    read === undefined
      ? "這是下一次試走的推演。"
      : read === reference
        ? "這一步符合預期。"
        : "預期落空，後續不再按。";
  put("sceneNote", action + mark);
  $("position").setAttribute("aria-valuetext", action + mark);
  freeze();
}
function replay(p, isPreview = false) {
  playing = p;
  chosen = p.at ?? null;
  $("replay").hidden = false;
  put("scopeKind", isPreview ? "尚未執行　/　路徑預覽" : "試走紀錄　/　本機模擬");
  put("scopeTitle", p.query);
  put("stamp", isPreview ? "只做推演" : p.result === "done" ? "逐步符合" : "已停手");
  $("stamp").classList.toggle("alert", !isPreview && p.result !== "done");
  const end = (p.actual ?? p.expected.states).length - 1;
  $("position").max = String(end);
  $("position").value = String(isPreview ? 0 : end);
  showAt();
  selectHistory();
}
function station(useLast = true, measuring = false) {
  if (useLast && h.history.length) {
    replay(h.history[0]);
    return;
  }
  playing = null;
  chosen = null;
  selectHistory();
  const b = h.light;
  const probe = measuring ? null : b.probe;
  $("replay").hidden = true;
  put("scopeKind", "三燈模擬器　/　A、B、C");
  put("scopeTitle", probe ? "辨別接線的實測" : b.phase ? "最近一次讀取" : "哪一盞會跟著變");
  put("stamp", probe ? "試驗 " + fmt(b.trials) : b.phase ? "觀察 " + fmt(b.phase) : "尚未觀察");
  $("stamp").classList.remove("alert");
  $("expected").classList.remove("alert");
  const v = probe ? (probe.after ?? probe.before) : b.measured;
  shine(v, probe?.after ? probe.key : "");
  put(
    "observed",
    probe
      ? probe.after
        ? probe.before + " → 按 " + probe.key + " → " + v
        : "起點不符　" + v
      : b.phase
        ? "實測　" + v
        : "1 亮　0 熄　? 未讀",
  );
  put("expected", "輸出候選　" + (b.options.join("、") || "未定"));
  put(
    "sceneNote",
    probe
      ? "這是上次辨別的結果。若接線悄悄改變，舊判斷可能已過期。"
      : b.phase
        ? "1 亮、0 熄，? 表示這次沒有讀取。少讀的位置不當作實測。"
        : "兩個輸入決定一個輸出。先選擇要讀哪裡，再用試按分辨方向。",
  );
}
function renderBoard() {
  const n = h.next,
    m = h.material,
    l = h.language,
    b = h.light;
  put("intent", n.title);
  put("why", n.why);
  put("now", auto ? "自主學習中　·　第 " + round + " 步" : n.terminal ? "目前狀態" : "下一步");
  $("cue").hidden = !n.focus;
  put("cue", n.focus ? "「" + n.focus + "」" : "");
  const phases = [
    ["observe", "practice"],
    ["lesson", "personal", "conflict", "limit"],
    ["sense", "identify", "recheck"],
    ["run"],
  ];
  all("#pipeline li").forEach((node, i) => node.classList.toggle("active", phases[i].includes(n.action)));
  put("sourceScore", fmt(m.at) + " " + m.unit);
  put("sourceDetail", m.changes ? fmt(m.changes) + " 個確認狀態" : m.label);
  put("teacherScore", fmt(l.lessons) + " 句示範");
  put("teacherDetail", l.rules.length ? l.rules.length + " 種句型" : "尚未歸納出句型");
  put("lampScore", b.phase ? fmt(b.phase) + " 次觀察" : "尚未讀取");
  put(
    "lampDetail",
    b.blocked
      ? "上次失準，待複查"
      : b.options.length
        ? "輸出候選 " + b.options.join("、")
        : "等待足夠的證據",
  );
  put("runScore", fmt(h.covered) + " 種順序");
  put("runDetail", b.blocked ? "接線待確認" : h.history.length ? "目前接線下已完成" : "還沒有執行的句子");
  put("saved", "本機記憶　·　" + digest.slice(0, 12) + "　·　進度 " + fmt(h.clock));
}
function choosePhrase(text) {
  $("sentence").value = text;
  inputChanged = true;
  retire();
}
function fillSuggestions() {
  const list = h.phrases.length ? h.phrases : h.lexicon.map((x) => x.label);
  $("suggestions").replaceChildren(
    ...list.slice(0, 5).map((text) => {
      const b = el("button", text);
      b.onclick = () => choosePhrase(text);
      return b;
    }),
  );
  $("suggestions").hidden = !list.length;
  $("sentence").placeholder = list.length ? "輸入名稱或組合句" : "先讓它找出一段順序";
  if (
    list.length &&
    (!inputChanged ||
      !$("sentence").value ||
      ($("sentence").value === lastFill && !list.includes(lastFill)))
  ) {
    lastFill = list[0];
    $("sentence").value = lastFill;
  }
}
function renderMemory() {
  const m = h.material;
  put(
    "where",
    m.at
      ? m.label + "讀到第 " + fmt(m.at) + " " + m.unit + "。以下是最近的確認狀態。"
      : "尚未觀察。自學會從手上已有的資料或內建公開穿戴紀錄開始。",
  );
  const slots = Array.from({ length: 12 - m.examples.length }, () => el("span", "–", "blank"));
  for (const r of m.examples) {
    const a = el("span", r.value);
    a.title = "第 " + fmt(r.at) + " " + m.unit + "　·　" + r.value;
    a.setAttribute("aria-label", a.title);
    slots.push(a);
  }
  $("strip").replaceChildren(...slots);
  put(
    "notation",
    m.examples.length
      ? "每個數字代表三路訊號的組合，1、2、4 依序對應各路。相同字母代表這一段中相同的狀態。"
      : "有足夠例子後，它會替每種順序編一個代號。",
  );
  const mem = h.lexicon;
  $("proofs").replaceChildren(
    ...mem.slice(0, 4).map((p) => {
      const card = el("div"),
        bar = el("div", "", "row");
      bar.append(
        el("b", p.label + "　" + p.rule),
        el("span", p.personal ? "已命名" : "自動代號", "small"),
      );
      card.append(
        bar,
        el("p", p.values.join(" → ")),
        el(
          "p",
          p.place +
            "第 " +
            fmt(p.at) +
            " " +
            p.unit +
            "前後已累積 " +
            p.samples +
            " 個檢查例。" +
            (p.active ? "目前採用。" : "保留的舊例。"),
          "small",
        ),
      );
      return card;
    }),
  );
  const open = mem.filter((p) => !p.personal),
    prior = $("pattern").value;
  $("pattern").replaceChildren(
    ...open.map((p) => new Option(p.label + " · " + p.rule, p.rule, false, p.rule === prior)),
  );
  $("rename").hidden = !open.length || mem.filter((p) => p.personal).length >= 12;
  put("otherTrial", m.latest);
  const lang = h.language;
  put(
    "rules",
    lang.rules.length ? "可用句型　" + lang.rules.join("、") : "需要不同用詞的示範才能推敲句型。",
  );
  $("examples").replaceChildren(
    ...lang.items.map((item) => {
      const card = el("div", "", "example");
      card.append(el("span", item.text), el("b", item.actual));
      return card;
    }),
  );
  put(
    "tutor",
    lang.personal
      ? "包含個人示範，自動加課已暫停。"
      : "模擬教師提供例句和預期動作。只記住在軌道上做出相同動作的示範。",
  );
}

function selectHistory() {
  for (const b of all("#archive button")) {
    const selected = Number(b.dataset.tick) === chosen;
    b.classList.toggle("selected", selected);
    b.setAttribute("aria-pressed", String(selected));
  }
}
function renderStation() {
  const b = h.light,
    t = b.probe;
  put(
    "causeInfo",
    b.phase
      ? "觀察 " +
          fmt(b.phase) +
          " 次，共讀 " +
          fmt(b.reads) +
          " 個值，其中 " +
          fmt(b.complete) +
          " 次讀齊三盞。只靠這些觀察" +
          (b.possible.length ? "，輸出仍可能是 " + b.possible.join("、") + "。" : "還不能確定規律。")
      : "同一批燈號可能來自不同接線。先找出規律，再透過試按辨別哪一盞是輸出。",
  );
  const note = t
    ? t.after === null
      ? "要還原 " + t.start + "，讀到 " + t.before + "，沒有按鍵。"
      : t.before + " → 按 " + t.key + " → " + t.after + "。"
    : "還沒有試按紀錄。";
  put(
    "diagnostic",
    note +
      (b.blocked
        ? "舊預測失準，暫停試走。"
        : b.options.length
          ? "目前輸出候選為 " + b.options.join("、") + "。"
          : "還需要觀察。"),
  );
}
function renderHistory() {
  $("archive").replaceChildren(
    ...h.history.map((e) => {
      const b = el("button");
      b.dataset.tick = e.at;
      b.append(
        el("span", e.query),
        el(
          "small",
          (e.automatic ? "自學" : "指定") +
            " · " +
            e.presses +
            " 次按鍵 · " +
            (e.result === "done" ? "相符" : e.result === "start" ? "起點不同" : "途中停止"),
          e.result === "done" ? "" : "fail",
        ),
      );
      b.onclick = () => {
        if (preview) retire();
        replay(e);
        $("scope").scrollIntoView({ block: "center" });
      };
      b.title = e.text;
      return b;
    }),
  );
  if (!h.history.length)
    $("archive").append(el("p", "第一次試走後，可以在這裡選取紀錄，逐步比較預測與實測。"));
  put("bill", h.spending);
}
function retire() {
  if (preview && playing && chosen === null) station();
  preview = null;
  $("approval").hidden = true;
  $("report").hidden = true;
  freeze();
}
function proof(title, body = "", seq = "") {
  const panel = el("div");
  panel.append(el("h4", title));
  if (body) panel.append(el("p", body));
  if (seq) panel.append(el("p", seq, "seq"));
  $("evidence").append(panel);
}
function showReport(r) {
  $("report").hidden = !r;
  if (!r) return;
  const run = r.status === "completed",
    ready = r.status === "ready" && !!r.token;
  const failure = run && h.history[0].result !== "done";
  preview = ready ? r.token : null;
  $("approval").hidden = !ready;
  $("report").classList.toggle("alert", failure || (!ready && !run));
  put("taskName", r.query || "尚未指定句子");
  put("mode", ready ? "待確認" : run ? (failure ? "已停手" : "試走完成") : "未執行");
  put("resultText", r.text);
  $("evidence").replaceChildren();
  if (!r.words) return;
  proof(
    "用到的順序",
    r.names.map((n, i) => n + " ＝ " + r.words[i]).join("，") +
      (r.words.length > 1 ? "。相鄰兩段共用一個端點，共需 " : "。共需 ") +
      r.required +
      " 次按鍵。",
  );
  const [from, to, skip, limit] = r.edge;
  if (r.path) {
    const path = r.path;
    proof(
      "三燈推演 · " + fmt(r.choices) + " 種按法",
      from +
        " → " +
        to +
        "，" +
        (skip === null ? "未限制按鍵" : "不按 " + abc[skip]) +
        "，上限 " +
        limit +
        " 次。列出第一條預測路徑。",
      path.states.map((v, i) => (i ? " —" + path.keys[i - 1] + "→ " + v : v)).join(""),
    );
    if (ready) replay({ query: r.query, expected: path }, true);
  }
  for (const s of r.readings) {
    const a = s.first;
    const bound =
      (s.limited ? "留存的 " : "共 ") +
      fmt(s.scope) +
      " 個確認狀態，" +
      fmt(s.separate) +
      " 段互不重疊。";
    const span = a
      ? "第一段在第 " + fmt(a.start) + " 到 " + fmt(a.end) + " " + s.unit + "。"
      : "在可查的範圍沒見過完整組合。";
    proof(s.source + " · 找到 " + fmt(s.count) + " 段", bound + span, a ? a.values.join(" → ") : "");
  }
  for (const x of r.examples)
    proof(
      "句型從哪來 · " + x.frame,
      x.examples.map((e) => "「" + e.text + "」走出「" + e.path + "」").join("，") + "。",
    );
}
function display(data, op) {
  $("classroom").hidden = data.classroom !== true;
  const initial = !h;
  if (digest && digest !== data.sha256 && $("version").textContent) {
    put("response", "記憶已更新。可以再問一次，取得目前的答覆。");
    put("version", "");
  }
  const event = data.event,
    action = event?.action;
  digest = data.sha256;
  h = data.home;
  renderBoard();
  renderMemory();
  renderStation();
  renderHistory();
  fillSuggestions();
  station(!["recheck", "identify", "sense"].includes(action), action === "sense");
  showReport(data.report);
  if (event) say(event.text, action === "run" && h.history[0].result !== "done");
  if (op === "open") {
    if (!initial || h.clock)
      say("已讀入本機記憶。" + (h.history.length ? h.history[0].text : "可以繼續學習。"));
    put("setting", "");
    put("nameResult", "");
  }
  if (op === "cancel") {
    say("已取消推演，沒有試按。");
    $("task").scrollIntoView({ block: "nearest" });
  }
  if (op === "plan" || op === "test") $("report").scrollIntoView({ block: "start" });
  if (op === "name") {
    put("nameResult", event.text);
    $("newName").value = "";
    $("nameResult").scrollIntoView({ block: "nearest" });
  }
  if (["reverse", "redirect", "verify"].includes(op) || ["recheck", "identify", "sense"].includes(action))
    put("setting", event.text);
  if (data.answer) {
    put("response", data.answer);
    put("version", "答覆根據本機進度 " + fmt(h.clock) + " · " + digest.slice(0, 12));
    $("response").scrollIntoView({ block: "nearest" });
  }
}
async function send(op, args = {}) {
  if (busy || (broken && op !== "open")) return null;
  busy = true;
  retire();
  $("notice").hidden = true;
  let code = 0;
  try {
    const response = await fetch("/api", {
      method: "POST",
      headers: { "X-Lab": labKey, "Content-Type": "application/json" },
      cache: "no-store",
      body: JSON.stringify({ action: "home", op, ...(op === "open" ? {} : { sha256: digest }), ...args }),
    });
    code = response.status;
    if (!response.ok) throw Error("request failed");
    const data = await response.json();
    if (!data.home || !data.sha256 || data.physical_authority !== false) throw Error("response failed");
    broken = false;
    display(data, op);
    return data;
  } catch {
    broken = true;
    let hint = "尚未確認最新狀態。請檢查本機程式是否還在執行，再重讀記憶。";
    if (code === 400 || code === 409) hint = "推演已過期、輸入無效或記憶已更新。請重讀記憶後再試。";
    if (op === "name" && code === 400)
      hint =
        "名稱可能重複、含保留詞，或對應的順序已變更。請重讀記憶，再使用 1 到 12 個中文字、小寫字母或數字。";
    if (code === 503) hint = "本機寫入結果無法確認。請重啟程式，重讀記憶核對，請勿重複試走。";
    put("notice", hint);
    $("notice").hidden = false;
    $("notice").scrollIntoView({ block: "center" });
    return null;
  } finally {
    busy = false;
    freeze();
  }
}
function stop() {
  if (auto) {
    pause = true;
    put("stopAuto", "正在暫停…");
    freeze();
  }
}
async function start() {
  if (auto || busy || broken || h.next.terminal) return;
  auto = true;
  pause = false;
  round = 0;
  try {
    while (!pause && round < 64) {
      round++;
      const data = await send("step");
      if (!data || data.event?.stop || h.next.terminal) break;
      if (!pause && round < 64) await new Promise((done) => setTimeout(done, 180));
    }
    if (!broken && (pause || round >= 64))
      say((pause ? "已暫停。" : "本輪已到 64 步。") + $("feedback").textContent);
  } finally {
    auto = false;
    pause = false;
    put("stopAuto", "暫停自學");
    if (h) renderBoard();
    freeze();
  }
}
$("prev").onclick = () => {
  $("position").stepDown();
  showAt();
};
$("next").onclick = () => {
  $("position").stepUp();
  showAt();
};
$("position").oninput = showAt;
$("once").onclick = () => send("step");
$("startAuto").onclick = start;
$("stopAuto").onclick = stop;
$("load").onclick = () => send("open");
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
window.addEventListener("pagehide", stop);
for (const key of ["redirect", "reverse", "verify", "cancel"]) $(key).onclick = () => send(key);
$("accept").onclick = () => {
  if (preview) send("test", { token: preview });
};
$("sentence").oninput = () => {
  inputChanged = true;
  retire();
};
const fields = ["from", "to", "skip", "quota"];
for (const key of fields) {
  $(key).oninput = retire;
  $(key).oninvalid = () => {
    $("constraints").open = true;
  };
}
function conditions(edge) {
  fields.forEach((k, i) => ($(k).value = edge[i] ?? ""));
  retire();
}
$("resetTask").onclick = () => conditions(["???", "???", null, 16]);
$("lastTask").onclick = () => {
  const p = h.history[0];
  choosePhrase(p.query);
  conditions(p.edge);
  $("constraints").open = p.edge.join() !== "???,???,,16";
};
$("compose").onsubmit = (e) => {
  e.preventDefault();
  const text = $("sentence").value.trim();
  if (!text) return;
  const skip = $("skip").value;
  send("plan", {
    text,
    edge: [$("from").value, $("to").value, skip === "" ? null : Number(skip), Number($("quota").value)],
  });
};
$("rename").onsubmit = (e) => {
  e.preventDefault();
  send("name", { rule: $("pattern").value, name: $("newName").value.trim() });
};
$("question").onsubmit = (e) => {
  e.preventDefault();
  const q = $("ask").value.trim();
  if (q) send("say", { q });
};
for (const btn of all("#topics button"))
  btn.onclick = () => {
    $("ask").value = btn.textContent;
    send("say", { q: btn.textContent });
  };
busy = false;
send("open");
