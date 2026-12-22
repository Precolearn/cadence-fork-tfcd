import { CameraFeed } from "./camera.js";
import { Tracker, WIDTH as W, HEIGHT as H } from "./tracker.js";
import { anchor, renderMarker, trajectory, step, startPoint, ORIENTATIONS } from "./marker.js";
const $ = (id) => document.getElementById(id);
const nonce = document.querySelector("meta[name=token]").content;
const canvas = $("frame"),
  g = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
const video = document.createElement("video");
video.playsInline = true;
video.muted = true;
const ns = "http://www.w3.org/2000/svg";
const put = (id, s) => ($(id).textContent = s);
function shape(parent, name, attrs) {
  const elem = document.createElementNS(ns, name);
  for (const [k, v] of Object.entries(attrs)) elem.setAttribute(k, String(v));
  parent.append(elem);
  return elem;
}
const constrain = (x, min, max) => Math.min(max, Math.max(min, x));
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let state = null,
  memory = null,
  trial = null,
  busy = false;
let last = null,
  waiting = null,
  preview = null,
  now = startPoint,
  stale = false;
let capture = null,
  pointer = null,
  aim = null,
  region = null,
  camera = null,
  opening = false;
let animation = 0,
  previousTime = -1;
const source = () => (camera ? "camera" : "desk");
const ready = () => memory?.source === source() && memory.ready && (camera || !stale);
const orientation = () => ORIENTATIONS[Number($("orientation").value)];
const tell = (t) => put("guide", t);
const flag = (text, alarm = false) => {
  $("flag").classList.toggle("alert", alarm);
  put("flagText", text);
};
function controls() {
  const idle = !busy && !capture && !opening && !aim && !!state;
  const active = !!camera,
    next = !!waiting;
  $("deskTools").hidden = active || next;
  $("cameraTools").hidden = !active || (next && !capture);
  $("returnTools").hidden = !next || !!capture;
  $("returnDemo").hidden = !next || active || !waiting.demo;
  $("returnCam").hidden = !next || !active;
  $("returnCam").disabled = !idle || !region;
  $("returnDemo").disabled = !idle;
  $("cancelReturn").disabled = !idle;
  $("orientation").disabled = !idle || next;
  $("directionLabel").hidden = active || opening;
  $("sensor").textContent = opening ? "等待鏡頭許可" : active ? "鏡頭開啟" : "鏡頭關閉";
  $("safety").classList.toggle("on", active || opening);
  $("connect").classList.toggle("active", active || opening);
  $("connect").disabled = !(active || opening || (idle && !next));
  put("connectLabel", active ? "關閉鏡頭" : opening ? "取消開啟" : "使用鏡頭");
  $("auto").disabled = !idle;
  put("auto", ready() ? "重新校正" : "讓它自己校正");
  $("example").disabled = !idle || !ready();
  $("hide").disabled = !idle || !ready();
  $("calibrate").disabled = !idle || !region || !memory?.ask;
  put("calibrate", ready() ? "重新校正" : "示範「" + (memory?.ask?.word ?? "方向") + "」");
  $("record").disabled = !idle || !ready() || !region;
  $("finish").disabled = !capture || !active;
  $("domain").disabled = !idle || next;
  $("clear").disabled = busy || opening || !state;
  $("paired").disabled = !idle || next;
  $("adapt").disabled = !idle || next;
  $("walk").disabled = !idle || !trial;
  $("name").disabled = !idle || !trial;
  $("again").disabled = !idle || !last || last.source !== source();
  canvas.setAttribute("aria-disabled", String(busy || opening || (!camera && !ready())));
}
function problem(text) {
  $("error").hidden = false;
  put("problem", text);
}
async function job(fn) {
  if (busy) return;
  busy = true;
  $("error").hidden = true;
  controls();
  try {
    await fn();
  } catch (e) {
    trial = null;
    problem(e.message || "無法讀取本機實驗室。請重新整理。");
  } finally {
    busy = false;
    controls();
  }
}
async function request(data) {
  const response = await fetch("/api", {
    method: "POST",
    cache: "no-store",
    headers: { "Content-Type": "application/json", "X-Lab": nonce },
    body: JSON.stringify(data),
  });
  if (!response.ok) {
    throw Error(
      response.status === 400
        ? "記憶已更新、名稱重複或示範格式不合。請重新讀取後再試。"
        : "本機服務暫時無法使用。請確認啟動程式仍在執行。",
    );
  }
  const info = await response.json();
  state = info.view;
  if (info.alignment && info.alignment.source === source()) memory = info.alignment;
  paintMemory();
  return info.answer;
}
async function load() {
  await request({ action: "vision", source: source(), op: "read" });
  if (!memory?.ask) {
    await train("track");
    await request({ action: "vision", source: source(), op: "read" });
  }
}
async function train(name) {
  trial = null;
  await request({ action: "train", name, reverse: false });
}
function paintMemory() {
  if (!state) return;
  $("domain").value = state.name;
  if (memory?.source !== source()) return;
  put("source", camera ? "鏡頭取樣" : "桌面練習");
  put("stageTitle", camera ? "圈選要追蹤的物件" : "移動標記");
  put("saved", memory.history.length + " 筆示範");
  const n = !camera && stale ? 8 : memory.possible;
  put("hypotheses", n);
  const choices = $("choices");
  choices.replaceChildren();
  for (let i = 0; i < 8; i++)
    shape(choices, "rect", {
      x: i * 14,
      y: 4,
      width: 10,
      height: 18,
      rx: 3,
      fill: i < n ? "#168867" : "#dce9e3",
    });
  choices.setAttribute("aria-label", "還有 " + n + " 種可能");
  put(
    "state",
    !camera && stale
      ? "桌面方向有變動。請重新校正。"
      : ready()
        ? "兩條軸都已查證，可試著走一段。"
        : memory.text,
  );
  const grid = $("directions");
  grid.replaceChildren();
  const recent = memory.history.slice(memory.history.length - memory.kept);
  for (const word of ["右", "上", "左", "下"]) {
    const learned = memory.learned.find((m) => m.word === word);
    const evidence = recent.filter((m) => m.word === word).at(-1);
    const card = document.createElement("div"),
      symbol = document.createElement("span");
    card.className = "card" + (!learned || (!camera && stale) ? " waiting" : "");
    symbol.textContent = !camera && stale ? "·" : (learned?.arrow ?? evidence?.arrow ?? "·");
    card.append(word, symbol);
    grid.append(card);
  }
  put("question", ready() ? "試試換個環境" : "它會自己選下一題");
  put(
    "why",
    ready()
      ? "先示範動作，再切換下方環境。它會保留動作的意思，重新找出能達成的按鍵。"
      : "先找出最能區分方向的詞。每條軸要有至少兩次相符的觀察，才能開始推演。",
  );
  const list = $("history");
  list.replaceChildren();
  for (const row of memory.history.slice().reverse()) {
    const li = document.createElement("li");
    li.textContent = "第 " + row.clock + " 步　「" + row.word + "」對應 " + row.arrow;
    list.append(li);
  }
  if (!list.childElementCount) {
    const li = document.createElement("li");
    li.textContent = "尚無示範";
    list.append(li);
  }
}
function outline(rect, alarm = false) {
  const frame = $("box");
  frame.classList.toggle("lost", alarm);
  $("focus").setAttribute("visibility", rect && !alarm ? "visible" : "hidden");
  if (!rect) {
    frame.removeAttribute("d");
    return;
  }
  const [cx, cy, w, h] = rect.map((r) => r * 4),
    l = cx - w / 2 - 4,
    t = cy - h / 2 - 4,
    r = cx + w / 2 + 4,
    b = cy + h / 2 + 4;
  $("focus").setAttribute("cx", cx);
  $("focus").setAttribute("cy", cy);
  frame.setAttribute(
    "d",
    [
      "M",
      l + 11,
      t,
      "H",
      l,
      "V",
      t + 11,
      "M",
      r - 11,
      t,
      "H",
      r,
      "V",
      t + 11,
      "M",
      l,
      b - 11,
      "V",
      b,
      "H",
      l + 11,
      "M",
      r,
      b - 11,
      "V",
      b,
      "H",
      r - 11,
    ].join(" "),
  );
}
function trail(id, line) {
  let move = true,
    path = "";
  for (const p of line) {
    if (!p) {
      move = true;
      continue;
    }
    path += (move ? "M" : "L") + p[0] * 4 + " " + p[1] * 4;
    move = false;
  }
  $(id).setAttribute("d", path);
}
function desk(p = startPoint, tick = 0, hidden = false) {
  now = p;
  const data = renderMarker(now, tick, { hidden });
  g.putImageData(new ImageData(data, W, H), 0, 0);
  return data;
}
function stats(line = [], times = []) {
  const hits = line.filter(Boolean).length;
  put("found", line.length ? hits + " / " + line.length : "—");
  put("lost", line.length ? line.length - hits + " 幀" : "—");
  const v = times.slice().sort((a, b) => a - b);
  put("time", v.length ? (v[Math.floor(v.length / 2)] || 0).toFixed(2) + " ms" : "—");
}

function board(plan = null) {
  if (!state) return;
  const svg = $("model"),
    xy = ([x, y]) => [44 + 53 * x, 144 - 30 * y];
  svg.replaceChildren();
  const path = plan?.path ?? [];
  const lastPoint = path.at(-1),
    here = state.position;
  for (let i = 0; i <= 4; i++) {
    const x = 44 + i * 53,
      y = 24 + i * 30;
    shape(svg, "path", {
      d: "M44 " + y + "h212M" + x + " 24v120",
      fill: "none",
      stroke: "#c2d9cf",
      "stroke-width": 1.5,
    });
  }
  for (let i = 1; i < path.length; i++) {
    const [a, b] = xy(path[i - 1]),
      [c, d] = xy(path[i]);
    const wrap = Math.abs(c - a) > 53 || Math.abs(d - b) > 30;
    let course = "M" + a + " " + b + "L" + c + " " + d;
    if (wrap) {
      const ex = Math.sign(a - c) * 21,
        ey = Math.sign(b - d) * 16;
      course = "M" + a + " " + b + "l" + ex + " " + ey + "M" + c + " " + d + "l" + -ex + " " + -ey;
    }
    shape(svg, "path", {
      d: course,
      stroke: "#148261",
      "stroke-width": 4,
      fill: "none",
      "stroke-dasharray": wrap ? "4 4" : "none",
    });
  }
  for (let x = 0; x < 5; x++)
    for (let y = 0; y < 5; y++) {
      const [cx, cy] = xy([x, y]),
        at = x === here[0] && y === here[1];
      const visit = path.findIndex((p) => p[0] === x && p[1] === y);
      shape(svg, "circle", {
        cx,
        cy,
        r: at ? 9 : visit >= 0 ? 6 : 3.5,
        fill: at ? "#123f35" : visit >= 0 ? "#158463" : "#b2c8c0",
      });
      if (at) shape(svg, "circle", { cx, cy, r: 3, fill: "#b4ffd2" });
      if (lastPoint?.[0] === x && lastPoint?.[1] === y) {
        shape(svg, "circle", { cx, cy, r: 12, fill: "none", stroke: "#bb6f18", "stroke-width": "2.5" });
      }
    }
  const text =
    "目前 (" + here.join(", ") + ")" + (lastPoint ? "　預測 (" + lastPoint.join(", ") + ")" : "");
  put("position", text);
  svg.setAttribute("aria-label", text);
}
function renderPlan(answer = null) {
  board(answer);
  trial = answer?.trial ?? null;
  let recognized = "等待示範";
  if (answer) {
    if (answer.words?.length) {
      recognized = answer.words.join(" → ");
      if (answer.known?.length) recognized += "　「" + answer.known.join("、") + "」";
    } else recognized = answer.kind === "walk" ? "已完成模擬" : "暫不推演";
  }
  put("words", recognized);
  put(
    "forecast",
    answer
      ? (answer.retraced ? "回程吻合。" : "") + answer.text
      : "完成校正後，在上方移動標記，或按「示範轉角」。",
  );
  put(
    "terms",
    answer?.simulator_checked && !trial
      ? "已完成推演。本輪可用步數不足，請重新探索環境。"
      : "只在走完且預測相符後記住名字，不會控制實體裝置。",
  );
}
function sample(data) {
  const model = capture.model;
  const t = performance.now();
  const result = model.see(data);
  capture.times.push(performance.now() - t);
  capture.line.push(result.box ? result.box.slice(0, 2) : null);
  if (result.box) {
    capture.rect = result.box;
    flag("追蹤中");
  } else flag("失去目標", true);
  outline(capture.rect, !result.box);
  trail("trail", capture.line);
  stats(capture.line, capture.times);
}
function startCapture(data, rect, purpose, demo = false) {
  trial = null;
  last = null;
  const model = new Tracker($("adapt").checked);
  const seed = model.mark(data, rect);
  if (seed.contrast < 4) {
    flag("請重選", true);
    tell("圈選區域與背景差異太小。請選輪廓清楚的物件，包含一點邊緣。");
    return false;
  }
  capture = {
    model,
    rect: seed.box,
    line: [seed.box.slice(0, 2)],
    times: [],
    purpose,
    demo,
    word: memory?.ask?.word,
    sha: state.evidence_sha256,
  };
  flag("追蹤中");
  trail("trail", []);
  outline(seed.box);
  stats(capture.line, []);
  renderPlan();
  controls();
  return true;
}
function reset() {
  capture = null;
  pointer = null;
  waiting = null;
  last = null;
  aim = null;
  trial = null;
  $("name").value = "";
  trail("ghost", []);
  trail("trail", []);
  stats();
  renderPlan();
  flag("待命");
  if (!camera) {
    desk();
    outline(anchor(startPoint));
  } else outline(region);
  controls();
}
function suggest() {
  if (camera) {
    tell(
      !region
        ? "請先在畫面上拖出一個框，圈住輪廓清楚的物件。"
        : ready()
          ? "按「示範動作」後移動，再按「完成這段」。"
          : "先按示範方向，再把物件往你認定的「" +
            (memory?.ask?.word ?? "方向") +
            "」移動，最後按「完成這段」。",
    );
  } else if (ready()) {
    tell("拖曳標記或按「示範轉角」。也可聚焦畫面，用方向鍵移動，按 Enter 完成。");
  } else tell("按「讓它自己校正」，觀察它怎麼選問題、學會畫面方向。");
}
async function teach(c) {
  const note = await request({
    action: "vision",
    op: "teach",
    source: source(),
    sha256: c.sha,
    word: c.word,
    line: c.line,
  });
  if (note.kind !== "observed") {
    tell(note.text);
    flag("未記住", true);
    return false;
  }
  if (!camera) stale = false;
  paintMemory();
  flag("記下方向");
  tell(note.text + " " + memory.text);
  return true;
}
async function predict() {
  const record = last;
  if (!record || record.source !== source()) return;
  const data = { source: record.source, sha256: state.evidence_sha256, line: record.line };
  const answer = await request(
    record.back
      ? { ...data, action: "retrace", back: record.back }
      : { ...data, action: "vision", op: "interpret" },
  );
  if (last !== record) return;
  renderPlan(answer);
  if (answer.trial) {
    flag("已推演");
    tell(
      (answer.retraced ? "回程吻合。" : "") +
        "我看到了「" +
        answer.words.join("、") +
        "」。請確認下方的模擬路徑。",
    );
  } else {
    flag(answer.simulator_checked ? "僅預測" : "暫停", !answer.simulator_checked);
    tell(answer.text);
  }
}
async function complete() {
  const c = capture;
  if (!c) return;
  capture = null;
  pointer = null;
  if (camera) region = c.rect;
  if (c.line.length < 3) {
    flag("太短", true);
    tell("請移動一段距離再完成。");
    return;
  }
  if (c.purpose === "teach") {
    if (await teach(c)) {
      if (ready()) suggest();
      else if (camera) tell("下一題是「" + memory.ask.word + "」。確認物件仍在框內，再按方向示範。");
    }
    return;
  }
  if (c.line.includes(null)) {
    waiting = null;
    trail("ghost", []);
    flag("失去目標", true);
    tell("有影格失去目標，不連接缺失的軌跡。請重新示範。");
    renderPlan({ text: "沒有連續觀察到同一條路。本次未交給模擬器。" });
    return;
  }
  if (waiting) {
    last = { line: waiting.line, back: c.line, source: source() };
    waiting = null;
  } else if ($("paired").checked) {
    waiting = { line: c.line, demo: c.demo };
    trail("ghost", c.line);
    flag("等候回程");
    tell(
      "再從終點沿原路返回。" +
        (c.demo
          ? "按「示範回程」繼續。"
          : camera
            ? "確認物件位置後按「錄製回程座標」。"
            : "從目前位置往回拖曳或用方向鍵示範。"),
    );
    return;
  } else last = { line: c.line, source: source() };
  await predict();
}

async function demo(moves, purpose, hidden = false) {
  const back = !!waiting;
  const points = trajectory(orientation(), moves, back ? now : startPoint, 24, 12);
  const first = desk(points[0]);
  if (!startCapture(first, anchor(points[0]), purpose, true)) return;
  for (let i = 1; i < points.length; i++) {
    await delay(40);
    sample(desk(points[i], i, hidden && i >= 8 && i < 12));
  }
  await complete();
}
$("auto").onclick = () =>
  job(async () => {
    reset();
    const original = $("orientation").value;
    for (let i = 0; i < 7; i++) {
      const q = memory.ask;
      if (!q) throw Error("尚未學到方向詞，請先探索環形軌道。");
      tell("校正第 " + (i + 1) + " 題　它選了「" + q.word + "」，正在看標記怎麼移動。");
      await demo([q.effect], "teach");
      if (ready()) {
        try {
          localStorage.setItem("tfcd-desk-basis", original);
        } catch {}
        flag("已校正");
        suggest();
        return;
      }
      await delay(200);
    }
    tell("方向尚未確認，請重新校正。");
  });
$("example").onclick = () =>
  job(async () => {
    reset();
    tell("觀察轉角的兩段移動。");
    await demo([1, 2], "gesture");
  });
$("hide").onclick = () =>
  job(async () => {
    reset();
    tell("中途讓目標消失四幀，檢查是否會暫停推演。");
    await demo([1, 2], "gesture", true);
  });
$("returnDemo").onclick = () =>
  job(async () => {
    tell("重新看一次回程，核對轉折和方向。");
    await demo([-2, -1], "gesture");
  });
$("orientation").onchange = () => {
  stale = true;
  reset();
  paintMemory();
  suggest();
};
$("clear").onclick = $("cancelReturn").onclick = () => {
  reset();
  suggest();
};
$("again").onclick = () =>
  job(async () => {
    if (!state.ready || state.trial_budget < 4) await train(state.name);
    await predict();
  });
$("domain").onchange = () =>
  job(async () => {
    const target = $("domain").value;
    tell("正在探索新環境。");
    await train(target);
    if (last) await predict();
    else {
      renderPlan();
      suggest();
    }
  });
$("walk").onclick = () =>
  job(async () => {
    const token = trial;
    if (!token) return;
    const label = $("name").value.trim();
    if (label && (state.words[label] || state.routines[label])) {
      problem("這個名字已經有意思了。請換一個名字，或留空只進行模擬。");
      return;
    }
    const answer = await request({ action: "walk", trial: token, label });
    $("name").value = "";
    renderPlan(answer);
    flag(answer.kind === "walk" ? "已走完" : "暫停", answer.kind !== "walk");
    tell(answer.text);
  });
function coordinates(e, edge = 0) {
  const r = canvas.getBoundingClientRect();
  return [
    constrain(Math.round(((e.clientX - r.left) * W) / r.width), edge, W - 1 - edge),
    constrain(Math.round(((e.clientY - r.top) * H) / r.height), edge, H - 1 - edge),
  ];
}
function rectangle([x, y], [a, b]) {
  return [(x + a) / 2, (y + b) / 2, Math.abs(x - a), Math.abs(y - b)];
}
function moveMarker(p) {
  if (!capture || camera) return;
  const [x, y] = now,
    u = p[0] - x,
    v = p[1] - y;
  const n = Math.ceil(Math.hypot(u, v) / 3);
  for (let i = 1; i <= n; i++) {
    if (capture.line.length >= 200) {
      reset();
      tell("這次示範太長，請縮短後再試。");
      return;
    }
    sample(desk([Math.round(x + (u * i) / n), Math.round(y + (v * i) / n)], capture.line.length));
  }
}
canvas.addEventListener("pointerdown", (e) => {
  if (busy || opening || !state || !e.isPrimary || e.button !== 0 || capture || aim) return;
  if (!camera && !ready()) {
    suggest();
    return;
  }
  if (!camera && waiting?.demo) return;
  e.preventDefault();
  canvas.setPointerCapture(e.pointerId);
  pointer = e.pointerId;
  if (camera) {
    aim = coordinates(e);
    region = null;
    outline(null);
    flag("框選中");
    controls();
    return;
  }
  const p = coordinates(e, 8);
  if (!waiting) reset();
  pointer = e.pointerId;
  startCapture(desk(p), anchor(p), "gesture");
  tell("拖出一到四段直線，放開結束。");
});
canvas.addEventListener("pointermove", (e) => {
  if (pointer !== e.pointerId) return;
  if (aim) outline(rectangle(aim, coordinates(e)));
  else if (capture && !camera) moveMarker(coordinates(e, 8));
});
canvas.addEventListener("pointerup", (e) => {
  if (pointer !== e.pointerId) return;
  pointer = null;
  if (aim) {
    const rect = rectangle(aim, coordinates(e));
    aim = null;
    if (rect[2] < 5 || rect[3] < 5) {
      flag("請重選", true);
      tell("框太小了。請重新拖曳，選取整個物件。");
      outline(null);
    } else {
      region = rect;
      outline(region);
      flag("已框選");
      if (!waiting) suggest();
    }
    controls();
    return;
  }
  if (capture && !camera) {
    moveMarker(coordinates(e, 8));
    if (capture) job(complete);
  }
});
canvas.addEventListener("pointercancel", () => {
  if (pointer !== null) {
    reset();
    suggest();
  }
});
canvas.addEventListener("keydown", (e) => {
  if (busy || camera || !ready() || pointer !== null || waiting?.demo) return;
  const t = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: 2, ArrowUp: -2 }[e.key];
  if (e.key === "Escape") {
    reset();
    suggest();
    return;
  }
  if (e.key === "Enter" && capture) {
    e.preventDefault();
    job(complete);
    return;
  }
  if (!t) return;
  e.preventDefault();
  if (!capture) {
    if (!waiting) reset();
    const point = now.slice();
    startCapture(desk(point), anchor(point), "gesture");
    tell("按方向鍵移動，每次 12 像素。按 Enter 完成，Esc 取消。");
  }
  const [u, v] = step(t, 12);
  moveMarker([constrain(now[0] + u, 8, W - 9), constrain(now[1] + v, 8, H - 9)]);
});

function cameraLoop(timestamp) {
  if (!camera) return;
  animation = requestAnimationFrame(cameraLoop);
  if (aim || video.readyState < 2 || previousTime === video.currentTime || timestamp - preview < 39)
    return;
  preview = timestamp;
  previousTime = video.currentTime;
  g.drawImage(video, 0, 0, W, H);
  if (capture) {
    sample(g.getImageData(0, 0, W, H).data);
    if (capture.line.length >= 200) job(complete);
  }
}
const feed = new CameraFeed(video, document, disconnect);
function shutdown() {
  cancelAnimationFrame(animation);
  feed.close();
  camera = null;
  opening = false;
  region = null;
  $("paired").checked = false;
  memory = null;
  reset();
  $("source").textContent = "桌面練習";
  $("stageTitle").textContent = "移動標記";
}
async function syncDesk() {
  while (busy) await delay(50);
  if (!camera && !opening)
    await job(async () => {
      await load();
      reset();
      suggest();
    });
}
function disconnect() {
  shutdown();
  syncDesk();
}
async function connect() {
  if (camera || opening) {
    disconnect();
    return;
  }
  if (document.hidden) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    problem("目前瀏覽器不支援鏡頭取樣。仍可使用桌面練習。");
    return;
  }
  opening = true;
  $("error").hidden = true;
  controls();
  try {
    const stream = await feed.open(navigator.mediaDevices);
    if (!stream || stream !== feed.stream) return;
    camera = stream;
    opening = false;
    preview = 0;
    previousTime = -1;
    $("paired").checked = true;
    reset();
    g.clearRect(0, 0, W, H);
    animation = requestAnimationFrame(cameraLoop);
    await job(async () => {
      await load();
      if (camera) suggest();
    });
  } catch (e) {
    shutdown();
    await syncDesk();
    problem("沒有開啟鏡頭，已回到桌面練習。鏡頭只會在你按下按鈕時要求許可。");
  }
}
function record(purpose) {
  if (!camera || !region || capture || busy || opening) return;
  const data = g.getImageData(0, 0, W, H).data;
  if (!waiting) reset();
  if (startCapture(data, region, purpose)) {
    tell(
      purpose === "teach"
        ? "請往你認定的「" + capture.word + "」移動，完成後按「完成這段」。"
        : "正在取樣。完成後請按「完成這段」。最多 200 幀。",
    );
  }
}
$("connect").onclick = (e) => {
  if (e.isTrusted) connect();
};
$("calibrate").onclick = () => record("teach");
$("record").onclick = $("returnCam").onclick = () => record("gesture");
$("finish").onclick = () => job(complete);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && (camera || opening)) disconnect();
});
window.addEventListener("pagehide", () => {
  if (camera || opening) shutdown();
});
$("refresh").onclick = () =>
  job(async () => {
    reset();
    await load();
    renderPlan();
    suggest();
  });
try {
  const value = localStorage.getItem("tfcd-desk-basis");
  if (["0", "1", "2", "3"].includes(value)) $("orientation").value = value;
} catch {}
desk();
outline(anchor(startPoint));
job(async () => {
  await load();
  renderPlan();
  suggest();
});
