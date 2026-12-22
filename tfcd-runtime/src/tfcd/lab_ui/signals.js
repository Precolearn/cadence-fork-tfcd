"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector("meta[name=token]").content;
const write = (id, value) => {
  $(id).textContent = value;
};
const make = (tag, label, cls = "") => {
  const el = document.createElement(tag);
  el.textContent = label;
  el.className = cls;
  return el;
};
let state = null,
  busy = false,
  running = false,
  processing = false,
  reading = false,
  failed = false,
  stage = 0,
  loaded = null,
  offset = 0,
  position = 0,
  selectedWord = "";
const sites = ["軀幹", "手臂", "腿部"];
function attention(text) {
  $("alert").hidden = !text;
  write("alert", text);
}
function feedback(msg) {
  write("feedback", msg);
}
function resetLog() {
  $("chat").replaceChildren(make("p", "詢問下一次變化，或選擇一個問題回看當時的判斷。"));
  $("chat").dataset.used = "";
}
function note(text, cls = "") {
  const feed = $("chat");
  if (!feed.dataset.used) feed.replaceChildren();
  feed.dataset.used = "true";
  feed.append(make("p", text, cls));
  while (feed.children.length > 20) feed.firstElementChild.remove();
  feed.scrollTop = feed.scrollHeight;
}

function condition() {
  const wait = busy || reading || processing,
    blocked = !state || failed;
  $("reload").disabled = wait;
  $("choose").disabled = wait || blocked || !!state?.pending;
  $("scale").disabled = wait || blocked || !!state?.initialized;
  $("continue").disabled =
    wait || blocked || position > 0 || !state?.initialized || state.through_ns === "-1";
  $("run").disabled =
    !running && (wait || !loaded || offset >= loaded.total || blocked || !!state?.pending);
  $("run").setAttribute("aria-pressed", String(running));
  write("run", running ? "暫停" : position ? "繼續觀察" : "開始觀察");
  for (const el of document.querySelectorAll(
    "#items button,.shortcuts button,#talk button,#talk input,#answer input,#answer button,#waiting,#forget button,#forget input",
  )) {
    el.disabled = wait || blocked;
  }
  for (const el of document.querySelectorAll("#words button,#remove"))
    el.disabled = wait || blocked || !!state?.pending;
  $("wipe").disabled = wait || blocked || $("confirm").value !== "清除我的觀測";
  $("example").disabled = wait || blocked || !!state?.pending;
}

function trace() {
  const panel = state.track,
    f = panel.forecast;
  write("forecast", panel.statement);
  write("explain", panel.reason);
  write("strength", f?.supported != null ? "有歷史支持" : f?.guess != null ? "尚待觀察" : "待確認");
  write("stateName", "最近狀態　" + panel.current_text);
  write("branch", (f?.branches ?? 0) + " 條啟用規則");
  const graph = $("view");
  const legend = make("b", "");
  sites.forEach((x) => legend.append(make("span", x)));
  graph.replaceChildren(legend);
  for (let i = -12; i < 0; i++) {
    const item = panel.recent[i + panel.recent.length];
    const column = make("span", "", item?.start ? "joint" : "");
    if (item) column.title = "第 " + item.second + " 秒 · " + item.name;
    if (item && i === -1) column.classList.add("current");
    for (let p = 0; p < 3; p++) column.append(make("i", "", item && item.mask & (1 << p) ? "lit" : ""));
    graph.append(column);
  }
  graph.setAttribute(
    "aria-label",
    "最近組合依序為" + (panel.recent.map((x) => x.name).join("，") || "尚無紀錄"),
  );
}

function reveal() {
  const p = state.entry;
  const waiting = !!state.pending,
    here = waiting && state.pending.question === p?.question;
  $("answer").hidden = !here;
  $("waiting").hidden = !waiting || here;
  $("evidence").hidden = !p;
  $("levels").hidden = !p;
  write("badge", p ? (p.closed ? (p.word ? "已教過" : "略過") : "待回答") : "還沒提問");
  write("when", p ? "第 " + p.session + " 段 · 累計 " + p.second + " 秒" : "");
  write(
    "lessonHead",
    p
      ? p.word
        ? "記住了「" + p.word + "」"
        : p.closed
          ? "這次沒有取名"
          : "最近五秒是在做什麼？"
      : state.seconds
        ? "繼續觀察"
        : "先選一份觀測檔",
  );
  write(
    "lessonText",
    p
      ? p.original + (p.closed ? " " + p.change : "")
      : "系統會從最近五秒的活動幅度、差異和穩定度選擇問題。你也可以跳過。",
  );
  const scale = state.scale === "raw" ? 128 : 512;
  $("levels").replaceChildren();
  if (p) {
    p.amplitudes.forEach((v, j) => {
      const row = make("span", sites[j] + (scale === 128 ? " m/s²" : " 比值"));
      row.append(make("b", (v / scale).toFixed(2)));
      $("levels").append(row);
    });
    write(
      "proof",
      p.why +
        " 等待 " +
        p.choice.wait +
        " 秒後，分數 " +
        p.choice.score +
        " 達到門檻 " +
        p.choice.price +
        "。",
    );
    write("replay", p.after ? "教完重看時，" + p.after : "這次沒有新的示範。");
    write("current", "現在重看時，" + p.today + (p.review ? " 這一段是複習。" : ""));
  }
  write("budget", "已用 " + state.spent + " 次提問機會，尚有 " + state.credit + " 次。");
}

function render() {
  write("elapsed", state.seconds.toLocaleString("zh-TW"));
  write("taught", state.lessons);
  write("version", "本機記憶　" + state.sha256.slice(0, 16));
  if (state.initialized) $("scale").value = state.scale;
  if (!state.initialized) {
    $("scale").value = "raw";
    $("continue").value = "fresh";
  }
  trace();
  reveal();
  const box = $("items"),
    scroll = box.scrollTop;
  box.replaceChildren();
  for (const e of state.history) {
    const b = make("button", "");
    b.setAttribute("aria-current", String(e.tick === state.entry?.question));
    b.append(
      make("span", e.second + " 秒"),
      make("span", e.word || (e.open ? "待回答" : "略過")),
      make("small", "第 " + e.session + " 段"),
    );
    b.onclick = async () => {
      if (await request("read", { tick: e.tick })) note("已選累計第 " + e.second + " 秒。", "notice");
    };
    box.append(b);
  }
  if (!state.history.length) box.append(make("p", "有提問後，可以在這裡選一筆回想。"));
  box.scrollTop = scroll;
  $("forget").hidden = !state.initialized;
  $("words").replaceChildren();
  $("confirmWord").hidden = true;
  selectedWord = "";
  $("confirm").value = "";
  for (const [w, n] of Object.entries(state.counts)) {
    const b = make("button", w + " · " + n);
    b.onclick = () => {
      selectedWord = w;
      write("forgotten", "要忘記「" + w + "」的 " + n + " 筆示範，並清除最近問答嗎？");
      $("confirmWord").hidden = false;
    };
    $("words").append(b);
  }
  condition();
}

async function request(op, extra = {}) {
  if (busy || (failed && op !== "open")) return false;
  busy = true;
  condition();
  const input = op === "input",
    data = { action: input ? "samples" : "sensor", op, ...extra };
  if (op !== "open") data.sha256 = state.sha256;
  const cancel = new AbortController(),
    timeout = setTimeout(() => cancel.abort(), 15000);
  try {
    const r = await fetch(input ? "/samples" : "/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Lab": token },
      body: JSON.stringify(data),
      signal: cancel.signal,
    });
    if (!r.ok)
      throw Error(
        r.status === 400
          ? input
            ? "本段未通過檢查，請確認欄位、數值、時間連續性與記憶版本。"
            : "記憶可能已更新，或輸入不符合要求。"
          : "本機服務未完成寫入。",
      );
    const update = await r.json();
    if (update.physical_authority !== false || !update.sha256) throw Error("回傳格式異常。");
    const was = state?.pending?.question;
    state = update;
    if (was !== state.pending?.question) $("word").value = "";
    failed = false;
    attention("");
    render();
    if (op === "say") {
      note(extra.text, "user");
      note(state.answer);
    }
    if (op === "answer")
      feedback(loaded && offset < loaded.total ? "回答已保存。按「繼續觀察」接著看。" : "回答已保存。");
    if (op === "open" || op === "forget" || op === "clear") resetLog();
    if (op === "open")
      feedback(
        state.pending
          ? "先回答上次留下的問題，再選擇檔案。"
          : "每讀滿一分鐘多一次機會。開始讀取後，遇到問題會暫停。",
      );
    return true;
  } catch (e) {
    failed = true;
    running = false;
    attention(
      (e.name === "AbortError"
        ? "等候回覆超時。"
        : e instanceof TypeError
          ? "無法連到本機。"
          : e.message) + " 請重新讀取並核對已保存的進度。",
    );
    return false;
  } finally {
    clearTimeout(timeout);
    busy = false;
    condition();
  }
}

async function* fileLines(file) {
  const reader = file
    .stream()
    .pipeThrough(new TextDecoderStream("utf-8", { fatal: true }))
    .getReader();
  let tail = "";
  try {
    for (;;) {
      const r = await reader.read();
      if (r.done) break;
      const rows = (tail + r.value).split("\n");
      tail = rows.pop();
      if (tail.length > 2049) throw Error("有一行超過 2,048 位元組。");
      for (const s of rows) yield s.replace(/\r$/, "");
    }
    if (tail.length) yield tail.replace(/\r$/, "");
  } finally {
    await reader.cancel();
  }
}
function progress() {
  const total = loaded?.total ?? 0;
  $("position").max = total || 1;
  $("position").value = offset;
  write("progressText", offset / 25 + " / " + total / 25 + " 秒");
}
function clearFile() {
  if (loaded?.it) loaded.it.return().catch(() => {});
  loaded = null;
  offset = 0;
  position = 0;
  $("file").value = "";
  write("picked", "尚未選擇檔案");
  $("continue").value = "fresh";
  $("confirmWord").hidden = true;
  selectedWord = "";
  progress();
}
function checkLine(line, last) {
  if (line.length > 2048 || !line.trim() || new TextEncoder().encode(line).length > 2048)
    throw Error("請每行只放一個 JSON 物件，最多 2,048 位元組。");
  const stamp = /"at_ns"\s*:\s*(\d+)\s*[,}]/.exec(line);
  if (!stamp) throw Error("缺少整數奈秒 at_ns。");
  const n = BigInt(stamp[1]);
  if (n <= last || n >= 9223372036854775808n) throw Error("時間戳必須嚴格遞增且低於 2⁶³。");
  let row;
  try {
    row = JSON.parse(line);
  } catch {
    throw Error("JSON 格式錯誤。");
  }
  if (
    !row ||
    Object.keys(row).length !== 4 ||
    !Number.isInteger(row.at_ns) ||
    line.split(":").length !== 5
  )
    throw Error("請確認四個資料欄位。");
  for (const name of ["torso", "arm", "leg"]) {
    const v = row[name];
    if (!Array.isArray(v) || v.length !== 3 || v.some((x) => !Number.isFinite(x) || Math.abs(x) > 156))
      throw Error("每個部位需三個介於 −156 與 156 的值。");
  }
  return n;
}
async function prepare(f) {
  if (reading || busy || processing || !f || !state || state.pending || failed) return;
  clearFile();
  attention("");
  reading = true;
  condition();
  let n = 0,
    last = -1n,
    found = -1;
  try {
    feedback("正在本頁檢查內容，還沒寫入記憶。");
    for await (const line of fileLines(f)) {
      const stamp = checkLine(line, last);
      if (last >= 0n && (stamp - last < 32000000n || stamp - last > 48000000n) && n % 25)
        throw Error("未滿一秒便發生時間中斷，請分檔或用命令列串流。");
      n++;
      last = stamp;
      if (stamp.toString() === state.through_ns) found = n;
    }
    if (n < 25) throw Error("至少需要一個整秒。");
    loaded = { file: f, total: n - (n % 25), tail: n % 25, found, it: null };
    write("picked", f.name);
    $("continue").value = found > 0 && found % 25 === 0 ? "resume" : "fresh";
    if ($("continue").value === "resume") offset = found;
    progress();
    feedback(
      (offset === loaded.total
        ? "時間戳已到本檔結尾。若要再讀一遍，請選「從頭讀新段」。"
        : offset
          ? "檔內有相同時間戳，請核實是原檔後再接續。"
          : "按「開始觀察」從檔首讀一段。") +
        (n % 25 ? " 尾端不足一秒的 " + (n % 25) + " 行將略過。" : "") +
        (state.initialized ? " 既有示範會保留。" : ""),
    );
  } catch (e) {
    attention("讀取第 " + (n + 1) + " 行附近時停止。" + e.message);
    feedback("沒有匯入這份檔案。");
    clearFile();
  } finally {
    reading = false;
    condition();
  }
}
function pause() {
  stage++;
  running = false;
  feedback(busy ? "送出的這段完成後暫停。" : "已暫停。上一次完成的進度已保存。");
  condition();
}
async function run() {
  if (running) {
    pause();
    return;
  }
  if (
    !loaded ||
    busy ||
    failed ||
    processing ||
    reading ||
    !state ||
    state.pending ||
    offset >= loaded.total
  )
    return;
  const resume = $("continue").value === "resume";
  if (!position && resume && (loaded.found < 1 || loaded.found % 25 !== 0)) {
    attention("沒有在整秒結尾找到上次時間戳。請核對檔案。若確定是另一段，可選「從頭讀新段」。");
    return;
  }
  running = true;
  processing = true;
  const id = ++stage;
  attention("");
  condition();
  try {
    if (!loaded.it) {
      loaded.it = fileLines(loaded.file);
      if (resume) {
        feedback("正在尋找上次的時間戳。");
        for (let k = 0; k < loaded.found; k++) {
          if (!running || id !== stage || document.hidden) {
            await loaded.it.return();
            loaded.it = null;
            feedback("已暫停，尚未寫入新資料。");
            return;
          }
          if ((await loaded.it.next()).done) throw Error("找不到可接續的部分。");
        }
        offset = loaded.found;
        progress();
      }
    }
    while (offset < loaded.total && running && id === stage && !state.pending) {
      if (document.hidden) {
        pause();
        break;
      }
      const lines = [],
        size = Math.min(loaded.total - offset, 125);
      for (let i = 0; i < size; i++) {
        const r = await loaded.it.next();
        if (r.done) throw Error("檔案在讀取期間改變。");
        lines.push(r.value);
      }
      if (id !== stage || !running) {
        await loaded.it.return();
        loaded.it = null;
        if (position > 0) {
          loaded.found = offset;
          $("continue").value = "resume";
        }
        return;
      }
      feedback("正在讀取，每次至多五秒。可以隨時暫停。");
      const ok = await request("input", {
        start: !resume && !position,
        scale: $("scale").value,
        lines: lines.join("\n"),
      });
      if (!ok) return;
      offset += size;
      position += size;
      progress();
      if (offset < loaded.total && !state.pending && running)
        await new Promise((resolve) => setTimeout(resolve, 95));
    }
    if (state.pending) feedback("有一筆待回答。請取名或跳過，進度已保存。");
    else if (offset >= loaded.total) feedback("已讀到本檔最後一個整秒。請選擇下一份檔案。");
    else feedback("已暫停，完成的進度已保存。");
  } catch (e) {
    attention("讀取中斷。" + e.message + " 請重新選擇原檔，再接續已保存的位置。");
    clearFile();
  } finally {
    running = false;
    processing = false;
    condition();
  }
}

async function ask(text) {
  const q = text.trim();
  if (!q || busy || processing || !state) return;
  if (await request("say", { tick: state.entry?.question ?? null, text: q })) $("q").value = "";
}
$("talk").onsubmit = (e) => {
  e.preventDefault();
  ask($("q").value);
};
for (const b of document.querySelectorAll(".shortcuts button")) b.onclick = () => ask(b.textContent);
$("answer").onsubmit = (e) => {
  e.preventDefault();
  if (state.pending) request("answer", { tick: state.pending.question, word: $("word").value.trim() });
};
$("pass").onclick = () => request("answer", { tick: state.pending.question, word: null });
$("waiting").onclick = () => request("read", { tick: state.pending.question });
$("choose").onclick = () => {
  $("file").value = "";
  $("file").click();
};
$("file").onchange = (e) => prepare(e.target.files[0]);
$("continue").onchange = () => {
  if (!loaded || position || processing || busy || reading) return;
  if (loaded.it) loaded.it.return().catch(() => {});
  loaded.it = null;
  const resume = $("continue").value === "resume";
  const found = loaded.found > 0 && loaded.found % 25 === 0;
  offset = resume && found ? loaded.found : 0;
  attention("");
  feedback(
    !resume
      ? "將從檔首新增一段，重複的資料也會再次學習。"
      : !found
        ? "沒有在整秒結尾找到上次時間戳，無法接續。"
        : offset === loaded.total
          ? "上次的時間戳已在本檔結尾。"
          : "時間戳相符。請核實選的是原檔。",
  );
  progress();
  condition();
};
$("reload").onclick = () => {
  clearFile();
  request("open");
};
$("run").onclick = run;
$("cancel").onclick = () => {
  $("confirmWord").hidden = true;
  selectedWord = "";
};
$("remove").onclick = async () => {
  if (selectedWord && (await request("forget", { word: selectedWord })))
    feedback("已忘記選取的詞，並清除最近的問答。");
};
$("confirm").oninput = condition;
$("erase").onsubmit = async (e) => {
  e.preventDefault();
  if (
    $("confirm").value === "清除我的觀測" &&
    (await request("clear", { confirmation: $("confirm").value }))
  ) {
    clearFile();
    condition();
    feedback("已清除本機目前的個人觀測。");
  }
};
$("example").onclick = () => {
  const lines = [];
  for (let i = 0; i < 3750; i++) {
    const mask = [0, 1, 2, 1][Math.floor(i / 250) % 4];
    const xyz = (p) => [mask & p ? (i % 2 ? -2 : 2) : 0, 0, 9.8];
    lines.push(JSON.stringify({ at_ns: i * 40000000, torso: xyz(1), arm: xyz(2), leg: xyz(4) }) + "\n");
  }
  $("format").open = false;
  prepare(new File(lines, "練習觀測－合成資料.jsonl", { type: "application/x-ndjson" }));
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden && running) pause();
});
request("open");
