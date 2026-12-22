"use strict";
const $ = (id) => document.getElementById(id);
const put = (id, s) => ($(id).textContent = s);
const all = (q) => Array.from(document.querySelectorAll(q));
const token = document.querySelector("meta[name=token]").content;
const labels = Object.fromEntries(all("[data-src]").map((b) => [b.dataset.src, b.textContent]));
const fmt = (i) => i.toLocaleString("zh-TW");
const pos = (n, j) => (n >> j) & 1;
const bits = (n) => [0, 1, 2].map((i) => pos(n, i)).join("");
const names = (m, channels) => channels.filter((_, i) => pos(m, i)).join("、");
const el = (tag, str = "", cls = "") => {
  let a = document.createElement(tag);
  a.className = cls;
  a.textContent = str;
  return a;
};
let f = null,
  sha = null,
  plan = null,
  busy = false,
  halted = false,
  broken = false,
  reveal = false;
const ids = ["A", "B", "C"];
const stepping = () => !$("halt").hidden;
const fieldName = () => f?.source ?? "lights";
const target = () => $("site").selectedIndex;
const currentRule = () => f.rules[target()];
function lock() {
  for (const b of all("input,select,button")) {
    b.disabled = b.id === "halt" ? halted : busy || ((!f || broken) && b.id !== "reopen");
  }
  if (!f || busy || broken) return;
  for (const b of all("#readers button")) b.disabled = f.end;
  const full = currentRule().code !== null,
    filled = f.words.length >= f.limit;
  $("keep").disabled = $("word").disabled = !full || filled;
  $("clear").disabled = !(f.steps || f.bench?.controls);
  $("commit").disabled = !plan?.token;
}
function resetChoice() {
  $("proposal").hidden = true;
  plan = null;
}
function boards() {
  $("site").replaceChildren(...f.channels.map((c, i) => new Option(c, i, false, i === 2)));
  $("bits").replaceChildren(
    ...f.channels.map((c, i) => {
      const b = el("label", c),
        menu = el("select");
      menu.append(new Option("未知", "?"), new Option("0", "0"), new Option("1", "1"));
      menu.value = "01?"[i];
      menu.onchange = () => ($("answer").hidden = true);
      b.append(menu);
      return b;
    }),
  );
  $("prompt").textContent = {
    lights: "只看到兩盞燈，能推算第三盞嗎？再試試只改一盞，看看誰會跟著變。",
    movement: "依照公開穿戴紀錄，一秒讀一次。哪個部位值得先看？同一套規律還成立嗎？",
    electric: "每分鐘從三個分電表中選擇讀值。可以猜中哪裡有用電嗎？缺失分鐘會跳過。",
  }[fieldName()];
  $("bench").hidden = !f.bench;
  $("word").value = "";
  reveal = false;
}
function plot() {
  $("reveal").setAttribute("aria-pressed", String(reveal));
  $("reveal").textContent = reveal ? "看原先推測" : "對照實際值";
  $("wrong").hidden = !reveal;
  const log = f.log;
  put(
    "range",
    log.length ? "第 " + fmt(f.steps - log.length + 1) + "–" + fmt(f.steps) + " 次" : "最近 12 次",
  );
  $("tracks").replaceChildren(
    ...f.channels.map((name, i) => {
      const row = el("div", "", "line");
      const channel = el("b", name === "熱水與空調" ? "熱／冷" : name.replace("洗衣區", "洗衣"));
      channel.title = name;
      row.append(channel);
      for (let j = 0; j < 12 - log.length; j++) row.append(el("span", "", "empty"));
      for (const a of log) {
        const measured = pos(a.mask, i),
          determined = pos(a.forced, i),
          val = pos(a.guess, i),
          y = pos(a.truth, i);
        const cls = measured ? "reading" : determined ? "lawValue" : "prediction";
        const bit = el("span", reveal ? y : val, cls + (reveal && val !== y ? " incorrect" : ""));
        bit.title =
          fmt(a.at) +
          " · " +
          name +
          " " +
          (measured ? "實測" : determined ? "依規律推測" : "推測") +
          val +
          (reveal ? "，實際" + y : "") +
          (a.gap ? "，分段起點" : "");
        bit.setAttribute("aria-label", bit.title);
        row.append(bit);
      }
      return row;
    }),
  );
  put(
    "explain",
    reveal
      ? "顯示評分用的實際值。橘色標出原本猜錯的位置，查看不會補教。"
      : f.end
        ? "已經讀到末筆有效紀錄。"
        : f.steps
          ? "從左到右是過去到現在。亮圈標出下次要讀的位置，圈下是累積讀取次數。"
          : "亮圈標出下次要讀的位置。按「讀到規律改變」會在首次採納或撤回規律時暫停。",
  );
}
function ports() {
  const n = f.next;
  put("progress", fmt(f.steps));
  put("checks", fmt(f.total));
  put("miss", fmt(f.errors));
  put("request", n ? "下次讀 " + n.need.join("、") : "已讀完紀錄");
  put("kind", n ? { joint: "一起讀三路", single: "只讀一路", pair: "讀兩路" }[n.kind] : "已結束");
  $("ports").replaceChildren(
    ...f.channels.map((c, i) => {
      const active = n?.need.includes(c);
      const port = el("div", "", "port" + (active ? " on" : ""));
      port.append(
        el("i"),
        el("b", c),
        el("span", n ? (active ? "要讀" : "先不讀") : "結束"),
        el("small", fmt(f.counts[i]) + " 次"),
      );
      return port;
    }),
  );
  plot();
}
function lesson() {
  const r = currentRule(),
    active = r.code !== null,
    k = r.rows.filter((v) => v && v[1] !== v[2]).length;
  $("active").parentElement.parentElement.classList.toggle("live", active);
  put(
    "active",
    active
      ? r.depends.length
        ? "可由 " + r.depends.join("、") + " 推算"
        : "目前看到固定值"
      : "已核對 " + k + " / 4 組",
  );
  put("tally", "採用 " + fmt(r.enabled) + " 次 · 撤回 " + fmt(r.retired) + " 次");
  put("left", r.inputs[0]);
  put("right", r.inputs[1]);
  put("output", r.target);
  $("examples").replaceChildren(
    ...[0, 2, 1, 3].map((j) => {
      const tr = el("tr"),
        w = r.rows[j],
        checked = w && w[1] !== w[2];
      tr.append(
        el("td", pos(j, 0)),
        el("td", pos(j, 1)),
        el("td", w ? w[0] : "—", checked ? "confirmed" : ""),
        el("td", w ? (checked ? fmt(w[1]) + "、" + fmt(w[2]) : fmt(w[1]) + " · 待核對") : "—"),
      );
      return tr;
    }),
  );
  put(
    "hint",
    f.words.length >= f.limit
      ? "名稱已滿。忘記舊名稱後可再記。"
      : !active
        ? "學會以後，才能記住這條規律。"
        : "可用中文、英文和數字，開頭不能是數字，限 12 字。",
  );
  const unseen = 3 * f.steps - f.counts.reduce((a, b) => a + b, 0);
  put(
    "baseline",
    f.steps
      ? "沒讀的 " +
          fmt(unseen) +
          " 個值中，直接猜錯 " +
          fmt(f.baseline) +
          " 個，加入規律後錯 " +
          fmt(f.errors) +
          " 個。"
      : "等第一筆讀值，就可以比較加入規律前後的結果。",
  );
}
function library() {
  put("capacity", "已記住 " + f.words.length + " / " + f.limit);
  put(
    "dictionaryLead",
    f.words.length
      ? "按 " +
          f.channels.join("、") +
          " 的位置順序，對照「" +
          f.label +
          "」歷來所有完整抽驗。比對不會把舊規律教給新來源。"
      : "先在上方替學會的規律取名。再選另一份紀錄，讀一段後回來看它在哪裡失效。",
  );
  $("dictionary").replaceChildren(
    ...f.words.map((w) => {
      const area = el("article", "", "notion"),
        stem = el("div"),
        description = el("div", "", "description");
      stem.append(el("strong", w.name), el("small", labels[w.source] + " · 第 " + (w.site + 1) + " 路"));
      const matches =
        fmt(w.matching) + " / " + fmt(w.tested) + " 次相符，涵蓋 " + w.covered + " / 4 組。";
      description.append(el("b", w.tested ? matches : "還沒有完整抽驗。"));
      if (w.example !== null)
        description.append(
          el(
            "small",
            "反例之一為 " + bits(w.example) + "。共 " + fmt(w.conflicts) + " 次不符。",
            "trouble",
          ),
        );
      const rows = el("details");
      rows.append(el("summary", "查看命名時的實測"));
      for (const y of w.compatible) {
        const indices = [0, 1, 2].filter((i) => i !== w.site);
        const a = w.evidence[pos(y, indices[0]) + 2 * pos(y, indices[1])];
        rows.append(el("p", bits(y) + "　·　第 " + fmt(a[1]) + "、" + fmt(a[2]) + " 次"));
      }
      description.append(rows);
      const del = el("button", "忘記");
      del.setAttribute("aria-label", "忘記" + w.name);
      del.onclick = () => {
        if (confirm("忘記「" + w.name + "」？實測紀錄會保留。")) send("forget", { word: w.name });
      };
      area.append(stem, description, del);
      return area;
    }),
  );
}
function proposals(p) {
  if (!p) return;
  $("proposal").hidden = false;
  $("agree").hidden = p.status !== "ready";
  if (p.status !== "ready") {
    put("intent", p.text);
    put("forecast", "");
    return;
  }
  plan = p;
  const why = p.goal ? "讓 " + ids[p.goal[0]] + (p.goal[1] ? " 亮" : " 熄") : "辨別輸出";
  put("intent", why + "　·　先還原 " + bits(p.start) + "，再改 " + ids[p.press]);
  const predictions = p.hypotheses.map((h, j) => "若輸出為 " + h + "，預期 " + bits(p.outcomes[j]));
  put("forecast", predictions.join("。") + "。起點和結果各實測三個值，起點不符就不按。");
}
function stage() {
  const b = f.bench;
  if (!b) return;
  put("possible", b.possible.join("、") || "證據不足");
  put("remaining", b.remaining.join("、") || (b.after ? "待重新核對" : "證據不足"));
  put(
    "bill",
    "另計 " +
      fmt(b.trials) +
      " 次還原、" +
      fmt(b.presses) +
      " 次試按，共讀 " +
      fmt(b.verified) +
      " 個值。修正或暫停 " +
      fmt(b.revised) +
      " 次。",
  );
  put("controls", "改動 " + fmt(b.controls) + " 次");
  $("prior").hidden = !b.revisions.length;
  $("mistakes").replaceChildren(
    ...b.revisions.map((r) => {
      const action =
        r.after === null
          ? "沒能還原 " + bits(r.base) + "，讀到 " + bits(r.before) + "，沒有試按"
          : bits(r.before) + " → 改 " + ids[r.site] + " → " + bits(r.after);
      const before = r.previous.join("、"),
        after = r.remaining.join("、");
      return el(
        "p",
        "第 " +
          fmt(r.trial) +
          " 次試驗（觀察 " +
          fmt(r.at) +
          " 次後）　" +
          action +
          "。原有 " +
          before +
          "，" +
          (after ? "改判為 " + after : "暫停判斷") +
          "。",
      );
    }),
  );
  const result = b.latest;
  $("finding").hidden = !result;
  if (!result) return;
  const g = result.goal;
  const title = {
    reduced: "縮小了範圍",
    confirmed: "符合預期",
    replaced: "舊接線解釋不了這次結果，已改判",
    suspended:
      result.after === null ? "找不到預期起點，先停用接線判斷" : "沒有符合結果的接線，先停用判斷",
  };
  $("finding").classList.toggle("changed", ["replaced", "suspended"].includes(result.effect));
  put("verdict", "上一次試驗　·　" + title[result.effect]);
  const effect =
    result.after === null
      ? "原訂 " + bits(result.base) + "，實測 " + bits(result.before) + "，沒有試按。"
      : bits(result.before) + " → 改 " + ids[result.site] + " → " + bits(result.after) + "。";
  const goal =
    g && result.after !== null
      ? "目標讓 " + ids[g[0]] + (g[1] ? " 亮" : " 熄") + (result.success ? "，達成。" : "，沒有達成。")
      : "";
  const old = result.previous.join("、"),
    current = result.remaining.join("、");
  put(
    "result",
    effect +
      goal +
      (old === current
        ? "當時候選仍為 " + old + "。"
        : current
          ? "當時候選由 " + old + " 變為 " + current + "。"
          : "原有 " + old + "，需重新觀察。"),
  );
}
function display(data) {
  const switched = f?.source !== data.field.source;
  f = data.field;
  sha = data.sha256;
  if (switched) boards();
  const last = f.log.at(-1);
  const changed = data.elapsed ? last?.promoted || last?.lost : 0;
  const focus =
    changed || (switched && f.rules.reduce((m, r, i) => (r.code === null ? m : m | (1 << i)), 0));
  if (focus && !pos(focus, target()) && !$("word").value)
    $("site").selectedIndex = f.channels.findIndex((_, i) => pos(focus, i));
  for (const b of all("[data-src]")) b.setAttribute("aria-pressed", String(b.dataset.src === f.source));
  $("answer").hidden = !data.question;
  if (data.question) put("answer", data.question.text);
  put("digest", "本機記憶　·　" + sha.slice(0, 12));
  ports();
  lesson();
  stage();
  library();
  proposals(data.plan);
}
function progress(n, stop) {
  let parts = ["本次讀取 " + fmt(n) + " 次"];
  const a = f.log.at(-1);
  if (a?.promoted) parts.push("已採用 " + names(a.promoted, f.channels) + " 的規律");
  if (a?.lost) parts.push("已撤回 " + names(a.lost, f.channels) + " 的規律");
  if (f.end) parts.push("已結束");
  else if (halted) parts.push("已暫停");
  else if (stop && !a?.promoted && !a?.lost)
    parts.push(n >= 2048 ? "達到本次 2,048 次上限" : "尋找下一次改變…");
  return parts.join("　·　");
}
function note(op, d) {
  if (d.plan) return d.plan.status === "ready" ? "已設計試驗。請先核對預測，再確認試按。" : d.plan.text;
  return {
    open: f.steps ? f.summary : "已就緒。從「讀一次」開始，或直接讀到學會第一條規律。",
    name: "已記住名稱。切換資料後也可以回來比較。",
    forget: "已忘記名稱，保留原有實測。",
    clear: "這組觀察和從它學到的名稱已清除。",
    if: "已用現有規律推算，記憶不變。",
    test: $("verdict").textContent,
    cancel: "已取消試驗，沒有試按。",
    redirect: "輸出已暗中改接，先前的接線判斷可能已過期。",
    reverse: "亮暗已暗中反轉，先前的規律可能已過期。",
  }[op];
}
async function send(op, extra = {}, source = fieldName()) {
  if (busy || (broken && op !== "open")) return;
  busy = true;
  halted = false;
  resetChoice();
  $("notice").hidden = true;
  const loop = op === "read" && extra.stop;
  $("halt").hidden = !loop;
  $("run").hidden = loop;
  lock();
  let n = 0;
  try {
    do {
      const req = { action: "joint", source, op, ...extra };
      if (op !== "open") req.sha256 = sha;
      const response = await fetch("/api", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Lab": token },
        body: JSON.stringify(req),
        cache: "no-store",
      });
      if (!response.ok) {
        if (response.status === 503) throw Error("存檔狀態不確定。請關閉服務再重開，核對保存的進度。");
        throw Error("操作未完成。記憶或試驗可能已更新，請按「重讀記憶」後再試。");
      }
      const d = await response.json();
      if (d.physical_authority !== false || d.field?.source !== source)
        throw Error("無法確認來源或操作範圍。");
      broken = false;
      n += d.elapsed;
      display(d);
      if (op === "name") $("word").value = "";
      if (op === "clear") {
        $("word").value = "";
        reveal = false;
        plot();
      }
      const a = f.log.at(-1);
      put("message", op === "read" ? progress(n, loop) : note(op, d));
      if (!loop || !d.elapsed || f.end || a?.promoted || a?.lost || n >= 2048 || halted) break;
    } while (true);
  } catch (error) {
    broken = true;
    resetChoice();
    $("notice").hidden = false;
    put("notice", error instanceof TypeError ? "連線中斷，請重讀記憶核對最近一次操作。" : error.message);
    put("message", "先核對本機狀態，再繼續。");
    $("notice").scrollIntoView({ block: "nearest" });
  } finally {
    busy = false;
    $("halt").hidden = true;
    $("run").hidden = false;
    lock();
  }
}
for (const b of all("[data-src]")) b.onclick = () => send("open", {}, b.dataset.src);
$("reopen").onclick = () => send("open");
$("one").onclick = () => send("read", { steps: 1, stop: false });
$("cycle").onclick = () => send("read", { steps: 12, stop: false });
$("run").onclick = () => send("read", { steps: 64, stop: true });
function pause() {
  if (stepping()) {
    halted = true;
    lock();
  }
}
$("halt").onclick = pause;
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
$("site").onchange = () => {
  lesson();
  lock();
};
$("reveal").onclick = () => {
  reveal = !reveal;
  plot();
};
$("teach").onsubmit = (e) => {
  e.preventDefault();
  const word = $("word").value.trim();
  if (!/^[一-鿿a-zA-Z][一-鿿a-zA-Z0-9]{0,11}$/u.test(word) || f.words.some((w) => w.name === word)) {
    put("hint", "請換個尚未使用的名稱，以中文或英文開頭，最多 12 個中文字、英文字母或數字。");
    return;
  }
  send("name", { word, site: target() });
};
$("ifForm").onsubmit = (e) => {
  e.preventDefault();
  send("if", {
    question: all("#bits select")
      .map((s) => s.value)
      .join(""),
  });
};
$("diagnose").onclick = () => send("prepare", { goal: null });
$("reach").onclick = () =>
  send("prepare", { goal: [$("target").selectedIndex, Number($("goal").value)] });
$("commit").onclick = () => {
  if (plan?.token) send("test", { token: plan.token });
};
$("cancel").onclick = () => send("cancel");
for (const k of ["target", "goal"])
  $(k).onchange = () => {
    if (!$("proposal").hidden) send("cancel");
  };
for (const k of ["redirect", "reverse"]) $(k).onclick = () => send(k);
$("clear").onclick = () => {
  if (confirm("清除「" + f.label + "」的觀測、試驗和由它命名的規律？其他來源會保留。"))
    send("clear", { confirm: "清除這組觀測" });
};
send("open");
