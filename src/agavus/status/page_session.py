"""The "Training session" section of the page: its CSS and JavaScript, spliced into PAGE.

Everything is drawn from `/api/live` with `textContent` or numbers only, so the untrusted
session file can never inject markup, and the chart is inline SVG with no external asset.
"""

SESSION_STYLE = r"""
.what { margin: 0 0 10px; color: var(--muted); font-size: .88rem; }
.session-head { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; margin: 0; }
.session-head .run { font-weight: 700; }
.stale { color: var(--bad); font-weight: 700; }
.message { margin: 10px 0; font-size: 1.4rem; font-weight: 700; line-height: 1.3; }
.message.failed { color: var(--bad); }
.bar { height: 28px; overflow: hidden; background: var(--grey-bg); border-radius: 14px; }
.bar-fill { height: 100%; background: var(--ok); transition: width .6s; }
.bar-label { margin: 6px 0 0; font-size: 1.15rem; font-weight: 700; }
.stepper {
  display: grid; gap: 6px; margin: 8px 0 14px; padding: 0; list-style: none;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr));
}
.step {
  display: grid; grid-template-columns: 26px 1fr; gap: 6px; padding: 6px 8px;
  border: 1px solid var(--line); border-radius: 6px;
}
.step.pending, .step.skipped { opacity: .7; }
.step.running { border-color: var(--ok); background: var(--ok-bg); opacity: 1; }
.step.failed { border-color: var(--bad); background: var(--bad-bg); }
.step .mark { font-weight: 700; text-align: center; }
.step.done .mark { color: var(--ok); }
.step.failed .mark { color: var(--bad); }
.step p { margin: 0; }
.step .detail { font: 12px/1.4 ui-monospace, Menlo, Consolas, monospace; word-break: break-word; }
.facts {
  display: grid; gap: 8px; margin: 10px 0;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
}
.fact { padding: 8px 10px; background: var(--grey-bg); border-radius: 6px; }
.fact b { display: block; font-size: 1.15rem; }
.fact span { color: var(--muted); font-size: .82rem; }
.chart svg { display: block; width: 100%; max-width: 680px; height: auto; }
.chart .axis { fill: var(--muted); font: 11px system-ui, sans-serif; }
.chart .frame { stroke: var(--line); stroke-width: 1; }
polyline.l-train { fill: none; stroke: #1f6feb; stroke-width: 2; }
polyline.l-valid { fill: none; stroke: #c2410c; stroke-width: 2; stroke-dasharray: 6 3; }
circle.l-train { fill: #1f6feb; }
circle.l-valid { fill: #c2410c; }
.legend { margin: 4px 0; font-size: .88rem; }
.legend .train { color: #1f6feb; font-weight: 700; }
.legend .valid { color: #c2410c; font-weight: 700; }
"""

SESSION_SCRIPT = r"""
const STALE_SECONDS = 120;
const SESSION_STATE = {
  running: ["Running", "ok"], waiting: ["Waiting", ""],
  complete: ["Finished", "ok"], failed: ["Failed", "bad"],
};
const MARK = { done: "✓", running: "●", pending: "○", skipped: "\u2013", failed: "✕" };
const STATUS_WORD = {
  done: "done", running: "in progress", pending: "not started yet", skipped: "skipped",
  failed: "failed",
};
const FACTS = [
  ["Loss", (t) => fixed(t.loss, 3),
    "How wrong the model still is on its training text. Lower is better."],
  ["Validation loss", (t) => fixed(t.validation_loss, 3),
    "The same error on text it never trained on."],
  ["Epoch", (t) => fixed(t.epoch, 2), "How many times it has seen the whole training set."],
  ["Learning rate", (t) => (isNum(t.learning_rate) ? String(t.learning_rate) : "—"),
    "How big each correction is."],
  ["Time per step", (t) => (isNum(t.seconds_per_step) ? t.seconds_per_step.toFixed(1) + " s" : "—"),
    "How long the GPU needs for one step."],
];
const isNum = (n) => typeof n === "number";
const fixed = (n, digits) => (isNum(n) ? n.toFixed(digits) : "—");
const money = (n) => (isNum(n) ? "R$ " + n.toFixed(2) : null);
function humanTime(seconds) {
  if (seconds < 60) return Math.round(seconds) + " s";
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? minutes + " min" : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}
function sessionAge(stamp) {
  const then = Date.parse(stamp || "");
  return Number.isNaN(then) ? null : Math.max(0, (Date.now() - then) / 1000);
}
function etaText(t, stale) {
  if (t.total_steps > 0 && t.step >= t.total_steps) return "all steps done";
  const left = isNum(t.eta_seconds) ? t.eta_seconds
    : isNum(t.seconds_per_step) ? (t.total_steps - t.step) * t.seconds_per_step : null;
  if (left === null) return "time left not known yet";
  const text = left < 60 ? "less than a minute left" : `about ${humanTime(left)} left`;
  return stale ? "last estimate: " + text : text;
}
function stageTime(stage) {
  const start = Date.parse(stage.started_at || "");
  const end = stage.finished_at ? Date.parse(stage.finished_at)
    : stage.status === "running" ? Date.now() : NaN;
  return Number.isNaN(start) || Number.isNaN(end)
    ? null : humanTime(Math.max(0, (end - start) / 1000));
}
function costLine(s) {
  const gpu = s.gpu || {};
  const spent = money(s.cost.charged_brl);
  const hours = isNum(s.cost.hours) ? ` for ${s.cost.hours.toFixed(2)} h of GPU time` : "";
  const parts = [spent ? `Spent so far: ${spent}${hours}` : "Spent so far: not known yet"];
  if (gpu.label || isNum(gpu.price_per_hour_brl)) {
    const price = isNum(gpu.price_per_hour_brl)
      ? ` at ${money(gpu.price_per_hour_brl)} per hour` : "";
    const state = gpu.instance_status ? ` (${gpu.instance_status})` : "";
    parts.push(`GPU: ${gpu.label || "rented GPU"}${price}${state}`);
  }
  return parts.join(" · ");
}
function progressBlock(s, stale) {
  const t = s.training;
  const settled = s.stages.filter((x) => x.status === "done" || x.status === "skipped").length;
  const ratio = t && t.total_steps > 0 ? t.step / t.total_steps : settled / s.stages.length;
  const percentText = (100 * ratio).toFixed(1) + "%";
  const label = t && t.total_steps > 0
    ? `Step ${t.step} of ${t.total_steps} · ${percentText}`
    : `${settled} of ${s.stages.length} stages done · ${percentText}`;
  const bar = el("div", null, "bar");
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-valuemin", "0");
  bar.setAttribute("aria-valuemax", "100");
  bar.setAttribute("aria-valuenow", (100 * ratio).toFixed(0));
  const fillBar = el("div", null, "bar-fill");
  fillBar.style.width = percentText;
  bar.append(fillBar);
  const block = el("div");
  block.append(bar, el("p", label, "bar-label"));
  if (t && s.state === "running") block.append(el("p", etaText(t, stale), "bar-label"));
  block.append(el("p", costLine(s), "muted"));
  return block;
}
function stepper(s) {
  const ol = el("ol", null, "stepper");
  s.stages.forEach((stage, i) => {
    const li = el("li", null, `step ${stage.status}`);
    const took = stageTime(stage);
    const head = el("p");
    head.append(el("strong", `${i + 1}. ${stage.title}`),
      el("span", ` · ${STATUS_WORD[stage.status]}${took ? " · " + took : ""}`, "muted"));
    const body = el("div");
    body.append(head, el("p", stage.help, "muted"));
    if (stage.detail) body.append(el("p", stage.detail, "detail"));
    li.append(el("span", MARK[stage.status], "mark"), body);
    ol.append(li);
  });
  return ol;
}
function chartSvg(points) {
  const W = 600, H = 220, L = 52, R = 12, T = 12, B = 30;
  const steps = points.map((p) => p.step);
  const values = points.flatMap((p) => [p.loss, p.validation_loss]).filter(isNum);
  const [x0, x1] = [Math.min(...steps), Math.max(...steps)];
  const [y0, y1] = [Math.min(...values), Math.max(...values)];
  const px = (v) => L + (x1 === x0 ? 0 : (v - x0) / (x1 - x0)) * (W - L - R);
  const py = (v) => T + (y1 === y0 ? 0.5 : 1 - (v - y0) / (y1 - y0)) * (H - T - B);
  const draw = (key, cls) => {
    const rows = points.filter((p) => isNum(p[key])).map((p) => [px(p.step), py(p[key])]);
    if (!rows.length) return "";
    const last = rows[rows.length - 1];
    const line = rows.length > 1 ? `<polyline class="${cls}" points="`
      + rows.map((r) => r.map((v) => v.toFixed(1)).join(",")).join(" ") + `"/>` : "";
    const [cx, cy] = last.map((v) => v.toFixed(1));
    return `${line}<circle class="${cls}" cx="${cx}" cy="${cy}" r="4"/>`;
  };
  const text = (x, y, anchor, label) =>
    `<text class="axis" x="${x}" y="${y}" text-anchor="${anchor}">${label}</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Loss over training steps">`
    + `<line class="frame" x1="${L}" y1="${T}" x2="${L}" y2="${H - B}"/>`
    + `<line class="frame" x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}"/>`
    + text(L - 6, T + 8, "end", y1.toFixed(2)) + text(L - 6, H - B, "end", y0.toFixed(2))
    + text(L, H - 8, "start", `step ${x0}`) + text(W - R, H - 8, "end", `step ${x1}`)
    + draw("loss", "l-train") + draw("validation_loss", "l-valid") + "</svg>";
}
function lossChart(history) {
  const points = history.filter((p) => isNum(p.loss) || isNum(p.validation_loss));
  const box = el("div", null, "chart");
  if (points.length < 2) {
    box.append(el("p", "The chart appears once two measurements have been recorded.", "muted"));
    return box;
  }
  // Only numbers reach this string (see chartSvg), so assigning markup is safe.
  box.innerHTML = chartSvg(points);
  const legend = el("p", null, "legend");
  legend.append(el("span", "Solid blue: loss", "train"), el("span", " · "),
    el("span", "Dashed orange: validation loss", "valid"));
  box.append(legend);
  return box;
}
function trainingDetails(box, t) {
  const facts = el("div", null, "facts");
  FACTS.forEach(([name, format, help]) => {
    const fact = el("div", null, "fact");
    fact.append(el("span", name), el("b", format(t)), el("span", help));
    facts.append(fact);
  });
  box.append(facts, el("h3", "Is the model learning?"), lossChart(t.history));
  box.append(el("p", "Loss going down means the model is learning. Validation loss is the same "
    + "measurement on text it never trained on: if it goes up while training loss goes down, the "
    + "model is memorizing its examples instead of learning.", "muted"));
}
function renderSession(box, d) {
  if (d.state !== "ready") {
    box.append(el("p", "No training session yet.", "message"));
    box.append(el("p", "When a GPU training run starts, its stages, progress, cost and loss "
      + "chart appear here and refresh every second.", "muted"));
    if (d.state === "invalid") note(box, d.reason, "muted");
    return;
  }
  const s = d.session;
  const age = sessionAge(s.updated_at);
  const stale = s.state === "running" && age !== null && age > STALE_SECONDS;
  const [word, kind] = SESSION_STATE[s.state];
  const head = el("p", null, "session-head");
  head.append(el("span", word, `badge big ${kind}`), el("span", s.run, "run"),
    el("span", age === null ? "update time unknown" : `updated ${humanTime(age)} ago`,
      stale ? "stale" : "muted"));
  box.append(head);
  if (stale) {
    note(box, `Warning: no update for ${humanTime(age)} while the run is marked as running. `
      + "It may be stuck or have lost its connection.", "banner");
  }
  box.append(el("p", s.message, `message ${s.state}`), progressBlock(s, stale));
  box.append(el("h3", "What is happening, step by step"), stepper(s));
  if (s.training) trainingDetails(box, s.training);
}
"""
