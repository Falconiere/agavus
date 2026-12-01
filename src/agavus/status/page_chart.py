"""The loss chart (JavaScript, spliced into PAGE): inline SVG, no libraries.

Training loss is a smooth line over a soft area, validation loss is a set of ringed points,
and a pointer (mouse or touch) shows the nearest measurement in a tooltip. The SVG string is
built from numbers only (the server validated every one), and the tooltip uses `textContent`.
"""

CHART_SCRIPT = r"""
const PLOT = { height: 300, left: 48, right: 16, top: 16, bottom: 44 };
const chart = { signature: "", model: null };
function niceTicks(lo, hi, wanted) {
  const width = hi - lo || Math.abs(hi) || 1;
  const rough = width / wanted;
  const power = 10 ** Math.floor(Math.log10(rough));
  const unit = rough / power;
  const step = (unit < 1.5 ? 1 : unit < 3 ? 2 : unit < 7 ? 5 : 10) * power;
  const ticks = [];
  for (let n = Math.floor(lo / step); n <= Math.ceil(hi / step); n += 1) ticks.push(n * step);
  const digits = Math.min(4, Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));
  return { ticks, digits, step };
}
// Monotone cubic through the points: smooth, and never overshoots a measurement.
function smoothPath(points) {
  if (points.length < 3) return points.map((p, i) => `${i ? "L" : "M"}${p[0]} ${p[1]}`).join("");
  const slopes = points.slice(1).map((p, i) => (p[1] - points[i][1]) / (p[0] - points[i][0]));
  const tangent = points.map((_, i) => {
    if (i === 0) return slopes[0];
    if (i === points.length - 1) return slopes[i - 1];
    return slopes[i - 1] * slopes[i] <= 0 ? 0 : (slopes[i - 1] + slopes[i]) / 2;
  });
  slopes.forEach((slope, i) => {
    if (slope === 0) { tangent[i] = 0; tangent[i + 1] = 0; return; }
    const a = tangent[i] / slope, b = tangent[i + 1] / slope, size = Math.hypot(a, b);
    if (size > 3) { tangent[i] = (3 * a * slope) / size; tangent[i + 1] = (3 * b * slope) / size; }
  });
  let path = `M${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i += 1) {
    const [x0, y0] = points[i], [x1, y1] = points[i + 1], third = (x1 - x0) / 3;
    path += `C${(x0 + third).toFixed(1)} ${(y0 + tangent[i] * third).toFixed(1)} `
      + `${(x1 - third).toFixed(1)} ${(y1 - tangent[i + 1] * third).toFixed(1)} `
      + `${x1.toFixed(1)} ${y1.toFixed(1)}`;
  }
  return path;
}
function chartModel(history, width) {
  // One row per step: a training row and a validation row at the same step are merged.
  const byStep = new Map();
  history.forEach((p) => {
    const known = Object.fromEntries(Object.entries(p).filter(([, v]) => v !== null));
    byStep.set(p.step, { ...byStep.get(p.step), ...known });
  });
  const rows = [...byStep.values()].filter((p) => isNum(p.loss) || isNum(p.validation_loss));
  const steps = rows.map((p) => p.step);
  if (steps.length < 2) return null;
  const values = rows.flatMap((p) => [p.loss, p.validation_loss]).filter(isNum);
  const [lo, hi] = [Math.min(...values), Math.max(...values)];
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.06;
  const y = niceTicks(lo - pad, hi + pad, 4);
  const x = niceTicks(steps[0], steps[steps.length - 1], Math.max(3, Math.floor(width / 110)));
  const [y0, y1] = [y.ticks[0], y.ticks[y.ticks.length - 1]];
  const [x0, x1] = [steps[0], steps[steps.length - 1]];
  const inner = [PLOT.left, width - PLOT.right, PLOT.top, PLOT.height - PLOT.bottom];
  const px = (v) => inner[0] + ((v - x0) / (x1 - x0)) * (inner[1] - inner[0]);
  const py = (v) => inner[3] - ((v - y0) / (y1 - y0)) * (inner[3] - inner[2]);
  return { rows, x, y, px, py, inner, x0, x1, width };
}
function chartSvg(m) {
  const [left, right, top, bottom] = m.inner;
  const f = (n) => n.toFixed(1);
  const train = m.rows.filter((p) => isNum(p.loss)).map((p) => [m.px(p.step), m.py(p.loss)]);
  const valid = m.rows.filter((p) => isNum(p.validation_loss))
    .map((p) => [m.px(p.step), m.py(p.validation_loss)]);
  const grid = m.y.ticks.map((v) => {
    const y = f(m.py(v));
    return `<line class="gl" x1="${left}" x2="${right}" y1="${y}" y2="${y}"/>`
      + `<text class="ax" x="${left - 8}" y="${f(m.py(v) + 4)}" text-anchor="end">`
      + `${v.toFixed(m.y.digits)}</text>`;
  }).join("");
  const whole = (v) => v >= m.x0 && v <= m.x1 && Math.abs(v - Math.round(v)) < 1e-9;
  const xs = m.x.ticks.filter(whole).map((v) => `<text class="ax" x="${f(m.px(v))}" `
    + `y="${bottom + 18}" text-anchor="middle">${Math.round(v)}</text>`).join("");
  const line = train.length > 1 ? smoothPath(train) : "";
  const area = line ? `<path d="${line}L${f(train[train.length - 1][0])} ${bottom}L`
    + `${f(train[0][0])} ${bottom}Z" fill="url(#fade)"/><path class="l-train" d="${line}"/>` : "";
  const dashes = valid.length > 1
    ? `<polyline class="l-valid" points="${valid.map((p) => p.map(f).join(",")).join(" ")}"/>` : "";
  const dots = valid.map((p) => `<circle class="p-valid" cx="${f(p[0])}" cy="${f(p[1])}" r="4"/>`)
    .join("");
  const now = train.length ? train[train.length - 1] : null;
  const head = now ? `<circle class="halo" cx="${f(now[0])}" cy="${f(now[1])}" r="9"/>`
    + `<circle class="p-now" cx="${f(now[0])}" cy="${f(now[1])}" r="5"/>` : "";
  return `<svg width="${m.width}" height="${PLOT.height}" viewBox="0 0 ${m.width} ${PLOT.height}" `
    + `role="img" aria-label="Loss over training steps"><defs><linearGradient id="fade" x1="0" `
    + `y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--accent)" stop-opacity=".28"/>`
    + `<stop offset="1" stop-color="var(--accent)" stop-opacity="0"/></linearGradient></defs>`
    + `${grid}<line class="base" x1="${left}" x2="${right}" y1="${bottom}" y2="${bottom}"/>${xs}`
    + `<text class="ax-title" x="${left}" y="${top - 4}">LOSS</text>`
    + `<text class="ax-title" x="${right}" y="${PLOT.height - 6}" text-anchor="end">TRAINING STEP`
    + `</text>${area}${dashes}${dots}${head}`
    + `<line id="guide" class="guide" y1="${top}" y2="${bottom}" hidden/>`
    + `<circle id="hv-a" class="hv-a" r="5" hidden/><circle id="hv-b" class="hv-b" r="5" hidden/>`
    + `</svg>`;
}
function tipRow(name, value, cls) {
  const row = make("div");
  const label = make("span", cls, name);
  row.append(label, make("span", "v", value));
  return row;
}
function chartHover(event) {
  const m = chart.model;
  const svg = $("plot").firstElementChild;
  if (!m || !svg) return;
  const box = svg.getBoundingClientRect();
  const x = event.clientX - box.left;
  const near = m.rows.reduce((a, b) => (Math.abs(m.px(b.step) - x) < Math.abs(m.px(a.step) - x)
    ? b : a));
  const cx = m.px(near.step);
  const guide = svg.querySelector("#guide");
  guide.setAttribute("x1", cx);
  guide.setAttribute("x2", cx);
  show(guide, true);
  [["hv-a", near.loss], ["hv-b", near.validation_loss]].forEach(([id, v]) => {
    const dot = svg.querySelector(`#${id}`);
    show(dot, isNum(v));
    if (isNum(v)) { dot.setAttribute("cx", cx); dot.setAttribute("cy", m.py(v)); }
  });
  const tip = $("tip");
  tip.replaceChildren(make("b", "", `Step ${near.step}`));
  if (isNum(near.loss)) tip.append(tipRow("Training loss", loss(near.loss)));
  if (isNum(near.validation_loss)) {
    tip.append(tipRow("Validation loss", loss(near.validation_loss)));
  }
  show(tip, true);
  const room = $("chart").clientWidth - tip.offsetWidth - 8;
  tip.style.left = `${Math.max(0, Math.min(room, cx + 12))}px`;
  tip.style.top = `${PLOT.top}px`;
}
function chartLeave() {
  show($("tip"), false);
  const svg = $("plot").firstElementChild;
  if (svg) svg.querySelectorAll("#guide, #hv-a, #hv-b").forEach((n) => show(n, false));
}
function lastWith(rows, key) {
  const row = [...rows].reverse().find((p) => isNum(p[key]));
  return row ? row[key] : null;
}
function paintLegend(history) {
  const legend = $("legend");
  const items = [["a", "Training loss", lastWith(history, "loss")],
    ["b", "Validation loss", lastWith(history, "validation_loss")]];
  const text = items.map((i) => i.join(":")).join("|");
  if (legend.dataset.text === text) return;
  legend.dataset.text = text;
  legend.replaceChildren(...items.filter((i) => isNum(i[2])).map(([cls, name, value]) => {
    const item = make("span", cls);
    item.append(make("i"), `${name} `, make("b", "", loss(value)));
    return item;
  }));
}
function paintChart(history) {
  const width = Math.floor($("chart").clientWidth);
  const last = history[history.length - 1];
  const signature = `${width}|${history.length}|${history.length ? history[0].step : ""}|`
    + JSON.stringify(last || null);
  if (width < 200 || signature === chart.signature) return;
  chart.signature = signature;
  chart.model = chartModel(history, width);
  chartLeave();
  if (!chart.model) {
    $("plot").replaceChildren(make("div", "empty-chart",
      "The chart appears once two measurements have been recorded."));
    return;
  }
  $("plot").innerHTML = chartSvg(chart.model);
}
"""
