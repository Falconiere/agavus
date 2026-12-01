"""The dashboard page: one self-contained HTML document, no external assets."""

# Panel ids in page order; api_test checks them against the sections and the payload.
PANELS = (
  "gpu",
  "box",
  "memorization",
  "candidates",
  "open_items",
  "store",
  "repository",
  "jobs",
)

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agathe status</title>
<style>
:root {
  color-scheme: light;
  --ink: #1d2025; --muted: #5b6270; --line: #d8dce2; --paper: #ffffff; --ground: #f5f6f8;
  --ok: #136136; --ok-bg: #ddf3e6; --bad: #a1121a; --bad-bg: #fde3e4; --grey-bg: #eceef1;
}
* { box-sizing: border-box; }
body {
  margin: 0; color: var(--ink); background: var(--ground);
  font: 15px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
}
header { padding: 14px 16px; background: var(--paper); border-bottom: 1px solid var(--line); }
h1 { margin: 0; font-size: 1.25rem; }
#updated { margin: 4px 0 0; color: var(--muted); font-size: .9rem; }
main {
  display: grid; gap: 14px; padding: 14px; max-width: 1600px; margin: 0 auto;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr));
}
section {
  min-width: 0; padding: 12px 14px; background: var(--paper);
  border: 1px solid var(--line); border-radius: 8px;
}
section.wide { grid-column: 1 / -1; }
h2 { margin: 0 0 8px; font-size: 1rem; }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: .9rem; }
th, td {
  padding: 4px 10px 4px 0; text-align: left; vertical-align: top;
  border-bottom: 1px solid var(--line);
}
th { color: var(--muted); font-weight: 600; white-space: nowrap; }
td.ok { color: var(--ok); background: var(--ok-bg); font-weight: 600; }
td.alert { color: var(--bad); background: var(--bad-bg); font-weight: 700; }
pre {
  margin: 8px 0 0; padding: 8px; overflow-x: auto; background: var(--grey-bg);
  font: 12px/1.4 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap;
  word-break: break-word;
}
ul, ol { margin: 0; padding-left: 20px; }
.muted { color: var(--muted); }
.note { padding: 6px 10px; border-radius: 6px; color: var(--muted); background: var(--grey-bg); }
.banner {
  margin: 0 0 8px; padding: 6px 10px; border-radius: 6px;
  color: var(--bad); background: var(--bad-bg); font-weight: 700;
}
#fetch-error { margin: 14px 14px 0; }
.badge {
  display: inline-block; padding: 1px 9px; border-radius: 999px; font-weight: 700;
  color: var(--muted); background: var(--grey-bg);
}
.badge.ok { color: var(--ok); background: var(--ok-bg); }
.badge.bad { color: #ffffff; background: var(--bad); }
.badge.big { font-size: 1.3rem; padding: 4px 14px; }
</style>
</head>
<body>
<header>
  <h1>Agathe status</h1>
  <p id="updated">loading</p>
</header>
<p id="fetch-error" class="banner" role="alert" hidden></p>
<main>
<section id="panel-gpu" class="wide">
  <h2>GPU Brasil</h2>
  <div class="body"><p class="muted">Waiting for the slow refresh (up to a minute).</p></div>
</section>
<section id="panel-box" class="wide">
  <h2>Box session log</h2>
  <div class="body"><p class="muted">Waiting for the slow refresh (up to a minute).</p></div>
</section>
<section id="panel-memorization" class="wide">
  <h2>Memorization probes</h2>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-candidates" class="wide">
  <h2>Candidates (pt-BR fluency)</h2>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-open_items">
  <h2>Open items</h2>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-store">
  <h2>Unified store</h2>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-repository">
  <h2>Repository</h2>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-jobs">
  <h2>Local jobs</h2>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
</main>
<script>
"use strict";
const seen = { fast: 0, slow: 0 };
const PARTIAL = ["candidates", "memorization"];
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (cls) node.className = cls;
  return node;
}
function list(tag, items) {
  const node = el(tag);
  items.forEach((item) => node.append(el("li", item)));
  return node;
}
function cell(value) {
  const [content, cls] = Array.isArray(value) ? value : [value, ""];
  const td = el("td", null, cls);
  if (content instanceof Node) td.append(content);
  else td.textContent = content === null || content === undefined ? "—" : String(content);
  return td;
}
function table(head, rows) {
  const grid = el("table");
  const top = el("tr");
  head.forEach((name) => top.append(el("th", name)));
  grid.append(top);
  rows.forEach((row) => {
    const tr = el("tr");
    row.forEach((value) => tr.append(cell(value)));
    grid.append(tr);
  });
  const wrap = el("div", null, "scroll");
  wrap.append(grid);
  return wrap;
}
function note(box, text, cls) {
  box.append(el("p", text, cls || "note"));
}
function badge(text, big) {
  const value = String(text || "unknown");
  const kind = { CLEAN: "ok", MEMORIZATION_RISK: "bad" }[value.toUpperCase()] || "";
  return el("span", value, ["badge", kind, big ? "big" : ""].join(" ").trim());
}
const two = (n) => (typeof n === "number" ? n.toFixed(2) : null);
const RENDER = {
  gpu(box, d) {
    if (!d.available) return note(box, "Unavailable: " + d.reason);
    if (!d.instances.length) return note(box, "No instances.");
    box.append(table(["Name", "Status", "GPU", "R$/hour", "R$/day stopped", "Deleting", "Error"],
      d.instances.map((i) => [i.name, [i.status, i.status === "running" ? "ok" : ""],
        i.gpu_model_label, two(i.price_per_hour_brl), two(i.daily_stopped_brl),
        i.deleting ? ["yes", "alert"] : "no",
        i.error_message ? [i.error_message, "alert"] : null])));
  },
  box(box, d) {
    if (!d.available) return note(box, "Unavailable: " + d.reason);
    box.append(el("p", `${d.instance} · ${d.stage || "no stage line yet"}`, "badge big"));
    box.append(el("pre", d.lines.join("\n")));
  },
  memorization(box, d) {
    if (!d.probes.length) return note(box, "No probe files yet.");
    const valid = d.probes.filter((p) => p.current);
    if (!valid.length) {
      note(box, "No verdict under the current metric: every probe below ran with the broken "
        + "overlap metric and is void.", "banner");
    } else {
      const latest = valid[valid.length - 1];
      const head = el("p", "Latest valid verdict: ");
      head.append(badge(latest.verdict, true), el("span", " " + latest.file, "muted"));
      box.append(head);
    }
    box.append(table(["File", "Verdict", "Cases", "Flagged", "From memory",
      "Context copy", "Metric"], d.probes.map((p) => [p.error ? [`${p.file}: ${p.error}`, "alert"]
      : p.file, badge(p.current ? p.verdict : `void · ${p.verdict}`), p.cases, p.flagged,
      p.flagged_from_memory, p.flagged_context_copy_only,
      p.current ? p.rule : [`${p.rule || "no rule recorded"} — void`, "muted"]])));
  },
  candidates(box, d) {
    note(box, "Judge scores are a cross-check only; the owner's native scores decide.", "muted");
    box.append(table(["Blind", "Model", "Judge mean", "Judge culture", "Gate", "Native scores",
      "Native verdict"], d.rows.map((c) => {
      const full = c.native_rows > 0 && c.native_scored === c.native_rows;
      const cover = `${c.native_scored}/${c.native_rows}${full ? "" : " MISSING"}`;
      return [c.blind, c.name || c.model_id, two(c.judge_mean), two(c.judge_culture),
        c.gate ? [c.gate + (c.gate_source === "native" ? "" : ` · ${c.gate_source}`), ""] : null,
        [cover, full ? "ok" : "alert"],
        c.native_verdict ? ["yes", "ok"] : ["NONE", "alert"]];
    })));
  },
  open_items(box, d) {
    const shown = d.items.length < d.total ? ` (newest ${d.items.length} shown)` : "";
    note(box, `${d.total} open${shown}`, "muted");
    box.append(list("ul", d.items));
  },
  store(box, d) {
    box.append(table(["Table", "Rows"], Object.entries(d.counts)
      .map(([name, rows]) => [name, rows === null ? ["absent", "alert"] : rows])));
    note(box, `Newest decision ${d.newest_decision || "—"} · newest transcript `
      + (d.newest_transcript || "—"), "muted");
  },
  repository(box, d) {
    note(box, `${d.branch} · ahead ${d.ahead} · behind ${d.behind} · ${d.dirty} dirty`, "muted");
    box.append(list("ol", d.subjects));
  },
  jobs(box, d) {
    if (!d.sessions.length) return note(box, "No tmux sessions.", "muted");
    box.append(list("ul", d.sessions));
  },
};
function fill(name, data) {
  const box = document.querySelector(`#panel-${name} .body`);
  if (!box || !data || !RENDER[name]) return;
  box.replaceChildren();
  if (data.error) box.append(el("p", "Collector error: " + data.error, "banner"));
  if (data.error && !PARTIAL.includes(name)) return;
  try {
    RENDER[name](box, data);
  } catch (err) {
    box.append(el("p", "Cannot render this panel: " + err, "banner"));
  }
}
async function load(fast) {
  const banner = document.getElementById("fetch-error");
  const part = fast ? "fast" : "slow";
  try {
    const res = await fetch(fast ? "/api/status?fast=1" : "/api/status", { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const status = await res.json();
    Object.entries(status[part] || {}).forEach(([name, data]) => fill(name, data));
    seen[part] = Date.now();
    banner.hidden = true;
  } catch (err) {
    banner.textContent = "Cannot reach the status server: " + err.message;
    banner.hidden = false;
  }
}
const age = (stamp) => (stamp ? `${Math.round((Date.now() - stamp) / 1000)}s ago` : "pending");
function tick() {
  document.getElementById("updated").textContent =
    `last updated ${age(seen.fast)} · GPU and box log ${age(seen.slow)}`;
}
load(true);
load(false);
setInterval(() => load(true), 10000);
setInterval(() => load(false), 60000);
setInterval(tick, 1000);
tick();
</script>
</body>
</html>
"""
