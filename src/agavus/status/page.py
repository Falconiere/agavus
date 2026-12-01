"""The dashboard page: one self-contained HTML document, no external assets."""

from agavus.status.page_session import SESSION_SCRIPT, SESSION_STYLE

# Panel ids in page order; api_test checks them against the sections and the payload. The last
# six sit inside the collapsed "Technical details" section.
PANELS = (
  "training_session",
  "fluency_training",
  "gpu",
  "box",
  "memorization",
  "candidates",
  "pipeline",
  "depth_pilot",
  "store",
  "open_items",
  "repository",
  "jobs",
)

_TEMPLATE = r"""<!doctype html>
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
main { max-width: 1600px; margin: 0 auto; padding: 14px; }
main, .grid {
  display: grid; gap: 14px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr));
}
details.technical { grid-column: 1 / -1; }
details.technical > summary {
  padding: 10px 14px; cursor: pointer; font-weight: 700; background: var(--paper);
  border: 1px solid var(--line); border-radius: 8px;
}
details.technical > .grid { margin-top: 14px; }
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
/*SESSION_STYLE*/
</style>
</head>
<body>
<header>
  <h1>Agathe status</h1>
  <p class="what">Where the Agathe model stands: first the GPU training run in progress, then
    supporting checks. Everything refreshes by itself.</p>
  <p id="updated">loading</p>
</header>
<p id="fetch-error" class="banner" role="alert" hidden></p>
<p id="live-error" class="banner" role="alert" hidden></p>
<main>
<section id="panel-training_session" class="wide">
  <h2>Training session</h2>
  <p class="what">The run that teaches the model: what it is doing now, how far along it is, what
    it costs so far and whether it is really learning. Refreshes every second.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-fluency_training" class="wide">
  <h2>Live training <span class="muted">research only</span></h2>
  <p class="what">The small Portuguese-conversation model trained on this Mac. Validation loss is
    its error on text it never trained on (lower is better). Research only: it never proves an
    answer is legally right or safe.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-gpu" class="wide">
  <h2>GPU Brasil</h2>
  <p class="what">The rented cloud graphics cards (GPUs) that do the heavy training work, and what
    each one costs per hour while it runs.</p>
  <div class="body"><p class="muted">Waiting for the slow refresh (up to a minute).</p></div>
</section>
<section id="panel-box" class="wide">
  <h2>Box session log</h2>
  <p class="what">The box is the rented remote computer. These are the last lines of its log, so
    you can see what it is doing right now.</p>
  <div class="body"><p class="muted">Waiting for the slow refresh (up to a minute).</p></div>
</section>
<section id="panel-memorization" class="wide">
  <h2>Memorization probes</h2>
  <p class="what">A memorization probe tests whether the model just repeats text it was trained on
    instead of understanding it. Results marked void used an older, broken measurement and do
    not count.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-candidates" class="wide">
  <h2>Candidates (pt-BR fluency)</h2>
  <p class="what">The Portuguese-fluency models being compared. The judge (an AI) scores are only
    a cross-check; the owner's own native-speaker scores decide.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<details id="technical" class="technical">
<summary>Technical details (for engineers)</summary>
<div class="grid">
<section id="panel-pipeline" class="wide">
  <h2>Agathe 100M training pipeline</h2>
  <p class="what">How the Agathe 100M model (about 100 million parameters, its adjustable numbers)
    gets its data: a teacher model writes examples, Claude reviews them, then the student model
    trains on them.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-depth_pilot" class="wide">
  <h2>Agathe training runs</h2>
  <p class="what">Benchmark runs that test how big and how deep the model should be. An adapter is
    a small add-on trained on top of a frozen model instead of retraining all of it.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-store">
  <h2>Unified store</h2>
  <p class="what">How many records the local database (the unified store) holds, so you can see
    that data is arriving.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-open_items">
  <h2>Open items</h2>
  <p class="what">Unfinished to-do items copied from the fluency run log.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-repository">
  <h2>Repository</h2>
  <p class="what">The code folder's current branch and its most recent commits (saved changes).</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
<section id="panel-jobs">
  <h2>Local jobs</h2>
  <p class="what">Background terminal sessions (tmux) running on this Mac.</p>
  <div class="body"><p class="muted">Loading.</p></div>
</section>
</div>
</details>
</main>
<script>
"use strict";
const seen = { fast: 0, slow: 0 };
let liveLoading = false;
let liveSeen = false;
const lastStore = { data: null, updated: null };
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
const rate = (n) => (typeof n === "number" ? n.toFixed(2) + " tok/s" : null);
const percent = (done, total) => (typeof done === "number" && typeof total === "number" && total > 0
  ? (100 * done / total).toFixed(1) + "%" : null);
const eta = (done, total, perSecond) => (typeof done === "number" && typeof total === "number"
  && typeof perSecond === "number" && perSecond > 0 && total >= done
  ? Math.ceil((total - done) / perSecond) + " s" : null);
const stepEta = (done, total, seconds) => (typeof done === "number" && typeof total === "number"
  && typeof seconds === "number" && seconds > 0 && total >= done
  ? Math.ceil((total - done) * seconds) + " s" : null);
const gib = (n) => (typeof n === "number" ? (n / 1024 ** 3).toFixed(2) + " GiB" : null);
const stageTokens = (r) => (typeof r.processed_tokens === "number"
  ? r.processed_tokens - (typeof r.previous_tokens === "number" ? r.previous_tokens : 0) : null);
function freshness(stamp) {
  const then = Date.parse(stamp || "");
  return Number.isNaN(then) ? null : `${Math.max(0, Math.round((Date.now() - then) / 1000))}s ago`;
}
/*SESSION_SCRIPT*/
const RENDER = {
  training_session: renderSession,
  pipeline(box, d) {
    const rows = [["teacher", "Gemma 4 → Claude"], ["student", "Agathe 100M"],
      ["migration", "Live store"]].map(([id, name]) => {
      const e = d.events[id];
      if (!e) return [name, "Awaiting first run", null, null, null, null];
      return [name, e.stage, e.total ? e.done + "/" + e.total : null,
        e.accepted, e.detail, e.updated ? new Date(e.updated).toLocaleString() : null];
    });
    box.append(table(["Stage", "Last event", "Completed", "Accepted", "Detail", "Updated"], rows));
    if (d.migration_error) return note(box, d.migration_error);
    box.append(table(["Database", "Verified migration", "Legacy file"],
      Object.entries(d.databases).map(([n, v]) =>
        [n, v.verified ? ["Verified", "ok"] : "Pending",
          v.legacy_present ? "Present" : "Absent"])));
    note(box, d.journals + " dialogue journals indexed", "muted");
    if (d.scored.length) {
      box.append(el("h3", "Recent scored items"));
      box.append(table(["Item", "Area", "Claude model", "Fluency", "Adequacy"],
        d.scored.map((row) => [row.id, row.area, row.judge_models.join(", "),
          row.fluency, row.adequacy])));
    }
  },
  fluency_training(box, d) {
    note(box, "Next model target after Portuguese fluency training: Agathe 100M parameters.",
      "muted");
    const index = d.research_index;
    if (index?.state === "ready") {
      box.append(el("h3", "Local research index"));
      box.append(table(["Source", "Indexed"], [
        ["Statute passages", index.statutes], ["Publication passages", index.publications],
        ["Held-out publication passages", index.validation], ["Legal example passages",
          index.examples], ["Transcript segments awaiting review", index.asr],
        ["Reference passages", index.reference],
        ["Restricted court documents", index.court_documents],
        ["Restricted web documents", index.web_documents],
      ]));
      note(box, "Index updated " + index.updated_at, "muted");
    }
    const dialogue = d.dialogue_progress;
    if (dialogue) {
      if (dialogue.state === "empty") note(box, dialogue.error, "note");
      else if (dialogue.state !== "ready") {
        note(box, dialogue.error || "Invalid dialogue snapshot", "banner");
      }
      else {
        const activeDialogue = ["initializing", "training", "evaluating"].includes(dialogue.stage);
        const staleDialogue = activeDialogue
          && Date.now() - Date.parse(dialogue.updated_at) > 30000;
        const stateDialogue = staleDialogue
          ? [`${dialogue.stage} · last update ${freshness(dialogue.updated_at) || "unknown"}`,
            "alert"]
          : dialogue.stage;
        box.append(el("h3", "Reviewed dialogues · 1 GB target"));
        box.append(table(["Stage", "Bytes", "Progress", "Accepted", "Reviewed", "Duplicates",
          "Updated", "Freshness"], [[stateDialogue, `${dialogue.bytes}/${dialogue.target_bytes}`,
          percent(dialogue.bytes, dialogue.target_bytes), dialogue.accepted, dialogue.reviewed,
          dialogue.duplicates, dialogue.updated_at, freshness(dialogue.updated_at)]]));
        if (dialogue.reviewers) {
          box.append(el("h3", `Latest reviewer batch · ${dialogue.review_batch} (not cumulative)`));
          box.append(table(["Reviewer", "Reviewed", "Mean fluency", "Mean adequacy", "Supported"],
            dialogue.reviewers.map((row) => [row.model, row.reviewed, two(row.mean_fluency),
              two(row.mean_adequacy), row.supported])));
        }
      }
    }
    if (d.state === "empty") return note(box, d.error, "note");
    if (d.state !== "ready") return note(box, d.error || "Invalid training snapshot", "banner");
    const age = freshness(d.updated_at);
    const active = ["initializing", "training", "evaluating"].includes(d.stage);
    const stale = active && Date.now() - Date.parse(d.updated_at) > 30000;
    const state = d.stage === "failed" ? ["FAILED", "alert"]
      : stale ? [`${d.stage} · last update ${age || "unknown"}`, "alert"] : [d.stage, "ok"];
    box.append(table(["Run", "State", "Step", "Progress", "ETA", "Step time", "Validation loss",
      "Updated", "Freshness"], [[d.run, state, `${d.step}/${d.total_steps}`,
      percent(d.step, d.total_steps),
      d.stage === "training" && !stale ? stepEta(d.step, d.total_steps, d.seconds_per_step) : null,
      d.seconds_per_step === null ? null : `${two(d.seconds_per_step)} s`, two(d.validation_loss),
      d.updated_at, age]]));
    if (d.capability_summary) note(box, d.capability_summary, "note");
    box.append(table(["Fluency", "Adequacy", "Judge", "Reviewed run", "Cited answers"], [[
      two(d.fluency_score), two(d.adequacy_score), d.judge, d.reviewed_run,
      typeof d.legal_solved === "number" && typeof d.legal_total === "number"
        ? `${d.legal_solved}/${d.legal_total}${d.legal_run ? ` · ${d.legal_run}` : ""}` : null,
    ]]));
  },
  depth_pilot(box, d) {
    const activity = d.activity;
    if (activity) box.append(table(["Current stage", "Detail", "Last updated", "Freshness"],
      [[activity.stage, activity.detail, activity.updated_at, freshness(activity.updated_at)]]));
    const headings = ["Candidate", "Shape", "Parameters", "Stage", "Stage / cumulative tokens",
      "Progress", "ETA",
      "Tokens/s", "Peak memory", "Validation loss", "Checkpoint", "Updated", "Freshness"];
    box.append(table(headings, d.records.map((r) => {
      if (r.error) return [r.candidate, [r.error, "muted"], null, null, null, null, null, null,
        null, null, null, null, null];
      return [r.candidate, `${r.layers} layers · residual width ${r.width} · `
        + `FFN width ${r.hidden} · `
        + `${r.heads}/${r.kv_heads} heads`, r.parameters, r.stage,
        `${stageTokens(r)} / ${r.processed_tokens}`,
        percent(r.processed_tokens, r.target_tokens), eta(r.processed_tokens, r.target_tokens,
          r.tokens_per_second), rate(r.tokens_per_second), gib(r.peak_memory_bytes),
        r.validation_loss, r.checkpoint,
        r.updated_at ? new Date(r.updated_at).toLocaleString() : null, freshness(r.updated_at)];
    })));
    const current = d.records.find((r) => !r.error);
    if (current) {
      const seconds = current.training_seconds || "—";
      const steps = current.optimizer_steps || "—";
      const time = `${seconds} s over ${steps} steps.`;
      const live = `Live milestone ${current.candidate}: ${current.processed_tokens}/`
        + `${current.target_tokens || "—"} cumulative tokens; `
        + `stage ${stageTokens(current)} tokens; ${time}`;
      note(box, live, "muted");
    }
    if (d.summary && !d.summary.error) {
      const s = d.summary;
      const stepOne = `${s.stage_one_seconds || "—"} s total, `
        + `${s.stage_one_step_seconds || "—"} s/step`;
      const result = `Historical stage-1 ${stepOne}. `
        + `Measured 1B: ${s.selected_1b || "—"}; ${s.train_tokens || "—"} tokens; `
        + `${s.one_pass_hours || "—"} h/pass; bf16 ${rate(s.bf16_tokens_per_second)}; `
        + `batch-2 ${rate(s.batch_two_tokens_per_second)}; LoRA ${s.lora_dev_cases ?? "—"} cases; `
        + `promotion ${s.promotion || "—"}.`;
      note(box, result);
      if (s.small_sweep) box.append(table(["Small-model batch", "Tokens/s", "Peak memory", "Loss"],
        s.small_sweep.map((row) => [row.batch, rate(row.tokens_per_second),
          gib(row.peak_memory_bytes), row.loss])));
      if (s.lora) note(box, "12-case dev comparison: 100M/base/adapter task " + s.lora.task
        + `; citation ${s.lora.citation_rate}; unsupported ${s.lora.unsupported}; `
        + `${s.lora.promotion}.`, "muted");
      if (s.fluency) note(box, `Portuguese conversation training · ${s.fluency.rows} dialogues · `
        + `${s.fluency.dev_rows} held out · answer-token loss ${two(s.fluency.before)} → `
        + `${two(s.fluency.after)}.`);
      if (s.context_test) note(box, `Experimental native input · ${s.context_test.tokens} tokens · `
        + `end-of-input recall ${s.context_test.correct}/${s.context_test.trials}.`);
      if (s.gpu) {
        const quote = `RTX 5090 quote: R$${s.gpu.price_brl_hour}/hour; checked `
          + `${s.gpu.checked_at}.`;
        note(box, quote, "muted");
      }
    }
  },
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
    if (d.busy) {
      note(box, "Store is busy; " + (lastStore.data
        ? "showing the last successful values from " + lastStore.updated.toLocaleTimeString() + "."
        : "waiting for its first successful read."), "banner");
      if (!lastStore.data) return;
      d = lastStore.data;
    } else {
      lastStore.data = d;
      lastStore.updated = new Date();
    }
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
  // An "empty" state only means the run has not started: its renderer explains that calmly.
  const failed = data.error && data.state !== "empty";
  if (failed) box.append(el("p", "Collector error: " + data.error, "banner"));
  if (failed && !PARTIAL.includes(name)) return;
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
    Object.entries(status[part] || {}).forEach(([name, data]) => {
      if (name !== "fluency_training" || !liveSeen) fill(name, data);
    });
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
async function loadLive() {
  if (liveLoading) return;
  liveLoading = true;
  const notice = document.getElementById("live-error");
  try {
    const res = await fetch("/api/live", { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const live = await res.json();
    fill("training_session", live.training_session);
    fill("depth_pilot", { ...live.depth_pilot, activity: live.activity });
    fill("fluency_training", {
      ...live.fluency_training, dialogue_progress: live.dialogue_progress,
    });
    liveSeen = true;
    notice.hidden = true;
  } catch (err) {
    notice.textContent = "Live update failed; showing the last successful rows: " + err.message;
    notice.hidden = false;
  } finally {
    liveLoading = false;
  }
}
load(true);
load(false);
loadLive();
setInterval(() => load(true), 10000);
setInterval(() => load(false), 60000);
setInterval(loadLive, 1000);
setInterval(tick, 1000);
tick();
</script>
</body>
</html>
"""

PAGE = _TEMPLATE.replace("/*SESSION_STYLE*/", SESSION_STYLE).replace(
  "/*SESSION_SCRIPT*/", SESSION_SCRIPT
)
