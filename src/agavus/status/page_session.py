"""The session view (JavaScript, spliced into PAGE): hero, facts, stepper and the polling loop.

The page skeleton is static HTML; every second `paint()` writes the newest data into it and
changes only what differs, so animations keep running and selections survive. Times tick
without refetching because `paint()` also runs on a timer. All text from the session file
goes in through `textContent`.
"""

SESSION_SCRIPT = r"""
const STALE_SECONDS = 120;
const PILLS = {
  running: ["run", "Training"], complete: ["done", "Finished"],
  failed: ["fail", "Failed"], waiting: ["wait", "Waiting"],
};
const RING_WORD = {
  running: "complete", waiting: "complete", complete: "finished", failed: "stopped",
};
const EYEBROW = { complete: "Result", failed: "What happened" };
const NO_SESSION_HELP = "When a GPU training run starts, its progress, cost, loss chart and live "
  + "log appear here and refresh every second.";
const app = { live: null, machines: null, offline: null };
function rented() {
  const m = app.machines;
  return m && m.available ? m.instances.filter((i) => i.status === "running") : [];
}
function rentedSince(s) {
  const stage = s && s.stages.find((x) => x.key === "gpu");
  return stage && stage.status === "done" ? toMs(stage.started_at) : null;
}
function machineFact(s, now) {
  const m = app.machines;
  if (!m) return ["Checking…", "Looking up the rented machines"];
  if (!m.available) {
    const label = s && s.gpu && s.gpu.label;
    return label ? [label, "Last reported by the session; live check unavailable"]
      : ["Unknown", `Could not check: ${m.reason}`];
  }
  const live = rented();
  if (!live.length) return ["None rented", "No GPU is billing right now"];
  const names = live.map((i) => i.gpu_model_label || i.name);
  if (live.length > 1) return [`${live.length} machines`, names.join(" · ")];
  const since = rentedSince(s);
  const label = (s && s.gpu && s.gpu.label) || names[0];
  return [label, since === null ? "Running now" : `Running for ${span((now - since) / 1000)}`];
}
function billingNote(s) {
  const live = rented();
  if (!s || !live.length || (s.state !== "complete" && s.state !== "failed")) return null;
  const prices = live.map((i) => i.price_per_hour_brl).filter(isNum);
  const rate = prices.reduce((sum, n) => sum + n, 0);
  const one = live.length === 1;
  const price = rate > 0 ? ` ${money(rate)}/h` : "";
  return `${one ? "The GPU is" : `${live.length} GPUs are`} still rented and billing${price}. `
    + `Delete ${one ? "it" : "them"} when you are done.`;
}
function progressOf(s) {
  const t = s.training;
  const settled = s.stages.filter((x) => x.status === "done" || x.status === "skipped").length;
  const known = t && t.total_steps > 0;
  const ratio = s.state === "complete" ? 1
    : known ? t.step / t.total_steps : settled / s.stages.length;
  const pct = ratio >= 1 ? 100 : Math.min(99, Math.floor(ratio * 100));
  const what = known ? `Step ${t.step} of ${t.total_steps}`
    : `${settled} of ${s.stages.length} stages done`;
  return { pct, label: `${what} (${pct}%)` };
}
const leftText = (secs) => (secs < 60 ? "less than a minute left" : `about ${span(secs)} left`);
function etaSeconds(t) {
  if (!t) return null;
  if (isNum(t.eta_seconds)) return t.eta_seconds;
  return isNum(t.seconds_per_step) ? (t.total_steps - t.step) * t.seconds_per_step : null;
}
function etaFact(s, c) {
  const t = s.training;
  const at = c.updated === null ? null : when(c.updated, c.now);
  if (s.state === "complete") return ["Finished at", at || "Done", "all steps completed"];
  if (s.state === "failed") return ["Stopped at", at || "Failed", "the run did not finish"];
  if (t && t.total_steps > 0 && t.step >= t.total_steps) {
    return ["ETA", "Almost done", "all steps finished; wrapping up"];
  }
  const eta = etaSeconds(t);
  if (eta === null || c.updated === null) {
    return ["ETA", "Not known yet", "it appears once training is under way"];
  }
  if (c.stale) return ["ETA", `last estimate: ${leftText(eta)}`, "the session stopped updating"];
  const finish = c.updated + eta * 1000;
  return ["ETA", leftText((finish - c.now) / 1000), `finishes around ${when(finish, c.now)}`];
}
function trainFact(s, c) {
  const stage = s.stages.find((x) => x.key === "train");
  const start = stage ? toMs(stage.started_at) : null;
  const k = "Training time";
  if (start === null) return [k, "Not started yet", "training has not begun"];
  const done = toMs(stage.finished_at);
  const open = s.state === "running" && !c.stale;
  const end = done !== null ? done : open ? c.now : (c.updated === null ? c.now : c.updated);
  return [k, span((end - start) / 1000), `Started ${when(start, c.now)}`];
}
function costFact(s) {
  const price = s.gpu && isNum(s.gpu.price_per_hour_brl) ? s.gpu.price_per_hour_brl : null;
  const sub = price === null ? "price per hour not known yet" : `${money(price)}/h`;
  return ["Spent so far", money(s.cost.charged_brl) || "—", sub];
}
function stageMeta(stage, until) {
  const start = toMs(stage.started_at), end = toMs(stage.finished_at);
  const took = start !== null && end !== null ? span((end - start) / 1000) : null;
  if (stage.status === "done") return took ? `Done · took ${took}` : "Done";
  if (stage.status === "skipped") return "Already done";
  if (stage.status === "failed") return took ? `Failed after ${took}` : "Failed";
  if (stage.status === "running") {
    return start === null ? "Running" : `Running for ${span((until - start) / 1000)}`;
  }
  return "Not started yet";
}
function paintStepper(s, until) {
  const list = $("stepper");
  if (list.children.length !== s.stages.length) {
    list.replaceChildren(...s.stages.map(() => {
      const item = make("li", "stage");
      const body = make("div");
      body.append(make("p", "name"), make("p", "meta"), make("p", "help"), make("p", "detail"));
      const icon = make("span", "ico");
      icon.setAttribute("aria-hidden", "true");
      item.append(icon, body);
      return item;
    }));
  }
  s.stages.forEach((stage, i) => {
    const item = list.children[i];
    const [name, meta, help, detail] = item.querySelectorAll("p");
    mark(item, `stage ${stage.status}`);
    put(name, `${i + 1}. ${stage.title}`);
    put(meta, stageMeta(stage, until));
    put(help, stage.help);
    put(detail, stage.detail || "");
    detail.title = stage.detail || "";
    show(detail, Boolean(stage.detail));
  });
}
function paintFacts(s, c) {
  const rows = [["eta", etaFact(s, c)], ["time", trainFact(s, c)], ["cost", costFact(s)]];
  rows.forEach(([id, row]) => {
    put($(`${id}-k`), row[0]);
    put($(`${id}-v`), row[1]);
    put($(`${id}-s`), row[2]);
  });
}
function paintHeader(s, c) {
  const [kind, word] = PILLS[s.state];
  mark($("pill"), `pill ${kind}`);
  put($("pill-text"), word);
  put($("run"), s.run);
  show($("run"), Boolean(s.run));
  mark($("updated"), c.stale ? "updated old" : s.state === "running" ? "updated on" : "updated");
  put($("updated-t"),
    c.updated === null ? "update time unknown" : `updated ${ago(c.updated, c.now)}`);
  return kind;
}
function paintReady(s, now) {
  show($("hero"), true);
  const updated = toMs(s.updated_at);
  const age = updated === null ? null : Math.max(0, (now - updated) / 1000);
  const c = { now, updated, stale: s.state === "running" && age !== null && age > STALE_SECONDS };
  const kind = paintHeader(s, c);
  const p = progressOf(s);
  mark(document.body, c.stale ? "stale-view" : "");
  mark($("hero"), `card hero ${kind}`);
  put($("eyebrow"), EYEBROW[s.state] || "Right now");
  put($("message"), s.message);
  put($("progress-label"), p.label);
  put($("ring-pct"), `${p.pct}%`);
  put($("ring-sub"), RING_WORD[s.state]);
  $("ring-arc").style.strokeDashoffset = String(100 - p.pct);
  $("ring").setAttribute("aria-valuenow", String(p.pct));
  $("ring").setAttribute("aria-valuetext", p.label);
  paintFacts(s, c);
  const note = billingNote(s);
  put($("billing"), note || "");
  show($("billing"), note !== null);
  put($("stale"), c.stale ? `No update for ${span(age)} — the session may have stopped. `
    + "Run the same command again to resume it." : "");
  show($("stale"), c.stale);
  show($("session-view"), true);
  paintStepper(s, c.stale ? updated : now);
  const history = s.training ? s.training.history : [];
  paintLegend(history);
  paintChart(history);
  syncLog(s.log, now);
  const title = `${PILLS[s.state][1]} ${p.pct}%`;
  if (document.title !== `${title} · Agathe`) document.title = `${title} · Agathe`;
}
function paintEmpty(d) {
  mark($("pill"), "pill none");
  put($("pill-text"), d ? "No training running" : "Loading");
  show($("run"), false);
  put($("updated-t"), "");
  mark($("updated"), "updated");
  mark($("hero"), "card hero empty");
  // With no session, the card only earns its space while a GPU is billing or the file is damaged.
  show($("hero"), !d || d.state === "invalid" || rented().length > 0);
  put($("message"), d ? "No training session yet." : "Loading…");
  put($("progress-label"), !d ? "" : d.state === "invalid" ? d.reason : NO_SESSION_HELP);
  show($("billing"), false);
  show($("stale"), false);
  show($("session-view"), false);
  mark(document.body, "");
}
function paintMachine(s, now) {
  const [v, sub] = machineFact(s, now);
  put($("mach-v"), v);
  put($("mach-s"), sub);
}
function paint() {
  const now = Date.now();
  let problem = app.offline === null ? null
    : `Cannot reach the dashboard server (${app.offline}). Showing the last data.`;
  try {
    const d = app.live ? app.live.training_session : null;
    const ready = d && d.state === "ready";
    if (ready) paintReady(d.session, now);
    else paintEmpty(d);
    paintMachine(ready ? d.session : null, now);
    paintJobs(now);
    if (app.live) put($("source"), app.live.source);
  } catch (error) {
    problem = `The page could not draw this update: ${error.message}`;
  }
  put($("offline"), problem || "");
  show($("offline"), problem !== null);
}
const inFlight = new Set();
async function refresh(name, url, apply, fail) {
  if (inFlight.has(name)) return;
  inFlight.add(name);
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    apply(await res.json());
  } catch (error) {
    fail(error);
  } finally {
    inFlight.delete(name);
  }
  paint();
}
const pollLive = () => refresh("live", "/api/live",
  (body) => { app.live = body; app.offline = null; },
  (error) => { app.offline = error.message; });
const pollMachines = () => refresh("machines", "/api/status",
  (body) => { app.machines = body.gpu; },
  () => {
    const unknown = { available: false, reason: "the dashboard did not answer", instances: [] };
    app.machines = app.machines || unknown;
  });
startLog();
const plot = $("chart");
["pointermove", "pointerdown"].forEach((name) => plot.addEventListener(name, chartHover));
plot.addEventListener("pointerleave", chartLeave);
pollLive();
pollMachines();
setInterval(pollLive, 1000);
setInterval(pollMachines, 30000);
setInterval(paint, 1000);
"""
