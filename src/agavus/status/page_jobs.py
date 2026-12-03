"""The background-jobs card (style and JavaScript, spliced into PAGE): one row per job with a
progress bar, speed, time left, where it runs and what it has cost. Hidden when there is none.
A finished job (complete or failed) can be archived, alone or all at once; its record moves to
`lab/jobs/archive/` and the card disappears."""

JOBS_STYLE = r"""
.jobs { display: grid; gap: var(--s3); }
.job { display: grid; gap: var(--s2); padding: var(--s3); border: 1px solid var(--line);
  border-radius: var(--radius-sm); background: var(--soft); }
.job-top { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
  gap: var(--s1) var(--s3); }
.job-title { font-weight: 650; }
.job-pct { font-size: 1.25rem; font-weight: 700; }
.job-help { color: var(--ink-2); font-size: .8125rem; }
.job-bar { height: 10px; overflow: hidden; border-radius: 999px; background: var(--line); }
.job-fill { height: 100%; border-radius: inherit; background: var(--accent);
  transition: width .6s ease; }
.job.complete .job-fill { background: var(--ok); }
.job.failed .job-fill { background: var(--bad); }
.job.stale .job-fill { background: var(--warn); }
.job-facts { display: flex; flex-wrap: wrap; gap: var(--s1) var(--s3); color: var(--ink-2);
  font-size: .875rem; }
.job-facts b { color: var(--ink); font-weight: 600; }
.job-detail { color: var(--ink-3); font: .75rem/1.4 var(--mono); overflow-wrap: anywhere; }
.job-head-end { display: flex; align-items: center; gap: var(--s2); }
.archive { padding: 4px 12px; border: 1px solid var(--line); border-radius: 8px;
  color: var(--ink-2); background: var(--card); font: 600 .75rem var(--font); cursor: pointer; }
.archive:hover { color: var(--ink); }
.archive:disabled { opacity: .5; cursor: progress; }
"""

JOBS_SCRIPT = r"""
const rateText = (r) => (r >= 1 ? `${count(r)}/min` : `${count(r * 60)}/h`);
const PLACE = { mac: "on this Mac", gpu: "on the rented GPU" };
const count = (n) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
function jobFacts(j, now) {
  const updated = toMs(j.updated_at);
  const age = updated === null ? 0 : (now - updated) / 1000;
  const stale = j.state === "running" && age > j.stale_after;
  const facts = [[`${count(j.done)} of ${count(j.total)}`, j.unit], ["", PLACE[j.where]]];
  if (j.state === "running" && isNum(j.rate_per_minute) && j.rate_per_minute > 0) {
    facts.push([rateText(j.rate_per_minute), ""]);
    const left = (j.total - j.done) / j.rate_per_minute * 60;
    facts.push(["", `${leftText(left)} (done around ${clock(now + left * 1000)})`]);
  }
  if (j.state === "complete") facts.push(["Finished", updated === null ? "" : when(updated, now)]);
  if (j.state === "failed") facts.push(["Failed", "see the detail below"]);
  if (stale) facts.push(["No update", `for ${span(age)}; it may have stopped`]);
  if (isNum(j.cost_brl)) facts.push([money(j.cost_brl), "spent on the GPU"]);
  const started = toMs(j.started_at);
  if (started !== null) facts.push(["Started", when(started, now)]);
  return { facts, stale };
}
function jobRow(j, now) {
  const row = make("article", "job");
  const top = make("div", "job-top");
  top.append(make("span", "job-title", j.title));
  const pct = j.total > 0 ? Math.floor((j.done / j.total) * 100) : 0;
  top.append(make("span", "job-pct", `${j.state === "complete" ? 100 : Math.min(pct, 99)}%`));
  const bar = make("div", "job-bar");
  const fill = make("div", "job-fill");
  fill.style.width = `${j.state === "complete" ? 100 : pct}%`;
  bar.append(fill);
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-label", j.title);
  bar.setAttribute("aria-valuenow", String(pct));
  const { facts, stale } = jobFacts(j, now);
  const line = make("p", "job-facts");
  facts.forEach(([strong, rest]) => {
    const item = make("span", "");
    if (strong) item.append(make("b", "", strong));
    if (rest) item.append(document.createTextNode(strong ? ` ${rest}` : rest));
    line.append(item);
  });
  row.className = `job ${stale ? "stale" : j.state}`;
  row.append(top, bar, line, make("p", "job-help", j.help));
  if (j.detail) row.append(make("p", "job-detail", j.detail));
  if (j.state !== "running") {
    const button = make("button", "archive", "Archive");
    button.type = "button";
    button.dataset.archive = j.key;
    button.setAttribute("aria-label", `Archive ${j.title}`);
    top.append(button);
  }
  return row;
}
async function archiveJobs(key, button) {
  button.disabled = true;
  const path = key ? `/api/jobs/${encodeURIComponent(key)}/archive` : "/api/jobs/archive";
  try {
    const res = await fetch(path, { method: "POST", headers: { "X-Agathe-Action": "archive" } });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch (error) {
    app.offline = `Archiving failed: ${error.message}`;
  }
  pollLive();
}
$("jobs-card").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-archive]");
  if (button) archiveJobs(button.dataset.archive, button);
});
function paintJobs(now) {
  const list = (app.live && app.live.jobs) || [];
  show($("jobs-card"), list.length > 0);
  const running = list.filter((j) => j.state === "running").length;
  put($("jobs-sub"), running ? `${running} running` : "all finished");
  show($("jobs-archive"), list.length > running);
  $("jobs").replaceChildren(...list.map((j) => jobRow(j, now)));
}
"""
