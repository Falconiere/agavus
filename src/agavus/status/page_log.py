"""The live log (JavaScript, spliced into PAGE): a terminal-style box that follows the newest line.

Lines are appended, never redrawn, so text stays selectable while the run writes. It follows
the bottom only while the reader is there; scrolling up shows a "jump to latest" button.
Log text is untrusted: it only ever enters the page through `textContent`.
"""

LOG_SCRIPT = r"""
const LOG_MAX = 300;
const LOG_SOURCE = { mac: "MAC", gpu: "GPU" };
const logState = { keys: [], filter: "all" };
const logKey = (entry) => `${entry.at}|${entry.source}|${entry.text}`;
const atBottom = (box) => box.scrollHeight - box.scrollTop - box.clientHeight < 24;
function logLine(entry, now) {
  const row = make("div", `line ${entry.source in LOG_SOURCE ? entry.source : "mac"}`);
  const ms = toMs(entry.at);
  const time = make("span", "t", ms === null ? "--:--:--" : clock(ms));
  if (ms !== null) time.title = when(ms, now);
  const badge = make("span", "b", LOG_SOURCE[entry.source] || "MAC");
  row.append(time, badge, make("span", "m", entry.text));
  return row;
}
function logEmpty(box) {
  box.replaceChildren(make("p", "log-empty", "Waiting for the first log line…"));
}
function syncLog(lines, now) {
  const box = $("log");
  const keys = lines.map(logKey);
  const known = logState.keys;
  if (!keys.length) {
    if (known.length || !box.firstChild) logEmpty(box);
    logState.keys = keys;
    return;
  }
  const last = known.length ? known[known.length - 1] : null;
  if (last !== null && keys[keys.length - 1] === last && keys.length === known.length) return;
  const found = last === null ? -1 : keys.lastIndexOf(last);
  if (found < 0) box.replaceChildren();
  const pinned = found < 0 || atBottom(box);
  const fresh = lines.slice(found + 1);
  fresh.forEach((entry) => box.append(logLine(entry, now)));
  while (box.childElementCount > LOG_MAX) box.firstElementChild.remove();
  logState.keys = keys;
  if (pinned) box.scrollTop = box.scrollHeight;
  else if (fresh.length) show($("jump"), true);
}
function setFilter(filter) {
  logState.filter = filter;
  const box = $("log");
  mark(box, filter === "all" ? "log" : `log only-${filter}`);
  document.querySelectorAll(".seg button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.filter === filter));
  });
  box.scrollTop = box.scrollHeight;
}
function startLog() {
  const box = $("log");
  box.addEventListener("scroll", () => show($("jump"), !atBottom(box)));
  $("jump").addEventListener("click", () => {
    box.scrollTop = box.scrollHeight;
    show($("jump"), false);
    box.focus();
  });
  document.querySelectorAll(".seg button").forEach((button) => {
    button.addEventListener("click", () => setFilter(button.dataset.filter));
  });
  logEmpty(box);
}
"""
