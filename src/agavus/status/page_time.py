"""Small DOM helpers and the time formatting the page uses (JavaScript, spliced into PAGE).

Every timestamp in the data is ISO UTC; it only ever reaches the screen through these
functions, which render it in the browser's own time zone as a clock time, a short date, a
relative age or a duration. Nothing here touches markup: text goes in with `textContent`.
"""

TIME_SCRIPT = r"""
const $ = (id) => document.getElementById(id);
const isNum = (n) => typeof n === "number" && Number.isFinite(n);
function put(node, text) {
  if (node.textContent !== text) node.textContent = text;
}
// `toggleAttribute` works on HTML and SVG elements alike (SVG has no `hidden` property).
function show(node, on) {
  node.toggleAttribute("hidden", !on);
}
function mark(node, cls) {
  if (node.className !== cls) node.className = cls;
}
function make(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const pad2 = (n) => String(n).padStart(2, "0");
function toMs(stamp) {
  const ms = Date.parse(stamp || "");
  return Number.isNaN(ms) ? null : ms;
}
// 15:27:03 in the viewer's time zone.
function clock(ms) {
  const d = new Date(ms);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}
// 15:27 today, or "Tue 1 Dec, 15:27" on any other day.
function when(ms, now) {
  const d = new Date(ms);
  const time = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  if (new Date(now).toDateString() === d.toDateString()) return time;
  return `${WEEKDAYS[d.getDay()]} ${d.getDate()} ${MONTHS[d.getMonth()]}, ${time}`;
}
// A length of time: 45 s, 3 min, 1 h 12 min.
function span(seconds) {
  const secs = Math.round(Math.max(0, seconds));
  if (secs < 60) return `${secs} s`;
  const minutes = Math.round(secs / 60);
  if (minutes < 60) return `${minutes} min`;
  const rest = minutes % 60;
  return rest ? `${Math.floor(minutes / 60)} h ${rest} min` : `${Math.floor(minutes / 60)} h`;
}
// How long ago: just now, 42 s ago, 3 min ago, 2 h ago, 3 d ago.
function ago(ms, now) {
  const secs = Math.max(0, (now - ms) / 1000);
  if (secs < 2) return "just now";
  if (secs < 60) return `${Math.floor(secs)} s ago`;
  if (secs < 3600) return `${Math.floor(secs / 60)} min ago`;
  if (secs < 48 * 3600) return `${Math.floor(secs / 3600)} h ago`;
  return `${Math.floor(secs / 86400)} d ago`;
}
const money = (n) => (isNum(n) ? `R$ ${n.toFixed(2)}` : null);
const loss = (n) => (isNum(n) ? n.toFixed(3) : "—");
"""
