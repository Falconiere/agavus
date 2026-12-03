"""The dashboard page: one self-contained HTML document with no external asset.

The skeleton below is static; `page_session.SESSION_SCRIPT` fills it from `/api/live` (the
training session, every second) and `/api/status` (the rented machines, every 30 seconds).
"""

from agavus.status.page_chart import CHART_SCRIPT
from agavus.status.page_jobs import JOBS_SCRIPT, JOBS_STYLE
from agavus.status.page_log import LOG_SCRIPT
from agavus.status.page_session import SESSION_SCRIPT
from agavus.status.page_style import STYLE
from agavus.status.page_time import TIME_SCRIPT

# Nothing may leave the page: no remote scripts, fonts, images or form posts, only same-origin
# fetches of the two JSON endpoints.
POLICY = (
  "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; "
  "script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
)

_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta http-equiv="Content-Security-Policy" content="/*POLICY*/">
<title>Agathe training</title>
<style>/*STYLE*/</style>
</head>
<body>
<header class="top">
  <div class="wrap top-in">
    <div class="brand">
      <span class="mark" aria-hidden="true">A</span>
      <h1>Agathe training</h1>
    </div>
    <span id="pill" class="pill none"><span class="dot" aria-hidden="true"></span><span
      id="pill-text">Loading</span></span>
    <code id="run" class="run-name" hidden></code>
    <p id="updated" class="updated"><span class="live" aria-hidden="true"></span><span
      id="updated-t"></span></p>
  </div>
</header>
<main class="wrap">
  <p id="offline" class="callout bad" role="alert" hidden></p>
  <p id="stale" class="callout warn" role="status" hidden></p>
  <section id="jobs-card" class="card" aria-labelledby="jobs-title" hidden>
    <div class="card-head"><h2 id="jobs-title">Background jobs</h2><div class="job-head-end">
      <span id="jobs-sub" class="legend"></span><button id="jobs-archive" type="button"
      class="archive" data-archive="" hidden>Archive finished</button></div></div>
    <div id="jobs" class="jobs"></div>
  </section>
  <section id="hero" class="card hero empty" aria-labelledby="message">
    <div class="hero-main">
      <div id="ring" class="ring" role="progressbar" aria-label="Training progress"
        aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
        <svg viewBox="0 0 120 120" aria-hidden="true">
          <circle class="track" cx="60" cy="60" r="52"/>
          <circle id="ring-arc" class="arc" cx="60" cy="60" r="52" pathLength="100"/>
        </svg>
        <div class="ring-text"><b id="ring-pct">0%</b><span id="ring-sub">complete</span></div>
      </div>
      <div class="hero-text">
        <p id="eyebrow" class="eyebrow">Right now</p>
        <h2 id="message" class="message" aria-live="polite">Loading&hellip;</h2>
        <p id="progress-label" class="progress-label"></p>
      </div>
    </div>
    <div class="facts">
      <div class="fact"><span id="eta-k" class="k">ETA</span><b id="eta-v" class="v"></b><span
        id="eta-s" class="s"></span></div>
      <div class="fact"><span id="time-k" class="k">Training time</span><b id="time-v"
        class="v"></b><span id="time-s" class="s"></span></div>
      <div class="fact"><span id="cost-k" class="k">Spent so far</span><b id="cost-v"
        class="v"></b><span id="cost-s" class="s"></span></div>
      <div class="fact machine"><span class="k">GPU machine</span><b id="mach-v"
        class="v"></b><span id="mach-s" class="s"></span></div>
    </div>
    <p id="billing" class="callout warn" role="status" hidden></p>
  </section>
  <div id="session-view" class="stack" hidden>
    <section class="card" aria-labelledby="stages-title">
      <div class="card-head"><h2 id="stages-title">What is happening, step by step</h2></div>
      <ol id="stepper" class="stepper"></ol>
    </section>
    <div class="cols">
      <section class="card" aria-labelledby="chart-title">
        <div class="card-head">
          <h2 id="chart-title">Is the model learning?</h2>
          <p id="legend" class="legend"></p>
        </div>
        <div id="chart" class="chart">
          <div id="plot"></div>
          <div id="tip" class="tip" hidden></div>
        </div>
        <p class="caption">Loss going down means the model is learning. Validation loss is the
          same measurement on text it never trained on: if it goes up while training loss goes
          down, the model is memorizing its examples instead of learning.</p>
      </section>
      <section class="card log-card" aria-labelledby="log-title">
        <div class="card-head">
          <h2 id="log-title">Live log</h2>
          <div class="seg" role="group" aria-label="Show log lines from">
            <button type="button" data-filter="all" aria-pressed="true">All</button>
            <button type="button" data-filter="mac" aria-pressed="false">Mac</button>
            <button type="button" data-filter="gpu" aria-pressed="false">GPU</button>
          </div>
        </div>
        <div class="log-box">
          <div id="log" class="log" role="log" aria-live="off" aria-label="Live log"
            tabindex="0"></div>
          <button id="jump" type="button" class="jump" hidden>Jump to latest &darr;</button>
        </div>
      </section>
    </div>
  </div>
</main>
<footer class="wrap foot">Data: <code id="source">lab/gpu-session/session.json</code> &middot;
  refreshes every second</footer>
<script>
"use strict";
/*TIME_SCRIPT*/
/*CHART_SCRIPT*/
/*LOG_SCRIPT*/
/*JOBS_SCRIPT*/
/*SESSION_SCRIPT*/
</script>
</body>
</html>
"""

PAGE = (
  _TEMPLATE.replace("/*POLICY*/", POLICY)
  .replace("/*STYLE*/", STYLE + JOBS_STYLE)
  .replace("/*TIME_SCRIPT*/", TIME_SCRIPT)
  .replace("/*CHART_SCRIPT*/", CHART_SCRIPT)
  .replace("/*LOG_SCRIPT*/", LOG_SCRIPT)
  .replace("/*JOBS_SCRIPT*/", JOBS_SCRIPT)
  .replace("/*SESSION_SCRIPT*/", SESSION_SCRIPT)
)
