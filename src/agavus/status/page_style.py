"""The page's stylesheet: design tokens for light and dark, then one block per component.

Spacing sits on an 8 px grid (--s1 .. --s6), there is one accent colour plus the four status
colours, and every colour pair keeps a readable contrast in both schemes.
"""

TOKENS = r"""
:root {
  --s1: 4px; --s2: 8px; --s3: 16px; --s4: 24px; --s5: 32px; --s6: 48px;
  --radius: 16px; --radius-sm: 12px;
  --font: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  --bg: #f4f5f9; --card: #ffffff; --soft: #f1f3f8;
  --ink: #141821; --ink-2: #4a5365; --ink-3: #667085;
  --line: #e4e7ee; --line-strong: #cfd5e1; --grid: #e9ecf3;
  --accent: #3b5bdb; --accent-soft: #e7ecff; --accent-ink: #2a45b4;
  --ok: #12805c; --ok-soft: #dcf5e9; --ok-ink: #0b5e43;
  --warn: #b45309; --warn-soft: #fff3d6; --warn-ink: #763f06; --warn-line: #efcf86;
  --bad: #c0291f; --bad-soft: #fde8e5; --bad-ink: #9a1c13; --bad-line: #f3b9b3;
  --warm: #d4690c;
  --shadow: 0 1px 2px rgba(16, 24, 40, .05), 0 8px 24px rgba(16, 24, 40, .06);
  --term-bg: #0f1420; --term-ink: #dce2ee; --term-dim: #7d889b; --term-line: #1b2233;
  --tip-bg: #172033; --tip-ink: #f2f5fb;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0a0d13; --card: #131822; --soft: #1a202c;
    --ink: #e9edf5; --ink-2: #b2bccc; --ink-3: #8f9ab0;
    --line: #232b39; --line-strong: #333d4f; --grid: #1d2431;
    --accent: #8ea6ff; --accent-soft: #1c2748; --accent-ink: #b9c8ff;
    --ok: #3ddc97; --ok-soft: #123628; --ok-ink: #86eabd;
    --warn: #fbbf24; --warn-soft: #3a2c0b; --warn-ink: #fcd582; --warn-line: #6b4f12;
    --bad: #ff7b72; --bad-soft: #3d1917; --bad-ink: #ffaaa3; --bad-line: #74302b;
    --warm: #f6a04d;
    --shadow: 0 1px 2px rgba(0, 0, 0, .4), 0 8px 24px rgba(0, 0, 0, .35);
    --term-bg: #080b10; --term-line: #151b27;
  }
}
"""

BASE = r"""
* { box-sizing: border-box; }
html { color-scheme: light dark; }
body {
  margin: 0; color: var(--ink); background: var(--bg); font: 15px/1.5 var(--font);
  font-variant-numeric: tabular-nums; -webkit-font-smoothing: antialiased;
}
h1, h2, p, ol { margin: 0; }
code { font-family: var(--mono); }
.wrap { max-width: 1152px; margin: 0 auto; padding: 0 var(--s3); }
main.wrap { display: grid; gap: var(--s3); padding-top: var(--s4); padding-bottom: var(--s4); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 6px; }
[hidden] { display: none !important; }
.card {
  min-width: 0; padding: var(--s4); background: var(--card); border: 1px solid var(--line);
  border-radius: var(--radius); box-shadow: var(--shadow);
}
.card-head {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: var(--s2) var(--s3); margin-bottom: var(--s3);
}
h2 { font-size: 1.0625rem; font-weight: 650; letter-spacing: -.005em; }
.caption { margin-top: var(--s3); color: var(--ink-2); font-size: .8125rem; }
.callout {
  display: flex; align-items: flex-start; gap: 12px; padding: 12px var(--s3);
  border: 1px solid; border-radius: var(--radius-sm); font-size: .875rem; font-weight: 500;
}
.callout::before {
  flex: none; width: 20px; height: 20px; border-radius: 50%; color: var(--card);
  font: 700 .75rem/20px var(--font); text-align: center; content: "!";
}
.callout.warn {
  color: var(--warn-ink);
  background: var(--warn-soft);
  border-color: var(--warn-line);
}
.callout.warn::before { background: var(--warn); }
.callout.bad { color: var(--bad-ink); background: var(--bad-soft); border-color: var(--bad-line); }
.callout.bad::before { background: var(--bad); }
.foot { padding-bottom: var(--s5); color: var(--ink-3); font-size: .75rem; text-align: center; }
.foot code { overflow-wrap: anywhere; }
.stack { display: grid; gap: var(--s3); }
"""

HEADER = r"""
.top {
  position: sticky; top: 0; z-index: 5; border-bottom: 1px solid var(--line);
  background: color-mix(in srgb, var(--bg) 82%, transparent);
  -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
}
.top-in {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--s2) var(--s3);
  padding-top: 12px;
  padding-bottom: 12px;
}
.brand { display: flex; align-items: center; gap: 12px; }
.brand h1 { font-size: 1.125rem; font-weight: 650; letter-spacing: -.01em; }
.mark {
  display: grid; place-items: center; width: 32px; height: 32px; border-radius: 10px;
  color: #fff; font-weight: 700; background: linear-gradient(135deg, #5b7cff, #3b46c9);
}
.pill {
  display: inline-flex; align-items: center; gap: var(--s2); padding: 6px 16px 6px 12px;
  border-radius: 999px; font-size: .9375rem; font-weight: 650; color: var(--ink-2);
  background: var(--soft);
}
.pill .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.pill.run { color: var(--accent-ink); background: var(--accent-soft); }
.pill.run .dot { animation: pulse 1.8s ease-in-out infinite; }
.pill.done { color: var(--ok-ink); background: var(--ok-soft); }
.pill.fail { color: var(--bad-ink); background: var(--bad-soft); }
.pill.wait { color: var(--warn-ink); background: var(--warn-soft); }
.run-name {
  padding: 4px 10px; border-radius: 8px; color: var(--ink-2); background: var(--soft);
  font-size: .8125rem; overflow-wrap: anywhere;
}
.updated {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-left: auto;
  color: var(--ink-3);
  font-size: .8125rem;
}
.updated .live { display: none; width: 6px; height: 6px; border-radius: 50%; }
.updated.on .live {
  display: block;
  background: var(--ok);
  animation: pulse 1.8s ease-in-out infinite;
}
.updated.old { color: var(--warn-ink); }
.updated.old .live { display: block; background: var(--warn); }
@keyframes pulse { 50% { opacity: .35; transform: scale(.8); } }
@keyframes spin { to { transform: rotate(360deg); } }
"""

HERO = r"""
.hero { --ring: var(--accent); }
.hero.done { --ring: var(--ok); }
.hero.fail { --ring: var(--bad); }
.hero.wait { --ring: var(--warn); }
.hero-main { display: flex; align-items: center; gap: var(--s4); }
.ring { position: relative; flex: none; width: 128px; height: 128px; }
.ring svg { display: block; width: 100%; height: 100%; transform: rotate(-90deg); }
.ring circle { fill: none; stroke-width: 10; }
.ring .track { stroke: var(--soft); }
.ring .arc {
  stroke: var(--ring); stroke-linecap: round; stroke-dasharray: 100; stroke-dashoffset: 100;
  transition: stroke-dashoffset .8s cubic-bezier(.2, .8, .2, 1);
}
.ring-text {
  position: absolute;
  inset: 0;
  display: grid;
  place-content: center;
  text-align: center;
}
.ring-text b { font-size: 1.875rem; font-weight: 650; letter-spacing: -.02em; line-height: 1.1; }
.ring-text span { color: var(--ink-3); font-size: .75rem; }
.hero-text { min-width: 0; }
.eyebrow {
  color: var(--ink-3);
  font-size: .75rem;
  font-weight: 650;
  letter-spacing: .08em;
  text-transform: uppercase;
}
.message {
  margin: var(--s1) 0 var(--s2); font-size: clamp(1.375rem, 1rem + 1.6vw, 2rem); font-weight: 650;
  line-height: 1.2; letter-spacing: -.02em; text-wrap: balance; overflow-wrap: anywhere;
}
.hero.fail .message { color: var(--bad-ink); }
.progress-label { color: var(--ink-2); font-weight: 500; }
.facts {
  display: grid; gap: var(--s2); margin-top: var(--s4);
  grid-template-columns: repeat(auto-fit, minmax(208px, 1fr));
}
.fact {
  min-width: 0;
  padding: var(--s3);
  border-radius: var(--radius-sm);
  background: var(--soft);
}
.fact .k {
  display: block;
  color: var(--ink-3);
  font-size: .75rem;
  font-weight: 650;
  letter-spacing: .06em;
  text-transform: uppercase;
}
.fact .v {
  display: block;
  margin-top: var(--s1);
  font-size: 1.25rem;
  font-weight: 650;
  line-height: 1.25;
  letter-spacing: -.01em;
  overflow-wrap: anywhere;
}
.fact .s { display: block; margin-top: 2px; color: var(--ink-2); font-size: .8125rem; }
.hero .callout { margin-top: var(--s3); }
.hero.empty .ring, .hero.empty .fact:not(.machine), .hero.empty .eyebrow { display: none; }
@media (max-width: 560px) {
  .card { padding: var(--s3); }
  .hero-main { flex-direction: column; align-items: flex-start; gap: var(--s3); }
}
"""

STEPPER = r"""
.stepper {
  display: grid; gap: 12px; padding: 0; list-style: none;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr));
}
.stage {
  display: grid; grid-template-columns: 24px minmax(0, 1fr); gap: 12px; padding: 12px;
  border: 1px solid var(--line); border-radius: var(--radius-sm); background: var(--card);
  transition: border-color .3s, background-color .3s;
}
.stage .ico {
  display: grid; place-items: center; width: 24px; height: 24px; border-radius: 50%;
  border: 2px solid var(--line-strong); font-size: .75rem; font-weight: 700;
}
.stage.done .ico { border: 0; color: var(--ok-ink); background: var(--ok-soft); }
.stage.done .ico::before { content: "\2713"; }
.stage.skipped .ico { border: 0; color: var(--ink-2); background: var(--soft); font-size: 1.25rem; }
.stage.skipped .ico::before { content: "\21B7"; }
.stage.failed .ico { border: 0; color: var(--card); background: var(--bad); }
.stage.failed .ico::before { content: "\2715"; }
.stage.running .ico {
  border-color: var(--accent-soft); border-top-color: var(--accent);
  animation: spin .9s linear infinite;
}
.stage.running { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
.stage.failed { border-color: var(--bad); background: var(--bad-soft); }
.stale-view .stage.running .ico { animation-play-state: paused; }
.stage .name { font-size: .875rem; font-weight: 650; line-height: 1.3; }
.stage .meta { margin-top: 2px; color: var(--ink-3); font-size: .75rem; font-weight: 500; }
.stage.done .meta { color: var(--ok-ink); }
.stage.running .meta { color: var(--accent-ink); }
.stage.failed .meta { color: var(--bad-ink); }
.stage .help {
  margin-top: var(--s2);
  color: var(--ink-2);
  font-size: .78125rem;
  line-height: 1.45;
}
.stage .detail {
  display: -webkit-box; margin-top: var(--s2); padding: 4px var(--s2); overflow: hidden;
  border-radius: 8px; color: var(--ink-2); background: var(--soft); overflow-wrap: anywhere;
  font: .71875rem/1.45 var(--mono); -webkit-box-orient: vertical; -webkit-line-clamp: 2;
}
"""

CHART = r"""
.cols { display: grid; gap: var(--s3); grid-template-columns: repeat(2, minmax(0, 1fr)); }
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: var(--s1) var(--s3);
  color: var(--ink-2);
  font-size: .8125rem;
}
.legend i {
  display: inline-block;
  width: 10px;
  height: 10px;
  margin-right: 6px;
  border-radius: 50%;
}
.legend .a i { background: var(--accent); }
.legend .b i { border: 2px solid var(--warm); background: var(--card); }
.legend b { color: var(--ink); font-weight: 650; }
.chart { position: relative; }
.chart svg { display: block; touch-action: pan-y; }
.chart .ax { fill: var(--ink-3); font: 11px var(--font); }
.chart .ax-title { fill: var(--ink-3); font: 600 11px var(--font); letter-spacing: .04em; }
.chart .gl { stroke: var(--grid); stroke-width: 1; }
.chart .base { stroke: var(--line-strong); stroke-width: 1; }
.chart .l-train {
  fill: none;
  stroke: var(--accent);
  stroke-width: 2.25;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.chart .l-valid {
  fill: none;
  stroke: var(--warm);
  stroke-width: 1.5;
  stroke-dasharray: 4 4;
  opacity: .65;
}
.chart .p-valid { fill: var(--card); stroke: var(--warm); stroke-width: 2; }
.chart .p-now { fill: var(--accent); stroke: var(--card); stroke-width: 2; }
.chart .halo { fill: var(--accent); opacity: .18; }
.chart .guide { stroke: var(--ink-3); stroke-width: 1; stroke-dasharray: 3 3; }
.chart .hv-a { fill: var(--accent); stroke: var(--card); stroke-width: 2; }
.chart .hv-b { fill: var(--warm); stroke: var(--card); stroke-width: 2; }
.empty-chart {
  display: grid; place-items: center; height: 240px; padding: var(--s3); color: var(--ink-3);
  border: 1px dashed var(--line-strong); border-radius: var(--radius-sm); text-align: center;
}
.tip {
  position: absolute; z-index: 2; min-width: 148px; padding: 8px 12px; pointer-events: none;
  color: var(--tip-ink); background: var(--tip-bg); border-radius: 10px; font-size: .75rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, .25);
}
.tip b { display: block; margin-bottom: 4px; font-size: .8125rem; }
.tip div { display: flex; justify-content: space-between; gap: var(--s3); }
.tip .v { font-weight: 650; }
"""

LOG = r"""
.log-card { display: flex; flex-direction: column; }
.seg { display: inline-flex; padding: 2px; border-radius: 10px; background: var(--soft); }
.seg button {
  padding: 4px 12px; border: 0; border-radius: 8px; color: var(--ink-2); background: none;
  font: 600 .75rem var(--font); cursor: pointer;
}
.seg button[aria-pressed="true"] {
  color: var(--ink);
  background: var(--card);
  box-shadow: 0 1px 2px rgba(16, 24, 40, .12);
}
.log-box {
  position: relative;
  flex: 1;
  overflow: hidden;
  border-radius: var(--radius-sm);
  background: var(--term-bg);
}
.log {
  height: 360px; padding: var(--s2) 0; overflow-y: auto; color: var(--term-ink);
  font: .78125rem/1.6 var(--mono); scrollbar-width: thin; scrollbar-color: #3a4357 transparent;
}
.log:focus-visible { outline-offset: -2px; border-radius: var(--radius-sm); }
.line {
  display: grid;
  grid-template-columns: 64px 36px minmax(0, 1fr);
  gap: 0 var(--s2);
  padding: 1px 12px;
  animation: fade .4s ease-out;
}
.line:hover { background: rgba(255, 255, 255, .04); }
.line .t { color: var(--term-dim); }
.line .b {
  align-self: start;
  margin-top: 3px;
  padding: 1px 0;
  border-radius: 4px;
  font-size: .625rem;
  font-weight: 700;
  letter-spacing: .06em;
  text-align: center;
}
.line.mac .b { color: #aebfff; background: rgba(142, 166, 255, .16); }
.line.gpu .b { color: #74eab6; background: rgba(61, 220, 151, .14); }
.line .m { white-space: pre-wrap; overflow-wrap: anywhere; }
.log.only-mac .line.gpu, .log.only-gpu .line.mac { display: none; }
.log-empty { padding: var(--s3); color: var(--term-dim); }
.jump {
  position: absolute; right: var(--s3); bottom: 12px; padding: 6px 14px; border: 0;
  border-radius: 999px;
  color: #fff; background: var(--accent); font: 650 .75rem var(--font); cursor: pointer;
  box-shadow: 0 4px 16px rgba(0, 0, 0, .35);
}
@media (prefers-color-scheme: dark) { .jump { color: #0a0d13; } }
@keyframes fade { from { opacity: 0; } }
@media (max-width: 900px) { .cols { grid-template-columns: minmax(0, 1fr); } }
@media (max-width: 560px) {
  .log { height: 320px; }
  .line { grid-template-columns: 56px 32px minmax(0, 1fr); padding: 1px var(--s2); }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .stage.running .ico { border-right-color: var(--accent); }
}
"""

STYLE = TOKENS + BASE + HEADER + HERO + STEPPER + CHART + LOG
