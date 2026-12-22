"use strict";
// fs-engine front-end. No framework: one state object, small render functions.
// Everything shown comes from scraped or uploaded data, so ALL text goes through esc().

const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const safeUrl = (u) => (/^https?:\/\//i.test(u || "") ? u : null);
const api = async (path, opts) => {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `${r.status} ${r.statusText}`);
  return r.json();
};
const fmt = (v) => (typeof v === "number" ? (Math.abs(v) >= 1000 ? v.toLocaleString("en-IN", { maximumFractionDigits: 0 }) : +v.toFixed(2)) : v ?? "");

const STAGES = [
  ["planner", "Plan the research"], ["collector", "Collect sources"], ["cleaner", "Clean and structure"],
  ["critic", "Check coverage"], ["enricher", "Fill gaps and link entities"], ["analyst", "Find patterns"],
  ["reporter", "Write the report"],
];
const STARTERS = [
  { q: "Analyse this sales data: clean it, find anomalies and trends, and advise management.", file: "sales_messy.csv", note: "Messy file with duplicates, mixed dates and planted anomalies" },
  { q: "Clean this company list, merge duplicates, fill the missing HQ cities, founded years and sectors, and show how the companies spread by sector and city.", file: "companies_messy.json", note: "30 rows with gaps, aliases and duplicate names" },
  { q: "Compare Kestrel Foods and Tarangini Textiles on growth, margins and risks, and say which one looks healthier.", file: "docs/", note: "Three short reports: questions answered with citations" },
  { q: "Build a structured dataset of Indian quick-commerce companies (funding raised, founders, HQ city, founded year) and surface the key competitive insights.", note: "Web research, about 2–3 minutes" },
  { q: "Which Indian EV two-wheeler makers matter most right now, and what risks do recent news reports show?", note: "Web and news research" },
];

const state = { runId: null, files: [], es: null, which: "clean", flagged: new Set(), fills: {}, charts: [], tableTimer: null };

/* ---------------- theme ---------------- */
function setTheme(name) {
  if (!["bauhaus", "brutal", "deck"].includes(name)) name = "bauhaus";
  $("#theme-css").href = `themes/${name}.css`;
  document.querySelectorAll(".look button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.theme === name)));
  localStorage.setItem("fs-theme", name);
  const u = new URL(location.href); u.searchParams.set("theme", name); history.replaceState(null, "", u);
  $("#theme-css").onload = () => drawCharts();  // chart colours come from the theme
}

/* ---------------- attachments ---------------- */
function renderAttached() {
  $("#attached").innerHTML = state.files.map((f, i) =>
    `<li>${esc(f.name)}<button type="button" aria-label="Remove ${esc(f.name)}" data-i="${i}">×</button></li>`).join("");
}
async function attach(fileList) {
  for (const f of fileList) {
    const fd = new FormData(); fd.append("file", f);
    try { state.files.push(await api("/api/upload", { method: "POST", body: fd })); }
    catch (e) { logLine("upload", `Could not attach ${f.name}: ${e.message}`); }
  }
  renderAttached();
}

/* ---------------- run + live trace ---------------- */
function resetTrace() {
  $("#rail").innerHTML = STAGES.map(([k, label]) =>
    `<li data-stage="${k}" data-state="idle"><span class="lamp" aria-hidden="true"></span><span>${label}</span><span class="meta"></span></li>`).join("");
  $("#log").innerHTML = "";
}
function logLine(node, msg) {
  const p = document.createElement("p");
  p.innerHTML = `<b>${esc(node)}</b> ${esc(msg)}`;
  $("#log").prepend(p);
}
function onStep(s) {
  const li = document.querySelector(`#rail li[data-stage="${s.node}"]`);
  if (s.message === "started") {
    if (li) li.dataset.state = "running";
    if (li) $("#working-stage").textContent = li.children[1].textContent;
    return;
  }
  if (li && s.duration_ms) {
    li.dataset.state = "done";
    const pass = Number(li.dataset.pass || 0) + 1; li.dataset.pass = pass;
    li.querySelector(".meta").textContent = `${(s.duration_ms / 1000).toFixed(1)} s${pass > 1 ? ` · pass ${pass}` : ""}`;
  }
  if (s.node === "system" && s.message.startsWith("failed")) {
    document.querySelectorAll('#rail li[data-state="running"]').forEach((l) => (l.dataset.state = "failed"));
  }
  logLine(s.node, s.message);
  if (s.node !== "system") $("#working-last").textContent = s.message;
}
function follow(runId) {
  if (state.es) state.es.close();
  resetTrace();
  const es = new EventSource(`/api/runs/${runId}/stream`);
  state.es = es;
  es.addEventListener("step", (e) => onStep(JSON.parse(e.data)));
  es.addEventListener("end", async (e) => {
    es.close();
    $("#run-btn").disabled = false; $("#run-btn").textContent = "Run analysis";
    const { status } = JSON.parse(e.data);
    $("#working").hidden = true;
    if (status === "done") await loadResult(runId);
    else { $("#welcome").hidden = false; logLine("system", "The run stopped. Read the last step above for the reason, then run again."); }
    loadHistory();
  });
  es.onerror = () => { /* the browser retries automatically; the server replays steps */ };
}
async function startRun(question) {
  $("#run-btn").disabled = true; $("#run-btn").textContent = "Running…";
  try {
    const { run_id } = await api("/api/runs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, files: state.files.map((f) => f.path) }),
    });
    state.runId = run_id; location.hash = run_id;
    $("#welcome").hidden = true; $("#result").hidden = true;
    $("#working-q").textContent = question; $("#working-stage").textContent = "Starting"; $("#working-last").textContent = "";
    $("#working").hidden = false;
    follow(run_id);
  } catch (e) {
    $("#run-btn").disabled = false; $("#run-btn").textContent = "Run analysis";
    logLine("system", `Could not start: ${e.message}`);
  }
}

/* ---------------- result ---------------- */
function md(text) {
  // tiny markdown: headings, bullets, paragraphs (input already escaped)
  return esc(text).split(/\n{2,}/).map((block) => {
    if (block.startsWith("# ")) return `<h1>${block.slice(2)}</h1>`;
    if (block.startsWith("## ")) {
      const [h, ...rest] = block.split("\n");
      return `<h2>${h.slice(3)}</h2>` + (rest.length ? md(rest.join("\n")) : "");
    }
    if (/^- /m.test(block)) return `<ul>${block.split("\n").filter((l) => l.startsWith("- ")).map((l) => `<li>${l.slice(2)}</li>`).join("")}</ul>`;
    return `<p>${block.replace(/\n/g, "<br>")}</p>`;
  }).join("");
}
function composition(ins) {
  // shape area ∝ number of insights at that severity
  const n = { hi: 0, med: 0, low: 0 };
  ins.forEach((i) => (n[i.severity === "high" ? "hi" : i.severity] += 1));
  const max = Math.max(1, n.hi, n.med, n.low);
  const size = (k) => (n[k] ? 30 + 70 * Math.sqrt(n[k] / max) : 0);
  const spots = { hi: [0, 0], med: [38, 22], low: [8, 46] };
  $("#composition").innerHTML = ["hi", "med", "low"].filter((k) => n[k]).map((k) => {
    const s = size(k) * 0.62;
    return `<span class="c-${k}" style="width:${s}%;height:${s}%;left:${spots[k][0]}%;top:${spots[k][1]}%"></span>`;
  }).join("");
  $("#composition").title = `${n.hi} high, ${n.med} medium, ${n.low} low`;
}
const tagLabel = (id) => ({ sig: "statistic", rec: "record", src: "source", doc: "document", ent: "entity" }[id.slice(0, 3)] || "evidence");

async function loadResult(runId) {
  const [run, insights, signals, sources] = await Promise.all([
    api(`/api/runs/${runId}`), api(`/api/runs/${runId}/insights`), api(`/api/runs/${runId}/signals`), api(`/api/runs/${runId}/sources`),
  ]);
  $("#welcome").hidden = true; $("#working").hidden = true; $("#result").hidden = false;
  $("#summary").innerHTML = run.summary ? md(run.summary) : `<h1>${esc(run.question)}</h1>`;
  composition(insights);

  const order = { high: 0, med: 1, low: 2 };
  insights.sort((a, b) => order[a.severity] - order[b.severity] || b.confidence - a.confidence);
  $("#insights").innerHTML = insights.map((i) => `
    <li class="insight">
      <span class="sev sev-${i.severity}" role="img" aria-label="${i.severity} severity"></span>
      <div>
        <h3>${esc(i.title)}</h3>
        <p>${esc(i.body)}</p>
        <div class="tags">${i.evidence_ids.map((e, k) => `<button type="button" class="tag" data-ev="${esc(e)}">${tagLabel(e)} ${k + 1}</button>`).join("") || '<span class="muted">no linked evidence, treat with care</span>'}</div>
      </div>
      <span class="dial" style="--v:${i.confidence}" role="img" aria-label="confidence ${Math.round(i.confidence * 100)} percent"><i></i><b>${Math.round(i.confidence * 100)}</b></span>
    </li>`).join("") || `<li class="muted">No insights were produced.</li>`;

  const conflicts = signals.filter((s) => s.kind === "conflict");
  $("#conflicts-wrap").hidden = !conflicts.length;
  $("#conflicts").innerHTML = conflicts.map((c) => `<li>${esc(c.detail)}</li>`).join("");

  state.flagged = new Set(signals.filter((s) => s.kind === "anomaly" || s.kind === "outlier").flatMap((s) => s.record_ids));
  state.fills = {};
  (run.stats?.fills || []).forEach((f) => (state.fills[`${f.rid}|${f.field}`] = f));

  $("#sources").innerHTML = sources.map((s) => {
    const u = safeUrl(s.uri);
    return `<li>${u ? `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${esc(s.title || u)}</a>` : esc(s.title || s.uri)}<small>${esc(s.kind)}${s.kind === "file" ? "" : `, fetched ${esc(String(s.fetched_at).slice(0, 16).replace("T", " "))}`}</small></li>`;
  }).join("") || '<li class="muted">No external sources.</li>';

  const st = run.stats || {};
  $("#quality").textContent = st.rows_in != null
    ? `${st.rows_in} rows in, ${st.rows_out} after cleaning, ${st.exact_dupes || 0} duplicates removed, ${(st.fills || []).length} cells filled by AI, average completeness ${Math.round((st.avg_quality || 0) * 100)}%`
    : "";
  $("#exports").innerHTML = [["csv", "Download cleaned data (CSV)"], ["json", "Download everything (JSON)"], ["md", "Download report (Markdown)"]]
    .map(([f, l]) => `<a class="btn" href="/api/runs/${runId}/export?fmt=${f}">${l}</a>`).join("");
  $("#answer").innerHTML = "";
  $("#evidence").innerHTML = '<p class="muted">Select any evidence tag on an insight to see the record, statistic or source behind it.</p>';

  state.charts = await api(`/api/runs/${runId}/charts`);
  drawCharts();
  state.which = "clean"; setTab("clean");
  refreshUsage();
}

/* ---------------- evidence ---------------- */
async function showEvidence(id, btn) {
  document.querySelectorAll(".tag[aria-pressed]").forEach((b) => b.removeAttribute("aria-pressed"));
  if (btn) btn.setAttribute("aria-pressed", "true");
  const box = $("#evidence");
  try {
    const e = await api(`/api/evidence/${encodeURIComponent(id)}`);
    let html = `<p class="ev-kind">${esc(tagLabel(id))}</p>`;
    if (e.type === "signals") {
      html += `<h3>${esc(e.kind)} in ${esc(e.metric)}</h3><p>${esc(e.detail)}</p>`;
      if (e.zscore != null) html += `<dl><dt>Distance from typical</dt><dd>${esc(e.zscore)} robust z</dd></dl>`;
      if (e.record_ids?.length) html += `<div class="tags">${e.record_ids.slice(0, 12).map((r, k) => `<button type="button" class="tag" data-ev="${esc(r)}">record ${k + 1}</button>`).join("")}</div>`;
    } else if (e.type === "records") {
      html += `<dl>${Object.entries(e.fields).map(([k, v]) => {
        const f = state.fills[`${id}|${k}`];
        return `<dt>${esc(k)}</dt><dd>${esc(fmt(v))}${f ? ` <span class="fill-swatch" title="${esc(f.reason || "")}">ai ${Math.round(f.confidence * 100)}%</span>` : ""}</dd>`;
      }).join("")}</dl><p class="muted">Completeness ${Math.round(e.quality_score * 100)}%</p>`;
      if (e.source_ids?.length) html += `<div class="tags">${e.source_ids.map((s, k) => `<button type="button" class="tag" data-ev="${esc(s)}">source ${k + 1}</button>`).join("")}</div>`;
    } else if (e.type === "sources") {
      const u = safeUrl(e.uri);
      html += `<h3>${esc(e.title || e.uri)}</h3><dl><dt>Type</dt><dd>${esc(e.kind)}</dd><dt>Fetched</dt><dd>${esc(String(e.fetched_at).slice(0, 16))}</dd></dl>`
        + (u ? `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">Open the original page</a>` : "");
    } else {
      html += `<blockquote>${esc((e.text || JSON.stringify(e)).slice(0, 3000))}</blockquote>`;
    }
    box.innerHTML = html;
  } catch (err) {
    box.innerHTML = `<p>That evidence could not be loaded (${esc(err.message)}).</p>`;
  }
}

/* ---------------- table ---------------- */
function setTab(which) {
  state.which = which;
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.which === which)));
  loadTable();
}
async function loadTable() {
  if (!state.runId) return;
  const q = $("#table-q").value.trim();
  const t = await api(`/api/runs/${state.runId}/table?which=${state.which}&limit=300&q=${encodeURIComponent(q)}`);
  const cols = t.columns.filter((c) => !c.startsWith("_") || c === "_quality");
  const label = (c) => (c === "_quality" ? "completeness" : c);
  $("#table").innerHTML = `<thead><tr>${cols.map((c) => `<th scope="col">${esc(label(c))}</th>`).join("")}</tr></thead><tbody>${
    t.rows.map((r) => {
      const flagged = state.which === "clean" && state.flagged.has(r._rid);
      return `<tr${flagged ? ' class="flagged"' : ""}>${cols.map((c) => {
        const v = r[c];
        const f = state.which === "clean" && state.fills[`${r._rid}|${c}`];
        const shown = c === "_quality" ? `${Math.round(v * 100)}%` : typeof v === "string" && /^\d{4}-\d\d-\d\dT00:00:00/.test(v) ? v.slice(0, 10) : fmt(v);
        return `<td class="${typeof v === "number" ? "num" : ""}${f ? " filled" : ""}"${f ? ` title="Filled by AI, confidence ${Math.round(f.confidence * 100)}%. ${esc(f.reason || "")}"` : ""}>${esc(shown)}</td>`;
      }).join("")}</tr>`;
    }).join("")}</tbody>`;
  $("#table-count").textContent = `${t.total} rows${t.total > 300 ? ", showing 300" : ""}`;
}

/* ---------------- charts ---------------- */
function drawCharts() {
  if (!window.Plotly || !state.charts) return;
  const css = getComputedStyle(document.documentElement);
  const v = (n) => css.getPropertyValue(n).trim();
  const wrap = $("#charts");
  wrap.innerHTML = state.charts.map((_, i) => `<div class="chart" id="chart-${i}"></div>`).join("");
  state.charts.forEach((c, i) => {
    let traces;
    if (c.kind === "line") traces = [{ x: c.x, y: c.y, type: "scatter", mode: "lines+markers", line: { color: v("--chart-1"), width: 3 }, marker: { size: 7 } }];
    else if (c.kind === "bar") traces = [{ x: c.x, y: c.y, type: "bar", marker: { color: v("--chart-1") } }];
    else {
      const pick = (flag) => c.y.map((_, k) => k).filter((k) => c.flag[k] === flag);
      const sub = (ks) => ({ x: ks.map((k) => c.x[k]), y: ks.map((k) => c.y[k]), customdata: ks.map((k) => c.ids[k]) });
      traces = [
        { ...sub(pick(false)), type: "scatter", mode: "markers", name: "typical", marker: { color: v("--chart-2"), size: 6, opacity: .55 } },
        { ...sub(pick(true)), type: "scatter", mode: "markers", name: "unusual", marker: { color: v("--chart-flag"), size: 13, symbol: "diamond", line: { width: 2, color: v("--ink") } } },
      ];
    }
    Plotly.newPlot(`chart-${i}`, traces, {
      title: { text: esc(c.title), font: { family: v("--font-display"), size: 15, color: v("--ink") }, x: 0.02 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: v("--font-data"), color: v("--muted"), size: 11 },
      xaxis: { title: esc(c.xlabel), gridcolor: v("--chart-grid"), zeroline: false },
      yaxis: { title: esc(c.ylabel), gridcolor: v("--chart-grid"), zeroline: false },
      margin: { l: 60, r: 16, t: 44, b: 54 }, showlegend: c.kind === "scatter", legend: { orientation: "h", y: 1.12, x: 1, xanchor: "right" },
    }, { displayModeBar: false, responsive: true });
    if (c.kind === "scatter") document.getElementById(`chart-${i}`).on("plotly_click", (ev) => {
      const id = ev.points[0]?.customdata; if (id) showEvidence(id);
    });
  });
}

/* ---------------- follow-up questions ---------------- */
async function askFollowup(q) {
  const box = $("#answer");
  box.innerHTML = '<p class="muted">Working on it…</p>';
  try {
    const a = await api(`/api/runs/${state.runId}/ask`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) });
    let html = md(a.answer);
    if (a.sql) html += `<details><summary>Query used</summary><pre>${esc(a.sql)}</pre></details>`;
    if (a.rows?.length > 1) {
      const cols = Object.keys(a.rows[0]).filter((c) => c !== "_rid");
      html += `<details><summary>${a.rows.length} result rows</summary><div class="table-wrap"><table><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${a.rows.map((r) => `<tr>${cols.map((c) => `<td>${esc(fmt(r[c]))}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>`;
    }
    if (a.citations?.length) html += `<div class="tags">${a.citations.map((c) => `<button type="button" class="tag" data-ev="${esc(c.source_id)}">[${c.n}] ${esc(c.title.slice(0, 40))}</button>`).join("")}</div>`;
    box.innerHTML = html;
  } catch (e) {
    box.innerHTML = `<p>No answer: ${esc(e.message)}</p>`;
  }
}

/* ---------------- history, health ---------------- */
async function loadHistory() {
  const runs = await api("/api/runs?limit=15").catch(() => []);
  $("#history").innerHTML = runs.map((r) => `<li><a href="#${esc(r.id)}">${esc(r.question.slice(0, 70))}${r.question.length > 70 ? "…" : ""}</a><span class="muted">${esc(r.status)}</span></li>`).join("") || '<li class="muted">None yet.</li>';
}
async function refreshUsage() {
  const h = await api("/api/health").catch(() => null);
  if (!h) { $("#health").textContent = "Server unreachable"; return; }
  $("#health").innerHTML = `Cloud model<span class="dot ${h.groq ? "on" : ""}"></span>Local model<span class="dot ${h.ollama ? "on" : ""}"></span>${h.offline ? " offline mode" : ""}`;
  $("#usage").textContent = `${h.usage.calls} model calls, ${h.usage.tokens.toLocaleString()} tokens this session`;
}
async function openFromHash() {
  const id = location.hash.slice(1);
  if (!/^run_[a-f0-9]+$/.test(id)) return;
  state.runId = id;
  const run = await api(`/api/runs/${id}`).catch(() => null);
  if (!run) return;
  $("#question").value = run.question;
  follow(id);  // replays the trace, then loads the result
}

/* ---------------- wiring ---------------- */
document.addEventListener("DOMContentLoaded", async () => {
  setTheme(new URL(location.href).searchParams.get("theme") || localStorage.getItem("fs-theme") || "bauhaus");
  resetTrace();
  document.querySelectorAll(".look button").forEach((b) => b.addEventListener("click", () => setTheme(b.dataset.theme)));

  const demos = await api("/api/demo").catch(() => []);
  $("#starters").innerHTML = STARTERS.map((s, i) => `<li><button type="button" data-i="${i}">${esc(s.q)}<small>${esc(s.note)}</small></button></li>`).join("");
  $("#starters").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const s = STARTERS[b.dataset.i];
    $("#question").value = s.q;
    state.files = [];
    // s.file is a name or a folder prefix ("docs/" attaches every file in it)
    if (s.file) demos.filter((d) => d.name.startsWith(s.file)).forEach((d) => state.files.push({ name: d.name, path: d.path }));
    renderAttached();
    $("#question").focus();
  });

  $("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#question").value.trim(); if (q) startRun(q); });
  $("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("#ask-form").requestSubmit(); });
  $("#file-input").addEventListener("change", (e) => attach(e.target.files));
  $("#attached").addEventListener("click", (e) => { const i = e.target.dataset.i; if (i != null) { state.files.splice(+i, 1); renderAttached(); } });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files.length) attach(e.dataTransfer.files); });

  document.body.addEventListener("click", (e) => { const t = e.target.closest(".tag[data-ev]"); if (t) showEvidence(t.dataset.ev, t); });
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.which)));
  $("#table-q").addEventListener("input", () => { clearTimeout(state.tableTimer); state.tableTimer = setTimeout(loadTable, 250); });
  $("#followup").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#followup-q").value.trim(); if (q) askFollowup(q); });
  window.addEventListener("hashchange", openFromHash);

  loadHistory(); refreshUsage(); openFromHash();
});
