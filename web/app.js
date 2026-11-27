// Glacier Thermal Model: browser interface.
// UI code only. The physics runs in Python (glacier_thermal) inside worker.js via Pyodide.

"use strict";

// Optional links shown in the footer (filled in once the GitHub repository exists).
const REPO_URL = "https://github.com/kdivakarla/glacier-thermal-model";

const BLUE = "#2a78d6", ORANGE = "#eb6834", GRAY = "#52514e";
const LAYER_SHADES = { snow: "#e8eef7", firn: "#d5e2f2", ice: "#bcd3ee", debris: "#d9cbb8", rock: "#c9c4bd" };
const KINDS = ["snow", "firn", "ice", "debris", "rock"];

// Mirrors glacier_thermal.materials.DEFAULT_MATERIALS (used to fill new table rows).
const MATERIALS = {
  snow:    { rho: 300,  k: 0.25, c: 2090, kind: "snow" },
  firn:    { rho: 550,  k: 0.80, c: 2090, kind: "firn" },
  ice:     { rho: 917,  k: 2.10, c: 2097, kind: "ice" },
  debris:  { rho: 2000, k: 1.40, c: 800,  kind: "debris" },
  bedrock: { rho: 2700, k: 2.80, c: 800,  kind: "rock" },
};
const layer = (material, thickness) => ({ name: material, thickness, ...MATERIALS[material] });
const STANDARD = () => [layer("snow", 1), layer("firn", 14), layer("ice", 135)];

const BASE = {
  layers: STANDARD(), T_mean: -8, amplitude: 12, trend: 0, step: 0, step_year: 0,
  bottom: "flux", G: 0.06, T_bottom: -2, melt_cap: true, accumulation: 0, advection: "central",
  dz: 0.5, dt_days: 1, years: 30, scheme: "CN", initial: "steady", T_init: -5,
};

// Demo scenarios (each answers one of the science questions).
const PRESETS = [
  { name: "Default: 150 m cold glacier, 30 yr", note: "Seasonal cycle on a cold 150 m column. The bed stays frozen (about −2.9 °C).", p: {} },
  { name: "Q1 · How deep do the seasons reach?", note: "Watch the trumpet curve: the 20 °C yearly range shrinks to about 0.03 °C by 15 m.",
    p: { years: 10 } },
  { name: "Q2 · Snow insulation (5 m of snow)", note: "Compare with Q1: at 5 m depth the yearly range drops from about 4.8 °C (bare ice) to 0.6 °C.",
    p: { years: 10, layers: [layer("snow", 5), layer("ice", 145)] } },
  { name: "Q3 · Climate warming step reaching the bed", note: "+6 °C at year 0. The bed barely moves for 50 years and reaches the melting point after about 380 years.",
    p: { amplitude: 6, step: 6, years: 1500, dt_days: 30 } },
  { name: "Q4 · Geothermal heat warming a cold bed", note: "Starts with a −15 °C bed. With G = 0.10 the bed reaches the melting point after about 610 yr, then melts. Try G = 0.06: it stays frozen.",
    p: { T_mean: -6, amplitude: 6, G: 0.1, initial: "linear", T_init: -15, years: 1500, dt_days: 30 } },
  { name: "Temperate glacier on bedrock (melting cap)", note: "The bed is held at the melting point and melts about 1.6 mm/yr. Untick the melting cap to see the unphysical result.",
    p: { layers: [layer("firn", 10), layer("ice", 50), layer("bedrock", 30)], T_mean: -1, amplitude: 8, G: 0.1, years: 200, dt_days: 5 } },
  { name: "Ice flow: 1000 m, snowfall 0.3 m/yr", note: "Flow carries cold ice down (Pe ≈ 9): the bed stays near −7.9 °C. Set accumulation to 0 and the bed melts.",
    p: { layers: [layer("snow", 1), layer("firn", 14), layer("ice", 985)], T_mean: -20, amplitude: 0, accumulation: 0.3, dz: 5, dt_days: 365, years: 3000 } },
  { name: "Numerics · FTCS above its stability limit", note: "Δt = 2 days is above the FTCS limit (1.32 days): it blows up after about 5 months. Switch to Crank–Nicolson to fix it.",
    p: { scheme: "FTCS", dt_days: 2, years: 2 } },
];

// ----------------------------------------------------------------------------- DOM helpers
const $ = (id) => document.getElementById(id);
const num = (id) => parseFloat($(id).value);
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const setRadio = (name, v) => { document.querySelector(`input[name="${name}"][value="${v}"]`).checked = true; };
const fmt = (x, d = 2) => (x === null || x === undefined || !isFinite(x) ? "–" : Number(x).toFixed(d));
const sig = (x, d = 3) => (x === null || x === undefined || !isFinite(x) ? "–" : Number(x).toPrecision(d));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ----------------------------------------------------------------------------- layer table
function renderLayers(layers) {
  const body = $("layer-rows");
  body.innerHTML = "";
  layers.forEach((L) => body.appendChild(layerRow(L)));
}

function layerRow(L) {
  const tr = document.createElement("tr");
  const kindOpts = KINDS.map((k) => `<option${k === L.kind ? " selected" : ""}>${k}</option>`).join("");
  tr.innerHTML = `
    <td><input type="text" data-f="name" value="${esc(L.name)}" aria-label="Layer name"></td>
    <td><select data-f="kind" aria-label="Layer kind">${kindOpts}</select></td>
    <td><input type="number" data-f="thickness" value="${L.thickness}" min="0" step="any" aria-label="Thickness (m)"></td>
    <td><input type="number" data-f="rho" value="${L.rho}" min="0" step="any" aria-label="Density (kg/m³)"></td>
    <td><input type="number" data-f="k" value="${L.k}" min="0" step="any" aria-label="Conductivity (W/m/K)"></td>
    <td><input type="number" data-f="c" value="${L.c}" min="0" step="any" aria-label="Specific heat (J/kg/K)"></td>
    <td><button type="button" class="icon-btn" title="Remove layer" aria-label="Remove layer">✕</button></td>`;
  tr.querySelector("button").addEventListener("click", () => {
    if ($("layer-rows").children.length > 1) { tr.remove(); onInputChange(); }
  });
  return tr;
}

function readLayers() {
  return [...$("layer-rows").children].map((tr) => {
    const get = (f) => tr.querySelector(`[data-f="${f}"]`).value;
    return { name: get("name"), kind: get("kind"), thickness: parseFloat(get("thickness")),
             rho: parseFloat(get("rho")), k: parseFloat(get("k")), c: parseFloat(get("c")) };
  });
}

// ----------------------------------------------------------------------------- parameters
const SCALAR_IDS = ["T_mean", "amplitude", "trend", "step", "step_year", "G", "T_bottom", "accumulation",
                    "dz", "dt_days", "years", "T_init"];

function readParams() {
  const p = { layers: readLayers() };
  SCALAR_IDS.forEach((id) => { p[id] = num(id); });
  p.bottom = radio("bottom");
  p.advection = radio("advection");
  p.scheme = radio("scheme");
  p.initial = $("initial").value;
  p.melt_cap = $("melt_cap").checked;
  return p;
}

function validate(p) {
  for (const id of SCALAR_IDS) if (!isFinite(p[id])) return `Enter a number for “${id}”.`;
  for (const L of p.layers) {
    if (!L.name.trim()) return "Every layer needs a name.";
    if (!(L.thickness > 0 && L.rho > 0 && L.k > 0 && L.c > 0)) return `Layer “${L.name}”: thickness, ρ, k and c must be positive.`;
  }
  if (!(p.dz > 0 && p.dt_days > 0 && p.years > 0)) return "Δz, Δt and run length must be positive.";
  return null;
}

function applyParams(p) {
  renderLayers(p.layers);
  SCALAR_IDS.forEach((id) => { $(id).value = p[id]; });
  setRadio("bottom", p.bottom);
  setRadio("advection", p.advection);
  setRadio("scheme", p.scheme);
  $("initial").value = p.initial;
  $("melt_cap").checked = p.melt_cap;
  updateVisibility();
}

function updateVisibility() {
  const flux = radio("bottom") === "flux";
  $("G-field").hidden = !flux;
  $("T_bottom-field").hidden = flux;
  const init = $("initial").value;
  $("T_init-field").hidden = init === "steady";
  $("T_init-label").textContent = init === "uniform" ? "Initial temperature (°C)" : "Initial bottom temperature (°C)";
  $("advection-field").hidden = !(num("accumulation") > 0);
}

// ----------------------------------------------------------------------------- worker
let worker = null, pyReady = false, nextId = 1, running = null, previewId = 0, runTimer = null;

function setPyStatus(kind, text) {
  $("py-status").className = `pill ${kind}`;
  $("py-status-text").textContent = text;
}

function startWorker() {
  pyReady = false;
  $("run").disabled = true;
  setPyStatus("loading", "Starting Python…");
  worker = new Worker("worker.js");
  worker.onmessage = onWorkerMessage;
  worker.onerror = (e) => setPyStatus("error", `Worker error: ${e.message || "see console"}`);
}

function send(type, params) {
  const id = nextId++;
  worker.postMessage({ id, type, params });
  return id;
}

function onWorkerMessage(ev) {
  const m = ev.data;
  if (m.type === "status") return setPyStatus("loading", m.text);
  if (m.type === "fatal") return setPyStatus("error", `Could not start Python: ${m.message}`);
  if (m.type === "ready") {
    pyReady = true;
    setPyStatus("ready", "Python ready");
    $("versions").textContent = `Python ${m.versions.python}, NumPy ${m.versions.numpy}, SciPy ${m.versions.scipy}.`;
    $("run").disabled = false;
    requestPreview();
    return;
  }
  if (running && m.id === running.id) return finishRun(m);
  if (m.kind === "preview" && m.id === previewId) {
    if (m.type === "error") return showPreviewError(m.message);
    return showPreview(m.data);
  }
}

// ----------------------------------------------------------------------------- live readouts
let previewTimer = null;
function onInputChange() {
  updateVisibility();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(requestPreview, 250);
}

function requestPreview() {
  const p = readParams();
  const bad = validate(p);
  if (bad) return showPreviewError(bad);
  if (!pyReady || running) return;
  previewId = send("preview", p);
}

function showPreviewError(msg) {
  $("stability").innerHTML = `<span class="warn">⚠ ${esc(msg)}</span>`;
  $("steady-info").textContent = "";
  $("flow-info").textContent = "";
}

function showPreview(d) {
  if (!d.ok) return showPreviewError(d.error);
  const p = readParams();
  let s = `Grid: N = ${d.N} nodes. FTCS stability limit: Δt ≤ <b>${sig(d.dt_limit_days)} days</b> (α = κΔt/Δz² ≤ ½).`;
  if (p.scheme === "FTCS" && p.dt_days > d.dt_limit_days) s += `<br><span class="warn">⚠ Δt exceeds the limit: FTCS will become unstable.</span>`;
  else if (p.scheme === "CN") s += "<br>Crank–Nicolson is unconditionally stable.";
  $("stability").innerHTML = s;

  if (p.bottom === "flux" && d.T_bed_steady !== undefined) {
    const melts = d.T_bed_steady >= d.T_pmp_bed;
    $("steady-info").innerHTML = `Steady-state bed temperature for these settings: <b>${fmt(d.T_bed_steady)} °C</b> ` +
      `(T<sub>pmp</sub> = ${fmt(d.T_pmp_bed)} °C → ${melts ? "<b>bed would melt</b>" : "frozen bed"}).`;
  } else {
    $("steady-info").textContent = "";
  }

  if (p.accumulation > 0) {
    const pe = d.peclet;
    const regime = pe < 1 ? "conduction dominates" : pe < 3 ? "flow and conduction comparable" : "flow dominates: cold ice carried toward the bed";
    let f = `Péclet number Pe = aH/κ = <b>${sig(pe, 2)}</b> (${regime}). Grid Péclet w·Δz/κ = ${sig(d.cell_peclet, 2)}`;
    f += p.advection === "central" && d.cell_peclet > 2
      ? `<br><span class="warn">⚠ Grid Péclet > 2: central differences may wiggle; use upwind or a smaller Δz.</span>`
      : " (central differences are safe below 2).";
    $("flow-info").innerHTML = f;
  } else {
    $("flow-info").textContent = "No ice flow: pure conduction.";
  }
}

// ----------------------------------------------------------------------------- run
function startRun() {
  const p = readParams();
  const bad = validate(p);
  if (bad) { $("run-status").innerHTML = `<span class="warn">⚠ ${esc(bad)}</span>`; return; }
  stopAnimation();
  running = { id: send("run", p), params: p, t0: performance.now() };
  $("run").disabled = true;
  $("stop").disabled = false;
  $("run").textContent = "Running…";
  runTimer = setInterval(() => {
    $("run-status").textContent = `Running in Python… ${((performance.now() - running.t0) / 1000).toFixed(0)} s`;
  }, 250);
}

function endRunUI() {
  clearInterval(runTimer);
  running = null;
  $("run").disabled = !pyReady;
  $("run").textContent = "Run simulation";
  $("stop").disabled = true;
}

function finishRun(m) {
  const params = running.params;
  const secs = (performance.now() - running.t0) / 1000;
  endRunUI();
  if (m.type === "error") {
    $("run-status").innerHTML = `<span class="warn">⚠ ${esc(m.message)}</span>`;
    return;
  }
  $("run-status").textContent = `Finished in ${secs.toFixed(1)} s.`;
  showResult(m.data, params);
  requestPreview();
}

function stopRun() {
  if (!running) return;
  worker.terminate();
  endRunUI();
  $("run-status").textContent = "Stopped. Restarting Python…";
  startWorker();
}

// ----------------------------------------------------------------------------- results
let R = null, xRange = null, animTimer = null;

function showResult(d, params) {
  R = d;
  R.params = params;
  xRange = profileRange(d);
  $("result-msg").innerHTML = statusMessage(d);
  drawProfile(d.t_yr.length - 1);
  drawHeatmap(d);
  drawTrumpet(d);
  drawBed(d);
  const fr = $("frame");
  fr.max = d.t_yr.length - 1;
  fr.value = d.t_yr.length - 1;
  fr.disabled = false;
  $("play").disabled = false;
}

function statusMessage(d) {
  const m = d.meta, lines = [];
  let done = `<b>Done.</b> N = ${m.N} nodes, Δz = ${sig(m.dz)} m, Δt = ${sig(m.dt_days)} days, ${m.n_steps} steps, ${m.scheme === "CN" ? "Crank–Nicolson" : "FTCS"}.`;
  if (m.accumulation_m_yr > 0) done += ` Ice flow: a = ${m.accumulation_m_yr} m/yr, Pe = ${sig(m.peclet, 2)} (${m.advection}).`;
  lines.push(done);
  if (m.blew_up) {
    lines.push(`<span class="warn">⚠ FTCS became unstable at t = ${fmt(d.t_yr[d.t_yr.length - 1])} yr (|T| > 10⁶ °C).</span> ` +
               `Δt = ${sig(m.dt_days)} days is above the limit of ${sig(m.dt_limit_days)} days.`);
    return lines.map((l) => `<p>${l}</p>`).join("");
  }
  const reach = d.t_bed_reaches_pmp_yr;
  const Tend = d.T_bed[d.T_bed.length - 1];
  if (reach !== null) {
    const when = reach === 0 ? "from the start" : `at t = ${fmt(reach)} yr`;
    lines.push(`🔥 Bed reaches the pressure-melting point (${fmt(d.T_pmp_bed)} °C) ${when} → <b>temperate (wet) bed</b>.`);
    if (m.melt_cap) {
      const { rate, total } = basalMelt(d);
      lines.push(`💧 Melting cap on: the bed is held at T<sub>pmp</sub>. Basal melt: <b>${fmt(total, 1)} mm w.e.</b> in total, ` +
                 `<b>${fmt(rate, 2)} mm w.e./yr</b> over the final year.`);
    } else {
      lines.push("Note: the melting cap is off, so temperatures shown above T<sub>pmp</sub> are not physical.");
    }
  } else {
    lines.push(`❄️ Bed stays below T<sub>pmp</sub> (${fmt(d.T_pmp_bed)} °C): <b>frozen (cold) bed</b>. Final bed T = ${fmt(Tend)} °C.`);
  }
  const inside = d.melt_total_mm[d.melt_total_mm.length - 1] - d.melt_basal_mm[d.melt_basal_mm.length - 1];
  if (m.melt_cap && inside > 0.05) lines.push(`Melt inside the column (above the bed): ${fmt(inside, 1)} mm w.e.`);
  return lines.map((l) => `<p>${l}</p>`).join("");
}

function basalMelt(d) {
  const t = d.t_all_yr, mb = d.melt_basal_mm, n = t.length - 1;
  let j = t.findIndex((x) => x >= t[n] - 1);
  if (j < 0 || j === n) j = Math.max(0, n - 1);
  const span = t[n] - t[j];
  return { rate: span > 0 ? (mb[n] - mb[j]) / span : 0, total: mb[n] };
}

// One fixed temperature axis for the whole run (ignores frames after an FTCS blow-up).
function profileRange(d) {
  let lo = Infinity, hi = -Infinity;
  for (const row of d.T) {
    if (row.some((v) => v === null || Math.abs(v) > 1e3)) continue;
    for (const v of row) { if (v < lo) lo = v; if (v > hi) hi = v; }
  }
  for (const v of d.T_pmp) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!isFinite(lo)) { lo = -30; hi = 10; }
  const pad = 0.05 * (hi - lo) + 0.5;
  return [lo - pad, hi + pad];
}

function layerShapes(d) {
  return d.layers.map((L) => ({
    type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: L.top, y1: L.bottom,
    fillcolor: LAYER_SHADES[L.kind] || "#eee", opacity: 0.6, line: { width: 0 }, layer: "below",
  }));
}

function layerLabels(d) {
  return d.layers.map((L) => ({
    xref: "paper", x: 0.99, yref: "y", y: (L.top + L.bottom) / 2, text: esc(L.name), showarrow: false,
    xanchor: "right", font: { size: 10, color: GRAY },
  }));
}

const baseLayout = (title) => ({
  title: { text: title, font: { size: 14 } }, margin: { l: 60, r: 20, t: 40, b: 50 },
  paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: { family: "system-ui, sans-serif", size: 12 },
  legend: { font: { size: 11 }, bgcolor: "rgba(255,255,255,0.8)" },
});
const CONFIG = { responsive: true, displaylogo: false };

function meltingNodes(d, i) {
  const x = [], y = [];
  d.T[i].forEach((v, j) => { if (d.is_ice[j] && v !== null && v >= d.T_pmp[j] - 1e-9) { x.push(v); y.push(d.z[j]); } });
  return { x, y };
}

function drawProfile(i) {
  const d = R;
  const hot = meltingNodes(d, i);
  const traces = [
    { x: d.T[i], y: d.z, mode: "lines", name: "temperature", line: { color: BLUE, width: 2.5 },
      hovertemplate: "%{y:.1f} m: %{x:.2f} °C<extra></extra>" },
    { x: d.T_pmp, y: d.z, mode: "lines", name: "pressure-melting point", line: { color: ORANGE, width: 1.5, dash: "dash" },
      hovertemplate: "T_pmp %{x:.3f} °C at %{y:.1f} m<extra></extra>" },
    { x: hot.x, y: hot.y, mode: "markers", name: d.meta.melt_cap ? "at T_pmp (melting)" : "at/above T_pmp",
      marker: { color: ORANGE, size: 6 }, hoverinfo: "skip" },
  ];
  const layout = baseLayout(`Temperature profile at t = ${fmt(d.t_yr[i])} yr`);
  layout.xaxis = { title: "temperature (°C)", range: xRange, zeroline: false };
  layout.yaxis = { title: "depth (m)", autorange: false, range: [d.z[d.z.length - 1], 0] };
  layout.shapes = [...layerShapes(d),
    { type: "line", xref: "paper", x0: 0, x1: 1, y0: d.z_bed, y1: d.z_bed, line: { color: GRAY, width: 1 } }];
  layout.annotations = layerLabels(d);
  layout.legend = { ...layout.legend, x: 0.01, y: 0.01, xanchor: "left", yanchor: "bottom" };
  Plotly.react("plot-profile", traces, layout, CONFIG);
  $("frame-label").textContent = `t = ${fmt(d.t_yr[i])} yr`;
}

function drawHeatmap(d) {
  const nz = d.z.length, nt = d.t_yr.length;
  const z = Array.from({ length: nz }, (_, j) => Array.from({ length: nt }, (_, i) => {
    const v = d.T[i][j];
    return v === null || Math.abs(v) > 1e3 ? null : v;
  }));
  const layout = baseLayout("Depth–time temperature");
  layout.xaxis = { title: "time (yr)" };
  layout.yaxis = { title: "depth (m)", autorange: "reversed" };
  Plotly.react("plot-heatmap", [{
    type: "heatmap", x: d.t_yr, y: d.z, z, colorscale: "RdBu",
    zmin: xRange[0], zmax: xRange[1], colorbar: { title: { text: "°C" } },
    hovertemplate: "t = %{x:.2f} yr<br>%{y:.1f} m: %{z:.2f} °C<extra></extra>",
  }], layout, CONFIG);
}

function drawTrumpet(d) {
  const layout = baseLayout("Yearly temperature range (trumpet curve), final year");
  layout.xaxis = { title: "temperature (°C)", zeroline: false };
  layout.yaxis = { title: "depth (m)", autorange: false, range: [d.z[d.z.length - 1], 0] };
  layout.shapes = layerShapes(d);
  layout.annotations = layerLabels(d);
  layout.legend = { ...layout.legend, x: 0.01, y: 0.01, xanchor: "left", yanchor: "bottom" };
  Plotly.react("plot-trumpet", [
    { x: d.env_min, y: d.z, mode: "lines", name: "minimum", line: { color: BLUE, width: 2 },
      hovertemplate: "%{y:.1f} m: min %{x:.2f} °C<extra></extra>" },
    { x: d.env_max, y: d.z, mode: "lines", name: "maximum", line: { color: ORANGE, width: 2 },
      fill: "tonextx", fillcolor: "rgba(42,120,214,0.18)", hovertemplate: "%{y:.1f} m: max %{x:.2f} °C<extra></extra>" },
  ], layout, CONFIG);
}

function drawBed(d) {
  const showMelt = d.meta.melt_cap && d.melt_basal_mm[d.melt_basal_mm.length - 1] > 0;
  const t = d.t_all_yr, tEnd = t[t.length - 1];
  const traces = [
    { x: t, y: d.T_bed, mode: "lines", name: `T at bed (${fmt(d.z_bed, 1)} m)`, line: { color: BLUE, width: 2 },
      hovertemplate: "t = %{x:.2f} yr: %{y:.3f} °C<extra></extra>" },
    { x: [t[0], tEnd], y: [d.T_pmp_bed, d.T_pmp_bed], mode: "lines", name: "T_pmp at bed",
      line: { color: ORANGE, width: 1.5, dash: "dash" }, hoverinfo: "skip" },
  ];
  // at least a 2 °C window so a bed held at T_pmp reads as flat
  const sane = d.T_bed.filter((v) => v !== null && Math.abs(v) < 1e3).concat([d.T_pmp_bed]);
  let lo = Math.min(...sane), hi = Math.max(...sane);
  if (hi - lo < 2) { const mid = (lo + hi) / 2; lo = mid - 1; hi = mid + 1; } else { const pad = 0.05 * (hi - lo); lo -= pad; hi += pad; }
  const layout = baseLayout(showMelt ? "Bed temperature and basal melt" : "Bed temperature");
  layout.legend = { ...layout.legend, x: 0.99, xanchor: "right", y: 0.99, yanchor: "top" };
  layout.xaxis = { title: showMelt ? "" : "time (yr)", anchor: "y" };
  layout.yaxis = { title: "temperature (°C)", range: [lo, hi], domain: showMelt ? [0.45, 1] : [0, 1] };
  layout.shapes = [];
  if (d.t_bed_reaches_pmp_yr !== null) {
    layout.shapes.push({ type: "line", x0: d.t_bed_reaches_pmp_yr, x1: d.t_bed_reaches_pmp_yr, yref: "paper",
                         y0: showMelt ? 0.45 : 0, y1: 1, line: { color: GRAY, width: 1, dash: "dot" } });
  }
  if (showMelt) {
    traces.push({ x: t, y: d.melt_basal_mm, mode: "lines", name: "cumulative basal melt", xaxis: "x2", yaxis: "y2",
                  line: { color: ORANGE, width: 2 }, hovertemplate: "t = %{x:.2f} yr: %{y:.1f} mm w.e.<extra></extra>" });
    layout.xaxis2 = { title: "time (yr)", anchor: "y2", matches: "x" };
    layout.yaxis2 = { title: "basal melt (mm w.e.)", domain: [0, 0.33], rangemode: "tozero", anchor: "x2" };
    layout.xaxis.showticklabels = false;
  }
  Plotly.react("plot-bed", traces, layout, CONFIG);
}

// ----------------------------------------------------------------------------- animation
function setFrame(i) {
  $("frame").value = i;
  drawProfile(i);
}

function stopAnimation() {
  clearInterval(animTimer);
  animTimer = null;
  $("play").textContent = "▶ Play";
}

function togglePlay() {
  if (!R) return;
  if (animTimer) return stopAnimation();
  const last = R.t_yr.length - 1;
  const stride = Math.max(1, Math.round(last / 150));       // about 150 frames per loop
  let i = parseInt($("frame").value, 10);
  if (i >= last) i = 0;
  $("play").textContent = "⏸ Pause";
  animTimer = setInterval(() => {
    i = i >= last ? 0 : Math.min(last, i + stride);
    setFrame(i);
  }, parseInt($("speed").value, 10));
}

// ----------------------------------------------------------------------------- wiring
function init() {
  const sel = $("preset");
  PRESETS.forEach((pr, i) => sel.add(new Option(pr.name, i)));
  sel.addEventListener("change", () => {
    const pr = PRESETS[sel.value];
    applyParams({ ...BASE, layers: STANDARD(), ...pr.p });
    $("preset-note").textContent = pr.note;
    onInputChange();
  });
  Object.keys(MATERIALS).forEach((m) => $("add-material").add(new Option(m, m)));
  $("add-material").value = "ice";
  $("add-layer").addEventListener("click", () => {
    $("layer-rows").appendChild(layerRow(layer($("add-material").value, 10)));
    onInputChange();
  });

  applyParams({ ...BASE, layers: STANDARD() });
  $("preset-note").textContent = PRESETS[0].note;

  document.querySelector(".controls").addEventListener("input", onInputChange);
  document.querySelector(".controls").addEventListener("change", onInputChange);
  $("run").addEventListener("click", startRun);
  $("stop").addEventListener("click", stopRun);
  $("play").addEventListener("click", togglePlay);
  $("frame").addEventListener("input", () => { stopAnimation(); drawProfile(parseInt($("frame").value, 10)); });
  $("speed").addEventListener("change", () => { if (animTimer) { stopAnimation(); togglePlay(); } });

  if (REPO_URL) {
    $("repo-links").innerHTML = `Source code: <a href="${REPO_URL}">${REPO_URL}</a> · ` +
      `<a href="${REPO_URL}/blob/main/verification.ipynb">verification notebook</a>`;
  }
  startWorker();
}

init();
