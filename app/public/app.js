"use strict";
// Space-Weather Threat Monitor — dashboard logic.
// Fetches the backend JSON API and renders an evidence-bounded view: the served product is
// shown with its 90%-target interval, lead time is stated against the physical L1
// ceiling, and empirical live performance is reported on matched comparator rows.

// Observed orange and forecast blue, the same as in storm.js.
const INK = { obs: "#e76624", fcst: "#338ced", band: "rgba(51,140,237,0.22)", surface: "#151d33" };
const TIER_COLORS = ["#2e9e6b", "#c9a227", "#d55e00", "#c0392b", "#8e44ad"];
const PULK = [18, 42, 66, 90];   // Unit-converted Pulkkinen et al. (2013) threshold magnitudes [nT/min]
const THREAT_CLASSES = ["threat-0","threat-1","threat-2","threat-3","threat-4"];
const THRESHOLDS = [ {y:-30,l:"minor"}, {y:-50,l:"moderate"}, {y:-100,l:"intense"}, {y:-200,l:"extreme"} ];
const REFRESH_MS = 60000;
const FETCH_TIMEOUT_MS = 15000;

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const fmt = (x, d=0) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : Number(x).toFixed(d);
const intervalLowerEdge = (th) => th
  ? (th.interval_lower_edge_min_dst_nt ?? th.lower_bound_min_dst_nt ?? th.worst_credible_dst_nt)
  : null;

// Markup-escape for text this page did not author. Panels are assembled as HTML strings, and the
// strings that go into them come from a third-party feed (NOAA product identifiers, alert
// summaries, the NOAA scale token, station codes) or from the forecast log (served labels, interval
// sources, per-row statuses). Interpolating either directly puts whatever they contain into the
// document; every such value passes through here first, so it is rendered as the text it is.
const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = (v) => (v === null || v === undefined)
  ? "" : String(v).replace(/[&<>"']/g, (c) => ESCAPES[c]);

// The same escape, for the strings handed to the plotting library as trace text, hover text and
// legend names. Those are not plain text either: the library parses its own markup subset out of
// them — anchors, styled spans, line breaks, emphasis — so a station name or a served label from
// the feed is markup there exactly as it is in the document. Escaping the tag delimiters keeps the
// library's parser from recognising a tag. The library resolves a small named-entity set (&mu; &amp;
// &lt; &gt; and numeric references among them), so &amp;, &lt; and &gt; render back as themselves;
// an entity outside that set would be shown literally, which no current field carries.
const escPlot = esc;

// Plotly is served from the same origin when a vendored copy is present. The page previously
// carried this fallback as an inline onerror attribute, which the response's script-src policy
// refuses; registering it here keeps the offline-first behaviour without inline script. This file
// is loaded at the end of the document, so the vendored tag has already run or failed by now.
(function plotlyFallback() {
  if (window.Plotly || window.__plotlyFallbackStarted) return;
  window.__plotlyFallbackStarted = true;
  const s = document.createElement("script");
  s.src = "https://cdn.plot.ly/plotly-4.4.0.min.js";      // the version of vendor-plotly.sh
  s.integrity = "sha384-HCN1rBd9gj6OWLTZyn64U/kdmyhsL543FvHq0tXwzZb4Hv2bMo9XesO2ugMBEzW5";
  s.crossOrigin = "anonymous";      // the browser runs the file only when it has this digest
  s.onerror = () => { window.__plotlyFailed = true; };
  document.head.appendChild(s);
})();

// Base map of the network panel, served from this origin. A scattergeo does not carry its
// coastlines, borders and subunit outlines in the plotting bundle: the library fetches a topojson
// file for the requested scope and resolution at draw time, and its default source is the plotting
// CDN. The response's connect-src policy admits this origin only, and an offline deployment could
// not reach that CDN in any case, so the file is vendored beside the bundle and the library is
// pointed at it. The name is the library's own: scope with spaces hyphenated, then the resolution.
const TOPOJSON_URL = "/vendor/topojson/";

// Applied once, before the first plot is drawn, because the setting is read when a geo subplot is
// created and the fetched map is then cached under its name for the life of the page.
function configurePlotly() {
  if (!window.Plotly || window.__plotlyConfigured) return;
  window.__plotlyConfigured = true;
  // The toolbar of a plot offers to upload the chart to an outside server unless it is told not to.
  Plotly.setPlotConfig({ topojsonURL: TOPOJSON_URL, showSendToCloud: false });
}

async function ensurePlotly() {
  for (let i = 0; i < 120; i++) {
    if (window.Plotly) { configurePlotly(); return true; }
    if (window.__plotlyFailed) return false;
    await sleep(80);
  }
  if (!window.Plotly) return false;
  configurePlotly();
  return true;
}

// A panel without data shows its text only, not an empty plot area.
function clearPlot(id) {
  if (window.Plotly) Plotly.purge(id);
  $(id).classList.add("hidden");
}
const showPlot = (id) => $(id).classList.remove("hidden");

async function fetchJSON(path) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    const r = await fetch(path, { cache: "no-store", signal: controller.signal });
    if (!r.ok) throw new Error(`${path} → HTTP ${r.status}`);
    return await r.json();
  } finally {
    clearTimeout(timeout);
  }
}

// A missed poll keeps the last product through its validity time. While the storm
// service is in use, losing that forecast must also mark the hourly substitute.
const lastAnswers = {};
function orLast(path, answer) {
  const now = Date.now();
  if (answer) lastAnswers[path] = { answer, received: now };
  const last = lastAnswers[path];
  if (!last) return null;
  const state = last.answer;
  const product = state.available ? state.forecast || state.outlook : null;
  if (!product) return now < last.received + 15 * 60000 ? state : null;
  if (now <= Date.parse(product.valid_until)) return state.outlook ? currentOutlook(state, now) : state;
  if (path === "/api/storm" && state.in_use && now <= Date.parse(product.issued) + 24 * 3600000) {
    return { available: false, in_use: true, reason: "The last storm forecast has expired and no newer one was received." };
  }
  return null;
}
const NO_ANSWER = "The server of this page does not answer. It is asked again every minute.";

function relTime(iso) {
  if (!iso) return "—";
  const t = Date.parse(iso.replace(/Z?$/, "Z"));
  if (Number.isNaN(t)) return iso;
  const sec = Math.round((Date.now() - t) / 1000);
  if (sec < 90) return `${sec}s ago`;
  if (sec < 5400) return `${Math.round(sec/60)} min ago`;
  if (sec < 172800) return `${Math.round(sec/3600)} h ago`;
  return `${Math.round(sec/86400)} d ago`;
}

// Re-render every [data-reltime] element once a second so relative timestamps keep counting
// ("updated 5s ago" → "6s ago" …) between the slower data refreshes — a visible live heartbeat.
// This only re-renders text from stored timestamps; the data fetch still runs on REFRESH_MS.
function tickRelTimes() {
  document.querySelectorAll("[data-reltime]").forEach(el => {
    el.textContent = (el.dataset.relprefix || "") + relTime(el.dataset.reltime);
  });
}

function setError(msg) {
  const b = $("banner-error");
  if (!msg) { b.classList.add("hidden"); return; }
  b.textContent = msg; b.classList.remove("hidden");
}

// ---- renderers -------------------------------------------------------------------------
// Human-readable capability list for a served-pipeline label (e.g. "inertial-sindy+sindy20x11+L1A+Bregime+Rprojection+H1inertia+Sinertia+Pinertia").
// Unknown tokens fall back to showing the raw label so a reduced/future pipeline is never
// silently described with capabilities it does not have.
// ---- pipeline-capability block (extracted verbatim and executed by the app test suite) ----
const PIPELINE_CAPS = {
  sindyfloor: "ten-forecast fitted combination (SINDy-family floor)",
  conformal: "conformal interval",
  L1A: "L1 look-ahead",
  Bregime: "regime-aware tail",
  Rprojection: "rapid-deepening projection",
  H1inertia: "one-hour inertia blend",
  Sinertia: "state-conditioned inertia",
  Pinertia: "extreme-Dst inertia guard",
  T1rcal: "analog-core correction",
  LAT: "lead-aware frozen blend",
  E: "capped error layer",
};
// Parameterised stages carry their configuration in parentheses, so they are matched by prefix.
const PIPELINE_CAPS_PREFIXED = [
  ["staticstack(", "static regime stack"],
  ["ADC(", "analog driver continuation"],
];
// ---- served-row label helper (executed by app/test) ----
// Name of the pooled served row in the live-skill table. `${product} served` only when every
// verified row matured under the current served label; otherwise the row is disclosed as a mixed
// record of the pipelines that were served, with the count under the current label.
function servedRowLabel(product, nUnderCurrent, nAll) {
  const under = Number.isFinite(Number(nUnderCurrent)) ? Number(nUnderCurrent) : 0;
  const all = Number.isFinite(Number(nAll)) ? Number(nAll) : 0;
  if (all > 0 && under >= all) return `${product} served`;
  return `served pipelines (mixed record; ${under} of ${all} rows under ${product})`;
}
// ---- end served-row label helper ----
// ---- interval-method label block (executed by app/test) ----
// Reader-facing name of the interval method the published cycle was issued under. The super-learner
// stage acts per horizon, so one cycle can carry more than one method by design; when none of them
// is the one the cycle is reported under, the payload sends no single name and the set instead, and
// the set is what is named. A cycle that cannot be published at all reports no method and no set,
// and the panel shows an em dash rather than inventing one.
function intervalMethodText(calibration) {
  const c = calibration || {};
  if (c.current_interval_source) return String(c.current_interval_source);
  const set = (Array.isArray(c.current_interval_sources) ? c.current_interval_sources : [])
    .filter(s => s !== null && s !== undefined && String(s) !== "").map(String);
  if (set.length === 0) return "—";
  if (set.length === 1) return set[0];
  return set.slice(0, -1).join(", ") + " and " + set[set.length - 1];
}
// True when the published cycle carries several methods and none of them is the reported one, so
// the sentences around the name have to speak of methods rather than of a single source.
function intervalMethodIsSet(calibration) {
  const c = calibration || {};
  if (c.current_interval_source) return false;
  return Array.isArray(c.current_interval_sources) && c.current_interval_sources.length > 1;
}
// ---- end interval-method label block ----
// Reader-facing product name of the served pipeline. Derived from the served label the log recorded
// (the API also sends it as served_product), never hardcoded: during a disclosed stack-stage
// degradation the product really is the previous one, and naming it otherwise would misreport it.
function productName(payload) {
  if (payload && payload.served_product) return String(payload.served_product);
  const label = (payload && (payload.served_model_version || payload.model_version)) || "";
  const token = String(label).split("+")[0];
  if (!token) return "the forecast";
  const pretty = { staticstack: "static stack", inertial_sindy: "inertial-SINDy",
                   "inertial-sindy": "inertial-SINDy", sindy_core: "SINDy core",
                   analog: "analog ensemble", "dst-superlearner": "super-learner" };
  return Object.prototype.hasOwnProperty.call(pretty, token) ? pretty[token] : token;
}

// Version tokens carry no capability of their own; the product name is derived separately.
const PIPELINE_VERSION_TOKENS = new Set(["sindy_core", "inertial_sindy", "inertial-sindy", "static_stack", "staticstack", "analog", "dst-superlearner"]);

function pipelineCapabilities(label) {
  if (!label) return "";
  const stages = String(label).split("+")
    .filter(p => p && !PIPELINE_VERSION_TOKENS.has(p) && !/^sindy\d/.test(p));
  const named = [];
  for (const p of stages) {
    // hasOwnProperty, not a truthiness test on the lookup: a token such as `constructor` or
    // `toString` resolves through Object.prototype and would otherwise be presented as a capability.
    const direct = Object.prototype.hasOwnProperty.call(PIPELINE_CAPS, p) ? PIPELINE_CAPS[p] : null;
    if (typeof direct === "string") { named.push(direct); continue; }
    const hit = PIPELINE_CAPS_PREFIXED.find(([prefix]) => p.startsWith(prefix));
    if (hit) { named.push(hit[1]); continue; }
    // An unrecognised stage falls back to the raw label for the whole pipeline. Dropping the token and
    // listing the rest would describe a reduced or future pipeline by the capabilities it happens to
    // share with this build, which is the failure this fallback exists to prevent.
    return String(label);
  }
  return named.length ? named.join(", ") : String(label);
}
// ---- end pipeline-capability block ----

function renderThreat(st) {
  const el = $("threat");
  THREAT_CLASSES.forEach(c => el.classList.remove(c));
  el.classList.remove("threat-unknown");
  if (!st || st.available === false) {
    el.classList.add("threat-unknown");
    $("threat-level").textContent = "UNKNOWN";      // no valid forecast is not the same as quiet
    $("threat-label").textContent = st && st.message ? st.message : "no valid forecast at the moment";
    $("cur-dst").textContent = "—";
    $("cur-dst-time").textContent = "";
    $("worst-dst").textContent = "—";
    $("horizon").textContent = "—";
    const wf = $("watch-flag");
    wf.textContent = "";
    wf.classList.add("hidden");
    $("model-line").textContent = st && st.message ? `Forecast unavailable: ${st.message}` : "Forecast unavailable.";
    return;
  }
  const th = st.threat;
  el.classList.add(`threat-${th.level}`);
  $("threat-level").textContent = th.label.toUpperCase();
  $("threat-label").textContent = th.basis;
  $("cur-dst-key").textContent = "Dst used at issue (nT)";
  $("worst-dst-key").textContent = "Conservative 90% alerting edge (nT)";
  $("cur-dst").textContent = fmt(st.latest_observation ? st.latest_observation.dst_nt : null, 0);
  const anchorTime = st.latest_observation && st.latest_observation.time_utc;
  $("cur-dst-time").textContent = anchorTime ? `hour tag ${anchorTime}` : "hour tag unavailable";
  const lowerEdge = intervalLowerEdge(th);
  $("worst-dst").textContent = fmt(lowerEdge, 0);
  const lt = st.lead_time || {};
  $("horizon").textContent = lt.forecast_horizon_hours != null ? `${fmt(lt.forecast_horizon_hours,1)} h` : "—";

  const wf = $("watch-flag");
  if (th.watch) {
    wf.textContent = `WATCH · conservative 90% alerting edge reaches ${fmt(lowerEdge,0)} nT (${th.watch_label} range)`;
    wf.classList.remove("hidden");
  } else { wf.classList.add("hidden"); }

  const served = st.served_model_version || st.model_version || "";
  const caps = served ? pipelineCapabilities(served) : "";
  const identityText = served ? `${served}${caps ? " · " + caps : ""}` : "identity unavailable";
  const staleNote = st.stale
    ? ` · STALE: issued ${st.age_hours != null ? fmt(st.age_hours, 1) + " h" : ""} ago`
    : "";
  const calibrationShadow = st.calibration && st.calibration.calibration_shadow;
  const shadowNote = calibrationShadow && calibrationShadow.collecting === true
    ? " · calibration shadow active (prospective, not served)" : "";
  $("model-line").textContent =
    `Forecast: ${productName(st)} (${identityText}) · `
    + `live interval method: ${intervalMethodText(st.calibration)} · `
    + `status generated ${relTime(st.generated_utc)} · latest solar wind ${relTime(st.latest_solar_wind_utc)}`
    + `${shadowNote}${staleNote}.`;
}

function thresholdShapes(ymin, ymax) {
  const shapes = [], anns = [];
  for (const t of THRESHOLDS) {
    if (t.y > ymin - 18 && t.y < ymax + 4) {
      shapes.push({ type:"line", xref:"paper", x0:0, x1:1, y0:t.y, y1:t.y,
        line:{ color:"rgba(192,57,43,0.35)", width:1, dash:"dot" } });
      anns.push({ xref:"paper", x:1, y:t.y, xanchor:"right", yanchor:"bottom",
        text:`${t.y} nT · ${t.l}`, showarrow:false, font:{size:9, color:"rgba(192,57,43,0.7)"} });
    }
  }
  return { shapes, anns };
}

const PLOT_LAYOUT = () => ({
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#9fb0cc", size: 12 },
  margin: { l: 52, r: 16, t: 10, b: 40 },
  xaxis: { type: "date", automargin:true, nticks:3, tickangle:0, gridcolor: "rgba(120,140,180,0.12)", zeroline:false, title:{text:"UTC", font:{size:11}} },
  yaxis: { title: { text: "Dst [nT]" }, gridcolor: "rgba(120,140,180,0.12)", zerolinecolor:"rgba(120,140,180,0.25)" },
  showlegend: true, legend: { orientation:"h", x:0, y:1.12, yanchor:"bottom", font:{size:11}, bgcolor:"rgba(0,0,0,0)" },
  hovermode: "x unified",
});

function observedSeries(history) {
  // Dedup verified rows by target time → one observed Dst per timestamp; sort ascending.
  const m = new Map();
  for (const r of (history.rows || [])) {
    if (r.observed_dst_nt != null && r.target_utc) m.set(r.target_utc, r.observed_dst_nt);
  }
  const xs = [...m.keys()].sort();
  return { x: xs, y: xs.map(t => m.get(t)) };
}

function forecastTrack(history, cutoffMs) {
  // Previously issued product forecasts for target hours that now have observations,
  // at the shortest available lead (the most-informed estimate for that hour).
  const best = new Map();
  for (const r of (history.rows || [])) {
    const y = r.pred_dst_nt;
    if (y == null || !r.target_utc) continue;
    if (cutoffMs) { const ms = Date.parse(r.target_utc); if (!Number.isNaN(ms) && ms < cutoffMs) continue; }
    const lead = Math.abs(r.horizon_hours == null ? 1e9 : r.horizon_hours);
    const cur = best.get(r.target_utc);
    if (!cur || lead < cur.lead) best.set(r.target_utc, { lead, pred: y });
  }
  const xs = [...best.keys()].sort();
  return { x: xs, y: xs.map(t => best.get(t).pred) };
}

// ---- severity-line block (extracted verbatim and executed by the app test suite) ----
// Reader-facing name of the stage whose own band edge the watch is assessed on.
const SEVERITY_EDGE_SOURCES = {
  served: "the served forecast band",
  static_stack: "the Static stack predecessor safety band",
  inertial_sindy_served: "the inertial-SINDy predecessor safety band",
  legacy_center_shift: "the legacy shifted safety band",
};

// The alerting center and watch edge, shown under the served forecast.
//
// The threat tier and the watch are taken on the deepest of the served value and the values every
// stage this product replaced would have published, so they can legitimately be deeper than the served
// center and band drawn above. Both numbers are therefore displayed: the alert text quotes the watch
// edge, and a number an operator is alerted on that appears nowhere on the page is not auditable.
function renderSeverityLine(horizons) {
  const el = $("severity-line");
  if (!el) return;
  const rows = (horizons || []).filter(h => h && (h.severity_dst_nt != null || h.severity_ci05_dst_nt != null));
  if (!rows.length) { el.textContent = ""; el.classList.add("hidden"); return; }
  const centers = rows.map(h => h.severity_dst_nt).filter(v => v != null);
  const edges = rows.map(h => h.severity_ci05_dst_nt).filter(v => v != null);
  if (!centers.length && !edges.length) { el.textContent = ""; el.classList.add("hidden"); return; }
  const deepest = rows.reduce((best, h) => {
    if (h.severity_ci05_dst_nt == null) return best;
    return best == null || h.severity_ci05_dst_nt < best.severity_ci05_dst_nt ? h : best;
  }, null);
  // Own-property lookup, for the same reason the capability list uses one: a source token that
  // resolved through Object.prototype would be rendered as the stage that set a warning.
  const token = deepest && deepest.severity_ci05_source ? String(deepest.severity_ci05_source) : null;
  const named = token && Object.prototype.hasOwnProperty.call(SEVERITY_EDGE_SOURCES, token)
    ? SEVERITY_EDGE_SOURCES[token] : null;
  const source = token === null ? null : (named || token);
  const centerText = centers.length ? `${fmt(Math.min(...centers), 0)} nT` : "—";
  const edgeText = edges.length ? `${fmt(Math.min(...edges), 0)} nT` : "—";
  el.classList.remove("hidden");
  el.textContent = `Conservative alerting envelope across these horizons: centre ${centerText}, `
    + `90% lower edge ${edgeText}${source ? ` (set by ${source})` : ""}. `
    + `This envelope retains the deepest value from the served forecast and each predecessor `
    + `safety stage. Predecessor values affect alerting only; the displayed and issued forecast `
    + `remains the served product.`;
}
// ---- end severity-line block ----

// ---- superseded-cycle notice block (extracted verbatim and executed by the app test suite) ----
// The forecast payload is served from the newest issue hour that produced a complete cycle. When
// that is not the newest issue hour, the payload says so, and the panel has to say so too: the
// chart shows a real, internally consistent forecast, and nothing in it reveals that the issuance
// after it has not completed. The notice states the situation rather than warning about it — the
// forecast is valid, its own issue time and age are the ones already displayed, and the panel
// returns to the newest hour as soon as one completes.
function renderSupersededNotice(forecast) {
  const el = $("forecast-supersede");
  if (!el) return;
  if (!forecast || forecast.superseded_cycle_incomplete !== true) {
    el.textContent = ""; el.classList.add("hidden"); return;
  }
  el.classList.remove("hidden");
  el.textContent = "The most recent hourly issuance has not completed. Shown here is the most "
    + "recent complete forecast cycle, carrying its own issue time and age; the panel moves to the "
    + "newer issuance as soon as it completes.";
}
// ---- end superseded-cycle notice block ----

async function renderForecast(forecast, history, status) {
  // Before the plotting guard: the disclosure belongs on the panel whether or not the chart draws.
  renderSupersededNotice(forecast);
  if (!(await ensurePlotly())) { setError("Could not load the Plotly library (offline and no vendored copy)."); return; }
  history = history || { rows: [] };
  const cap = $("forecast-caption");
  $("interval-badge").textContent = forecast && forecast.interval_source ? `interval: ${forecast.interval_source}` : "—";
  if (!forecast || !forecast.horizons || forecast.horizons.length === 0) {
    clearPlot("forecast-plot"); renderSeverityLine(null);
    cap.textContent = "No active forecast cycle in the log yet."; return;
  }
  showPlot("forecast-plot");
  const H = forecast.horizons;
  const product = productName(forecast) || productName(status);
  const anchorT = forecast.anchor_dst_time_utc, anchorY = forecast.anchor_dst_nt;
  const fx = H.map(h => h.target_utc);
  const operational = H.map(h => h.pred_dst_nt);
  const lo = H.map(h => h.ci05_dst_nt);
  const hi = H.map(h => h.ci95_dst_nt);

  // observed (past) context, last ~36 h. Merge the verified-row observations with the log's recent latest_dst
  // feed so the line is continuous up to the forecast anchor (verified rows lag by the verification delay).
  const obsMap = new Map();
  for (const r of (history.rows || [])) if (r.observed_dst_nt != null && r.target_utc) obsMap.set(r.target_utc, r.observed_dst_nt);
  for (const r of (forecast.recent_observed || [])) if (r.observed_dst_nt != null && r.target_utc) obsMap.set(r.target_utc, r.observed_dst_nt);
  const obsX = [...obsMap.keys()].sort();
  const obs = { x: obsX, y: obsX.map(t => obsMap.get(t)) };
  const cutoff = Date.now() - 36*3600*1000;
  const oi = obs.x.map((t,i)=>i).filter(i => { const ms = Date.parse(obs.x[i]); return !Number.isNaN(ms) && ms >= cutoff; });
  const ox = oi.map(i=>obs.x[i]), oy = oi.map(i=>obs.y[i]);

  // what we forecast for those same past hours,
  // so the chart continuously shows prediction vs realized observation
  const track = forecastTrack(history, cutoff);

  // lines connect from the anchor observation
  const px = (anchorT ? [anchorT] : []).concat(fx);
  const opY = (anchorT ? [anchorY] : []).concat(operational);

  const ally = [...oy, ...lo, ...hi, ...opY, ...track.y]
    .filter(v => v != null && !Number.isNaN(v));
  const ymin = ally.length ? Math.min(...ally) : -50, ymax = ally.length ? Math.max(...ally) : 20;
  const { shapes, anns } = thresholdShapes(ymin, ymax);
  // "now" / issue boundary
  if (forecast.issue_time_utc) {
    shapes.push({ type:"line", x0:forecast.issue_time_utc, x1:forecast.issue_time_utc, yref:"paper", y0:0, y1:1,
      line:{ color:"rgba(78,161,255,0.5)", width:1, dash:"dash" } });
    anns.push({ x:forecast.issue_time_utc, y:1, yref:"paper", yanchor:"bottom", xanchor:"left",
      text:"forecast issued", showarrow:false, font:{size:9, color:"rgba(78,161,255,0.8)"} });
  }

  const traces = [];
  // forward 90% band (current cycle). The past interval is summarized cleanly by the
  // calibration panel (coverage) rather than a per-hour band here, which mixes leads and
  // reads as visual noise; the dotted past-forecast line below carries the prediction.
  traces.push({ x: fx, y: hi, mode:"lines", line:{width:0}, hoverinfo:"skip", showlegend:false });
  traces.push({ x: fx, y: lo, mode:"lines", line:{width:0}, fill:"tonexty", fillcolor:INK.band,
    name:"90% interval", hoverinfo:"skip" });
  // previously issued product forecasts for verified hours (dotted), drawn under the observed reality
  if (track.x.length) traces.push({ x: track.x, y: track.y, mode:"lines",
    name:"Verified issued", line:{color:INK.fcst, width:1.6, dash:"dot"}, opacity:0.9,
    hovertemplate:"issued %{y:.0f} nT<extra></extra>" });
  // observed reality (on top)
  if (ox.length) traces.push({ x: ox, y: oy, mode:"lines+markers", name:"Observed Dst",
    line:{color:INK.obs, width:2}, marker:{size:5} });
  // The served product is issued only at the scored target hours. Connect those centers to the anchor as
  // a guide to the eye; do not substitute the legacy inertial-SINDy 15-minute diagnostic trajectory.
  const fcx = px;
  const fcy = opY;
  // The product name is read from the served label the log recorded, and legend names and hover
  // templates are parsed for the plotting library's markup subset, so it is escaped for that sink
  // exactly as it is for the caption below.
  const plotProduct = escPlot(product);
  const lineName = `${plotProduct} forecast`;
  traces.push({ x: fcx, y: fcy, mode:"lines", name:lineName,
    line:{color:INK.fcst, width:2.2},
    hovertemplate:`${lineName} %{y:.1f} nT<extra></extra>` });
  // markers at the issued hourly horizons (the scored targets)
  traces.push({ x: px, y: opY, mode:"markers", name:`issued horizons (${plotProduct})`,
    marker:{size:9, color:INK.fcst, line:{color:INK.surface, width:2}},
    hovertemplate:"issued %{y:.1f} nT<extra></extra>" });

  const layout = Object.assign(PLOT_LAYOUT(), { shapes, annotations: anns });
  // Keep the default view fully zoomed out over the plotted Dst window. Plotly
  // autorange spans recent observations, locked past forecasts, and the current
  // issued forecast; users can zoom manually without refresh forcing a narrow
  // forecast-window range.
  await Plotly.react("forecast-plot", traces, layout, {displayModeBar:"hover", displaylogo:false, scrollZoom:true, responsive:true});

  renderSeverityLine(H);

  const src = forecast.interval_source || "—";
  const shadowCollecting = H.length > 0 && H.every(h =>
    h.superlearner_cal_shadow_status === "ok" || String(h.superlearner_cal_shadow_status || "").startsWith("warmup:"));
  const shadowReady = shadowCollecting && H.every(h => h.superlearner_cal_shadow_status === "ok");
  const shadowNote = shadowCollecting
    ? ` A second method for the ranges is logged as a trial${shadowReady ? "" : " and is still warming up"}. It is not drawn or used for alerts.`
    : "";
  cap.innerHTML = `${esc(product)}, issued <span data-reltime="${esc(forecast.issue_time_utc)}">${esc(relTime(forecast.issue_time_utc))}</span> from solar wind measured up to `
    + `<span data-reltime="${esc(forecast.latest_solar_wind_utc)}">${esc(relTime(forecast.latest_solar_wind_utc))}</span>. The dots are the forecast hours. The line between them guides the eye, and no sub-hour values are claimed. `
    + `The shaded range is meant to hold nine of ten outcomes (method: ${esc(src)}). Dotted blue shows earlier forecasts for hours whose Dst is known by now (orange). `
    + `A watch appears when the lower end of the ranges reaches a stronger storm level than the forecast itself.${shadowNote}`;
}

async function renderHistory(history) {
  const cap = $("history-caption");
  if (!history || !Array.isArray(history.rows)) {
    $("cov-badge").textContent = "—";
    clearPlot("history-plot");
    cap.textContent = "Forecast history is currently unavailable.";
    return;
  }
  if (!(await ensurePlotly())) return;
  const rows = (history.rows || []).filter(r => r.observed_dst_nt != null && r.pred_dst_nt != null);
  $("cov-badge").textContent = history.coverage_90 != null
    ? `empirical coverage ${fmt(history.coverage_90,3)} · n ${rows.length}` : "—";
  if (rows.length === 0) { clearPlot("history-plot"); cap.textContent = "No verified forecasts in this window yet."; return; }

  showPlot("history-plot");
  const obs = observedSeries(history);
  const inside = rows.filter(r => r.inside_90ci === true);
  const outside = rows.filter(r => r.inside_90ci === false);
  const pt = (rs, color, symbol, name) => ({ x: rs.map(r=>r.target_utc), y: rs.map(r=>r.pred_dst_nt),
    mode:"markers", name, marker:{size:symbol === "x" ? 7 : 5, color, symbol, opacity:0.85} });

  const traces = [
    { x: obs.x, y: obs.y, mode:"lines", name:"Observed Dst", line:{color:INK.obs, width:2} },
    pt(inside, INK.fcst, "circle", "forecast · inside 90%"),
    pt(outside, "#e2574c", "x", "forecast · outside 90%"),
  ];
  const ally = [...obs.y, ...rows.map(r=>r.pred_dst_nt)].filter(v=>v!=null && !Number.isNaN(v));
  const ymin = ally.length ? Math.min(...ally) : -50, ymax = ally.length ? Math.max(...ally) : 20;
  const { shapes, anns } = thresholdShapes(ymin, ymax);
  const layout = Object.assign(PLOT_LAYOUT(), { shapes, annotations: anns });
  layout.margin.t = 10;
  await Plotly.react("history-plot", traces, layout, {displayModeBar:"hover", displaylogo:false, scrollZoom:true, responsive:true});

  cap.innerHTML = `Last ${fmt(history.hours,0)} h of issued forecasts, scored after observation (n=${rows.length}). `
    + `Dots: the observation fell inside the 90% interval; crosses: outside. `
    + `Empirical coverage ${fmt(history.coverage_90,3)} vs target 0.90; small samples are provisional.`;
}

function renderCalib(status) {
  const c = (status && status.calibration) || {};
  const el = $("calib");
  if (!status) { el.innerHTML = `<p class="caption">Live verification status unavailable; retrying automatically.</p>`; return; }
  if (!c || c.n_verified == null || c.n_verified === 0) { el.innerHTML = `<p class="caption">Empirical coverage and matched skill accrue once forecasts are verified.</p>` + renderVersionedShadowTrial(status.calibration_shadow_trial); return; }
  const bse = (v) => v == null ? "—" : `${fmt(v,2)}`;
  const opRmse = c.operational_rmse_nt != null ? c.operational_rmse_nt : c.rmse_nt;
  const opCov = c.operational_coverage_90 != null ? c.operational_coverage_90 : c.coverage_90;
  const opN = c.operational_n_verified != null && c.operational_n_verified > 0 ? c.operational_n_verified : c.n_verified;
  const matchedN = c.comparison_n_verified != null ? c.comparison_n_verified : 0;
  const minN = c.live_skill_min_verified != null ? c.live_skill_min_verified : 48;
  const mature = c.live_skill_mature === true && matchedN >= minN;
  const product = productName(status);
  // ---- served-row label block (executed by app/test) ----
  // Verified rows accumulate across served pipelines. Until every verified row matured under the
  // current served label, the pooled served RMSE is a mixed-pipeline record and must not be
  // presented under the current product's name alone.
  const nServedLabel = c.n_verified_current_served_model != null ? c.n_verified_current_served_model : 0;
  const nAllVerified = c.operational_n_verified != null && c.operational_n_verified > 0 ? c.operational_n_verified : c.n_verified;
  const servedRowName = servedRowLabel(product, nServedLabel, nAllVerified);
  // ---- end served-row label block ----
  const rows = [
    [servedRowName, c.operational_matched_rmse_nt],
    ["inertial-SINDy frozen-tail ablation", c.frozen_tail_ablation_matched_rmse_nt],
    ["SINDy core", c.sindy_core_matched_rmse_nt],
    ["Persistence", c.persistence_matched_rmse_nt],
    ["Burton", c.burton_matched_rmse_nt],
    ["Burton full", c.burton_full_matched_rmse_nt],
    ["O'Brien–McPherron", c.obrien_matched_rmse_nt],
  ];
  // A tiny live sample cannot support a winner. Highlight tied minima only after
  // the predeclared matched-row maturity threshold is reached.
  const vals = rows.map(r => r[1]).filter(v => v != null);
  const best = mature && vals.length ? Math.min(...vals) : null;

  let html = `<div class="big">
      <div class="stat"><div class="v">${opCov == null ? "—" : fmt(100 * opCov, 1) + "%"}</div><div class="k">Outcomes inside the 90% range</div></div>
      <div class="stat"><div class="v">${bse(opRmse)}</div><div class="k">RMSE of the served forecast (nT)</div></div>
      <div class="stat"><div class="v">${opN}</div><div class="k">Verified forecasts</div></div>
    </div>
    <table><thead><tr><th>matched point forecast (n=${matchedN})</th><th>RMSE [nT]</th></tr></thead><tbody>`;
  for (const [name, v] of rows) {
    const win = (mature && v != null && best != null && Math.abs(v-best) < 1e-9) ? ` class="win"` : "";
    html += `<tr><td>${esc(name)}</td><td${win}>${bse(v)}</td></tr>`;
  }
  html += `</tbody></table>`;

  // Scope note: live served-center intervals are empirically evaluated. Their
  // center shift and bounded online update do not inherit the ideal theorem.
  const liveSrc = intervalMethodText(c);
  const liveSrcIsSet = intervalMethodIsSet(c);
  const liveSrcNoun = liveSrcIsSet ? "these interval methods" : "the current interval source";
  const nLive = c.n_verified_current_source != null ? c.n_verified_current_source : 0;
  const remaining = Math.max(0, minN - matchedN);
  const targetNoun = matchedN === 1 ? "target" : "targets";
  const remainingNoun = remaining === 1 ? "target is" : "targets are";
  const nServed = c.n_verified_current_served_model != null ? c.n_verified_current_served_model : 0;
  let note = `The table compares all methods on the same ${matchedN} ${targetNoun}. The first row is the hourly forecast as it was issued. `;
  if (nServed !== opN) note += `${nServed} of the ${opN} checked forecasts come from its present version, the others from earlier ones. `;
  if (!mature) note += `<strong>The record is still short:</strong> ${remaining} more shared ${remainingNoun} needed before the best method is marked. `;
  note += `The ranges are meant to hold nine of ten outcomes (method: ${esc(liveSrc)}). The method does not guarantee this, so the share is counted here. `;
  if (nLive === 0) note += `No forecast from ${liveSrcNoun} has been checked yet. `;
  else if (nLive !== opN) note += `${nLive} of the checked forecasts used ${liveSrcNoun}. `;
  // n_storm_verified counts distinct verified target hours with observed Dst <= -50 nT.
  if (c.deepest_obs_dst_nt != null && c.n_storm_verified === 0) note += `This live period has been geomagnetically quiet — deepest observed Dst `
    + `${fmt(c.deepest_obs_dst_nt,0)} nT, no verified target hour at or below −50 nT — so storm-time performance is not yet stress-tested.`;
  else if (c.deepest_obs_dst_nt != null && c.n_storm_verified != null) note += `Deepest observed Dst in this live period: ${fmt(c.deepest_obs_dst_nt,0)} nT; `
    + `${c.n_storm_verified} distinct target ${c.n_storm_verified === 1 ? "hour" : "hours"} at or below −50 nT ${c.n_storm_verified === 1 ? "has" : "have"} been verified.`;
  html += `<div class="note">${note}</div>`;

  // What only the development of the hourly forecast needs stays folded.
  const overview = html; html = "";
  if (c.by_served_model && c.by_served_model.length > 1) {
    html += `<table><thead><tr><th>served pipeline</th><th>n</th><th>empirical coverage</th><th>RMSE [nT]</th></tr></thead><tbody>`;
    for (const b of c.by_served_model) html += `<tr><td>${esc(b.product || b.served_model_version)}</td><td>${esc(b.n)}</td><td>${fmt(b.coverage_90,3)}</td><td>${bse(b.rmse_nt)}</td></tr>`;
    html += `</tbody></table>`;
  }

  if (c.by_source && c.by_source.length > 1) {
    html += `<table><thead><tr><th>interval method</th><th>n</th><th>empirical coverage</th></tr></thead><tbody>`;
    for (const b of c.by_source) html += `<tr><td>${esc(b.source)}</td><td>${esc(b.n)}</td><td>${fmt(b.coverage_90,3)}</td></tr>`;
    html += `</tbody></table>`;
  }
  const shadow = c.calibration_shadow || null;
  if (shadow && shadow.current_status !== "not_logged" && !status.calibration_shadow_trial) {
    const active = shadow.collecting === true;
    const marginal = shadow.marginal_minimums || {};
    const storm = shadow.storm_minimums || {};
    const shadowCoverage = shadow.coverage_90 == null ? "—" : fmt(shadow.coverage_90, 3);
    html += `<div class="note"><strong>Calibration shadow — prospective, not served.</strong> `
      + `${active ? "Collection is active" : `Current status: ${esc(shadow.current_status)}`}; `
      + `${esc(shadow.n_verified || 0)} matured rows across ${esc(shadow.issue_cycles || 0)} complete issue cycles `
      + `and a ${esc(shadow.consecutive_days || 0)}-day consecutive run; provisional empirical coverage ${shadowCoverage}. `
      + `The marginal-calibration claim remains unverified until the full gate passes, including `
      + `${esc(marginal.consecutive_days || 30)} consecutive days, ${esc(marginal.issue_cycles || 500)} complete cycles, `
      + `${esc(marginal.rows || 2000)} rows and ${esc(marginal.rows_per_supported_step || 400)} at every supported internal step. `
      + `The storm-skill claim remains blocked: ${esc(shadow.n_storm_rows || 0)} shadow rows at Dst ≤ −50 nT `
      + `versus minimums of ${esc(storm.rows || 200)} rows and ${esc(storm.independent_events || 5)} independent events.</div>`;
    const assessment = status.claim_audit && status.claim_audit.available
      ? status.claim_audit.assessment : null;
    if (assessment) {
      const findings = (assessment.integrity.violations || []).length;
      const failed = Object.entries(assessment.marginal.gates || {}).filter(([, passed]) => passed === false).map(([name]) => name.replaceAll("_", " "));
      html += `<div class="note"><strong>Recorded validation assessment:</strong> ${esc(findings)} historical integrity findings. `
        + (findings ? `Collecting more days does not remove these findings. ` : "")
        + `Marginal claim: ${assessment.marginal.claim_ready ? "qualified" : "not qualified"}. `
        + (failed.length ? `Unmet checks: ${esc(failed.join(", "))}. ` : "")
        + `Assessment time: ${esc(assessment.generated_utc)}.</div>`;
    } else {
      html += `<div class="note">The recorded validation assessment is unavailable or stale; collection counts alone do not establish qualification.</div>`;
    }
  }
  html += renderVersionedShadowTrial(status.calibration_shadow_trial);
  el.innerHTML = overview + (html ? `<details><summary>Records of earlier versions and of the calibration trial</summary>${html}</details>` : "");
}

function renderVersionedShadowTrial(trial) {
  if (!trial) return "";
  let html = "";
  if (trial.legacy && trial.legacy.assessment) {
    const old = trial.legacy.assessment;
    const findings = (old.integrity.violations || []).length;
    html += `<div class="note"><strong>Sealed legacy A3 assessment.</strong> `
      + `${esc(findings)} historical integrity findings remain recorded. `
      + `Sealed at ${esc(trial.legacy.sealed_utc)}; assessed at ${esc(old.generated_utc)}. `
      + `Its evidence and findings are separate from the new trial.</div>`;
  }
  if (!trial.available) {
    return html + `<div class="note"><strong>Separate calibration trial unavailable.</strong> `
      + `${esc(trial.reason || "Evidence cannot be verified")}. No qualification is inferred.</div>`;
  }
  const assessment = trial.assessment;
  const collection = trial.collection || {};
  const findings = (assessment.integrity.violations || []).length;
  html += `<div class="note"><strong>Separate prospective calibration trial: ${esc(trial.trial_id)}.</strong> `
    + `Start ${esc(trial.start_utc)}. Current status: ${esc(collection.current_status || "not logged")}. `
    + `${esc(assessment.marginal.n_rows || 0)} matured trial rows; ${esc(findings)} trial integrity findings. `
    + `Residual history starts fresh; legacy rows are excluded. `
    + `Marginal claim: ${assessment.marginal.claim_ready ? "qualified" : "not qualified"}; `
    + `storm-skill claim: ${assessment.storm.claim_ready ? "qualified" : "not qualified"}. `
    + `The shadow is not served or used for alerts.</div>`;
  return html;
}

function renderUpstream(status) {
  const up = status && status.upstream, us = status && status.upstream_status;
  const badge = $("upstream-badge"), stats = $("upstream-stats"), alertsEl = $("swpc-alerts"), cap = $("upstream-caption");
  if (!up || up.available === false || !us || us.available === false) {
    const stale = up && up.available && us && us.available === false;
    badge.textContent = stale ? "stale" : "unavailable"; badge.style.color = "var(--ink-mute)";
    stats.innerHTML = ""; alertsEl.innerHTML = "";
    cap.textContent = stale
      ? "NOAA SWPC readings are too old or future-dated to assess current upstream conditions."
      : !status ? "Upstream status unavailable; retrying automatically."
      : "No current usable NOAA SWPC readings; the Dst forecast above is unaffected.";
    return;
  }
  const sw = up.solar_wind || {};
  const kp = us.kp_stale === false && up.kp ? up.kp.value : null;
  const g = us.scales_stale === false && up.scales ? up.scales.G : null;
  const magCurrent = us.mag_stale === false;
  const plasmaCurrent = us.plasma_stale === false;
  const partial = !magCurrent || !plasmaCurrent || kp == null || g == null;
  const elevated = us && us.elevated;
  badge.textContent = elevated ? "ELEVATED" : partial ? "partial" : "quiet";
  badge.style.color = elevated ? "var(--t2)" : partial ? "var(--ink-mute)" : "var(--good)";

  const bz = magCurrent ? sw.bz_gsm_nt : null;
  // Highlight Bz only when strongly southward (< -10 nT, the geoeffective threshold) — mild
  // southward is not alarming, so do not color it like a storm.
  const bzStyle = (bz != null && bz < -10) ? "color:var(--t2)" : "";
  const stat = (v, k, unit = "", style = "") =>
    `<div class="ustat"><span class="v" style="${style}">${v == null ? "—" : esc(v)}${unit}</span><span class="k">${k}</span></div>`;
  stats.innerHTML =
    stat(fmt(plasmaCurrent ? sw.speed_kms : null, 0), "L1 wind", " km/s") +
    stat(fmt(bz, 1), "Bz GSM", " nT", bzStyle) +
    stat(fmt(magCurrent ? sw.bt_nt : null, 1), "Bt", " nT") +
    stat(fmt(plasmaCurrent ? sw.density_cm3 : null, 1), "Density", " cm⁻³") +
    stat(fmt(kp, 1), "Kp", "") +
    stat(g == null ? "—" : "G" + g, "NOAA scale", "");

  const al = up.alerts || [];
  alertsEl.innerHTML = al.length
    ? `<div class="alabel">Recent SWPC alerts</div>` + al.slice(0, 4).map(a =>
        `<div class="arow"><span class="apid">${esc(a.product_id || "")}</span><span class="atime">${esc(relTime(a.issue_utc))}</span><span class="asum">${esc(a.summary || "")}</span></div>`).join("")
    : "";

  const reading = (label, current, source, time) => current
    ? `${label} (${esc(source || "source unspecified")}) <span data-reltime="${esc(time)}">${esc(relTime(time))}</span>. `
    : `${label} stale or unavailable. `;
  let c = reading("L1 magnetic field", magCurrent, sw.mag_source, sw.mag_time_utc)
    + reading("L1 plasma", plasmaCurrent, sw.plasma_source, sw.plasma_time_utc);
  if (elevated) c += `<strong style="color:var(--t2)">Elevated:</strong> ${esc((us.reasons || []).join("; "))}.`;
  else if (partial) c += "No elevated signal in the available current readings; other readings are stale or unavailable.";
  else c += `Quiet by NOAA scales (G${esc(g)}, Kp ${fmt(kp, 1)}); strong southward Bz or high wind speed would raise this.`;
  if (kp == null) c += " Kp stale or unavailable.";
  if (g == null) c += " NOAA scales stale or unavailable.";
  cap.innerHTML = c;
}

async function renderDbdt(dbdt) {
  const badge = $("dbdt-badge"), stats = $("dbdt-stats"), cap = $("dbdt-caption"), stn = $("dbdt-station");
  if (!dbdt || dbdt.available === false) {
    const stale = dbdt && dbdt.stale;
    const pending = dbdt && dbdt.refresh_in_progress;
    badge.textContent = pending ? (stale ? "stale · refreshing" : "refreshing") : (stale ? "stale" : "unavailable"); badge.style.color = "var(--ink-mute)";
    stats.innerHTML = "";
    stn.textContent = "";
    clearPlot("dbdt-plot");
    cap.textContent = stale
      ? "The latest USGS ground-magnetometer sample is too old or future-dated for a live dB/dt assessment."
      : "No current usable USGS ground-magnetometer data; this panel retries automatically. The Dst forecast above is unaffected.";
    if (pending) cap.textContent += " A refresh is in progress.";
    return;
  }
  showPlot("dbdt-plot");
  const variation = dbdt.data_type === "variation";
  stn.textContent = "· USGS " + dbdt.station + (variation ? " variation (uncorrected)" : " adjusted (provisional)");
  const ct = dbdt.current_tier, mt = dbdt.max30_tier;
  const col = (lvl) => lvl == null ? "var(--ink-soft)" : TIER_COLORS[lvl];
  badge.textContent = ct.label; badge.style.color = col(ct.level);
  const stat = (v, k, unit, color) =>
    `<div class="ustat"><span class="v" style="color:${color}">${v == null ? "—" : esc(v)}${unit}</span><span class="k">${k}</span></div>`;
  let statsHtml =
    stat(fmt(dbdt.current_dbdt, 1), "Current dB/dt", " nT/min", col(ct.level)) +
    stat(fmt(dbdt.max30_dbdt, 1), "Largest of 30 min", " nT/min", col(mt.level));
  const ge = dbdt.geoelectric;
  if (ge) {
    statsHtml += stat(fmt(ge.max_vkm, 2), "Estimated |E|, largest of 30 min", " V/km", "var(--accent)");
  }
  stats.innerHTML = statsHtml;

  if (await ensurePlotly() && dbdt.series && dbdt.series.length) {
    const x = dbdt.series.map(s => s.t), y = dbdt.series.map(s => s.dbdt).filter(v => v != null && !Number.isNaN(v));
    const ymax = y.length ? Math.max(22, 1.2 * Math.max(...y)) : 22;
    const shapes = [], anns = [];
    PULK.forEach((thr, i) => {
      if (thr <= ymax) {
        shapes.push({ type:"line", xref:"paper", x0:0, x1:1, y0:thr, y1:thr, line:{ color:TIER_COLORS[i+1], width:1, dash:"dot" } });
        anns.push({ xref:"paper", x:0, y:thr, xanchor:"left", yanchor:"bottom", text:`${thr} nT/min`, showarrow:false, font:{ size:9, color:TIER_COLORS[i+1] } });
      }
    });
    const layout = Object.assign(PLOT_LAYOUT(), { shapes, annotations: anns, showlegend: false });
    layout.yaxis.title.text = "dB/dt [nT/min]"; layout.yaxis.range = [0, ymax]; layout.margin.t = 8;
    await Plotly.react("dbdt-plot", [{ x, y, mode:"lines", line:{ color:"#4ea1ff", width:2 }, fill:"tozeroy", fillcolor:"rgba(78,161,255,0.12)" }], layout, { displayModeBar:false, responsive:true });
  }
  let capHtml = `Observed horizontal ground d<i>B</i>/d<i>t</i> = √(Δ<i>X</i>²+Δ<i>Y</i>²)/Δ<i>t</i>, with Δ<i>t</i> in minutes, at USGS ${esc(dbdt.station)}. `
    + (variation ? `Adjusted measurements are unavailable; this is the same station's uncorrected variation product, in the sensor reference frame. Calibration, alignment, and instrument artifacts can affect the indicator. No geoelectric estimate or calibrated forecast is produced from it. `
                 : `The adjusted near-real-time product is provisional and can be revised during archival quality control. `)
    + `Dotted lines are the four unit-converted Pulkkinen et al. (2013) threshold magnitudes (18/42/66/90 nT/min); this display does not reproduce that study's nonoverlapping 20-min validation protocol. `
    + `The plotted series is <strong>measured</strong>. It indicates a hazard of induced currents and is no measurement of such currents.`;
  if (dbdt.stands_in_for) capHtml += ` ${esc(dbdt.stands_in_for)} gives no current data, so ${esc(dbdt.station)} stands in for it. The field can differ between the two places.`;
  if (ge) capHtml += ` Estimated <i>E</i> uses a 1-D uniform reference ground (ρ = ${fmt(ge.rho_ohm_m, 0)} Ω·m); `
    + `it is not a site-specific field measurement, GIC estimate, or grid-risk category.`;
  if (dbdt.current_time_utc) capHtml += ` Observation: ${esc(dbdt.current_time_utc)} (<span data-reltime="${esc(dbdt.current_time_utc)}">${esc(relTime(dbdt.current_time_utc))}</span>).`;
  cap.innerHTML = capHtml;
}

function renderPipeline(status, dbdt, outlook, ground) {
  const sw = (status && status.upstream && status.upstream.solar_wind) || {};
  const us = (status && status.upstream_status) || {};
  const l1 = us.available ? `Bz ${fmt(us.mag_stale === false ? sw.bz_gsm_nt : null, 1)} nT · ${fmt(us.plasma_stale === false ? sw.speed_kms : null, 0)} km/s` : "L1 readings unavailable";
  const limits = ground && ground.available ? ground.forecast.stations.find(s => s.station === ground.station) : null;
  const dbdtIndicator = limits ? `up to ${rate(limits.limit90)} nT/min in the next 30 min at ${limits.name} (90% limit)` : (dbdt && dbdt.available) ? `${fmt(dbdt.current_dbdt, 1)} nT/min · ${dbdt.current_tier.label}` : "USGS magnetometers";
  const hasForecastIdentity = status && (status.served_product || status.served_model_version || status.model_version);
  const forecastLabel = !hasForecastIdentity ? "no valid forecast" : productName(status) === "storm forecaster" ? "Seven-hour storm forecast" : `${productName(status)} forecast`;
  const l1Live = us.available && (us.mag_stale === false || us.plasma_stale === false);
  const dstLive = status && status.available !== false && !status.stale && !status.expired && hasForecastIdentity;
  const groundLive = dbdt && dbdt.available && !dbdt.stale;
  const days = outlook && outlook.available ? outlook.outlook : null, cmesKnown = !!days && ["ok", "quiet"].includes(days.catalogue);
  const stages = [
    { ic:"☉", nm:"Eruption", ds:cmesKnown ? `${days.cmes.length || "no"} CME${days.cmes.length === 1 ? "" : "s"} under way to the Earth` : "CMEs near the Sun", tag:cmesKnown ? "live" : "future", tl:cmesKnown ? "live (DONKI)" : "unavailable" },
    { ic:"🪐", nm:"Next three days", ds:"Storm odds before the arrival", tag:days ? "live" : "future", tl:days ? "live outlook" : "unavailable" },
    { ic:"🛰", nm:"L1 solar wind", ds:l1, tag:l1Live ? "live" : "future", tl:l1Live ? "live (SWPC)" : "unavailable" },
    { ic:"🧲", nm:"Dst (ring current)", ds:forecastLabel, tag:dstLive ? "live" : "future", tl:dstLive ? "live nowcast" : "unavailable" },
    { ic:"📈", nm:"Ground dB/dt", ds:dbdtIndicator, tag:limits || groundLive ? "live" : "future", tl:limits ? "live forecast" : groundLive ? "live (USGS)" : "unavailable" },
    { ic:"⚡", nm:"Power grid", ds:"Currents in transformers", tag:"future", tl:"not forecast here" },
  ];
  const tagClass = { live:"tag-live", research:"tag-research", future:"tag-future" };
  $("pipeline").innerHTML = stages.map(s =>
    `<div class="stage"><div class="ic">${esc(s.ic)}</div><div class="nm">${esc(s.nm)}</div>`
    + `<div class="ds">${esc(s.ds)}</div><span class="tag ${tagClass[s.tag]}">${esc(s.tl)}</span></div>`).join("");
}

async function renderNetwork(net) {
  const badge = $("network-badge"), cap = $("network-caption");
  if (!net || !net.stations || net.stations.length === 0) {
    badge.textContent = "unavailable"; badge.style.color = "var(--ink-mute)";
    clearPlot("network-plot");
    cap.textContent = "No current usable USGS network data; the map retries automatically. The single-station panel above is independent.";
    return;
  }
  if (!(await ensurePlotly())) return;
  showPlot("network-plot");
  const S = net.stations;
  const maxLvl = Math.max(...S.map(s => s.tier.level || 0));
  badge.textContent = `${net.n_stations} stations`; badge.style.color = TIER_COLORS[maxLvl];
  const trace = {
    type: "scattergeo", mode: "markers+text",
    lon: S.map(s => s.lon), lat: S.map(s => s.lat),
    // Station codes and names come from the USGS feed; they are drawn through the plotting
    // library's own markup parser, so they pass the plot escape first.
    // Separate the nearby polar labels even when the map is phone-sized.
    text: S.map(s => escPlot(s.station)),
    textposition: S.map(s => s.station === "CMO" ? "bottom left" : s.station === "BRW" ? "middle right" : "top center"), textfont: { size: 9, color: "#9fb0cc" },
    marker: { size: S.map(s => 10 + Math.min(s.max_dbdt, 60) / 3),
              color: S.map(s => TIER_COLORS[s.tier.level || 0]),
              line: { width: 1, color: "rgba(255,255,255,0.5)" }, opacity: 0.9 },
    hovertext: S.map(s => `${escPlot(s.name)} (${escPlot(s.station)})<br>${escPlot(s.max_dbdt)} nT/min · ${escPlot(s.tier.label)}<br>${s.data_type === "variation" ? "Variation (uncorrected)" : "Adjusted (provisional)"}<br>Observed: ${escPlot(s.time_utc || "unavailable")}`),
    hoverinfo: "text",
  };
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 6, b: 0 }, height: 380,
    geo: { scope: "north america", resolution: 50, fitbounds: false,      // the ranges below set the view, not the stations
           projection: { scale: 0.85 },
           showland: true, landcolor: "#16203c", showocean: true, oceancolor: "#0b1020",
           showcountries: true, countrycolor: "#2a3550", showsubunits: true, subunitcolor: "#26314e",
           showlakes: false, bgcolor: "rgba(0,0,0,0)", framecolor: "#2a3550",
           lataxis: { range: [14, 80] }, lonaxis: { range: [-172, -58] } },
  };
  await Plotly.react("network-plot", [trace], layout, { displayModeBar: false, responsive: true });
  const times = S.map(s => s.time_utc).filter(t => t && Number.isFinite(Date.parse(t))).sort();
  cap.innerHTML = `Thirty-minute maximum ground d<i>B</i>/d<i>t</i> across available USGS observatories; marker size shows magnitude and colour shows the threshold-magnitude band. `
    + `Product quality is shown on hover; ${S.filter(s => s.data_type === "variation").length} station(s) use uncorrected variation measurements because adjusted data are unavailable. `
    + `The map is a spatial magnetic-variation indicator, not a GIC measurement or grid-impact map; local electric fields and network topology are required for those quantities.`
    + (times.length ? ` Latest station observations span ${esc(times[0])} to ${esc(times[times.length - 1])}. Stations and the single-station panel refresh independently.` : "");
}

// Desktop notification when the level rises, or when the forecast, the watch or the notice names a stronger storm than told so far
// at this level: the rule of the webhook (notify.jl), without a message for a falling level. Requests permission once.
// `notice`: null when the outlook gives none, undefined when there is no valid outlook. What was told then stays as it is.
// `lost`: why a storm service that is in use has no forecast. The hourly forecast then stands in, and its quiet ends no danger.
let _told = null;
function browserNotify(status, notice, lost = null) {
  if (!("Notification" in window)) return;
  if (Notification.permission === "default") Notification.requestPermission().catch(() => {});
  const say = (body) => {
    if (Notification.permission !== "granted") return;
    try { new Notification("⛬ Space-Weather alert", { body }); } catch (e) { /* notifications best-effort */ }
  };
  if (lost && _told && !_told.lost) { say(`The storm service gives no forecast. ${lost}`); _told.lost = true; }
  // An unavailable forecast is not quiet: keep what was told, so that its return is no new danger.
  if (!status || !status.available) return;
  const th = status.threat || {}, number = (x) => Number.isFinite(x) ? x : 0;
  const expected = number(th.level), watched = th.watch ? Math.max(expected, number(th.watch_level)) : expected;
  const named = { forecast: expected, watch: watched > expected ? watched : 0, notice: notice === undefined ? (_told ? _told.named.notice : 0) : notice && notice.class > watched ? notice.class : 0 };
  // A storm that may come on one of the next days counts two steps less than an expected one, as in the webhook.
  const level = Math.max(expected, Number.isFinite(th.watch_priority) ? th.watch_priority : watched, named.notice - 2);
  const before = _told, same = before !== null && level === before.level;
  if (lost && before && level <= before.level) return;
  const isNew = (source) => named[source] >= level && named[source] > before.named[source];
  if (before && (level > before.level || same && Object.keys(named).some(isNew))) {
    const texts = {
      forecast: th.reason ? `${th.reason}.` : `The point forecast reaches the ${th.label} range.`,
      watch: th.watch_reason ? `There is ${th.watch_reason}.` : `The conservative 90% alerting edge reaches ${fmt(intervalLowerEdge(th), 0)} nT (${th.watch_label} range).`,
      notice: notice && named.notice ? `There is ${noticeText(notice)}.` : "",
    };
    say(Object.keys(named).filter(source => named[source] > 0 && texts[source]).map(source => texts[source]).join(" "));
  }
  const kept = (source) => same ? Math.max(named[source], before.named[source]) : named[source];
  _told = { level, named: { forecast: kept("forecast"), watch: kept("watch"), notice: kept("notice") }, lost: !!lost };
}

// ---- main refresh loop -----------------------------------------------------------------
// Banner, browser notification and outlook. `main` is the forecast in use: the storm forecast (`fromStorm`) or the status of the hourly one.
async function renderMain(main, fromStorm, storm, outlook, health) {
  const usable = !!main && main.available !== false, hourlyAvailable = !fromStorm && !!main && main.available === true;
  const upd = $("updated");
  $("earlier-role").textContent = fromStorm ? "· for comparison" : hourlyAvailable ? "· in use, because the storm service has no forecast" : "";
  // A storm service that is in use and has failed: the hourly forecast stands in, and the banner says so.
  const lost = !fromStorm && storm && storm.available === false && storm.in_use ? storm.reason : null;
  $("lost-flag").classList.toggle("hidden", !lost);
  $("lost-flag").textContent = !lost ? "" : `NO STORM FORECAST · ${lost} ${usable ? "This level comes from the hourly forecast." : "There is no hourly forecast either."}`;
  $("health-dot").className = "dot " + (usable && !lost && (fromStorm || (health && health.status === "ok")) ? "dot-ok" : "dot-bad");
  if (usable) {
    // Show forecast ISSUE age, not the status generation time: a stale cycle would otherwise
    // read "updated seconds ago" because generated_utc is always now.
    const issued = main.forecast_issue_utc || main.generated_utc;
    upd.dataset.reltime = issued; upd.dataset.relprefix = "forecast issued ";
    upd.textContent = "forecast issued " + relTime(issued);
  } else {
    delete upd.dataset.reltime; delete upd.dataset.relprefix;
    upd.textContent = "forecast unavailable";
  }
  try { if (fromStorm) renderStormThreat(main); else renderThreat(main); } catch (e) { console.error(e); }
  try { browserNotify(main, outlook && outlook.available ? outlook.outlook.notice : undefined, lost); } catch (e) { console.error(e); }
  const threat = usable && !main.stale && main.threat || {};
  try { renderOutlook(outlook, Math.max(threat.level || 0, threat.watch && threat.watch_level || 0)); } catch (e) { console.error(e); }
  try { await renderStorm(storm, hourlyAvailable, fromStorm); } catch (e) { console.error(e); }
}

async function refresh() {
  // Every endpoint is fetched independently (failure → null) so a single failed/500 fetch can never reject
  // the whole batch and blank the dashboard. Each panel then renders inside its own guard, so one panel's
  // error does not stop the others.
  const get = (path) => fetchJSON(path).catch(() => null);
  const others = Promise.all(["/api/health", "/api/status", "/api/forecast", "/api/history?hours=72", "/api/dbdt", "/api/network"].map(get));
  const [storm, outlook, ground] = await Promise.all(["/api/storm", "/api/outlook", "/api/ground"].map(path => get(path).then(answer => orLast(path, answer))));
  // The storm service supplies the main forecast, and its picture does not wait for the other answers.
  let main = storm && storm.summary && storm.summary.available ? storm.summary : null;
  const early = main !== null;
  if (early) await renderMain(main, true, storm, outlook, null);
  try { await renderGround(ground); } catch (e) { console.error(e); }
  const [health, status, forecast, history, dbdt, network] = await others;
  // Without a storm forecast the hourly forecast takes its place.
  if (!early) main = status && status.storm && status.storm.available ? status.storm : status;
  const fromStorm = main !== status;
  if (!early) await renderMain(main, fromStorm, storm, outlook, health);
  setError(status ? null : fromStorm ? "The status of the hourly forecast and of the NOAA readings is not available. The storm forecast is not affected."
    : "Backend status unavailable; other panels may still update.");
  try { renderUpstream(status); renderCalib(status); renderPipeline(fromStorm ? { ...status, ...main } : status, dbdt, outlook, ground); } catch (e) { console.error(e); }
  try { await renderForecast(forecast, history, status); } catch (e) { console.error(e); }
  try { await renderHistory(history); } catch (e) { console.error(e); }
  try { await renderDbdt(dbdt); } catch (e) { console.error(e); }
  try { await renderNetwork(network); } catch (e) { console.error(e); }
}

async function refreshLoop() {
  await refresh();
  setTimeout(refreshLoop, REFRESH_MS); // schedule only after the prior refresh settles
}

refreshLoop();
setInterval(tickRelTimes, 1000);     // keep relative timestamps ticking between fetches
