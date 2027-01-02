// Panel of the storm service for the ground field: limits for the largest change from one minute to the next in the coming thirty minutes.
// Uses the helpers of app.js and storm.js.

const GROUND_BANDS = [18, 42, 66, 90];      // nT/min
let _groundStation = null, _groundState = null;       // station chosen by the reader, last state shown

// ---- ground text block (executed by app/test) ----
const rate = (v) => v == null ? "—" : `${v < 10 ? v.toFixed(1) : Math.round(v)}`;
const expectedBand = (s) => s.expected_level ? `above ${s.expected_level}` : "below 18";
function limitScore(score, place) {
  return score && score.half_hours >= 48 ? `${Math.round(100 * score.limit_held)}% of ${score.half_hours} half hours ${place}` : "";
}
function groundScoreText(f, s) {
  const parts = [limitScore(f.last_days, "at all stations"), limitScore(s.last_days, `at ${s.name}`)].filter(Boolean);
  return parts.length ? `In the last ${f.last_days.days} days the 90% limit held in ${parts.join(" and in ")}.` : "The share of limits that held appears after one day of forecasts.";
}
// ---- end ground text block ----

function groundOdds(s) {
  return `<div class="alabel">Chance that the largest rate passes this level within 30 minutes</div>` + GROUND_BANDS.map((level) => {
    const p = s.chances[level], width = Math.max(0, Math.min(100, 100 * p));
    return `<div class="odds-row" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${width.toFixed(1)}" aria-label="above ${level} nT/min">`
      + `<span class="odds-name">${level} nT/min</span><span class="odds-track"><span class="odds-fill" style="width:${width.toFixed(1)}%"></span></span>`
      + `<span class="odds-value">${esc(chance(p))}</span></div>`;
  }).join("");
}

function groundTable(f) {
  const row = (s) => `<tr><td>${esc(s.name)} <span class="muted">${esc(s.region)}</span></td><td>${rate(s.last_30_minutes)}</td><td>${rate(s.median)}</td><td>${rate(s.limit90)}</td><td>${rate(s.limit99)}</td>`
    + GROUND_BANDS.map(level => `<td>${esc(chance(s.chances[level]))}</td>`).join("") + `<td>${esc(expectedBand(s))}</td></tr>`;
  return `<table><thead><tr><th>Station, from north to south</th><th>last 30 min</th><th>middle</th><th>90% limit</th><th>99% limit</th>${GROUND_BANDS.map(level => `<th>&gt; ${level}</th>`).join("")}<th>expected</th></tr></thead><tbody>`
    + f.stations.map(row).join("") + "</tbody></table>";
}

async function drawGround(f, s) {
  if (!(await ensurePlotly())) return;
  const minutes = (iso, n) => new Date(Date.parse(iso) + 60000 * n).toISOString(), step = f.picture.step_minutes, line = { shape: "hv" };
  const floor = 0.1, up = (v) => v == null ? null : Math.max(v, floor);       // a logarithmic axis has no zero
  const seen = s.five_minute_maxima, observed = { x: [...seen.map((_, i) => minutes(f.picture.from, step * i)), minutes(f.picture.from, step * seen.length)], y: [...seen, seen[seen.length - 1]].map(up) };
  const earlier = { x: [], y: [], text: [] };
  for (const e of f.picture.earlier_limits) {
    const v = e.limit90[s.station]; if (v == null) continue;
    earlier.x.push(e.from, e.to, e.to); earlier.y.push(up(v), up(v), null); earlier.text.push(rate(v), rate(v), "");
  }
  const window_ = [f.from, f.to], at90 = [up(s.limit90), up(s.limit90)];
  const traces = [
    { x: window_, y: [floor / 10, floor / 10], mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { x: window_, y: at90, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: STORM_INK.band, hoverinfo: "skip", showlegend: false },
    { ...observed, mode: "lines", name: "measured, largest of 5 minutes", line: { ...line, color: STORM_INK.observed, width: 2 }, hovertemplate: "measured: %{y:.1f} nT/min<extra></extra>" },
  ];
  if (earlier.x.length) traces.push({ x: earlier.x, y: earlier.y, mode: "lines", name: "earlier 90% limits", line: { color: STORM_INK.earlier, width: 1.5, dash: "dot" }, customdata: earlier.text, hovertemplate: "earlier 90% limit: %{customdata} nT/min<extra></extra>" });
  traces.push({ x: window_, y: at90, mode: "lines", name: "90% limit", line: { color: STORM_INK.forecast, width: 2.5 }, hovertemplate: `90% limit: <b>${rate(s.limit90)} nT/min</b><extra></extra>` });
  traces.push({ x: [minutes(f.from, 15)], y: [up(s.median)], mode: "markers", name: "middle estimate", marker: { color: STORM_INK.forecast, size: 9, line: { width: 2, color: STORM_INK.surface } }, hovertemplate: `middle estimate: ${rate(s.median)} nT/min<extra></extra>` });
  const known = [...seen, s.limit90, s.median, ...earlier.y].filter(v => v != null), top = Math.log10(1.5 * Math.max(18, ...known)), bottom = Math.log10(0.7 * Math.max(floor, Math.min(...known, 1)));
  const bands = GROUND_BANDS.filter(level => Math.log10(level) < top - 0.03);
  // Adjacent high thresholds are only a few pixels apart on the log axis.
  $("ground-thresholds").textContent = bands.length === 1 ? `Dashed line at ${bands[0]} nT/min` : `Dashed lines at ${bands.join(", ")} nT/min`;
  const layout = Object.assign(PLOT_LAYOUT(), {
    uirevision: `ground ${s.station}`,
    shapes: bands.map(y => ({ type: "line", layer: "below", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: "rgba(159,176,204,0.65)", width: 1.5, dash: "6px,4px" } })),
  });
  layout.xaxis.range = [f.picture.from, minutes(f.to, 3)]; layout.xaxis.nticks = window.innerWidth < 620 ? 4 : 9;
  Object.assign(layout.yaxis, { type: "log", range: [bottom, top], tickvals: [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000], ticktext: ["0.1", "0.3", "1", "3", "10", "30", "100", "300", "1000", "3000"] });
  layout.yaxis.title = { text: "dB/dt [nT/min]" };
  await Plotly.react("ground-plot", traces, layout, { displayModeBar: "hover", displaylogo: false, responsive: true });
}

function groundChoice(f, chosen) {
  const select = $("ground-station");
  select.innerHTML = f.stations.map(s => `<option value="${esc(s.station)}"${s.station === chosen ? " selected" : ""}>${esc(s.name)} (${esc(s.station)}), ${esc(s.region)}</option>`).join("");
  select.value = chosen;
  select.onchange = () => { _groundStation = select.value; renderGround(_groundState); };
}

async function renderGround(state) {
  _groundState = state;
  const badge = $("ground-badge"), f = state && state.available ? state.forecast : null, warning = state && state.warning;
  $("ground-flag").classList.toggle("hidden", !(f && warning && warning.class));
  $("ground-flag").textContent = f && warning && warning.class ? `GROUND FIELD · ${warning.reason}` : "";
  const remarks = f ? [...(f.shock_ahead ? ["A shock in the solar wind has passed the spacecraft at L1. It reaches the Earth within these thirty minutes or has just arrived."] : []), ...f.remarks] : [(state && state.reason) || NO_ANSWER];
  $("ground-remarks").innerHTML = remarks.map(t => `<li><span aria-hidden="true">⚠</span> ${esc(t)}</li>`).join("");
  for (const id of ["ground-choice", "ground-details"]) $(id).classList.toggle("hidden", !f);
  if (!f) {
    badge.textContent = "not available"; badge.style.color = "var(--ink-mute)";
    for (const id of ["ground-figures", "ground-odds", "ground-table"]) $(id).innerHTML = "";
    $("ground-caption").textContent = ""; $("ground-thresholds").textContent = ""; clearPlot("ground-plot");
    return;
  }
  badge.textContent = f.status === "normal" ? "all data present" : "reduced data"; badge.style.color = f.status === "normal" ? "var(--good)" : "var(--t1)";
  const s = f.stations.find(x => x.station === _groundStation) || f.stations.find(x => x.station === state.station) || f.stations[0];
  groundChoice(f, s.station); showPlot("ground-plot");
  const figure = (value, key, note) => `<div class="ustat"><span class="v">${esc(value)}</span><span class="k">${esc(key)}</span><span class="figure-note">${esc(note)}</span></div>`;
  $("ground-figures").innerHTML =
    figure(`≤ ${rate(s.limit90)} nT/min`, `90% limit until ${clock(f.to)}`, "nine of ten half hours should stay below it")
    + figure(`${rate(s.last_30_minutes)} nT/min`, "Largest of the last 30 minutes", `newest minute ${s.minutes_since_newest} min before the forecast${s.data === "raw" ? ", raw data" : ""}`)
    + figure(`${rate(s.median)} nT/min`, "Middle estimate", "higher in every second half hour")
    + figure(`≤ ${rate(s.limit99)} nT/min`, "99% limit", "one of a hundred half hours goes beyond it");
  $("ground-odds").innerHTML = groundOdds(s); $("ground-table").innerHTML = groundTable(f);
  $("ground-caption").textContent = "The largest change of the horizontal magnetic field from one minute to the next at this observatory. Fast changes drive currents in power lines, pipelines and long cables. "
    + groundScoreText(f, s) + " The limits are least reliable when a disturbance begins suddenly. How large the currents become depends on the ground and on the network, which this forecast does not know.";
  await drawGround(f, s);
}
