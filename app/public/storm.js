// Panel of the storm service: level now, chances, course with the next seven hours, table. Uses the helpers of app.js.

// Observed orange and forecast blue: checked for colour-blind readers on the card surface.
const STORM_INK = { observed: "#e76624", forecast: "#338ced", band: "rgba(51,140,237,0.22)", earlier: "rgba(51,140,237,0.55)",
                    text: "#e8edf7", soft: "#9fb0cc", surface: "#151d33" };
const STORM_LEVELS = [["-50", "moderate storm"], ["-100", "intense storm"], ["-200", "extreme storm"], ["-300", "superstorm"]];
const HOUR_MS = 3600000;

// ---- storm text block (executed by app/test) ----
const minus = (text) => String(text).replace("-", "−");
const whole = (v) => v == null ? "—" : minus(Math.round(v));
const nt = (v) => v == null ? "—" : `${whole(v)} nT`;
function chance(p) {
  if (p == null) return "—";
  if (p < 0.01) return "<1%";
  if (p > 0.99) return ">99%";
  // Match the alert text in storm.jl, including half-percent ties such as 0.145.
  return `${Math.floor((Math.round(1000 * p) + 5) / 10)}%`;
}
const clock = (iso) => iso ? `${iso.slice(11, 16)} UTC` : "—";
// "Typical error" of the last days, for the hours that have at least a day of outcomes.
function scoreText(score) {
  const rows = (score || []).filter(s => s.forecasts >= 24 && [1, 3, 6].includes(s.hour));
  if (!rows.length) return "The score of the last 30 days appears after one day of forecasts.";
  const part = (s) => `${s.hour} h ahead ${s.rms_error_nt} nT (${s.rms_error_of_constant_level_nt} nT if the level is simply kept), range held ${Math.round(100 * s.share_in_range)}%`;
  return `Typical error in the last 30 days, from ${rows[0].forecasts} forecasts: ${rows.map(part).join("; ")}.`;
}
const SHORT_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const dayClock = (iso) => iso ? `${Number(iso.slice(8, 10))} ${SHORT_MONTHS[Number(iso.slice(5, 7)) - 1]}, ${iso.slice(11, 16)} UTC` : "—";
// ---- end storm text block ----

// The banner above all panels, from the storm service.
function renderStormThreat(st) {
  const el = $("threat"), th = st.threat;
  THREAT_CLASSES.forEach(c => el.classList.remove(c));
  el.classList.remove("threat-unknown"); el.classList.add(`threat-${th.level}`);
  $("threat-level").textContent = th.label.toUpperCase();
  $("threat-label").textContent = `${th.basis[0].toUpperCase()}${th.basis.slice(1)}, in force since ${clock(th.since_utc)} (${relTime(th.since_utc)})`;
  $("cur-dst").textContent = whole(st.latest_observation.dst_nt);
  $("cur-dst-key").textContent = "Dst now (nT)";
  const sd = st.latest_observation.standard_error_nt;
  $("cur-dst-time").textContent = `${clock(st.latest_observation.time_utc)}${sd == null ? ", carried forward" : ` ± ${Math.max(1, Math.round(1.645 * sd))}`}`;
  $("worst-dst").textContent = whole(th.newest_lowest_dst_nt);
  $("worst-dst-key").textContent = "Lowest Dst expected (nT)";
  $("horizon").textContent = `${fmt(st.lead_time.forecast_horizon_hours, 0)} h`;
  const flag = $("watch-flag");
  flag.classList.toggle("hidden", !th.watch);
  flag.textContent = th.watch ? `WATCH · ${th.watch_reason}` : "";
  $("model-line").textContent = `Forecast: ${st.served_model_version} · issued ${relTime(st.forecast_issue_utc)}.`;
}

function oddsRows(odds) {
  return STORM_LEVELS.map(([level, name]) => {
    const p = odds[level], width = Math.max(0, Math.min(100, 100 * p));
    return `<div class="odds-row" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${width.toFixed(1)}" aria-label="${esc(name)}, ${minus(level)} nT or lower">`
      + `<span class="odds-name">${minus(level)} nT <span class="muted">${esc(name)}</span></span>`
      + `<span class="odds-track"><span class="odds-fill" style="width:${width.toFixed(1)}%"></span></span>`
      + `<span class="odds-value">${esc(chance(p))}</span></div>`;
  }).join("");
}
const stormOdds = (odds) => `<div class="alabel">Chance that Dst falls to this level within seven hours</div>` + oddsRows(odds);

function stormTable(f) {
  const row = (name, h) => `<tr><td>${esc(name)}</td><td>${whole(h.value)}</td><td>${whole(h.low)} to ${whole(h.high)}</td>`
    + STORM_LEVELS.map(([level]) => `<td>${esc(chance(h.odds[level]))}</td>`).join("") + "</tr>";
  return `<table><thead><tr><th>UTC</th><th>Dst [nT]</th><th>90% range</th>${STORM_LEVELS.map(([level]) => `<th>≤ ${minus(level)}</th>`).join("")}</tr></thead><tbody>`
    + f.hours.map(h => row(`${h.from.slice(11, 16)}–${h.to.slice(11, 16)}`, h)).join("") + row("lowest", f.lowest_of_seven_hours) + "</tbody></table>";
}

async function drawStorm(f) {
  if (!(await ensurePlotly())) return;
  const at = (iso, minutes = 0) => new Date(Date.parse(iso) + 60000 * minutes).toISOString();
  const hourLine = { shape: "hv" };                                   // each value is the mean of its hour
  const r = f.recent, H = f.hours, end = H[H.length - 1].to;
  const steps = (key) => [...H.map(h => h[key]), H[H.length - 1][key]];
  const edges = [...H.map(h => h.from), end];
  const traces = [
    { x: edges, y: steps("high"), mode: "lines", line: { ...hourLine, width: 0 }, hoverinfo: "skip", showlegend: false },
    { x: edges, y: steps("low"), mode: "lines", line: { ...hourLine, width: 0 }, fill: "tonexty", fillcolor: STORM_INK.band, name: "90% range", hoverinfo: "skip" },
  ];
  if (r.third_hour_forecasts.length) {
    const e = r.third_hour_forecasts, x = [], y = [];
    e.forEach((h, i) => { if (i && Date.parse(h.from) - Date.parse(e[i - 1].from) > HOUR_MS) { x.push(at(e[i - 1].from, 60)); y.push(null); } x.push(h.from); y.push(h.value); });
    x.push(at(e[e.length - 1].from, 60)); y.push(e[e.length - 1].value);
    traces.push({ x, y, mode: "lines", name: "earlier forecasts, 2–3 h ahead", line: { ...hourLine, color: STORM_INK.earlier, width: 1.5, dash: "dot" }, hovertemplate: "forecast 2–3 h ahead: %{y:.0f} nT<extra></extra>" });
  }
  traces.push({ x: r.index.values.map((_, i) => at(r.index.from, (i + 0.5) * r.index.step_minutes)), y: r.index.values, mode: "lines", name: "level from ground stations",
                line: { color: STORM_INK.observed, width: 2 }, hovertemplate: "stations: %{y:.0f} nT<extra></extra>" });
  traces.push({ x: r.quick_look.map(q => at(q.from, 30)), y: r.quick_look.map(q => q.value), mode: "markers", name: "quick-look Dst (hourly)",
                marker: { color: STORM_INK.observed, size: 8, symbol: r.quick_look.map(q => q.final ? "circle" : "circle-open"), line: { width: 2, color: r.quick_look.map(q => q.final ? STORM_INK.surface : STORM_INK.observed) } },
                hovertext: r.quick_look.map(q => q.final ? "" : " (may still change)"), hovertemplate: "quick-look: %{y:.0f} nT%{hovertext}<extra></extra>" });
  traces.push({ x: edges, y: steps("value"), mode: "lines", name: "forecast", line: { ...hourLine, color: STORM_INK.forecast, width: 2.5 }, hoverinfo: "skip" });
  traces.push({ x: H.map(h => at(h.from, 30)), y: H.map(h => h.value), mode: "markers", showlegend: false,
                marker: { color: STORM_INK.forecast, size: 8, line: { width: 2, color: STORM_INK.surface } },
                customdata: H.map(h => `${nt(h.low)} to ${nt(h.high)}`), hovertemplate: "forecast: <b>%{y:.0f} nT</b>, 90% range %{customdata}<extra></extra>" });

  const issued = Date.parse(f.issued), narrow = window.innerWidth < 620;
  const from = issued - (narrow ? 6 : 17) * HOUR_MS, seen = (iso) => Date.parse(iso) >= from;
  const inView = [...r.index.values.filter((v, i) => v != null && Date.parse(r.index.from) + i * r.index.step_minutes * 60000 >= from),
                  ...r.quick_look.filter(q => seen(q.from)).map(q => q.value), ...H.flatMap(h => [h.low, h.high])];
  const low = Math.min(-62, ...inView), high = Math.max(12, ...inView), pad = 0.06 * (high - low);
  const levels = STORM_LEVELS.map(([level, name]) => [Number(level), name]).filter(([level]) => level > low - pad);
  const layout = Object.assign(PLOT_LAYOUT(), {
    uirevision: "storm",                                              // keeps the zoom of the reader when new data arrive
    shapes: [...levels.map(([y]) => ({ type: "line", layer: "below", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: "rgba(159,176,204,0.65)", width: 1.5, dash: "6px,4px" } })),
             { type: "line", layer: "below", x0: f.issued, x1: f.issued, yref: "paper", y0: 0, y1: 1, line: { color: "rgba(159,176,204,0.45)", width: 1 } }],
    annotations: [...levels.map(([y, name]) => ({ xref: "paper", x: 0, y, xanchor: "left", yanchor: "bottom", text: narrow ? name.replace(" storm", "") : `${minus(y)} nT ${name}`, showarrow: false, font: { size: 10, color: STORM_INK.soft } })),
                  { x: f.issued, y: 1, yref: "paper", xanchor: "left", yanchor: "top", text: ` issued ${clock(f.issued)}`, showarrow: false, font: { size: 10, color: STORM_INK.soft } }],
  });
  layout.xaxis.range = [new Date(from).toISOString(), at(end, 10)]; layout.xaxis.nticks = narrow ? 4 : 9;
  layout.yaxis.range = [low - pad, high + pad]; layout.yaxis.tickformat = ",.0f";
  await Plotly.react("storm-plot", traces, layout, { displayModeBar: "hover", displaylogo: false, scrollZoom: true, responsive: true });
}

async function renderStorm(storm, hourlyAvailable, fromStorm) {
  const badge = $("storm-badge"), f = storm && storm.available ? storm.forecast : null;
  const instead = fromStorm ? "The banner still has the storm summary." : hourlyAvailable ? "The hourly forecast below takes its place." : "The hourly forecast is not available either.";
  const remarks = f ? f.remarks : [`${(storm && storm.reason) || NO_ANSWER} ${instead}`];
  $("storm-remarks").innerHTML = remarks.map(t => `<li><span aria-hidden="true">⚠</span> ${esc(t)}</li>`).join("");
  if (!f) {
    badge.textContent = "not available"; badge.style.color = "var(--ink-mute)";
    for (const id of ["storm-figures", "storm-odds", "storm-table"]) $(id).innerHTML = "";
    $("storm-caption").textContent = "";
    clearPlot("storm-plot"); $("storm-details").classList.add("hidden");
    return;
  }
  showPlot("storm-plot"); $("storm-details").classList.remove("hidden");
  badge.textContent = f.status === "normal" ? "all data present" : "reduced data"; badge.style.color = f.status === "normal" ? "var(--good)" : "var(--t1)";
  const low = f.lowest_of_seven_hours, sd = f.now.standard_error, w = f.wind;
  const figure = (value, key, note) => `<div class="ustat"><span class="v">${esc(value)}</span><span class="k">${esc(key)}</span><span class="figure-note">${esc(note)}</span></div>`;
  $("storm-figures").innerHTML =
    figure(nt(f.now.value), "Dst now", sd == null ? "last known value, carried forward" : `± ${Math.max(1, Math.round(1.645 * sd))} nT, ${f.now.stations.length} stations`)
    + figure(nt(low.value), "Lowest of the next 7 hours", `90% range ${nt(low.low)} to ${nt(low.high)}`)
    + figure(w.bz_nt == null ? "—" : nt(w.bz_nt), "Bz at L1", w.measured ? `${clock(w.measured)}, ${w.field_from || "—"}` : "no data")
    + figure(w.speed_km_s == null ? "—" : `${Math.round(w.speed_km_s)} km/s`, "Solar wind at L1", w.density_per_cm3 == null ? "" : `${fmt(w.density_per_cm3, 0)} protons per cm³`);
  $("storm-odds").innerHTML = stormOdds(low.odds);
  $("storm-table").innerHTML = stormTable(f);
  $("storm-caption").textContent = "Dst says how far currents around Earth have lowered the magnetic field at the ground. A moderate storm begins at −50 nT. "
    + "Each forecast step is the mean of one hour, and the shaded range should contain nine of ten outcomes. " + scoreText(f.score_of_last_days);
  await drawStorm(f);
}

// ---- outlook for the next three days ----
function outlookDay(w, k) {
  return `<div><h3>${["Next 24 hours", "24 to 48 hours ahead", "48 to 72 hours ahead"][k]}</h3><div class="figure-note">until ${dayClock(w.to)}</div>${oddsRows(w.odds)}`
    + `<div class="figure-note">Lowest Dst: ${nt(w.median)}, 90% range ${nt(w.low)} to ${nt(w.high)}</div></div>`;
}

function outlookTable(cmes) {
  const direction = (c) => `Earth ${Math.abs(c.degrees_inside_cone)}° ${c.degrees_inside_cone >= 0 ? "inside" : "outside"} its cone`;
  // On a phone every row becomes a block, and the label of each value comes from its cell.
  const cell = (label, value, note) => `<td data-label="${label}"${note ? ' class="whole"' : ""}>${value}${note ? `<div class="figure-note">${note}</div>` : ""}</td>`;
  return `<div class="alabel">Coronal mass ejections (CMEs) under way to the Earth, with the chance of each storm level around the arrival</div>`
    + `<table><thead><tr><th>First seen</th><th>Expected arrival</th><th>Reaches Earth</th>${STORM_LEVELS.map(([level]) => `<th>${minus(level)} nT</th>`).join("")}</tr></thead><tbody>`
    + cmes.map(c => "<tr>" + cell("First seen", dayClock(c.first_sight), `${Math.round(c.speed_km_s)} km/s near the Sun, ${esc(direction(c))}`)
      + cell("Expected arrival", dayClock(c.arrival.expected), `90% range ${dayClock(c.arrival.earliest)} to ${dayClock(c.arrival.latest)}`)
      + cell("Reaches Earth", esc(chance(c.chance_to_reach_earth)))
      + STORM_LEVELS.map(([level]) => cell(`${minus(level)} nT`, esc(chance(c.window.odds[level])))).join("") + "</tr>").join("") + "</tbody></table>";
}

// A notice can end while the outlook that carries it is still current. Match outlook_state
// on a missed poll, including the most recent notice of the highest remaining class.
function currentOutlook(state, now) {
  const o = state.outlook, n = o.notice;
  if (!n || !Number.isFinite(n.hold_hours)) return state;
  const active = x => now < Math.min(Date.parse(x.to), Date.parse(x.issued) + n.hold_hours * 3600000);
  if (active(n)) return state;
  let notice = null;
  for (const x of o.held_notices || []) {
    if (!active(x) || (notice && x.class < notice.class)) continue;
    const [level, name] = STORM_LEVELS[x.class - 2];
    notice = { ...x, level_nt: Number(level), name, hold_hours: n.hold_hours };
  }
  return { ...state, outlook: { ...o, notice } };
}

// Notice of an intense or extreme storm on one of the next three days: the text of the flag in the banner. A notice holds for some hours after the
// outlook that gave it. `newest`: time of the newest outlook, whose chances may differ; the text then names the older one.
const noticeText = (n, newest = n.issued) => `a chance of ${chance(n.chance)} that Dst falls to ${minus(n.level_nt)} nT or lower between ${dayClock(n.from)} and ${dayClock(n.to)} (${n.name})`
  + (n.issued === newest ? "" : `, from the outlook of ${dayClock(n.issued)}`);

// `expected`: highest storm class that the seven-hour forecast expects or watches. A notice of the same class adds nothing to it.
function renderOutlook(state, expected = 0) {
  const badge = $("outlook-badge"), o = state && state.available ? state.outlook : null, notice = o && o.notice && o.notice.class > expected ? o.notice : null;
  $("notice-flag").classList.toggle("hidden", !notice);
  $("notice-flag").textContent = notice ? `OUTLOOK · ${noticeText(notice, o.issued)}` : "";
  const remarks = o ? o.remarks : [(state && state.reason) || NO_ANSWER];
  $("outlook-remarks").innerHTML = remarks.map(t => `<li><span aria-hidden="true">⚠</span> ${esc(t)}</li>`).join("");
  badge.textContent = !o ? "not available" : o.status === "normal" ? "all data present" : "reduced data";
  badge.style.color = !o ? "var(--ink-mute)" : o.status === "normal" ? "var(--good)" : "var(--t1)";
  $("outlook-days").innerHTML = o ? o.days.map(outlookDay).join("") : "";
  $("outlook-cmes").innerHTML = !o ? "" : o.cmes.length ? outlookTable(o.cmes)
    : `<div class="figure-note">${o.catalogue === "unavailable" ? "Whether a coronal mass ejection (CME) is under way is not known at present." : "No coronal mass ejection (CME) of the catalogue points to the Earth at present."}</div>`;
  $("outlook-caption").textContent = !o ? "" : `Made at ${clock(o.issued)}, every half hour, from the CMEs in NASA's DONKI catalogue${o.catalogue_newest ? ` (newest entry ${dayClock(o.catalogue_newest)})` : ""}, the solar wind now, and the usual activity in this part of the solar cycle. `
    + "The first day contains the seven-hour forecast above. A low chance is no all-clear, because a CME that has not left the Sun yet can arrive within two days.";
}
