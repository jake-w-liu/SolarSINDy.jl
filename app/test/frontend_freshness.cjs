// Execute the shipped dashboard against a minimal DOM; no network or test dependencies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { test } = require("node:test");
const page = name => fs.readFileSync(require("node:path").join(__dirname, "../public", name), "utf8");
const source = page("storm.js") + "\n" + page("ground.js") + "\n" + page("app.js");       // in the order of index.html

function dashboard() {
  const elements = {};
  const element = id => elements[id] ||= {
    style: {}, dataset: {}, innerHTML: "", textContent: "", className: "",
    classList: { add() {}, remove() {}, toggle() {} }, addEventListener() {},
  };
  const context = vm.createContext({
    document: { getElementById: element, querySelectorAll: () => [], addEventListener() {} },
    window: { Plotly: { purge() {}, setPlotConfig() {}, async react() {} } },
    Plotly: { purge() {}, setPlotConfig() {}, async react() {} }, console, AbortController,
    fetch: () => new Promise(() => {}),
    setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0,
  });
  vm.runInContext(source, context);
  return { context, element };
}

function upstream() {
  return {
    upstream: {
      available: true,
      solar_wind: {
        speed_kms: 431, density_cm3: 7.3, bz_gsm_nt: -2.8, bt_nt: 6.7,
        mag_time_utc: new Date().toISOString(), plasma_time_utc: new Date().toISOString(),
        mag_source: "SOLAR1", plasma_source: "ACE",
      },
      kp: { value: 8.7 }, scales: { G: "4" }, alerts: [],
    },
    upstream_status: {
      available: true, elevated: false, reasons: [],
      kp_stale: false, scales_stale: false, mag_stale: false, plasma_stale: false,
    },
  };
}

test("upstream readings respect each product's freshness", () => {
  for (const [flag, absent, retained] of [
    ["kp_stale", ["8.7"], ["431", "G4"]],
    ["scales_stale", ["G4"], ["431", "8.7"]],
    ["mag_stale", ["-2.8", "6.7"], ["431", "8.7"]],
    ["plasma_stale", ["431", "7.3"], ["-2.8", "8.7"]],
  ]) {
    const { context, element } = dashboard();
    const payload = upstream();
    payload.upstream_status[flag] = true;
    context.renderUpstream(payload);
    context.renderPipeline(payload, null);
    const stats = element("upstream-stats").innerHTML;
    const caption = element("upstream-caption").innerHTML;
    for (const value of absent) assert.ok(!stats.includes(value), `${flag}: stale ${value} displayed`);
    if (flag === "mag_stale") assert.ok(!element("pipeline").innerHTML.includes("-2.8"));
    if (flag === "plasma_stale") assert.ok(!element("pipeline").innerHTML.includes("431"));
    for (const value of retained) assert.ok(stats.includes(value), `${flag}: fresh ${value} hidden`);
    assert.ok(!caption.includes("Quiet by NOAA scales"));
    assert.match(caption, /stale|unavailable/i);
    assert.equal(element("upstream-badge").textContent, "partial");
  }
});

test("source names come from the feed and are escaped", () => {
  const { context, element } = dashboard();
  const payload = upstream();
  payload.upstream_status.elevated = true;
  payload.upstream_status.reasons = ["Kp storm level"];
  context.renderUpstream(payload);
  const caption = element("upstream-caption").innerHTML;
  assert.ok(caption.includes("SOLAR1") && caption.includes("ACE"));
  assert.ok(!caption.includes("DSCOVR"));
  payload.upstream.solar_wind.mag_source = "<img src=x onerror=BOOM>";
  context.renderUpstream(payload);
  assert.ok(!element("upstream-caption").innerHTML.includes("<img"));
  assert.ok(element("upstream-caption").innerHTML.includes("&lt;img"));
});

test("partial sources cannot imply quiet geomagnetic conditions", () => {
  const { context, element } = dashboard();
  const payload = upstream();
  // A fresh observation clock can contain the same digits as the stale Kp.
  const freshStamp = new Date(Date.now() - 60_000);
  freshStamp.setUTCSeconds(8, 700);
  payload.upstream.solar_wind.mag_time_utc = freshStamp.toISOString();
  payload.upstream.solar_wind.plasma_time_utc = freshStamp.toISOString();
  payload.upstream_status.kp_stale = payload.upstream_status.scales_stale = true;
  context.renderUpstream(payload);
  assert.equal(element("upstream-badge").textContent, "partial");
  assert.ok(!element("upstream-caption").innerHTML.includes("G4"));
  const captionHTML = element("upstream-caption").innerHTML;
  assert.ok(captionHTML.includes("8.7"), "regression timestamp must contain the stale Kp digits");
  assert.ok(!captionHTML.replace(/<[^>]*>/g, "").includes("8.7"));
  assert.ok(!element("upstream-stats").innerHTML.includes("8.7"));
  payload.upstream_status.elevated = true;
  payload.upstream_status.reasons = ["L1 wind 800 km/s"];
  context.renderUpstream(payload);
  assert.equal(element("upstream-badge").textContent, "ELEVATED");
  payload.upstream_status.available = false;
  context.renderUpstream(payload);
  assert.equal(element("upstream-badge").textContent, "stale");
  assert.equal(element("upstream-stats").innerHTML, "");
});

test("request timeout covers the body after response headers arrive", async () => {
  const { context } = dashboard();
  const timers = new Map();
  let nextTimer = 0, bodyStarted;
  const started = new Promise(resolve => { bodyStarted = resolve; });
  context.setTimeout = callback => { timers.set(++nextTimer, callback); return nextTimer; };
  context.clearTimeout = id => timers.delete(id);
  context.fetch = async (_path, { signal }) => ({
    ok: true,
    json: () => new Promise((_resolve, reject) => {
      signal.addEventListener("abort", () => reject(new Error("request aborted")), { once: true });
      bodyStarted();
    }),
  });
  const request = context.fetchJSON("/api/status");
  await started;
  assert.equal(timers.size, 1, "timeout cleared while response body is pending");
  [...timers.values()][0]();
  await assert.rejects(request, /request aborted/);
  assert.equal(timers.size, 0);
  context.fetch = async () => ({ ok: true, json: async () => ({ status: "ok" }) });
  assert.deepEqual(await context.fetchJSON("/api/status"), { status: "ok" });
  assert.equal(timers.size, 0);
  context.fetch = async () => ({ ok: true, json: async () => { throw new Error("invalid JSON"); } });
  await assert.rejects(context.fetchJSON("/api/status"), /invalid JSON/);
  assert.equal(timers.size, 0);
  context.fetch = async () => ({ ok: false, status: 503 });
  await assert.rejects(context.fetchJSON("/api/status"), /503/);
  assert.equal(timers.size, 0);
});

test("a failed status poll clears the previous upstream and verification displays", async () => {
  const { context, element } = dashboard();
  context.renderUpstream(upstream());
  element("calib").innerHTML = "previous verification";
  element("pipeline").innerHTML = "previous pipeline";
  context.fetch = async () => ({ ok: true, json: async () => null });
  await context.refresh();
  assert.equal(element("upstream-badge").textContent, "unavailable");
  assert.equal(element("upstream-stats").innerHTML, "");
  assert.ok(!element("calib").innerHTML.includes("previous verification"));
  assert.ok(!element("pipeline").innerHTML.includes("previous pipeline"));
});

test("an unavailable ground panel clears its previous station identity", async () => {
  const { context, element } = dashboard();
  element("dbdt-station").textContent = "USGS FRD";
  await context.renderDbdt({available:false});
  assert.equal(element("dbdt-station").textContent, "");
});

test("variation nowcasts disclose the same-station uncorrected product", async () => {
  const {context, element} = dashboard();
  const payload = {available:true, station:"FRD", data_type:"variation",
    current_dbdt:5, max30_dbdt:5, current_tier:{level:0,label:"Below 18 nT/min"},
    max30_tier:{level:0,label:"Below 18 nT/min"}, series:[], forecast:null};
  await context.renderDbdt(payload);
  assert.match(element("dbdt-station").textContent,/FRD variation \(uncorrected\)/);
  assert.match(element("dbdt-caption").innerHTML,/same station's uncorrected variation/);
  assert.match(element("dbdt-caption").innerHTML,/No geoelectric estimate or calibrated forecast/);
  assert.doesNotMatch(element("dbdt-caption").innerHTML,/adjusted near-real-time product is provisional/);
  payload.data_type = "adjusted";
  await context.renderDbdt(payload);
  assert.match(element("dbdt-station").textContent,/FRD adjusted \(provisional\)/);
  assert.doesNotMatch(element("dbdt-caption").innerHTML,/same station's uncorrected variation/);
});

test("claim display retains historical failures instead of suggesting only more waiting", () => {
  const { context, element } = dashboard();
  const status = {calibration:{n_verified:1, calibration_shadow:{current_status:"ok"}},
    claim_audit:{available:true, assessment:{generated_utc:"2026-09-19T12:00:00Z",
      integrity:{violations:Array(48).fill("historical failure")},
      marginal:{claim_ready:false, gates:{coverage:false, integrity:false}}}}};
  context.renderCalib(status);
  assert.match(element("calib").innerHTML, /48 historical integrity findings/);
  assert.match(element("calib").innerHTML, /Collecting more days does not remove/);
  assert.match(element("calib").innerHTML, /Unmet checks: coverage, integrity/);
  status.claim_audit.available = false;
  context.renderCalib(status);
  assert.match(element("calib").innerHTML, /assessment is unavailable or stale/);
  assert.doesNotMatch(element("calib").innerHTML, /48 historical/);
});

test("calibration note claims a quiet period only when no storm target was verified", () => {
  const { context, element } = dashboard();
  const status = {calibration:{n_verified:120, deepest_obs_dst_nt:-180, n_storm_verified:40}};
  context.renderCalib(status);
  const stormy = element("calib").innerHTML;
  assert.doesNotMatch(stormy, /geomagnetically quiet/);
  assert.doesNotMatch(stormy, /not yet stress-tested/);
  assert.match(stormy, /-180 nT/);
  assert.match(stormy, /40 distinct target hours at or below −50 nT/);
  status.calibration = {n_verified:120, deepest_obs_dst_nt:-31, n_storm_verified:0};
  context.renderCalib(status);
  assert.match(element("calib").innerHTML, /geomagnetically quiet/);
  assert.match(element("calib").innerHTML, /not yet stress-tested/);
});

test("wrapped chart legends stay above the data and date labels reserve space", () => {
  const { context } = dashboard();
  const layout = vm.runInContext("PLOT_LAYOUT()", context);
  assert.equal(layout.legend.yanchor, "bottom");
  assert.ok(layout.legend.y > 1);
  assert.equal(layout.xaxis.automargin, true);
  assert.equal(layout.xaxis.tickangle, 0);
  // Full date labels must also fit the narrow layout; five ticks overlapped.
  assert.equal(layout.xaxis.nticks, 3);
  const styles = fs.readFileSync(require("node:path").join(__dirname, "../public/style.css"), "utf8");
  for (const selector of ["calib", "footer"]) {
    assert.match(styles, new RegExp(`\\.${selector}\\s*\\{[^}]*overflow-wrap:\\s*anywhere`));
  }
  assert.match(styles, /\.card-head\s*\{[^}]*flex-wrap:\s*wrap/);
});

test("unavailable sources cannot carry live pipeline badges", () => {
  const {context, element} = dashboard();
  context.renderPipeline({available:false, upstream_status:{available:false}}, {available:false});
  assert.doesNotMatch(element("pipeline").innerHTML, /tag-live|live nowcast|live \(USGS\)|live \(SWPC\)/i);
  context.renderPipeline({available:true,served_product:"super-learner",upstream_status:{available:true,mag_stale:false}},
    {available:true,current_dbdt:1,current_tier:{label:"Below 18 nT/min"}});
  assert.equal((element("pipeline").innerHTML.match(/tag-live/g)||[]).length, 3);
});

test("ground and network expose observation timestamps independently", async () => {
  const {context,element} = dashboard();
  const time = "2026-09-20T04:29:00Z";
  await context.renderDbdt({available:true,station:"FRD",data_type:"variation",current_time_utc:time,
    current_dbdt:1,max30_dbdt:2,current_tier:{level:0,label:"quiet"},max30_tier:{level:0},series:[]});
  assert.ok(element("dbdt-caption").innerHTML.includes(time));
  assert.match(element("dbdt-caption").innerHTML,/data-reltime/);
  let plotted;
  context.Plotly.react = async (...args) => { plotted = args; };
  await context.renderNetwork({n_stations:1,stations:[{station:"CMO",name:"College",lon:-148,lat:65,
    max_dbdt:20,tier:{level:1,label:"18 nT/min"},data_type:"adjusted",time_utc:time}]});
  assert.ok(plotted[1][0].hovertext[0].includes(time));
  assert.ok(element("network-caption").innerHTML.includes(time));
});

test("pending ground refresh distinguishes waiting from completed unavailability", async () => {
  const {context,element}=dashboard();
  await context.renderDbdt({available:false,refresh_in_progress:true});
  assert.equal(element("dbdt-badge").textContent,"refreshing");
  assert.match(element("dbdt-caption").textContent,/refresh is in progress/);
  await context.renderDbdt({available:false,stale:true,refresh_in_progress:true});
  assert.equal(element("dbdt-badge").textContent,"stale · refreshing");
  context.renderPipeline({available:true,stale:true,served_product:"super-learner"},null);
  assert.doesNotMatch(element("pipeline").innerHTML,/live nowcast/);
});

test("notification escalation is deduplicated and permission-bound", () => {
  const {context}=dashboard();
  const notices=[];
  function Notification(title, options) { notices.push({title,...options}); }
  Notification.permission="granted";
  context.Notification=context.window.Notification=Notification;
  const quiet={available:true,threat:{level:0,label:"Quiet"}};
  const watch={available:true,threat:{level:0,label:"Quiet",watch:true,watch_level:2,
    watch_label:"Moderate storm",interval_lower_edge_min_dst_nt:-65}};
  context.browserNotify(quiet);
  context.browserNotify(watch);
  context.browserNotify(watch);
  assert.equal(notices.length,1);
  assert.match(notices[0].body,/-65 nT/);
  Notification.permission="denied";
  context.browserNotify({available:true,threat:{level:4,label:"Extreme storm"}});
  assert.equal(notices.length,1);
});

test("a stronger storm at the same level and a failed storm service are told once", () => {
  const {context}=dashboard();
  const notices=[];
  function Notification(title, options) { notices.push(options.body); }
  Notification.permission="granted";
  context.Notification=context.window.Notification=Notification;
  const storm=(level,watch)=>({available:true,threat:{level,label:"x",reason:`class ${level} expected`,watch:watch>level,watch_level:watch,
    watch_priority:Math.max(level,watch-1),watch_label:"y",watch_reason:`a chance of class ${watch}`}});
  const notice={class:4,chance:.1,level_nt:-200,from:"2026-12-21T00:00:00Z",to:"2026-12-22T00:00:00Z",name:"extreme storm"};
  context.browserNotify(storm(0,0));
  context.browserNotify(storm(3,3));
  assert.deepEqual(notices,["class 3 expected."]);
  context.browserNotify(storm(3,4)); context.browserNotify(storm(3,3)); context.browserNotify(storm(3,4));
  assert.deepEqual(notices.slice(1),["class 3 expected. There is a chance of class 4."]);   // the level is the same, the storm is stronger
  // The service fails and the quiet hourly forecast stands in: one message, and none when the same storm comes back.
  context.browserNotify(storm(0,0),null,"It is out of date."); context.browserNotify(storm(0,0),null,"It is out of date."); context.browserNotify(null,null,"It is out of date.");
  assert.deepEqual(notices.slice(2),["The storm service gives no forecast. It is out of date."]);
  context.browserNotify(storm(3,4));
  assert.equal(notices.length,3);
  context.browserNotify(storm(0,0)); context.browserNotify(storm(0,0),notice);
  assert.match(notices[3],/^There is a chance of 10% that Dst falls to −200 nT/);
  context.browserNotify(storm(2,2),notice);
  assert.match(notices[4],/^class 2 expected\. There is a chance of 10%/);                     // the storm begins, at the level of the notice
  assert.equal(notices.length,5);
});


test("one lost answer neither blanks a valid storm forecast nor repeats a notice", async () => {
  const {context,element}=dashboard();
  const told=[], drawn=[];
  function Notification(title, options) { told.push(options.body); }
  Notification.permission="granted";
  context.Notification=context.window.Notification=Notification;
  for (const name of ["renderUpstream","renderCalib","renderPipeline","renderForecast","renderHistory","renderDbdt","renderNetwork","renderStormThreat","renderThreat"]) context[name]=()=>{};
  context.renderStorm=async(storm)=>{ drawn.push(storm && storm.available ? storm.forecast.issued : null); };
  const at=(minutes)=>new Date(Date.now()+60000*minutes).toISOString().replace(/\.\d+Z$/,"Z");
  const forecast=(end)=>({available:true,forecast:{issued:at(-3),valid_until:at(end)},summary:{available:true,forecast_issue_utc:at(-3),threat:{level:0,label:"Quiet"}}});
  const outlook=(notice,end=150)=>({available:true,outlook:{issued:at(-20),valid_until:at(end),remarks:[],status:"normal",catalogue:"ok",days:[],cmes:[],notice}});
  const notice={class:4,chance:.1,level_nt:-200,from:at(0),to:at(1440),name:"extreme storm"};
  let answers={};
  context.fetch=async(path)=>{ if (!answers[path]) throw new Error("no answer"); return {ok:true,json:async()=>answers[path]}; };
  const poll=async(storm,odds)=>{ answers={"/api/storm":storm,"/api/outlook":odds,"/api/status":{available:true,threat:{level:0,label:"Quiet"}}}; await context.refresh(); };
  await poll(forecast(12),outlook(null)); await poll(forecast(12),outlook(notice));
  assert.equal(told.length,1); assert.match(told[0],/^There is a chance of 10% that Dst falls to −200 nT/);
  await poll(null,null);                                                                          // one answer is lost
  assert.match(element("notice-flag").textContent,/^OUTLOOK · a chance of 10%/); assert.ok(drawn.at(-1));
  await poll(forecast(12),outlook(notice)); assert.equal(told.length,1);                          // and nothing is told again
  await poll(forecast(12),{available:false,reason:"The newest outlook is out of date."});
  await poll(forecast(12),outlook(notice)); assert.equal(told.length,1);                          // the outlook was unknown, not withdrawn
  await poll(forecast(12),outlook(null)); await poll(forecast(12),outlook(notice)); assert.equal(told.length,2);     // withdrawn and issued anew
  await poll(forecast(-1),outlook(notice,-1)); await poll(null,null);                             // the last products have ended by themselves
  assert.equal(drawn.at(-1),null); assert.match(element("outlook-remarks").innerHTML,/The server of this page does not answer/);
  // A failed storm service stays failed while an answer is missing.
  const failed={available:false,in_use:true,reason:"The newest forecast is out of date."};
  await poll(failed,outlook(null)); await poll(null,outlook(null));
  assert.match(element("lost-flag").textContent,/^NO STORM FORECAST · The newest forecast is out of date\./);
});

test("Dst banner identifies its issuance anchor and clears its hour tag on outage", () => {
  const { context, element } = dashboard();
  const status = {
    available: true,
    latest_observation: {dst_nt: -16, time_utc: "2026-10-15T14:00:00Z"},
    threat: {level: 0, label: "Quiet", basis: "issued forecast", watch: false,
      interval_lower_edge_min_dst_nt: -28.233337},
    lead_time: {forecast_horizon_hours: 6},
  };
  context.renderThreat(status);
  assert.equal(element("cur-dst").textContent, "-16");
  assert.equal(element("cur-dst-time").textContent, "hour tag 2026-10-15T14:00:00Z");
  assert.equal(element("worst-dst").textContent, "-28");
  assert.equal(element("horizon").textContent, "6.0 h");
  assert.equal(element("threat-level").textContent, "QUIET");
  status.latest_observation = {dst_nt: -16};
  context.renderThreat(status);
  assert.equal(element("cur-dst-time").textContent, "hour tag unavailable");
  status.latest_observation = null;
  context.renderThreat(status);
  assert.equal(element("cur-dst-time").textContent, "hour tag unavailable");
  context.renderThreat({available: false, message: "outage"});
  assert.equal(element("cur-dst-time").textContent, "");
  const html = fs.readFileSync(require("node:path").join(__dirname, "../public/index.html"), "utf8");
  assert.match(html, /Dst used at issue \(nT\)/);
  assert.doesNotMatch(html, /current Dst \(nT\)/);
});

test("separate cold trial keeps sealed A3 findings visible without pooling evidence", () => {
  const { context, element } = dashboard();
  const payload = {
    available: true, trial_id: "synthetic-2027", start_utc: "2027-01-01T00:00:00Z",
    collection: { current_status: "warmup:0/30" },
    assessment: { integrity: { violations: [] }, marginal: { n_rows: 0, claim_ready: false },
      storm: { claim_ready: false } },
    legacy: { sealed_utc: "2026-12-31T12:00:00Z", assessment: {
      generated_utc: "2026-12-31T11:59:00Z", integrity: { violations: ["old mismatch", "old mismatch 2"] } } },
  };
  const html = context.renderVersionedShadowTrial(payload);
  assert.match(html, /2 historical integrity findings remain recorded/);
  assert.match(html, /0 matured trial rows; 0 trial integrity findings/);
  assert.match(html, /warmup:0\/30/);
  assert.match(html, /Residual history starts fresh; legacy rows are excluded/);
  assert.match(html, /Marginal claim: not qualified; storm-skill claim: not qualified/);
  assert.match(html, /2026-12-31T11:59:00Z/);
  assert.match(html, /not served or used for alerts/);
  context.renderCalib({calibration: {n_verified: 0},calibration_shadow_trial: payload});
  assert.match(element("calib").innerHTML, /2 historical integrity findings remain recorded/);
  assert.match(element("calib").innerHTML, /warmup:0\/30/);
});

test("unverifiable new trial retains sealed findings and escapes displayed identities", () => {
  const { context } = dashboard();
  assert.equal(context.renderVersionedShadowTrial(null), "");
  const legacy = { sealed_utc: "seal", assessment: { generated_utc: "old", integrity: { violations: ["retained"] } } };
  const html = context.renderVersionedShadowTrial({ available: false, legacy, reason: "<script>bad</script>" });
  assert.match(html, /1 historical integrity findings remain recorded/);
  assert.match(html, /No qualification is inferred/);
  assert.ok(!html.includes("<script>"));
  assert.match(html, /&lt;script&gt;/);
});

test("held notices end at the earlier of their window and hold even across a missed poll", () => {
  const {context}=dashboard();
  const t0=Date.parse("2026-12-20T17:00:00Z");
  const at=m=>new Date(t0+m*60000).toISOString();
  let now=t0;
  context.Date=class extends Date { static now(){ return now; } };
  const event=(k,issued,to,prob)=>({class:k,issued:at(issued),from:at(issued),to:at(to),chance:prob});
  const earlier={...event(4,-350,600,.08),name:"extreme storm",level_nt:-200,hold_hours:6};
  const latest=event(3,-10,20,.46);
  const state={available:true,outlook:{issued:at(0),valid_until:at(180),notice:earlier,
    held_notices:[earlier,event(3,-25,20,.38),latest]}};
  const poll=answer=>context.orLast("/api/outlook",answer);
  assert.equal(poll(state).outlook.notice.class,4);
  now=t0+10*60000-1;
  assert.equal(poll(null).outlook.notice.class,4);
  now+=1;
  const active=poll(null).outlook.notice;
  assert.equal(active.class,3);
  assert.equal(active.level_nt,-100);
  assert.equal(active.name,"intense storm");
  assert.equal(active.chance,.46);
  assert.equal(active.issued,latest.issued);
  assert.equal(state.outlook.notice.class,4);
  now=t0+20*60000;
  assert.equal(poll(null).outlook.notice,null);
  assert.equal(poll(state).outlook.notice,null);
  assert.equal(poll(null).available,true);
  now=t0+180*60000+1;
  assert.equal(poll(null),null);
});

test("when a cached forecast lapses the hourly substitute cannot signal an all-clear", async () => {
  const {context,element}=dashboard();
  const t0=Date.parse("2026-12-20T17:00:00Z");
  let now=t0;
  context.Date=class extends Date { static now(){ return now; } };
  for (const name of ["renderUpstream","renderCalib","renderPipeline","renderForecast","renderHistory","renderDbdt","renderNetwork","renderStormThreat","renderThreat","renderStorm","renderGround"]) context[name]=()=>{};
  const status={available:true,threat:{level:0,label:"Quiet"}};
  const current={available:true,in_use:true,forecast:{issued:new Date(t0).toISOString(),valid_until:new Date(t0+900000).toISOString()},summary:status};
  let answers={"/api/storm":current,"/api/status":status};
  context.fetch=async path=>{if (!answers[path]) throw new Error("no answer");return {ok:true,json:async()=>answers[path]};};
  await context.refresh();
  answers={"/api/status":status};
  now=t0+900000;
  await context.refresh();
  assert.equal(element("lost-flag").textContent,"");
  now+=1;
  await context.refresh();
  assert.match(element("lost-flag").textContent,/^NO STORM FORECAST/);
  assert.match(element("lost-flag").textContent,/hourly forecast/);
  assert.match(element("health-dot").className,/dot-bad/);
  now+=60000;
  await context.refresh();
  assert.match(element("lost-flag").textContent,/^NO STORM FORECAST/);
  answers["/api/status"]={...status,storm:status};
  await context.refresh();
  assert.equal(element("lost-flag").textContent,"");
  answers["/api/storm"]={available:false,in_use:false};
  answers["/api/status"]=status;
  await context.refresh();
  assert.equal(element("lost-flag").textContent,"");
});
