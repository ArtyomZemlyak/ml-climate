"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const replay = require("./replay.js");

// 1. Verify replay.js offline schedule simulator
{
  const arch = replay.syntheticArchive(4);
  const res = replay.compare(arch, replay.night());
  assert.equal(res.base.length, 4 * 24);
  assert.equal(res.plan.length, 4 * 24);
  assert.ok(Number.isFinite(res.baseline.mae) && res.baseline.mae > 0);
  assert.ok(Number.isFinite(res.controlled.mae) && res.controlled.mae > 0);
  assert.match(replay.csvText(res), /^local_time,goal_c,/);
  assert.throws(() => replay.simulate(arch, [24], "fixed"));
}

// 2. Load portal.html inside an isolated VM harness
const html = fs.readFileSync(__dirname + "/portal.html", "utf8");
assert.doesNotMatch(html, /sarsa|event-rl|timeZone:\s*["']|23,5 °C|23\.5 °C/i, "dead SARSA / air-trim / hardcoded TZ removed");
const script = html.split("<script>")[1].split("</script>")[0];

function makeHarness({ search = "", storage = {} } = {}) {
  const elements = new Map(
    [...html.matchAll(/ id="([^"]+)"/g)].map(m => [
      m[1],
      {
        textContent: "",
        innerHTML: "",
        className: "",
        style: {},
        hidden: false,
        disabled: false,
        checked: false,
        value: "",
        open: false,
        setAttribute(k, v) {
          this[k] = v;
        },
      },
    ])
  );

  const device = {
    mode: "live",
    site_name: "Example Nordic House",
    timezone_offset_hours: 2,
    schedule: Array.from({ length: 24 }, (_, h) => (h < 6 || h >= 21 ? 23 : 24)),
    automation: {
      enabled: true,
      healthy: true,
      reason: "Native schedule active",
      settings: { revision: 0, heat: true, pause: true, band: 0 },
      settings_seen: 0,
    },
    origin: "2026-01-15T23:00+02:00",
    values: [23.8, -9.0, 23.0, 24.5],
    adapters: {
      "4001": {
        flow: { value: 44.2 },
        requested: { value: 46.0 },
        flame: { value: 1 },
        ch: { value: 1 },
        dhw: { value: 0 },
        fault: { value: 0 },
      },
    },
  };

  const origin = Date.parse(device.origin) / 1000;
  const issued = { t: origin - 3600, checked: origin - 3585, forecast: { 1: [24.1, 24.0, 23.9, 23.75] } };
  let series = [
    issued,
    { t: origin - 3 * 3600, checked: origin - 3 * 3600 + 15, forecast: { 3: [23.6, 23.7, null, null] } },
    { t: origin - 4200, checked: origin - 4185, forecast: { 1: [25, 25, 25, 25] } },
  ];
  device.transition_v1 = {
    1: { profile: 23.3, hold: 23.4 },
    3: { profile: 23.5, hold: 23.6 },
    6: { profile: 23.5, hold: 24.0 },
  };

  let learning = {
    at: origin,
    timezone_offset_hours: 2,
    online_rl: {
      model_version: 3,
      gain_hat: 1.04,
      bias_hat: -0.02,
      hours_heating: 14,
      hours_idle: 8,
      skipped_dirty: 1,
      mae_24h: 0.22,
      within_0_5_24h: 92.5,
      gas_index_24h: 64.2,
      starts_24h: 3,
      retrain_recommended: false,
    },
    rls_history: [
      { stamp: origin - 7200, gain_hat: 1.0, bias_hat: 0.0, h_1h: 0.42, innov: 0.05, kind: "heat", mae_24h: 0.26, gas_24h: 60.0 },
      { stamp: origin - 3600, gain_hat: 1.02, bias_hat: -0.01, h_1h: 0.05, innov: -0.02, kind: "idle", mae_24h: 0.24, gas_24h: 62.1 },
      { stamp: origin, gain_hat: 1.04, bias_hat: -0.02, h_1h: 0.38, innov: 0.03, kind: "heat", mae_24h: 0.22, gas_24h: 64.2 },
    ],
    nlms: {
      at: origin,
      learned: 19,
      skipped: 3,
      weights: { "1": [0.02, -0.015, 0.04, 0.01, -0.03, 0.005] },
      scores: {
        "1": { n: 19, mae: [0.312, 0.26, 0.214] },
        "3": { n: 17, mae: [0.49, 0.41, 0.34] },
        "6": { n: 14, mae: [0.68, 0.59, 0.47] },
      },
    },
    weather_archive: {
      files: 65,
      hours_covered: 560,
      window_hours: 720,
      coverage_pct: 77.8,
      ready_for_retrain: true,
    },
    retrain_history: [
      {
        at: origin - 86400,
        promoted: false,
        gate_passed: true,
        promote_requested: false,
        weather_coverage_pct: 77.8,
        train_steps: 2800,
        val_days: 7,
        incumbent_mae_c: 0.312,
        candidate_mae_c: 0.278,
        incumbent_w05_pct: 84.0,
        candidate_w05_pct: 89.5,
        candidate_frost_over25_pct: 0.0,
        candidate_max_starts_day: 4.2,
        improvement_pct: 3.1,
        gate_reason: "Passed <script>alert(1)</script> dry-run",
      },
    ],
    active_policy: {
      version: 3,
      features: ["offset", "error", "gain_inv_delta", "pza_headroom"],
      weights: [
        [-0.12, -1.8, -0.35, 0.14],
        [45.0, -7.5, -3.2, 2.1],
      ],
      coef: [0.002, 0.036, 0.004, 0.014, 0.015, 0.012, 0.005],
    },
  };

  let decisions = {
    at: origin,
    slots: [
      { t: origin - 1200, rl_heat: true, rl_supply: 48.0, rl_source: "full", applied: "heat", applied_c: 48.0, boiler_on: true, boiler_flow: 47.5, boiler_req: 48.0 },
      { t: origin - 600, rl_heat: false, rl_supply: 36.0, rl_source: "full", applied: "pause", applied_c: 0.0, boiler_on: false, boiler_flow: 34.0, boiler_req: 10.0 },
      { t: origin, rl_heat: true, rl_supply: 50.0, rl_source: "full", applied: "none", applied_c: null, boiler_on: true, boiler_flow: 49.0, boiler_req: 50.0 },
    ],
    summary: { rl_heat_min: 20, applied_heat_min: 10, applied_pause_min: 10, boiler_on_min: 20, slots_with_rl: 3 },
  };

  const requests = [];
  const nativeRequests = [];
  let approved = false;

  const store = { ...storage };
  const context = vm.createContext({
    document: {
      documentElement: { lang: "en" },
      title: "",
      getElementById: k => elements.get(k),
    },
    location: { search },
    localStorage: {
      getItem: k => (k in store ? store[k] : null),
      setItem: (k, v) => {
        store[k] = String(v);
      },
    },
    URLSearchParams,
    setInterval: () => {},
    AbortSignal,
    confirm: () => approved,
    alert: () => {},
    fetch: async (path, opts = {}) => {
      if (path === "api/accuracy?series=1") return { ok: !!series, json: async () => ({ series }) };
      if (path === "api/learning") return { ok: !!learning, json: async () => learning };
      if (path === "api/decisions") return { ok: !!decisions, json: async () => decisions };
      if (path === "10min.csv") {
        return {
          ok: true,
          text: async () =>
            "time,room,outside,setpoint\n" +
            "2026-01-15T22:40+02:00,24,-9,24\n" +
            "2026-01-15T22:50+02:00,,-9,23\n" +
            "2026-01-15T23:00+02:00,23.8,-9,23",
        };
      }
      if (path === "api/automation") {
        const { settings, native } = JSON.parse(opts.body);
        if (native) {
          nativeRequests.push(native);
          device.automation.native.pending = native;
          return { ok: true, json: async () => device.automation };
        }
        if (settings) {
          assert.equal(settings.revision, device.automation.settings.revision);
          device.automation.settings = { ...settings, revision: settings.revision + 1 };
          return { ok: true, json: async () => device.automation };
        }
        requests.push(JSON.parse(opts.body));
        device.automation.enabled = requests.at(-1).enabled;
      } else {
        assert.equal(path, "api/status");
      }
      return { ok: true, json: async () => device };
    },
  });
  vm.runInContext(script, context);
  return {
    elements,
    device,
    origin,
    context,
    requests,
    nativeRequests,
    store,
    setSeries: s => {
      series = s;
    },
    setLearning: l => {
      learning = l;
    },
    setDecisions: d => {
      decisions = d;
    },
    setApproved: v => {
      approved = v;
    },
    content: id => elements.get(id).textContent,
  };
}

(async () => {
  const h = makeHarness();
  const { elements, device, origin, context, content, requests, nativeRequests } = h;

  // Initial English rendering, dynamic timezone (+02:00), and generic adapter ID 4001
  await vm.runInContext("refresh()", context);
  await vm.runInContext("plot()", context);
  assert.match(elements.get("graph").innerHTML, /svg/);
  assert.doesNotMatch(elements.get("graph").innerHTML, /NaN|undefined/);
  assert.equal(content("brandName"), "ML-CLIMATE · Example Nordic House");
  assert.equal(content("room"), "23.8°");
  assert.equal(content("target"), "23.0°");
  assert.match(content("goalBadge"), /Target 23\.0° · night/);
  assert.equal(content("otFlow"), "44.2°");
  assert.equal(content("otReq"), "46.0°");
  assert.equal(content("otFlame"), "ON (burning)");
  assert.equal(content("otMode"), "Heating");
  assert.match(content("tzCaption"), /UTC\+2/);

  // Chart readout, horizons, and models in English
  assert.match(content("readout"), /23:00 .*Actual 23\.80° .*22:00 — 24\.10° .*\+0\.30°/);
  assert.match(content("mae"), /0\.30° .*1 matches/);
  assert.match(content("caveat"), /UTC\+2.*00:00 — 23\.3°.*02:00 — 23\.5°.*05:00 — 23\.5°/);
  elements.get("h3").onclick();
  assert.match(content("readout"), /20:00 — 23\.60° .*-0\.20°/);
  elements.get("h6").onclick();
  assert.match(content("mae"), /No matched forecasts/);
  elements.get("h1").onclick();
  const selectModel = value => {
    elements.get("model").value = value;
    elements.get("model").onchange();
  };
  selectModel("1");
  assert.match(content("mae"), /0\.20°/);
  selectModel("2");
  assert.match(content("mae"), /0\.10°/);
  selectModel("3");
  assert.match(content("mae"), /0\.05°/);

  // RL v2 + ML safety envelope pipeline: nearest preset, #24.3 downward cap, #24.12 vetoes, stale reason suppression
  const native = (device.automation.native = {
    revision: 5,
    prepared: true,
    enabled: true,
    air: 0.2,
    boiler: 10,
    checked: Math.floor(Date.now() / 1000),
    link: "verified",
    last_received: origin,
    temperatures: [36, 40, 44, 48, 50, 56],
    boiler_sample: { at: origin - 10, request: 52, flow: 46.0, flame: true, ch: true, fault: false, dhw: false },
    decision: { at: origin - 3600, cap: 52, reason: "Stale reason 1h ago" },
  });
  device.heat_shadow = {
    dispatch: {
      at: origin,
      active: true,
      water_shadow: { heat: true, minutes: 20, supply: 48, peak: 52 },
      actor: { at: origin, version: 2, heat: true, supply: 42, water_sent: false },
    },
    flow: 46,
    pza: 52,
    scenario: { request_min: 40, supply_target: 44, simulated_1h: 23.3 },
    prediction: Object.fromEntries([1, 3, 6].map(hr => [hr, { hold: 23.3, flame_minutes: 25 }])),
    inertia: {
      hold: { 1: 23.0, 3: 23.5, 6: 24.0 },
      water_10min: 40,
      updates: 3,
      skipped: 2,
      plan: { blocked: "supply" },
      scores: { 1: { n: 2, mae: [0.3, 0.25, 0.2] } },
    },
  };
  await vm.runInContext("refresh()", context);
  // #24.3: non-preset 42 C under PZA 52 C (flow 46 C) must show downward preset 40.0 C, not PZA/flow hold
  assert.match(content("waterVote"), /Heat · 42\.0°/);
  assert.match(content("rlMeta"), /RL v2 · nearest preset 40\.0°/);
  assert.match(content("decisionOutcome"), /Heat · preset 40\.0°/);
  assert.doesNotMatch(content("decisionOutcome"), /PZA|already/);
  // Stale decision.reason (d.at !== disp.at) MUST be suppressed
  assert.doesNotMatch(content("decisionMeta"), /Stale reason/);
  // Current-slot decision.reason IS displayed
  native.decision = { at: origin, cap: 52, reason: "Fresh slot decision" };
  await vm.runInContext("refresh()", context);
  assert.match(content("decisionMeta"), /Fresh slot decision/);

  // ML safety envelope: peak >= 62 vetoes heat
  device.heat_shadow.dispatch.water_shadow.peak = 62;
  await vm.runInContext("refresh()", context);
  assert.match(content("decisionOutcome"), /ML safety blocked heat \(overheat risk\)/);

  // ML safety envelope: fc1 > maxG + 0.5 vetoes heat (night 23:00 -> maxG = 23 -> threshold 23.5)
  device.heat_shadow.dispatch.water_shadow.peak = 52;
  device.transition_v1[1].profile = 23.6;
  await vm.runInContext("refresh()", context);
  assert.match(content("decisionOutcome"), /ML safety blocked heat \(overheat risk\)/);

  // ML safety envelope: fc1 < minG - 0.6 vetoes pause (night 23:00 -> minG = 23 -> threshold 22.4)
  device.heat_shadow.dispatch.actor = { at: origin, version: 2, heat: false, supply: null, water_sent: false };
  device.transition_v1[1].profile = 22.3;
  await vm.runInContext("refresh()", context);
  assert.match(content("decisionOutcome"), /ML safety blocked shutoff \(too cool\)/);

  // Pause allowed when inside ML safety envelope
  device.transition_v1[1].profile = 23.3;
  await vm.runInContext("refresh()", context);
  assert.match(content("decisionOutcome"), /Hold off heating for 10 min \(ML safety OK\)/);

  // Stale actor slot rejected
  device.heat_shadow.dispatch.actor.at -= 600;
  await vm.runInContext("refresh()", context);
  assert.match(content("waterVote"), /Waiting next 10m slot/);

  // Diagnostics cards render cleanly without dead SARSA/pilot elements
  assert.match(content("scenario"), /40 min/);
  assert.match(elements.get("thermal").innerHTML, /25 min/);
  assert.match(content("newPlan"), /hidden/);
  assert.match(content("online"), /updates: 3/i);
  assert.match(content("actualScores"), /0\.200/);

  // EN -> RU language toggle works live and updates numbers, labels, and chart
  elements.get("langRu").onclick();
  assert.equal(h.store.ml_climate_lang, "ru");
  assert.equal(content("room"), "23,8°");
  assert.match(content("goalBadge"), /Цель 23,0° · ночь/);
  assert.match(content("decisionOutcome"), /Ждём решение умной модели/);
  assert.match(content("tzCaption"), /Время дома · UTC\+2/);
  // Toggle back to EN
  elements.get("langEn").onclick();
  assert.equal(h.store.ml_climate_lang, "en");
  assert.equal(content("room"), "23.8°");

  // Native direct control actions (prepare -> bands -> start -> stop)
  delete device.heat_shadow;
  Object.assign(native, { prepared: false, enabled: false, revision: 5, pending: null });
  await vm.runInContext("refresh()", context);
  assert.match(content("directBtn"), /Prepare virtual circuit/);
  await elements.get("directBtn").onclick();
  assert.equal(nativeRequests.length, 0, "confirm=false cancels command");
  h.setApproved(true);
  elements.get("airNative").value = "0.3";
  elements.get("airNative").onchange();
  await vm.runInContext("refresh()", context);
  assert.equal(elements.get("airNative").value, "0.3");
  await elements.get("nativeSave").onclick();
  assert.deepEqual(nativeRequests, [{ revision: 5, action: "bands", air: 0.3, boiler: 10 }]);
  Object.assign(native, { pending: null, prepared: true, revision: 6 });
  await vm.runInContext("refresh()", context);
  assert.match(content("directBtn"), /Enable direct control/);
  await elements.get("directBtn").onclick();
  assert.deepEqual(nativeRequests.at(-1), { revision: 6, action: "start" });
  Object.assign(native, { pending: null, enabled: true, revision: 7 });
  await vm.runInContext("refresh()", context);
  assert.match(content("directBtn"), /Stop direct control/);
  await elements.get("directBtn").onclick();
  assert.deepEqual(nativeRequests.at(-1), { revision: 7, action: "stop" });
  Object.assign(native, { pending: null, enabled: false, revision: 8 });

  // Settings & optimistic concurrency conflict handling
  const change = (id, key, value) => {
    const el = elements.get(id);
    el[key] = value;
    el.onchange();
  };
  change("bandChoice", "value", "0.4");
  await vm.runInContext("refresh()", context);
  assert.equal(elements.get("bandChoice").value, "0.4");
  elements.get("cancelSettings").onclick();
  assert.equal(elements.get("bandChoice").value, "0");
  change("allowBoth", "checked", false);
  await elements.get("saveSettings").onclick();
  assert.deepEqual(device.automation.settings, { revision: 1, heat: false, pause: false, band: 0 });
  assert.match(content("pill"), /observe/);
  device.automation.settings_seen = 1;
  await vm.runInContext("refresh()", context);
  assert.match(content("settingsMsg"), /applied/);
  change("allowBoth", "checked", true);
  change("allowPause", "checked", false);
  change("bandChoice", "value", "0.3");
  await elements.get("saveSettings").onclick();
  assert.deepEqual(device.automation.settings, { revision: 2, heat: true, pause: false, band: 0.3 });
  change("allowPause", "checked", true);
  device.automation.settings = { ...device.automation.settings, revision: 3 };
  await vm.runInContext("refresh()", context);
  assert.equal(elements.get("saveSettings").disabled, true);
  elements.get("cancelSettings").onclick();
  assert.equal(elements.get("allowPause").checked, false);

  // Master switch
  await elements.get("switch").onclick();
  await elements.get("switch").onclick();
  assert.deepEqual(requests, [{ enabled: false }, { enabled: true }]);

  // Offline state + OpenTherm archive fallback
  device.automation.healthy = false;
  Object.assign(native, {
    alarm: true,
    link: "offline",
    last_received: origin - 3600,
    boiler_sample: { at: origin - 3624, request: 51, flow: 51.97, flame: true, ch: true, fault: false, dhw: false },
  });
  await vm.runInContext("refresh()", context);
  assert.equal(content("room"), "—");
  assert.equal(content("target"), "—");
  assert.match(content("zontPill"), /offline/);
  assert.match(content("otHead"), /OpenTherm archive/);
  assert.equal(content("otFlow"), "52.0°");
  assert.equal(content("otReq"), "51.0°");

  // Gap recovery: live sensors stay visible, corridor polygon rendered, direct recovery start offered
  delete device.transition_v1;
  device.values = [23.1, -10.8, 24.0, 28.7];
  device.warning = "Gaps in the last 25 hours. Forecast paused.";
  device.thermal_history = { required: 216, complete: 70, earliest: origin + 146 * 600 };
  device.recovery = {
    at: origin,
    active: true,
    known_lag: true,
    gap_bins: 13,
    ml_on: 4,
    ml_n: 4,
    rl_on: 4,
    rl_n: 4,
    choice: 55,
    ml_supply: 49,
    forecast: { 1: [23.35, 23.4], 3: [23.93, 24.06], 6: [24.43, 24.5] },
  };
  device.automation.heartbeat = origin;
  device.automation.healthy = true;
  Object.assign(native, {
    alarm: false,
    enabled: false,
    link: "verified",
    last_received: origin,
    checked: origin,
    memory: 84,
    observed: { room: 23.1, room_at: origin - 60, dhw: 50, target: 24, outside: -10.8, boiler_room: 28.7 },
    boiler_sample: { at: origin - 24, request: 51, flow: 51.4, flame: true, ch: true, fault: false, dhw: false },
  });
  await vm.runInContext("refresh()", context);
  assert.equal(content("room"), "23.1°");
  assert.equal(content("outside"), "-10.8°");
  assert.equal(content("target"), "24.0°");
  assert.match(content("historyTitle"), /70 of 216/);
  assert.equal(content("fc1"), "23.4°");
  assert.match(content("fc1b"), /23\.35°–23\.40°/);
  assert.match(elements.get("graph").innerHTML, /polygon/);
  assert.match(content("directBtn"), /gap recovery/);
  assert.equal(elements.get("directBtn").disabled, false);

  // Without recovery, directBtn offers arm
  delete device.recovery;
  await vm.runInContext("refresh()", context);
  assert.match(content("directBtn"), /Arm after history/);

  // 3. Verify ?lang=ru&tab=boiler URL parameters boot directly in native Russian on the Boiler tab
  const hRu = makeHarness({ search: "?lang=ru&tab=boiler" });
  await vm.runInContext("refresh()", hRu.context);
  assert.equal(hRu.content("room"), "23,8°");
  assert.match(hRu.content("heroTitle"), /Комната/);
  assert.match(hRu.content("goalBadge"), /Цель 23,0°/);
  assert.equal(hRu.elements.get("panelBoiler").hidden, false);
  assert.equal(hRu.elements.get("panelOverview").hidden, true);
  assert.equal(hRu.elements.get("tabBoiler")["aria-selected"], "true");

  // 3b. Verify 5-tab switching, keyboard navigation, KPI badges, flash bar, and (i) tooltips in EN + RU
  {
    const hUi = makeHarness();
    const { elements: el, device: dev, context: ctx, content: txt, store } = hUi;
    dev.automation.native = {
      revision: 3,
      prepared: true,
      enabled: true,
      checked: Math.floor(Date.now() / 1000),
      link: "verified",
      memory: 89,
      temperatures: [36, 40, 44, 48, 50, 56],
    };
    await vm.runInContext("refresh()", ctx);
    assert.equal(txt("deltaBadge"), "+0.8°");
    assert.match(txt("schedNext"), /Next 24\.0° at 06:00/);
    assert.equal(el.get("memWrap").hidden, false);
    assert.equal(txt("memText"), "89%");
    assert.equal(el.get("memFill").className, "memFill warn");

    // Default tab is overview
    assert.equal(el.get("panelOverview").hidden, false);
    assert.equal(el.get("panelControl").hidden, true);
    assert.equal(el.get("panelBoiler").hidden, true);
    assert.equal(el.get("panelDiag").hidden, true);

    // Click Control tab
    el.get("tabControl").onclick();
    assert.equal(store.ml_climate_tab, "control");
    assert.equal(el.get("panelControl").hidden, false);
    assert.equal(el.get("panelOverview").hidden, true);
    assert.equal(el.get("tabControl")["aria-selected"], "true");

    // Keyboard ArrowRight from Control -> Boiler
    el.get("tabControl").onkeydown({ key: "ArrowRight", preventDefault() {} });
    assert.equal(store.ml_climate_tab, "boiler");
    assert.equal(el.get("panelBoiler").hidden, false);
    assert.equal(el.get("panelControl").hidden, true);

    // Every data-tip key in HTML must exist in both EN and RU dictionaries
    const tipKeys = [...new Set([...html.matchAll(/data-tip="([^"]+)"/g)].map(m => m[1]))];
    assert.ok(tipKeys.length >= 15, `expected >= 15 info tooltips, got ${tipKeys.length}`);
    for (const k of tipKeys) {
      vm.runInContext(`showTip(${JSON.stringify(k)}, null, true)`, ctx);
      assert.equal(el.get("tipPop").hidden, false, `EN tooltip missing for ${k}`);
      assert.ok(txt("tipPop").length > 15, `EN tooltip too short for ${k}`);
    }
    el.get("langRu").onclick();
    for (const k of tipKeys) {
      vm.runInContext(`showTip(${JSON.stringify(k)}, null, true)`, ctx);
      assert.equal(el.get("tipPop").hidden, false, `RU tooltip missing for ${k}`);
      assert.ok(txt("tipPop").length > 15, `RU tooltip too short for ${k}`);
    }
    // Switching tabs closes open tooltip
    el.get("tabDiag").onclick();
    assert.equal(el.get("tipPop").hidden, true);
    assert.equal(el.get("panelDiag").hidden, false);
  }

  // 4. Verify --read-only shadow mode, sim backend, and unsupervised mode display forecasts &
  //    heat_shadow.dispatch without red fault alerts while keeping all actuation buttons disabled
  {
    const hShadow = makeHarness();
    const { elements: el, device: dev, origin: org, context: ctx, content: txt } = hShadow;
    dev.backend = "zont";
    dev.supervised = true;
    dev.read_only = true;
    dev.automation = {
      enabled: true,
      healthy: false,
      reason: "Ожидание запуска",
      settings: { revision: 1, heat: true, pause: true, band: 0 },
      native: {
        revision: 2,
        prepared: true,
        enabled: true,
        alarm: false,
        checked: Math.floor(Date.now() / 1000),
        temperatures: [36, 40, 44, 48, 50, 56],
      },
    };
    dev.heat_shadow = {
      dispatch: {
        at: org,
        active: true,
        water_shadow: { heat: true, minutes: 20, supply: 48, peak: 52 },
        actor: { at: org, version: 2, heat: true, supply: 44, water_sent: false },
      },
      flow: 44.2,
      pza: 52,
      prediction: Object.fromEntries([1, 3, 6].map(hr => [hr, { hold: 23.4, flame_minutes: 20 }])),
      inertia: { hold: { 1: 23.3, 3: 23.5, 6: 23.7 }, water_10min: 44, updates: 1, skipped: 0 },
    };
    await vm.runInContext("refresh()", ctx);
    assert.equal(el.get("problem").className, "alert", "read-only must not show red fault banner");
    assert.equal(txt("problem"), "");
    assert.match(txt("waterVote"), /Heat · 44\.0°/, "read-only must still render RL dispatch");
    assert.match(txt("decisionOutcome"), /Heat · preset 44\.0°/);
    assert.equal(txt("fc1"), "23.3°");
    assert.match(el.get("thermal").innerHTML, /20 min/);
    for (const id of ["switch", "directBtn", "nativeSave", "airNative", "boilerNative", "saveSettings", "allowBoth", "allowHeat", "allowPause", "bandChoice"]) {
      assert.equal(el.get(id).disabled, true, `read-only must disable ${id}`);
    }

    // Switching read_only=false on live supervised ZONT with !healthy MUST show red fault banner & blank dispatch
    dev.read_only = false;
    await vm.runInContext("refresh()", ctx);
    assert.equal(el.get("problem").className, "alert bad");
    assert.match(txt("problem"), /supervisor/i);
    assert.equal(txt("waterVote"), "No calculation");

    // Virtual simulator backend (no automation/supervisor) must render forecasts & dispatch cleanly with disabled controls
    dev.backend = "sim";
    dev.supervised = false;
    dev.read_only = false;
    delete dev.automation;
    await vm.runInContext("refresh()", ctx);
    assert.equal(el.get("problem").className, "alert", "sim mode must not show red fault banner");
    assert.equal(txt("problem"), "");
    assert.match(txt("mode"), /Virtual House Simulator/);
    assert.match(txt("waterVote"), /Heat · 44\.0°/);
    assert.equal(txt("fc1"), "23.3°");
    for (const id of ["switch", "directBtn", "nativeSave", "airNative", "boilerNative", "saveSettings", "allowBoth", "allowHeat", "allowPause", "bandChoice"]) {
      assert.equal(el.get(id).disabled, true, `sim mode must disable ${id}`);
    }

    // Unsupervised ZONT mode (supervised=false, no automation) must also render cleanly with disabled controls
    dev.backend = "zont";
    dev.supervised = false;
    dev.read_only = false;
    await vm.runInContext("refresh()", ctx);
    assert.equal(el.get("problem").className, "alert");
    assert.equal(txt("problem"), "");
    assert.match(txt("waterVote"), /Heat · 44\.0°/);
    assert.equal(el.get("switch").disabled, true);
    assert.equal(el.get("directBtn").disabled, true);
  }

  // 5. Verify RL v3 (24-feature RMA) dispatch votes & Online RL live adaptation card (EN + RU + drift alert)
  {
    const hV3 = makeHarness();
    const { elements: el, device: dev, origin: org, context: ctx, content: txt } = hV3;
    dev.backend = "sim";
    dev.supervised = false;
    dev.heat_shadow = {
      dispatch: {
        at: org,
        active: true,
        water_shadow: { heat: true, minutes: 20, supply: 48, peak: 52 },
        actor: {
          at: org,
          version: 3,
          heat: true,
          supply: 46,
          rls_gain: 0.84,
          rls_bias: -0.05,
          water_sent: false,
        },
      },
      flow: 44.0,
      pza: 52,
      prediction: Object.fromEntries([1, 3, 6].map(hr => [hr, { hold: 23.4, flame_minutes: 20 }])),
      inertia: { hold: { 1: 23.3, 3: 23.5, 6: 23.7 }, water_10min: 44, updates: 2, skipped: 0 },
    };
    dev.online_rl = {
      model_version: 3,
      gain_hat: 0.84,
      bias_hat: -0.05,
      hours_heating: 18,
      hours_idle: 9,
      skipped_dirty: 2,
      mae_24h: 0.24,
      within_0_5_24h: 91.0,
      gas_index_24h: 82.4,
      starts_24h: 4,
      retrain_recommended: true,
    };
    await vm.runInContext("refresh()", ctx);
    assert.match(txt("waterVote"), /Heat · 46\.0°/);
    assert.match(txt("rlMeta"), /RL v3 .*gain ×0\.84/);
    assert.equal(txt("rlVerVal"), "RL v3 (24f RMA)");
    assert.equal(txt("rlGainVal"), "×0.84");
    assert.equal(txt("rlBiasVal"), "-0.05 °C/h");
    assert.equal(txt("rlGasVal"), "82.4");
    assert.match(txt("onlineRlPill"), /Drift alert/);
    assert.match(el.get("onlineRlPill").className, /\bwarn\b/);
    assert.match(txt("onlineRlMeta"), /18 heat · 9 idle \(2 skipped\).*MAE 0\.24°.*91%.*starts\/24h: 4/);

    // Switch to RU and verify localization + nominal status
    dev.online_rl.retrain_recommended = false;
    el.get("langRu").onclick();
    assert.match(txt("rlMeta"), /RL v3 .*отдача ×0,84/);
    assert.equal(txt("rlVerVal"), "RL v3 (24 пр. RMA)");
    assert.equal(txt("rlBiasVal"), "-0,05 °C/ч");
    assert.match(txt("onlineRlPill"), /В норме/);
    assert.match(el.get("onlineRlPill").className, /\bgood\b/);
  }

  // 6. Verify 3-scenario forecast strip + chart (RL vs Native ZONT vs No heat) + schedule transition note
  {
    const hSc = makeHarness();
    const { elements: el, device: dev, origin: org, context: ctx, content: txt } = hSc;
    // Set origin to 20:00+02:00 so target drops 24 -> 23 at 21:00 within next 6h!
    dev.origin = "2026-01-15T20:00+02:00";
    dev.forecast_scenarios = {
      at: Date.parse(dev.origin) / 1000,
      model_version: 3,
      hours: [1, 2, 3, 4, 5, 6],
      rl: [23.6, 23.4, 23.2, 23.1, 23.0, 23.0],
      native: [23.7, 23.5, 23.3, 23.0, 22.8, 22.9],
      no_heat: [23.2, 22.7, 22.2, 21.8, 21.4, 21.0],
      rl_heat_min_6h: 40,
      native_heat_min_6h: 70,
      rl_gas_6h: 34.5,
      native_gas_6h: 62.8,
      rl_starts_6h: 1,
      native_starts_6h: 2,
      rl_next_supply: 44.0,
    };
    await vm.runInContext("refresh()", ctx);
    await vm.runInContext("plot()", ctx);
    assert.equal(txt("fc1"), "23.6°");
    assert.equal(txt("fc1b"), "ZONT 23.7° · off 23.2°");
    assert.equal(txt("fc6"), "23.0°");
    assert.equal(txt("fc6b"), "ZONT 22.9° · off 21.0°");
    assert.match(txt("fcNote"), /RL ~40 min · ZONT ~70 min · gas 34\.5 vs 62\.8 · starts 1 vs 2.*drops to 23\.0° at 21:00/);
    // Also verify chart renders all 3 future trajectories when CSV end matches origin
    dev.origin = "2026-01-15T23:00+02:00";
    dev.forecast_scenarios.at = org;
    await vm.runInContext("refresh()", ctx);
    await vm.runInContext("plot()", ctx);
    assert.equal(el.get("legRl").hidden, false);
    assert.equal(el.get("legNoHeat").hidden, false);
    assert.equal(txt("legFuture"), "Native ZONT");
    assert.match(txt("caveat"), /With RL 23\.6° \/ ZONT 23\.7° \/ No heat 23\.2°/);
    assert.doesNotMatch(el.get("graph").innerHTML, /NaN|undefined/);

    // Switching model selector to modelId=1 hides RL/No-heat legend and restores "New forecast"
    el.get("model").value = "1";
    el.get("model").onchange();
    assert.equal(el.get("legRl").hidden, true);
    assert.equal(txt("legFuture"), "New forecast");
    el.get("model").value = "0";
    el.get("model").onchange();
    assert.equal(txt("legFuture"), "Native ZONT");

    // Switch to RU and verify scenario labels + anti-cycling backend translation
    el.get("langRu").onclick();
    assert.equal(txt("fc1b"), "ZONT 23,7° · выкл 23,2°");
    assert.match(txt("fcNote"), /с RL ~40 мин нагрева · ZONT ~70 мин · газ 34,5 против 62,8 · пусков 1 против 2/);
    assert.match(
      vm.runInContext(`trBackend("Задание на шине (котёл в паузе/антицикле)")`, ctx),
      /антицикл/
    );

    // Edge cases for #fcNote gas & starts rendering (EN): missing fields, zero RL gas vs positive ZONT,
    // all-zero idle 6h, and continuous-ON 0 vs 0 starts.
    el.get("langEn").onclick();
    delete dev.forecast_scenarios.rl_gas_6h;
    delete dev.forecast_scenarios.native_gas_6h;
    delete dev.forecast_scenarios.rl_starts_6h;
    delete dev.forecast_scenarios.native_starts_6h;
    await vm.runInContext("refresh()", ctx);
    assert.doesNotMatch(txt("fcNote"), /gas|starts|NaN|undefined/);

    dev.forecast_scenarios.rl_heat_min_6h = 0;
    dev.forecast_scenarios.native_heat_min_6h = 50;
    dev.forecast_scenarios.rl_gas_6h = 0;
    dev.forecast_scenarios.native_gas_6h = 42.3;
    dev.forecast_scenarios.rl_starts_6h = 0;
    dev.forecast_scenarios.native_starts_6h = 1;
    await vm.runInContext("refresh()", ctx);
    assert.match(txt("fcNote"), /RL ~0 min · ZONT ~50 min · gas 0\.0 vs 42\.3 · starts 0 vs 1/);

    dev.forecast_scenarios.rl_heat_min_6h = 0;
    dev.forecast_scenarios.native_heat_min_6h = 0;
    dev.forecast_scenarios.rl_gas_6h = 0;
    dev.forecast_scenarios.native_gas_6h = 0;
    dev.forecast_scenarios.rl_starts_6h = 0;
    dev.forecast_scenarios.native_starts_6h = 0;
    await vm.runInContext("refresh()", ctx);
    assert.doesNotMatch(txt("fcNote"), /gas|starts|NaN|undefined/);

    dev.forecast_scenarios.rl_heat_min_6h = 60;
    dev.forecast_scenarios.native_heat_min_6h = 60;
    dev.forecast_scenarios.rl_gas_6h = 50.0;
    dev.forecast_scenarios.native_gas_6h = 55.0;
    dev.forecast_scenarios.rl_starts_6h = 0;
    dev.forecast_scenarios.native_starts_6h = 0;
    await vm.runInContext("refresh()", ctx);
    assert.match(txt("fcNote"), /gas 50\.0 vs 55\.0 · starts 0 vs 0/);
  }

  // 7. Verify 5th Learning tab (GET /api/learning -> RLS chart, NLMS table/bars, retrain progress/audit, policy weights, XSS escape, offline clear)
  {
    const hL = makeHarness({ search: "?tab=learn" });
    const { elements: el, context: ctx, content: txt, setLearning } = hL;
    await vm.runInContext("loadLearning()", ctx);
    assert.equal(el.get("panelLearn").hidden, false);
    assert.equal(el.get("tabLearn")["aria-selected"], "true");
    assert.equal(txt("learnGain"), "×1.04");
    assert.equal(txt("learnBias"), "-0.02 °C/h");
    assert.equal(txt("learnHours"), "14 / 8");
    assert.equal(txt("learnMae24"), "0.22° (93%)");
    assert.match(el.get("rlsGraph").innerHTML, /<svg/);
    assert.doesNotMatch(el.get("rlsGraph").innerHTML, /NaN|undefined/);
    assert.match(txt("rlsReadout"), /gain ×1\.040 · drift -0\.020/);
    assert.match(txt("nlmsBadge"), /19 updates/);
    assert.match(el.get("nlmsScoreRows").innerHTML, /0\.214°/);
    assert.match(el.get("nlmsWeights").innerHTML, /Slab 2h/);
    assert.equal(txt("archivePct"), "77.8%");
    assert.match(txt("retrainReadyPill"), /Ready/);
    assert.match(el.get("retrainRows").innerHTML, /Passed \(dry-run\)/);
    assert.doesNotMatch(el.get("retrainRows").innerHTML, /<script>/, "gate_reason must be HTML-escaped");
    assert.match(el.get("policyWeightRows").innerHTML, /Live RLS heating gain/);

    // Switch to RU
    el.get("langRu").onclick();
    assert.equal(txt("tabLearn"), "Обучение");
    assert.equal(txt("learnBias"), "-0,02 °C/ч");
    assert.match(txt("nlmsBadge"), /Обновлений: 19/);
    assert.match(el.get("retrainRows").innerHTML, /Прошла тест/);
    assert.match(el.get("policyWeightRows").innerHTML, /Живая отдача RLS/);

    // Offline / failed api/learning clears ALL Learning tab cards cleanly (zero stale rows/bars)
    setLearning(null);
    await vm.runInContext("loadLearning()", ctx);
    assert.equal(txt("learnGain"), "—");
    assert.match(txt("learnRlsPill"), /Нет связи/);
    assert.match(el.get("rlsGraph").innerHTML, /недоступны/);
    assert.equal(el.get("archiveFill").style.width, "0%");
    assert.equal(txt("archiveText"), "");
    assert.equal(el.get("nlmsScoreRows").innerHTML, "");
    assert.equal(el.get("nlmsWeights").innerHTML, "");
    assert.equal(el.get("retrainRows").innerHTML, "");
    assert.equal(el.get("policyWeightRows").innerHTML, "");

    // Corrupt / partially null /api/learning fields must NOT throw or emit NaN into SVG
    setLearning({
      at: null,
      online_rl: { gain_hat: null, bias_hat: NaN, hours_heating: null, hours_idle: 0 },
      rls_history: [
        { stamp: null, gain_hat: NaN, bias_hat: 0.0, kind: "heat" },
        { stamp: origin, gain_hat: 1.01, bias_hat: 0.0, innov: null, gas_24h: null, kind: "idle" },
      ],
      nlms: { at: null, learned: null, skipped: null, scores: { "1": { n: "<b>1</b>", mae: [null, 0.2, NaN] } } },
      weather_archive: { coverage_pct: null },
      retrain_history: [{ at: null, incumbent_mae_c: null, candidate_mae_c: NaN, weather_coverage_pct: null }],
      active_policy: { version: 3, features: ["offset"], weights: [[null], [NaN]], coef: [null, 0.03] },
    });
    await vm.runInContext("loadLearning()", ctx);
    assert.match(el.get("rlsGraph").innerHTML, /<svg/);
    assert.doesNotMatch(el.get("rlsGraph").innerHTML, /NaN|undefined/);
    assert.doesNotMatch(el.get("nlmsScoreRows").innerHTML, /<b>/);
  }

  // 8. Verify Returning authority banner (warn, never green active heat) + EN/RU cloud-timeout translations
  {
    const hRet = makeHarness();
    const { elements: el, device: dev, origin: org, context: ctx, content: txt } = hRet;
    dev.automation.native = {
      revision: 9,
      prepared: true,
      enabled: false,
      alarm: false,
      returning: true,
      desired: 48,
      sent: org - 30,
      until: org + 570,
      ack: false,
      checked: Math.floor(Date.now() / 1000),
      link: "verified",
      message: "Проверяю возврат после таймаута ZONT (автовозобновление через 12 мин)",
      temperatures: [36, 40, 44, 48, 50, 56],
    };
    await vm.runInContext("refresh()", ctx);
    assert.equal(txt("pill"), "Returning");
    assert.match(el.get("pill").className, /\bwarn\b/);
    assert.equal(txt("nativeStatus"), "Returning");
    assert.match(txt("reason"), /ZONT cloud timeout \(auto-resumes in 12 min\)/);
    el.get("langRu").onclick();
    assert.equal(txt("pill"), "Возврат к ZONT");
    assert.match(txt("reason"), /автоматика вернётся через 12 мин/);
  }

  // 9. Verify distinct high-contrast chart colors, per-line hover callout (#graphTip), RL vs boiler tracks, future plan & 24h summary
  {
    const hDec = makeHarness();
    const { elements: el, device: dev, origin: org, context: ctx, content: txt, setDecisions } = hDec;
    dev.forecast_scenarios = {
      at: org,
      model_version: 3,
      hours: [1, 2, 3, 4, 5, 6],
      rl: [23.6, 23.4, 23.2, 23.1, 23.0, 23.0],
      native: [23.7, 23.5, 23.3, 23.0, 22.8, 22.9],
      no_heat: [23.2, 22.7, 22.2, 21.8, 21.4, 21.0],
      rl_heat_min_6h: 40,
      native_heat_min_6h: 70,
      rl_next_supply: 48.0,
      rl_plan_min: [40, 0, 20, 0, 0, 0],
      rl_plan_supply: [48.0, 0.0, 44.0, 0.0, 0.0, 0.0],
    };
    await vm.runInContext("refresh()", ctx);
    await vm.runInContext("plot()", ctx);
    const svgHtml = el.get("graph").innerHTML;
    assert.doesNotMatch(svgHtml, /NaN|undefined/);
    // High-contrast distinct hues across room, target, past forecast, RL, native ZONT, no-heat, boiler, RL cap & pause
    for (const hex of ["#0b7a5c", "#d97706", "#2563eb", "#9333ea", "#0284c7", "#dc2626", "#f97316", "#7e22ce", "#0d9488"]) {
      assert.ok(svgHtml.includes(hex), `expected high-contrast color ${hex} in chart SVG`);
    }
    // Hit targets + native <title> tooltips + both synchronized tracks
    for (const key of ["room", "set", "past", "rl", "nat", "off", "track_rl", "track_boiler"]) {
      assert.ok(svgHtml.includes(`data-series="${key}"`), `expected hover hit target for ${key}`);
    }
    assert.ok(svgHtml.includes("<title>"), "expected native <title> fallback tooltips");
    assert.equal(el.get("legDecRl").hidden, false);
    assert.equal(el.get("legDecBoiler").hidden, false);
    assert.equal(el.get("legDecSent").hidden, false);
    assert.equal(el.get("legDecPause").hidden, false);

    // Default readout on latest slot (23:00) includes RL choice + native ZONT + actual boiler flow
    assert.match(txt("readout"), /RL: heat 50\.0°.*native ZONT.*Boiler: ON 49\.0°\/50\.0°/);
    assert.match(txt("decisionSummary"), /RL chose heat 20m · RL commands sent 10m \(hold-off 10m\) · boiler actually heated 20m/);

    // Simulate hovering over the purple RL future curve at +1h (clientX = 724 -> 00:00, 40 min at 48.0°)
    el.get("graph").getBoundingClientRect = () => ({ left: 0, top: 0, width: 880 });
    el.get("graph").onpointermove({
      clientX: 724,
      clientY: 120,
      target: { closest: sel => (sel === "[data-series]" ? { getAttribute: () => "rl" } : null) },
    });
    assert.equal(el.get("graphTip").hidden, false);
    assert.match(el.get("graphTip").innerHTML, /With RL model \(\+6h\)/);
    assert.match(el.get("graphTip").innerHTML, /RL plan: 40 min at 48\.0°/);
    assert.match(txt("readout"), /RL plan: 40 min at 48\.0°/);

    // Hovering +2h (clientX = 752 -> 01:00) shows RL plan: off
    el.get("graph").onpointermove({
      clientX: 752,
      clientY: 120,
      target: { closest: sel => (sel === "[data-series]" ? { getAttribute: () => "rl" } : null) },
    });
    assert.match(txt("readout"), /RL plan: off/);

    // Hovering boiler track on slot origin-1200 (22:40) shows RL command & boiler ON
    el.get("graph").onpointermove({
      clientX: 700,
      clientY: 255,
      target: { closest: sel => (sel === "[data-series]" ? { getAttribute: () => "track_boiler" } : null) },
    });
    assert.match(el.get("graphTip").innerHTML, /Actual boiler &amp; commands/);

    // Leaving chart hides #graphTip cleanly
    el.get("graph").onpointerleave({ pointerType: "mouse" });
    assert.equal(el.get("graphTip").hidden, true);

    // Switch to RU and verify translated legend, tracks, decision summary, and tooltip
    el.get("langRu").onclick();
    assert.equal(txt("legDecRl"), "Выбор RL: греть");
    assert.equal(txt("legDecBoiler"), "Котёл грел");
    assert.match(txt("decisionSummary"), /За 24 ч: RL просила нагрев 20 мин · команд RL отправлено 10 мин \(приглуш\. 10 мин\) · котёл реально грел 20 мин/);
    assert.match(txt("readout"), /RL: греть 50,0°.*штатный ZONT.*Котёл: ГРЕЛ 49,0°\/50,0°/);

    // Without decisions endpoint, summary clears cleanly
    setDecisions(null);
    await vm.runInContext("plot()", ctx);
    assert.equal(txt("decisionSummary"), "");
    assert.equal(el.get("legDecBoiler").hidden, true);
  }

  // 9. Wave 1 UX polish: standby pill, diagnostic in #problem on alarm, controls.rs RU_TO_EN, and plot retry
  {
    const hW1 = makeHarness();
    const { elements: el, device: dev, origin: org, context: ctx, content: txt } = hW1;
    dev.automation.native = {
      revision: 9,
      prepared: true,
      enabled: true,
      until: org + 500,
      desired: 44,
      standby: true,
      confirmed: null,
      checked: Math.floor(Date.now() / 1000),
      link: "verified",
      temperatures: [36, 40, 44, 48, 50, 56],
    };
    await vm.runInContext("refresh()", ctx);
    assert.equal(txt("nativeStatus"), "Warm · standby");
    assert.equal(txt("pill"), "Warm · standby");
    // Anti-cycling standby (standby=true AND confirmed set) must still display standby pill
    dev.automation.native.confirmed = org - 30;
    await vm.runInContext("refresh()", ctx);
    assert.equal(txt("nativeStatus"), "Warm · standby");
    assert.equal(txt("pill"), "Warm · standby");
    el.get("langRu").onclick();
    assert.equal(txt("nativeStatus"), "Вода тёплая · ждём");
    el.get("langEn").onclick();

    // Alarm diagnostic surfaces directly in top #problem banner
    dev.automation.native.until = null;
    dev.automation.native.alarm = true;
    dev.automation.native.diagnostic = "bus=54.0 b_tgt=54.0 water=42.0 target=44 ch=false w_active=true";
    await vm.runInContext("refresh()", ctx);
    assert.match(txt("problem"), /bus=54\.0 b_tgt=54\.0/);

    // controls.rs veto strings translate cleanly into English
    assert.equal(
      vm.runInContext(`trBackend("Запуск нагрева от RL запрещён")`, ctx),
      "RL heating disabled in permissions"
    );
    assert.equal(
      vm.runInContext(`trBackend("Гистерезис RL сохраняет текущий запрос")`, ctx),
      "RL forecast deadband keeps current demand"
    );

    // If initial plot() failed (points.length === 0), refresh() retries plot() automatically
    vm.runInContext("points = []", ctx);
    await vm.runInContext("refresh()", ctx);
    await new Promise(r => setTimeout(r, 15));
    assert.ok(vm.runInContext("points.length", ctx) > 0, "refresh() must retry plot() when points is empty");

    // Wave 4 portal hardening: partial heat_shadow payload must NOT crash renderStatus or fake offline,
    // and new Wave 3 backend messages translate cleanly to English
    dev.heat_shadow = {
      flow: 44.0,
      pza: 50.0,
      prediction: { 1: null, 3: { hold: 23.2 } },
      inertia: { hold: null, water_10min: 44.0, updates: 1, skipped: 0, scores: { 1: { n: 3, mae: null } } },
    };
    dev.automation.native.alarm = false;
    dev.automation.healthy = true;
    await vm.runInContext("refresh()", ctx);
    assert.notEqual(txt("zontPill"), "Server offline", "partial heat_shadow must never fake Server offline");
    assert.equal(txt("actualScores"), "");
    assert.equal(
      vm.runInContext(`trBackend("Заявка устарела и отменена")`, ctx),
      "Pending request expired and was cancelled"
    );
    assert.equal(
      vm.runInContext(`trBackend("Запуск отменён: нет разрешения на прямое управление")`, ctx),
      "Start cancelled: direct control permission disabled"
    );
  }

  console.log("All ml-climate web portal & simulator tests passed (EN + RU)");
})().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
