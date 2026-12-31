// Pure offline thermal schedule simulator shared by schedule.html and tests.
"use strict";

const flat = () => Array(24).fill(24);
const night = () => flat().map((_, h) => (h < 6 || h >= 21 ? 23 : 24));
const mean = x => (x.length ? x.reduce((a, b) => a + b, 0) / x.length : 0);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function advance(weights, s, outside, weather, heat) {
  const [wind, cloud, se, nw, stored] = weather;
  const x = [
    1,
    s.r,
    s.r - s.prev,
    s.b - s.r,
    s.b - s.pb,
    outside - s.r,
    heat,
    heat * (s.b - s.r),
    heat * (outside - s.r),
    wind * (outside - s.r),
    cloud,
    se,
    nw,
    stored,
  ];
  let r = s.r;
  let b = s.b;
  for (let j = 0; j < x.length; j++) {
    r += x[j] * weights[j][0];
    b += x[j] * weights[j][1];
  }
  return { r, b, prev: s.r, pb: s.b, heat };
}

function relay(s, setting, thresholds, gain) {
  const equivalent = s.r - gain * (setting - 24);
  return equivalent < thresholds[0] ? 1 : equivalent > thresholds[1] ? 0 : s.heat;
}

function initial(rows, i) {
  return {
    r: rows[i].room,
    prev: rows[i - 1].room,
    b: rows[i].boiler,
    pb: rows[i - 1].boiler,
    heat: rows[i - 1].heat >= 0.5 ? 1 : 0,
  };
}

function disturbances(input) {
  const { series, weights, count } = input;
  const delta = [];
  for (let i = 1; i <= count; i++) {
    const d = series[i];
    const next = series[i + 1];
    const raw = advance(weights, initial(series, i), d.outside, d.weather, d.heat);
    delta[i] = [next.room - raw.r, next.boiler - raw.b];
  }
  return delta;
}

function plan(s, schedule, hour, previous, outlook, weights, thresholds) {
  const options = start => {
    const set = new Set();
    for (let j = start; j < start + 3; j++) {
      const goal = schedule[(hour + j) % 24];
      for (const v of [goal, goal - 0.5, goal + 0.5]) set.add(clamp(v, 22, 25));
    }
    return Array.from(set);
  };
  const first = options(0);
  const second = options(3);
  let best = Infinity;
  let setting = schedule[hour % 24];
  for (const a of first) {
    for (const b of second) {
      let cost = 0.045 * ((a - previous) ** 2 + (b - a) ** 2);
      let state = s;
      for (let j = 0; j < 9; j++) {
        const desired = schedule[(hour + j + 1) % 24];
        const u = j < 3 ? a : j < 6 ? b : schedule[(hour + j) % 24];
        const heat = relay(state, u, thresholds, 1);
        const w = outlook[j];
        cost += 0.018 * (u - schedule[(hour + j) % 24]) ** 2 + 0.04 * (heat !== state.heat);
        state = advance(weights, state, w.forecast, w.weather, heat);
        cost += (state.r - desired) ** 2 * (j < 6 ? 1 : 0.5);
      }
      if (cost < best) {
        best = cost;
        setting = a;
      }
    }
  }
  return setting;
}

function simulate(input, schedule, policy, { gain = 1, noise = 1, offset = 0 } = {}) {
  if (schedule.length !== 24 || schedule.some(v => !Number.isFinite(v) || v < 22 || v > 25 || (v * 2) % 1)) {
    throw Error("Schedule requires 24 hourly targets from 22.0 to 25.0 C in 0.5 C steps");
  }
  const { series, weights, thresholds, count } = input;
  const delta = disturbances(input);
  const actualThresholds = thresholds.map(v => v + offset);
  let s = initial(series, 1);
  let command = series[0].setting;
  const rows = [];
  for (let i = 1; i <= count; i++) {
    const d = series[i];
    const goal = schedule[d.hour];
    const previous = command;
    if (policy === "plan") {
      if ((i - 1) % 3 === 0) {
        const outlook = series.slice(i, i + 9).map(x => ({ forecast: x.forecast, weather: x.weather }));
        command = plan(s, schedule, d.hour, previous, outlook, weights, thresholds);
      }
    } else if (policy === "fixed") {
      command = goal;
    } else if (policy === "historical") {
      command = d.setting;
    } else {
      throw Error("Unknown simulation policy: " + policy);
    }
    const heat = relay(s, command, actualThresholds, gain);
    rows.push({
      time: d.time,
      hour: d.hour,
      goal,
      command,
      room: s.r,
      change: previous !== command,
      heat,
      switched: heat !== s.heat,
      measured: d.seen ? d.room : null,
      actual: d.setting,
    });
    s = advance(weights, s, d.outside, d.weather, heat);
    s.r += noise * delta[i][0];
    s.b += noise * delta[i][1];
  }
  return rows;
}

function metrics(rows, field = "room") {
  const valid = rows.filter(r => r.measured !== null);
  const errors = valid.map(r => Math.abs(r[field] - r.goal));
  return {
    n: valid.length,
    mae: mean(errors),
    hit: mean(errors.map(e => Number(e <= 0.5))),
    cold: valid.filter(r => r[field] < r.goal - 0.5).length,
    hot: valid.filter(r => r[field] > r.goal + 0.5).length,
    writes: rows.filter(r => r.change).length,
    switches: rows.filter(r => r.switched).length,
  };
}

function compare(input, schedule, opts) {
  const base = simulate(input, schedule, "fixed", opts);
  const planned = simulate(input, schedule, "plan", opts);
  const baseline = metrics(base);
  const controlled = metrics(planned);
  return {
    base,
    plan: planned,
    baseline,
    controlled,
    improvement: baseline.mae > 0 ? 1 - controlled.mae / baseline.mae : 0,
  };
}

function csvText(result) {
  const lines = [
    "local_time,goal_c,observed_room_c,observed_setpoint_c,scheduled_sim_c,planned_setpoint_c,write_if_changed,planned_sim_c",
  ];
  result.plan.forEach((p, i) =>
    lines.push(
      [
        p.time,
        p.goal,
        p.measured?.toFixed(2) ?? "",
        p.actual,
        result.base[i].room.toFixed(3),
        p.command,
        p.change ? 1 : 0,
        p.room.toFixed(3),
      ].join(",")
    )
  );
  return lines.join("\r\n") + "\r\n";
}

function syntheticArchive(days = 7) {
  const weights = [
    [0.02, 0.0],
    [-0.002, 0.0],
    [0.34, 0.04],
    [0.045, -0.18],
    [0.03, 0.12],
    [0.014, 0.005],
    [0.14, 2.3],
    [0.012, -0.12],
    [-0.002, 0.0],
    [0.00025, 0.0],
    [0.0, 0.0],
    [0.00055, 0.0001],
    [0.00022, 0.0],
    [0.00025, 0.0],
  ];
  const thresholds = [23.72, 24.18];
  const total = days * 24 + 12;
  const series = [];
  let r = 23.6;
  let prev = 23.6;
  let b = 27.5;
  let pb = 27.5;
  let heat = 1;
  let stored = 0;

  for (let i = 0; i < total; i++) {
    const day = Math.floor(i / 24);
    const hour = i % 24;
    const outside = -10.5 + 3.0 * Math.sin((2 * Math.PI * (hour - 9)) / 24) - 2.2 * Math.sin((2 * Math.PI * day) / 5);
    const forecast = outside + 0.4 * Math.sin(i * 0.37);
    const wind = 8 + 4 * Math.sin(i * 0.11);
    const cloud = 45 + 40 * Math.sin(i * 0.09);
    const clear = 1 - 0.7 * (cloud / 100);
    const se = hour >= 9 && hour <= 15 ? 280 * Math.sin(((hour - 8.5) * Math.PI) / 7) * clear : 0;
    const nw = hour >= 11 && hour <= 17 ? 90 * Math.sin(((hour - 10.5) * Math.PI) / 7) * clear : 0;
    stored = 0.76 * stored + se;
    const weather = [wind, cloud, se, nw, stored];
    const stamp = `Day ${day + 1} ${String(hour).padStart(2, "0")}:00`;
    series.push({
      time: stamp,
      room: r,
      outside,
      setting: 24,
      boiler: b,
      heat,
      weather,
      forecast,
      hour,
      seen: true,
      heatSeen: true,
    });
    const nextHeat = relay({ r, heat }, 24, thresholds, 1);
    const next = advance(weights, { r, prev, b, pb, heat: nextHeat }, outside, weather, nextHeat);
    prev = r;
    pb = b;
    r = next.r + 0.03 * Math.sin(i * 0.73);
    b = next.b;
    heat = nextHeat;
  }
  return { series, weights, thresholds, count: days * 24 };
}

if (typeof module !== "undefined") {
  module.exports = { flat, night, simulate, compare, metrics, csvText, disturbances, plan, syntheticArchive };
}
