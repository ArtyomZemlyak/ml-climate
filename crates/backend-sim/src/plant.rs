//! Generic 4-store masonry house + OpenTherm boiler physics plant, synthetic winter weather,
//! and generic RL v2 policy defaults for zero-hardware simulation.
use climate_core::config::{local_hour, Result, SiteConfig};
use climate_core::models::direct_actor::{ActorModel, FEATURES_V2, LIMITS_V2};
use climate_core::models::heat::LinearFit;
use climate_core::models::inertia::PlantFit;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

fn default_initial_room_c() -> f64 {
    23.3
}
fn default_initial_water_c() -> f64 {
    34.0
}
fn default_initial_outside_c() -> f64 {
    -12.0
}
fn default_air_band_c() -> f64 {
    0.2
}
fn default_boiler_band_c() -> f64 {
    5.0
}
fn default_supply_presets_c() -> Vec<i64> {
    vec![36, 40, 44, 48, 50, 56]
}

/// Configuration for the zero-hardware virtual house simulator (`backend.sim`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimConfig {
    #[serde(default = "default_initial_room_c")]
    pub initial_room_c: f64,
    #[serde(default = "default_initial_water_c")]
    pub initial_water_c: f64,
    #[serde(default = "default_initial_outside_c")]
    pub initial_outside_c: f64,
    #[serde(default = "default_air_band_c")]
    pub air_band_c: f64,
    #[serde(default = "default_boiler_band_c")]
    pub boiler_band_c: f64,
    #[serde(default = "default_supply_presets_c")]
    pub supply_presets_c: Vec<i64>,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            initial_room_c: default_initial_room_c(),
            initial_water_c: default_initial_water_c(),
            initial_outside_c: default_initial_outside_c(),
            air_band_c: default_air_band_c(),
            boiler_band_c: default_boiler_band_c(),
            supply_presets_c: default_supply_presets_c(),
        }
    }
}

impl SimConfig {
    pub fn from_site_config(site: &SiteConfig) -> Result<Self> {
        match &site.backend.sim {
            Some(v) => Ok(serde_json::from_value(v.clone())?),
            None => Ok(Self::default()),
        }
    }
}

/// Physically calibrated generic 4-store masonry house + modulating OpenTherm boiler plant.
/// Models 0.5h radiator water, 2h room air/inner wall, 6h masonry mass, and 12h deep envelope.
pub fn default_sim_plant() -> PlantFit {
    let boiler = LinearFit::from_parts(
        vec![0.0; 11],
        vec![1.0, 20.0, 20.0, 10.0, 10.0, 1.0, 20.0, 1.0, 25.0, 25.0, 20.0],
        vec![
            0.0,   // call offset
            11.0,  // call * gap (0.55 * gap)
            5.0,   // call * max(gap, 0) (+0.25 * gap on ramp-up)
            0.0,   // low-cs nonlinear term 1
            0.0,   // low-cs nonlinear term 2
            0.0,   // call * prev
            0.0,   // call * prev * gap
            -0.3,  // off * prev (post-burn cooldown kick)
            -4.5,  // off * excess (-0.18 * (bt - r))
            -0.5,  // off * prev * excess
            -1.2,  // off * max(excess - 9, 0)
        ],
        0.0,
    )
    .expect("valid default sim boiler fit");

    // Room heat balance per hour scale:
    // [base, air_loss, wind_loss, m_0.5h, m_2h, m_6h, m_12h, solar_se, solar_nw]
    let gain = [0.06, 0.34, 0.06, 0.02, 0.24, 0.40, 0.05, 0.10, 0.03];
    PlantFit::from_parts(boiler, gain).expect("valid default sim plant")
}

/// Generic RL v2 water supply policy (`version: 2`, 19 features, 1 °C step in `[30, 70]`).
/// Encodes anticipatory schedule tracking, thermal-mass coasting prevention, and negative residual feedback.
pub fn default_sim_actor() -> ActorModel {
    let w_ask = vec![
        -0.05, // offset
        -1.40, // error (r - goal)
        -0.45, // rate (r - r_1h)
        -0.12, // fast store
        -0.25, // slow store
        0.32,  // cold
        0.04,  // wind
        -0.14, // sun
        0.55,  // on (dwell hysteresis)
        -0.12, // residual (negative feedback)
        0.30,  // next_hour
        1.25,  // hours_1_3 (anticipatory pre-heat / pre-cool)
        0.35,  // hours_3_5
        0.00,  // hours_5_6
        -0.12, // weather_trend
        -0.20, // se_forecast
        -0.05, // nw_forecast
        -0.15, // water_excess
        0.05,  // stored_gradient
    ];
    let w_cap = vec![
        46.0,  // offset
        -10.0, // error
        -2.2,  // rate
        -1.2,  // fast
        -1.6,  // slow (negative feedback on stored mass)
        6.0,   // cold (positive PZA-like weather slope)
        1.8,   // wind
        -0.8,  // sun
        1.0,   // on
        -1.8,  // residual (negative feedback)
        3.5,   // next_hour
        7.5,   // hours_1_3
        2.0,   // hours_3_5
        1.0,   // hours_5_6
        -1.2,  // weather_trend
        -5.0,  // se_forecast
        -0.5,  // nw_forecast
        0.3,   // water_excess
        0.6,   // stored_gradient
    ];
    ActorModel {
        version: 2,
        features: FEATURES_V2.iter().map(|s| (*s).to_string()).collect(),
        weights: vec![w_ask, w_cap],
        coef: vec![0.06, 0.34, 0.06, 0.14, 0.56, 0.10, 0.03],
        limits: Some(vec![LIMITS_V2.0, LIMITS_V2.1]),
        step: Some(1),
    }
}

/// Generate realistic deterministic 10-minute winter weather forcing `[air_c, wind_kmh, cloud_pct, se_wm2, nw_wm2]`.
/// Includes a multi-day cold snap, diurnal swing, gusting wind, and daytime facade solar irradiance.
pub fn synthetic_winter_weather(
    start_ts: i64,
    total_steps: usize,
    base_outside_c: f64,
    tz_offset_hours: i32,
) -> Vec<[f64; 5]> {
    let mut out = Vec::with_capacity(total_steps);
    for i in 0..total_steps {
        let ts = start_ts + (i as i64) * 600;
        let hour_local = local_hour(tz_offset_hours, ts) as f64
            + ((ts.rem_euclid(3600)) as f64) / 3600.0;
        let day_phase = (i as f64) / 144.0;
        // Multi-day cold front (-8 °C wave around base_outside_c) + 3.5 °C diurnal wave
        let synoptic = -5.5 * (2.0 * PI * day_phase / 5.0).sin();
        let diurnal = -3.5 * (2.0 * PI * (hour_local - 14.0) / 24.0).cos();
        let air = (base_outside_c + synoptic + diurnal).clamp(-35.0, 5.0);

        let wind = (7.5 + 4.5 * (2.0 * PI * day_phase / 2.3).sin() + 1.5 * (hour_local / 4.0).cos())
            .clamp(1.0, 28.0);
        let cloud = (55.0 + 35.0 * (2.0 * PI * day_phase / 3.1).cos()).clamp(5.0, 100.0);
        let clear = (1.0 - 0.75 * (cloud / 100.0)).max(0.15);

        // Low winter sun peaking on SE facade around 11:00 and NW facade around 15:30 local time
        let se = if (8.5..=15.0).contains(&hour_local) {
            let s = ((hour_local - 8.5) / 6.5 * PI).sin().max(0.0);
            180.0 * clear * s * s
        } else {
            0.0
        };
        let nw = if (12.5..=17.5).contains(&hour_local) {
            let s = ((hour_local - 12.5) / 5.0 * PI).sin().max(0.0);
            75.0 * clear * s * s
        } else {
            0.0
        };
        out.push([air, wind, cloud, se, nw]);
    }
    out
}
