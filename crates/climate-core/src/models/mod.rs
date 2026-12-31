//! Immutable model bundle loader and complete thermal `heat_shadow` snapshot pipeline
//! (active production models only: direct ensemble, 2-store MPC, 4-store inertia, dispatch, RL v2).
pub mod climate;
pub mod direct_actor;
pub mod dispatch;
pub mod heat;
pub mod heat_plan;
pub mod inertia;
pub mod recovery;
pub mod transfer;

use crate::config::{goal_at, read_json_opt, round_digits, ClimateError, PzaCurve, Result};
use climate::{ClimateBundle, Phase6Bundle, ReplayBundle, ShortBundle};
use direct_actor::{recommend as actor_recommend, ActorModel};
use dispatch::{project as dispatch_project, DispatchOutput};
use heat::{direct_forecast, matrices_base55, matrices_with_horizon, DirectHorizonFit, ThermalGrid};
use heat_plan::{compare as heat_compare, state_at, ScenarioPlan};
use inertia::{live_tick, InertiaBundle, InertiaLiveOutput};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use transfer::{NetHorizons, TransitionRow};

#[derive(Debug, Clone, Deserialize)]
pub struct DirectBundle {
    #[serde(rename = "1")]
    pub h1: DirectHorizonFit,
    #[serde(rename = "3")]
    pub h3: DirectHorizonFit,
    #[serde(rename = "6")]
    pub h6: DirectHorizonFit,
}

impl DirectBundle {
    pub fn try_horizon(&self, h: usize) -> Option<&DirectHorizonFit> {
        match h {
            1 => Some(&self.h1),
            3 => Some(&self.h3),
            6 => Some(&self.h6),
            _ => None,
        }
    }
}

#[derive(Deserialize)]
struct PlantCoefFileRaw {
    coef: [f64; 7],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "PlantCoefFileRaw")]
pub struct PlantCoefFile {
    pub coef: [f64; 7],
}

impl TryFrom<PlantCoefFileRaw> for PlantCoefFile {
    type Error = String;
    fn try_from(raw: PlantCoefFileRaw) -> std::result::Result<Self, Self::Error> {
        if !raw.coef.iter().all(|v| v.is_finite()) {
            return Err("PlantCoefFile coef must be finite".into());
        }
        Ok(Self { coef: raw.coef })
    }
}

/// Active production model weights loaded once at startup into immutable memory.
/// Supports both nested (`edge/result`, `heat`, `charts`) and flat model directory layouts.
#[derive(Debug, Clone)]
pub struct ModelBundle {
    pub climate: Option<ClimateBundle>,
    pub phase6: Option<Phase6Bundle>,
    pub replay: Option<ReplayBundle>,
    pub short: Option<ShortBundle>,
    pub transition: Option<NetHorizons>,
    pub transition_stepped: Option<NetHorizons>,
    pub short_nets: Option<NetHorizons>,
    pub direct: Option<DirectBundle>,
    pub plant_coef: Option<[f64; 7]>,
    pub inertia: Option<InertiaBundle>,
    pub actor_v2: Option<ActorModel>,
}

fn read_first_opt<T: serde::de::DeserializeOwned>(paths: &[std::path::PathBuf]) -> Result<Option<T>> {
    for p in paths {
        if p.is_file() {
            return read_json_opt(p);
        }
    }
    Ok(None)
}

impl ModelBundle {
    /// Load models from `models_root` (supports both nested deployment layout and flat directory layout).
    pub fn load(models_root: &Path) -> Result<Self> {
        let edge_res = models_root.join("edge/result");
        let heat_dir = models_root.join("heat");
        let charts = models_root.join("charts");

        let climate: Option<ClimateBundle> =
            read_first_opt(&[edge_res.join("climate.json"), models_root.join("climate.json")])?;
        let phase6: Option<Phase6Bundle> =
            read_first_opt(&[edge_res.join("phase-6h.json"), models_root.join("phase-6h.json")])?;
        let replay: Option<ReplayBundle> =
            read_first_opt(&[edge_res.join("replay.json"), models_root.join("replay.json")])?;

        let short = read_first_opt(&[charts.join("short.json"), models_root.join("short.json")])?;
        let transition: Option<NetHorizons> = read_first_opt(&[
            edge_res.join("transfer/transition.json"),
            models_root.join("transition.json"),
        ])?;
        let transition_stepped: Option<NetHorizons> = read_first_opt(&[
            edge_res.join("transfer/transition-stepped.json"),
            models_root.join("transition-stepped.json"),
        ])?;
        let short_nets: Option<NetHorizons> = read_first_opt(&[
            edge_res.join("transfer/short-nets.json"),
            models_root.join("short-nets.json"),
        ])?;

        let check_net_dim =
            |nets: &Option<NetHorizons>, expected: usize, label: &str| -> Result<()> {
                if let Some(nh) = nets
                    && (nh.h1.in_dim() != expected
                        || nh.h3.in_dim() != expected
                        || nh.h6.in_dim() != expected)
                {
                    return Err(ClimateError::Validation(format!(
                        "{label} expected input dim {expected}"
                    )));
                }
                Ok(())
            };
        check_net_dim(&transition, 31, "transition.json")?;
        check_net_dim(&transition_stepped, 31, "transition-stepped.json")?;
        check_net_dim(&short_nets, 23, "short-nets.json")?;

        let direct =
            read_first_opt(&[heat_dir.join("direct.json"), models_root.join("direct.json")])?;
        let plant_coef: Option<PlantCoefFile> =
            read_first_opt(&[heat_dir.join("plant.json"), models_root.join("plant.json")])?;
        let inertia =
            read_first_opt(&[heat_dir.join("inertia.json"), models_root.join("inertia.json")])?;
        let actor_v2 = read_first_opt(&[
            heat_dir.join("supply-v2.json"),
            models_root.join("supply-v2.json"),
        ])?;

        if climate.is_none() && inertia.is_none() && actor_v2.is_none() && direct.is_none() {
            return Err(ClimateError::Validation(format!(
                "No recognized model weight files found in {}",
                models_root.display()
            )));
        }

        Ok(Self {
            climate,
            phase6,
            replay,
            short,
            transition,
            transition_stepped,
            short_nets,
            direct,
            plant_coef: plant_coef.map(|p| p.coef),
            inertia,
            actor_v2,
        })
    }

    pub fn active_actor(&self) -> Option<&ActorModel> {
        self.actor_v2.as_ref()
    }

    /// Return the required forecast model files missing from this bundle.
    /// All three (`climate.json`, `phase-6h.json`, `replay.json`) are required by `rolling_estimate`.
    pub fn missing_forecast_models(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.climate.is_none() {
            missing.push("climate.json");
        }
        if self.phase6.is_none() {
            missing.push("phase-6h.json");
        }
        if self.replay.is_none() {
            missing.push("replay.json");
        }
        missing
    }

    /// Return optional/control thermal & RL model files missing from this bundle.
    pub fn missing_control_models(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.transition.is_none() {
            missing.push("transition.json");
        }
        if self.direct.is_none() {
            missing.push("direct.json");
        }
        if self.plant_coef.is_none() {
            missing.push("plant.json");
        }
        if self.inertia.is_none() {
            missing.push("inertia.json");
        }
        if self.actor_v2.is_none() {
            missing.push("supply-v2.json");
        }
        missing
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DirectPrediction {
    pub hold: f64,
    pub flame_minutes: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HeatShadowOutput {
    pub prediction: BTreeMap<String, DirectPrediction>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scenario: Option<ScenarioPlan>,
    pub pza: f64,
    pub flow: f64,
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inertia: Option<InertiaLiveOutput>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<DispatchOutput>,
}

/// Complete thermal `heat_shadow` snapshot pipeline (direct ensemble + 2-store MPC + 4-store inertia + dispatch + RL v2).
pub fn heat_shadow_snapshot(
    folder: &Path,
    stamp: i64,
    stamps: &[i64],
    z: &ThermalGrid,
    w: &[[f64; 5]],
    weather_ts: &[i64],
    old_transition: &BTreeMap<String, TransitionRow>,
    models: &ModelBundle,
    air_band: f64,
    schedule: &[f64; 24],
    tz_offset_hours: i32,
    pza_curve: &PzaCurve,
    persist_inertia_state: bool,
) -> Result<HeatShadowOutput> {
    let direct = models
        .direct
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing direct.json".into()))?;
    let coef = models
        .plant_coef
        .as_ref()
        .ok_or_else(|| ClimateError::Validation("Missing plant.json".into()))?;

    let n = z.len();
    if n < 216 || !z.is_well_formed(n) || w.len() < n + 36 {
        return Err(ClimateError::Validation(
            "Insufficient thermal or weather history".into(),
        ));
    }
    let end = n - 1;
    let mut prediction = BTreeMap::new();
    let mut legacy_hold = [0.0; 3];
    let mut v2_hold = [0.0; 3];

    let base55 = matrices_base55(z, w, end);
    for (idx, h) in [1usize, 3, 6].into_iter().enumerate() {
        let k = h.to_string();
        let old_h = old_transition
            .get(&k)
            .ok_or_else(|| ClimateError::Validation("Missing transition horizon".into()))?
            .hold;
        legacy_hold[idx] = old_h;
        let x = matrices_with_horizon(&base55, w, end, h, pza_curve);
        let fit = direct
            .try_horizon(h)
            .ok_or_else(|| ClimateError::Validation("Invalid direct horizon".into()))?;
        let (temp, burn) = direct_forecast(fit, &x, old_h);
        if !(10.0 < temp && temp < 45.0) || !burn.is_finite() {
            return Err(ClimateError::Validation(
                "Unavailable thermal features".into(),
            ));
        }
        let rounded_temp = round_digits(temp, 3);
        v2_hold[idx] = rounded_temp;
        prediction.insert(
            k,
            DirectPrediction {
                hold: rounded_temp,
                flame_minutes: round_digits(burn * (h as f64) * 60.0, 1),
            },
        );
    }

    let s = state_at(z, end);
    let mut goals = [0.0; 36];
    for k in 0..36 {
        goals[k] = goal_at(schedule, tz_offset_hours, stamp + 600 * ((k + 1) as i64));
    }
    let scenario = heat_compare(s, &w[end + 1..end + 37], &goals, coef)?;
    let pza = round_digits(z.pza[end], 1);
    let flow = round_digits(z.water[end], 1);
    if !pza.is_finite() || !flow.is_finite() {
        return Err(ClimateError::Validation("Non-finite pza or flow".into()));
    }

    let mut out = HeatShadowOutput {
        prediction,
        scenario: Some(scenario),
        pza,
        flow,
        mode: "shadow".into(),
        inertia: None,
        dispatch: None,
    };

    if let Some(im) = &models.inertia {
        match live_tick(
            folder,
            stamp,
            z,
            w,
            legacy_hold,
            v2_hold,
            im,
            stamps,
            schedule,
            tz_offset_hours,
            pza_curve,
            persist_inertia_state,
        ) {
            Ok(live) => {
                let blocked = live.plan.is_blocked();
                out.inertia = Some(live);
                if blocked {
                    out.scenario = None;
                } else {
                    let mut disp = dispatch_project(
                        &im.plant,
                        z,
                        w,
                        stamp,
                        air_band,
                        schedule,
                        tz_offset_hours,
                        pza_curve,
                    );
                    if let DispatchOutput::Ready { ref mut actor, .. } = disp
                        && let Some(actor_model) = models.active_actor()
                    {
                        let vote = actor_recommend(
                            z,
                            w,
                            stamp,
                            actor_model,
                            schedule,
                            tz_offset_hours,
                            Some(stamps),
                            Some(weather_ts),
                        );
                        *actor = serde_json::to_value(vote).ok();
                    }
                    out.dispatch = Some(disp);
                }
            }
            Err(e) => {
                eprintln!("Inertia shadow error: {e}");
            }
        }
    }

    Ok(out)
}
