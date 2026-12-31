//! Heating control permissions (`control-options.json`) and forecast-margin hysteresis veto.
use crate::config::{read_json_opt, ClimateError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

pub const ALLOWED_BANDS: [f64; 6] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeatControls {
    pub revision: i64,
    pub heat: bool,
    pub pause: bool,
    pub band: f64,
}

impl Default for HeatControls {
    fn default() -> Self {
        Self {
            revision: 0,
            heat: true,
            pause: true,
            band: 0.0,
        }
    }
}

impl HeatControls {
    pub fn validate_json(val: &Value) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| ClimateError::Validation("Invalid heating permissions".into()))?;
        if obj.len() != 4
            || !obj.contains_key("revision")
            || !obj.contains_key("heat")
            || !obj.contains_key("pause")
            || !obj.contains_key("band")
        {
            return Err(ClimateError::Validation(
                "Invalid heating permissions".into(),
            ));
        }
        let revision = obj["revision"]
            .as_i64()
            .filter(|&r| (0..(1i64 << 52)).contains(&r))
            .ok_or_else(|| ClimateError::Validation("Invalid heating permissions".into()))?;
        let heat = obj["heat"]
            .as_bool()
            .ok_or_else(|| ClimateError::Validation("Invalid heating permissions".into()))?;
        let pause = obj["pause"]
            .as_bool()
            .ok_or_else(|| ClimateError::Validation("Invalid heating permissions".into()))?;
        let band = obj["band"]
            .as_f64()
            .filter(|b| ALLOWED_BANDS.contains(b))
            .ok_or_else(|| ClimateError::Validation("Invalid heating permissions".into()))?;
        Ok(Self {
            revision,
            heat,
            pause,
            band,
        })
    }

    /// Fail-closed load of `control-options.json`: returns `Err(Io(NotFound))` if absent.
    pub fn load(root: &Path) -> Result<Self> {
        match read_json_opt::<Value>(&root.join("control-options.json"))? {
            Some(v) => Self::validate_json(&v),
            None => Err(ClimateError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "control-options.json missing",
            ))),
        }
    }

    #[inline]
    pub fn allows(&self, heat: bool) -> bool {
        if heat { self.heat } else { self.pause }
    }

    /// Check whether RL heat/pause permission and 1h forecast margin allow an action.
    pub fn veto_reason(&self, ask_heat: bool, goal: f64, frame: &Value) -> Option<&'static str> {
        if !self.allows(ask_heat) {
            return Some(if ask_heat {
                "Запуск нагрева от RL запрещён"
            } else {
                "Пауза нагрева от RL запрещена"
            });
        }
        if self.band == 0.0 {
            return None;
        }
        let forecast = frame
            .pointer("/transition_v1/1/profile")
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let Some(fc) = forecast else {
            return Some("Нет прогноза для проверки гистерезиса");
        };
        let sign = if ask_heat { 1.0 } else { -1.0 };
        let delta = (goal - fc) * sign;
        if delta + 1e-9 < self.band {
            return Some("Гистерезис RL сохраняет текущий запрос");
        }
        None
    }
}
