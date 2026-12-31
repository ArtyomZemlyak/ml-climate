#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]
//! `backend-sim`: Zero-hardware 4-store virtual house, OpenTherm boiler, and PZA simulator
//! implementing `climate_core::backend::HeatingBackend` and `TelemetrySource`.

pub mod backend;
pub mod plant;

pub use backend::{run_simulation, SimBackend, SimComparisonReport, SimMetrics};
pub use plant::{default_sim_actor, default_sim_plant, synthetic_winter_weather, SimConfig};
