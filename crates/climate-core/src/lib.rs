#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
//! `climate-core`: Controller-agnostic thermal physics, ML safety envelope,
//! RL v2 water policy, weather forcing, and SQLite telemetry core.

pub mod backend;
pub mod config;
pub mod controls;
pub mod models;
pub mod telemetry;
pub mod weather;
