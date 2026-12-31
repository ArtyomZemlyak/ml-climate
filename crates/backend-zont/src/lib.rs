#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]
//! `backend-zont`: Modular ZONT SMART 2.0 PRO / Widget v3 heating controller adapter,
//! hardware-verified 10-minute lease supervisor, and `HeatingBackend` implementation.

pub mod adapter;
pub mod config;
pub mod native;
pub mod supervisor;
pub mod transport;
