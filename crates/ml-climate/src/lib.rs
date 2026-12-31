#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
//! `ml-climate`: Standalone thermal ML/RL observer, simulator runner, and loopback HTTP portal.

pub mod observer;
pub mod server;
