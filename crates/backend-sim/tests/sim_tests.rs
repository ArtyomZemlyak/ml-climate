#![forbid(unsafe_code)]

use backend_sim::{
    default_sim_actor, default_sim_plant, run_simulation, SimBackend, SimConfig,
};
use climate_core::backend::{ActuatorCommand, HeatingBackend, TelemetrySource};
use climate_core::config::SiteConfig;

#[test]
fn sim_backend_trait_heat_pause_hold_and_lease_expiry() {
    let site = SiteConfig::default_sim();
    let cfg = SimConfig::default();
    let plant = default_sim_plant();
    let t0 = 1_767_225_600i64;
    let mut sim = SimBackend::new(site, cfg, plant, t0);

    let caps = sim.capabilities();
    assert!(caps.supports_supply_modulation);
    assert!(caps.supports_pause_override);
    assert!(caps.supports_hardware_lease_timer);

    let snap0 = sim.read_snapshot(t0).expect("initial snapshot");
    assert!(snap0.room_temp_c.is_finite());

    // Issue a 10-minute Heat(52) lease
    let lease = sim
        .apply_command(ActuatorCommand::Heat { target_c: 52 }, 600, t0)
        .expect("apply Heat");
    assert!(lease.active);
    assert_eq!(lease.command, ActuatorCommand::Heat { target_c: 52 });

    let snap1 = sim.step_10min(None);
    assert!(snap1.boiler.central_heating);
    assert!(snap1.boiler.flow_temp_c > 35.0);

    // Issue a Pause lease
    let pause_lease = sim
        .apply_command(ActuatorCommand::Pause, 600, t0 + 600)
        .expect("apply Pause");
    assert!(pause_lease.active);
    assert_eq!(pause_lease.command, ActuatorCommand::Pause);

    let snap2 = sim.step_10min(None);
    assert!(!snap2.boiler.central_heating);

    // Restore hands control back to built-in thermostat + PZA
    let restored = sim.restore_schedule(t0 + 1200).expect("restore_schedule");
    assert!(!restored.active);
    assert!(!sim.lease_status().active);
}

#[test]
fn sim_closed_loop_3day_comparison_beats_thermostat_safely() {
    let site = SiteConfig::default_sim();
    let plant = default_sim_plant();
    let actor = default_sim_actor();
    let report = run_simulation(&site, &plant, &actor, 3, 0.2).expect("3-day simulation");

    assert_eq!(report.days, 3);
    assert_eq!(report.steps, 432);
    assert_eq!(report.ml_climate_rl.rl_commands, 432);
    assert!(report.mean_inference_us.is_finite() && report.mean_inference_us >= 0.0);

    let base = &report.baseline_thermostat;
    let rl = &report.ml_climate_rl;
    assert!(base.mae_c.is_finite() && rl.mae_c.is_finite());
    assert!(base.p90_c.is_finite() && rl.p90_c.is_finite());
    assert!(
        rl.mae_c < base.mae_c,
        "RL v2 MAE ({:.3}) should beat baseline thermostat ({:.3})",
        rl.mae_c,
        base.mae_c
    );
    assert!(
        rl.p90_c < base.p90_c,
        "RL v2 p90 ({:.3}) should beat baseline thermostat ({:.3})",
        rl.p90_c,
        base.p90_c
    );
    assert!(rl.min_room_c >= 21.5 && rl.max_room_c <= 25.0);
    assert!(rl.starts_per_day > 0.0 && rl.starts_per_day <= 8.0);
}
