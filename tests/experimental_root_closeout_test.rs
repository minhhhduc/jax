use jax::experimental::fused::FusedOptions;
use jax::experimental::jet::JetOrder;
use jax::experimental::multihost_utils::is_primary_process;
use jax::experimental::ode::{odeint_rk4, OdeOptions};
use jax::experimental::overlap::OverlapOptions;
use jax::experimental::rnn::LstmConfig;
use jax::experimental::scheduling_groups::SchedulingGroup;
use jax::experimental::serialize_executable::SerializedExecutable;
use jax::experimental::thunky::Thunk;
use jax::experimental::topologies::TopologyDescription;
use jax::experimental::transfer::TransferDirection;

#[test]
fn experimental_root_closeout_works() {
    let _ = FusedOptions {
        out_spaces: vec!["default".into()],
    };
    assert_eq!(JetOrder { order: 2 }.order, 2);
    assert!(is_primary_process());
    assert!(OdeOptions::default().rtol > 0.0);
    assert!(!OverlapOptions::default().enabled);
    assert_eq!(
        LstmConfig {
            hidden_size: 16,
            num_layers: 1,
            bidirectional: false,
        }
        .hidden_size,
        16
    );
    assert_eq!(
        SchedulingGroup {
            name: "g0".into()
        }
        .name,
        "g0"
    );
    assert!(SerializedExecutable { bytes: vec![] }.bytes.is_empty());
    assert!(Thunk::<i32> { value: None }.value.is_none());
    assert_eq!(
        TopologyDescription {
            platform: "cpu".into(),
            device_count: 4,
        }
        .device_count,
        4
    );
    assert_eq!(
        TransferDirection::HostToDevice,
        TransferDirection::HostToDevice
    );

    // dy/dt = y, y(0) = 1 -> y(1) = e
    let ts: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0).collect();
    let sol = odeint_rk4(|y, _t| vec![y[0]], &[1.0], &ts);
    assert!((sol.last().unwrap()[0] - std::f64::consts::E).abs() < 1e-8);
}
