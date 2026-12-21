use jax::_src::core::CoreIrError;
use jax::{ad_checkpoint, collect_profile, monitoring, profiler};

#[test]
fn checkpoint_and_profile_facades_match_source_inventories() {
    assert!(ad_checkpoint::has_ad_checkpoint_export("checkpoint_policies"));
    assert!(ad_checkpoint::has_ad_checkpoint_export("checkpoint_name"));
    assert!(ad_checkpoint::has_ad_checkpoint_export("Recompute"));
    assert!(ad_checkpoint::has_ad_checkpoint_export("Offloadable"));
    assert!(profiler::has_profiler_export("ProfileOptions"));
    assert!(profiler::has_profiler_export("start_trace"));
    let _: Option<profiler::ProfileOptions> = None;
    assert!(matches!(
        ad_checkpoint::native_boundary("print_saved_residuals"),
        CoreIrError::UnsupportedProvider {
            operation: "print_saved_residuals"
        }
    ));
}

#[test]
fn monitoring_facade_matches_all_public_source_names() {
    assert!(monitoring::has_monitoring_export("record_event"));
    assert!(monitoring::has_monitoring_export("record_scalar"));
    assert!(monitoring::has_monitoring_export("unregister_scalar_listener"));
    assert!(!monitoring::has_monitoring_export("not_an_export"));
    assert!(matches!(
        monitoring::native_boundary("record_event"),
        CoreIrError::UnsupportedProvider {
            operation: "record_event"
        }
    ));
}

#[test]
fn collect_profile_keeps_xprof_dependency_explicit() {
    assert!(collect_profile::has_collect_profile_export("collect_profile"));
    assert!(collect_profile::has_collect_profile_export("main"));
    assert!(collect_profile::has_collect_profile_export("_parse_xprof_flags"));
    assert!(matches!(
        collect_profile::native_boundary("collect_profile"),
        CoreIrError::UnsupportedProvider {
            operation: "collect_profile"
        }
    ));
}
