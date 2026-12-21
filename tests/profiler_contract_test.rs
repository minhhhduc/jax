use jax::_src::profiler::{ProfileOptions, ProfileSession, set_metadata, start_trace};

#[test]
fn profiler_session_frontend_contract_tracks_lifecycle_and_metadata() {
    let options = ProfileOptions::default().with_advanced_configuration("sample", "cpu");
    let mut session = ProfileSession::new(Some("profiles"), Some(options.clone()));
    assert_eq!(session.profiler_options, options);
    session.start().unwrap();
    assert!(session.is_running());
    set_metadata("run", "contract");
    let data = session.stop().unwrap();
    assert!(!session.is_running());
    assert_eq!(data.metadata().get("run"), Some(&"contract".to_owned()));
    assert_eq!(session.profile_data(), Some(&data));

    let mut traced = start_trace("profiles", None).unwrap();
    assert!(traced.is_running());
    traced.stop().unwrap();
}
