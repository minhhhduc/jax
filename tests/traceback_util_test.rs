use jax::_src::core::{SourceError, SourceErrorClass};
use jax::_src::traceback_util::{
    JAX_MESSAGE_APPEND, SIMPLIFIED_TB_MSG, SimplifiedTraceback, TracebackFilteringMode,
    TracebackFrame, UnfilteredStackTrace, api_boundary, exclude_paths, filter_traceback,
    include_filename, is_ignored_hidden_frame, path_starts_with, register_exclusion,
};

#[test]
fn path_starts_with_handles_nested_relative_and_cross_drive_paths() {
    assert!(path_starts_with(
        "D:/work/projects/rust-jax/src/lib.rs",
        "D:/work/projects/rust-jax/src"
    ));
    assert!(path_starts_with(
        "D:\\work\\projects\\rust-jax\\src",
        "D:/work/projects/rust-jax/src"
    ));
    assert!(!path_starts_with(
        "D:/work/projects/rust-jax/src_other/lib.rs",
        "D:/work/projects/rust-jax/src"
    ));
    assert!(!path_starts_with(
        "C:/other/lib.rs",
        "D:/work/projects/rust-jax/src"
    ));
}

#[test]
fn register_exclusion_and_filter_traceback_keep_only_user_frames() {
    let prefix = "D:/jax_internal_test_dir_unique_1";
    register_exclusion(prefix);
    assert!(exclude_paths().iter().any(|p| p == prefix));
    assert!(!include_filename(
        "D:/jax_internal_test_dir_unique_1/core.py"
    ));
    assert!(include_filename("D:/user_code_unique_1/main.rs"));

    assert!(!jax::macros::_src::traceback_util::include_filename!(
        "D:/jax_internal_test_dir_unique_1/jit.py"
    ));
    jax::macros::_src::traceback_util::register_exclusion!("D:/jax_internal_test_dir_unique_2");
    assert!(!include_filename(
        "D:/jax_internal_test_dir_unique_2/grad.py"
    ));

    let frames = vec![
        TracebackFrame {
            filename: "D:/user_code_unique_1/main.rs".to_owned(),
            name: "main".to_owned(),
            lineno: 10,
        },
        TracebackFrame {
            filename: "D:/jax_internal_test_dir_unique_1/core.py".to_owned(),
            name: "bind".to_owned(),
            lineno: 250,
        },
        TracebackFrame {
            filename: "D:/user_code_unique_1/helper.rs".to_owned(),
            name: "helper".to_owned(),
            lineno: 42,
        },
    ];
    let filtered = filter_traceback(&frames);
    assert_eq!(filtered.len(), 2);
    assert_eq!(filtered[0].name, "main");
    assert_eq!(filtered[1].name, "helper");
    assert_eq!(
        jax::macros::_src::traceback_util::filter_traceback!(&frames),
        filtered
    );

    assert!(is_ignored_hidden_frame("<frozen importlib._bootstrap>"));
    assert!(!is_ignored_hidden_frame("D:/user_code_unique_1/main.rs"));
}

#[test]
fn api_boundary_modes_and_types_match_source_semantics() {
    assert_eq!(SimplifiedTraceback.to_string(), SIMPLIFIED_TB_MSG);
    assert_eq!(UnfilteredStackTrace("raw".to_owned()).to_string(), "raw");

    assert_eq!(
        TracebackFilteringMode::parse("auto").unwrap(),
        TracebackFilteringMode::Auto
    );
    assert_eq!(
        TracebackFilteringMode::parse("off").unwrap(),
        TracebackFilteringMode::Off
    );
    assert_eq!(
        TracebackFilteringMode::parse("quiet_remove_frames").unwrap(),
        TracebackFilteringMode::QuietRemoveFrames
    );
    assert_eq!(
        TracebackFilteringMode::parse("remove_frames").unwrap(),
        TracebackFilteringMode::RemoveFrames
    );
    assert_eq!(
        TracebackFilteringMode::parse("tracebackhide").unwrap(),
        TracebackFilteringMode::TracebackHide
    );
    let invalid = TracebackFilteringMode::parse("bogus").unwrap_err();
    assert_eq!(invalid.class, SourceErrorClass::ValueError);
    assert_eq!(
        invalid.message(),
        "JAX_TRACEBACK_FILTERING=bogus is not a valid value."
    );

    register_exclusion("D:/jax_internal_boundary_dir");
    let frames = vec![
        TracebackFrame {
            filename: "D:/user_boundary_dir/app.rs".to_owned(),
            name: "app".to_owned(),
            lineno: 5,
        },
        TracebackFrame {
            filename: "D:/jax_internal_boundary_dir/api.py".to_owned(),
            name: "jit".to_owned(),
            lineno: 154,
        },
    ];

    let ok_val = api_boundary(TracebackFilteringMode::Auto, &frames, || Ok(42_i32)).unwrap();
    assert_eq!(ok_val, 42);

    let off_err = api_boundary::<(), _>(TracebackFilteringMode::Off, &frames, || {
        Err(SourceError::new(SourceErrorClass::ValueError, "bad arg"))
    })
    .unwrap_err();
    assert_eq!(off_err.message(), "bad arg");

    let quiet_err =
        api_boundary::<(), _>(TracebackFilteringMode::QuietRemoveFrames, &frames, || {
            Err(SourceError::new(SourceErrorClass::ValueError, "bad arg"))
        })
        .unwrap_err();
    assert!(quiet_err.message().contains("bad arg"));
    assert!(quiet_err.message().contains(SIMPLIFIED_TB_MSG));

    let removed_err = jax::macros::_src::traceback_util::api_boundary!(
        TracebackFilteringMode::RemoveFrames,
        &frames,
        || Err::<(), _>(SourceError::new(SourceErrorClass::ValueError, "bad arg"))
    )
    .unwrap_err();
    assert!(removed_err.message().contains(JAX_MESSAGE_APPEND));
    assert!(
        removed_err
            .message()
            .contains("D:/user_boundary_dir/app.rs")
    );
    assert!(
        !removed_err
            .message()
            .contains("D:/jax_internal_boundary_dir/api.py")
    );
}
