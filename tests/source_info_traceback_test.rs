//! Tests for traceback frame decoding in `src/_src/source_info_util.rs`.

use num_bigint::BigInt;

use jax::_src::source_info_util::{
    Frame, NameStack, SourceInfo, Traceback, TracebackFrame, new_source_info, raw_frame_to_frame,
    register_exclusion, summarize_source_info, traceback_handle, user_frame, user_frames,
};

fn frame(file_name: &str, function: &str, line: i64) -> TracebackFrame {
    TracebackFrame::new(
        file_name,
        function,
        BigInt::from(line),
        BigInt::from(0),
        BigInt::from(line),
        BigInt::from(0),
    )
}

#[test]
fn user_frames_filter_excluded_paths() {
    register_exclusion("/tmp/jax-internal/");
    let traceback = Traceback::new(vec![
        frame("/tmp/jax-internal/core.py", "trace", 10),
        frame("/home/user/model.py", "predict", 42),
        frame("/usr/lib/python3/contextlib.py", "exit", 5),
    ]);
    let frames = user_frames(Some(&traceback_handle(traceback)));
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].file_name(), "/home/user/model.py");
    assert_eq!(frames[0].function_name(), "predict");
    assert_eq!(frames[0].start_line(), &BigInt::from(42));

    let no_traceback = user_frames(None);
    assert!(no_traceback.is_empty());
}

#[test]
fn user_frame_and_summaries_follow_the_source() {
    register_exclusion("/tmp/jax-internal/");
    let traceback = Traceback::new(vec![
        frame("/tmp/jax-internal/x.py", "inner", 1),
        frame("/home/user/a.py", "first", 7),
        frame("/home/user/b.py", "second", 9),
    ]);
    let handle = traceback_handle(traceback);
    let innermost = user_frame(Some(&handle)).expect("user frame");
    assert_eq!(innermost.function_name(), "first");

    let source_info = SourceInfo::new(Some(handle), NameStack::new());
    let summary = summarize_source_info(&source_info, 2);
    // The source reverses the frame list so the innermost frame is last.
    assert_eq!(
        summary,
        "/home/user/b.py:9 (second)\n/home/user/a.py:7 (first)"
    );

    let empty = new_source_info();
    assert_eq!(summarize_source_info(&empty, 1), "");
}

#[test]
fn raw_frame_decoding_preserves_columns() {
    let source = TracebackFrame::new(
        "/home/user/c.py",
        "f",
        BigInt::from(3),
        BigInt::from(4),
        BigInt::from(5),
        BigInt::from(6),
    );
    let decoded: Frame = raw_frame_to_frame(&source);
    assert_eq!(decoded.file_name(), "/home/user/c.py");
    assert_eq!(decoded.start_column(), &BigInt::from(4));
    assert_eq!(decoded.end_line(), &BigInt::from(5));
    assert_eq!(decoded.end_column(), &BigInt::from(6));

    // Test files count as user code through the source `_test.py$` alternative.
    let tests = Traceback::new(vec![frame("/anywhere/thing_test.py", "t", 1)]);
    assert_eq!(user_frames(Some(&traceback_handle(tests))).len(), 1);
}
