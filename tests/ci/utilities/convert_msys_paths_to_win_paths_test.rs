#[path = "../../../ci/utilities/convert_msys_paths_to_win_paths.rs"]
mod utility;

use std::cell::RefCell;

use utility::{
    CommandResult, CommandRunner, RunnerError, ShouldConvertError, convert_environment,
    msys_to_windows_path_with, parse_args, run_with, should_convert,
};

#[derive(Default)]
struct FakeRunner {
    paths: RefCell<Vec<String>>,
    result: RefCell<Option<Result<CommandResult, RunnerError>>>,
}

impl FakeRunner {
    fn returning(result: Result<CommandResult, RunnerError>) -> Self {
        Self {
            paths: RefCell::new(Vec::new()),
            result: RefCell::new(Some(result)),
        }
    }
}

impl CommandRunner for FakeRunner {
    fn run(&self, path: &str) -> Result<CommandResult, RunnerError> {
        self.paths.borrow_mut().push(path.to_owned());
        self.result
            .borrow_mut()
            .take()
            .unwrap_or(Err(RunnerError::NotFound))
    }
}

#[test]
fn successful_conversion_passes_path_and_python_strips_unicode_whitespace() {
    let runner =
        FakeRunner::returning(Ok(CommandResult::success("\u{2003}C:\\Users\\jax\u{1c}\n")));
    let mut diagnostics = Vec::new();
    let converted = msys_to_windows_path_with("/c/Users/jax", &runner, &mut diagnostics).unwrap();
    assert_eq!(converted.as_deref(), Some("C:\\Users\\jax"));
    assert!(diagnostics.is_empty());
    assert_eq!(runner.paths.borrow().as_slice(), &["/c/Users/jax"]);
}

#[test]
fn missing_cygpath_prints_source_message_and_keeps_none() {
    let runner = FakeRunner::returning(Err(RunnerError::NotFound));
    let mut output = Vec::new();
    assert_eq!(
        msys_to_windows_path_with("/missing", &runner, &mut output).unwrap(),
        None
    );
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "Error: cygpath not found. Make sure it's in your PATH.\n"
    );
}

#[test]
fn nonzero_conversion_matches_called_process_error_text() {
    let runner = FakeRunner::returning(Ok(CommandResult::failure(3)));
    let mut output = Vec::new();
    assert_eq!(
        msys_to_windows_path_with("/bad", &runner, &mut output).unwrap(),
        None
    );
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "Error converting path: Command ['cygpath', '-w', '/bad'] returned non-zero exit status 3.\n"
    );
}

#[test]
fn shared_python_repr_preserves_unicode_and_quote_diagnostics() {
    for (argument, expected) in [
        ("\u{00a0}", "'\\xa0'"),
        ("\u{200b}", "'\\u200b'"),
        ("\u{2028}", "'\\u2028'"),
        ("\u{0001}", "'\\x01'"),
        ("O'Reilly", "\"O'Reilly\""),
    ] {
        let error = parse_args([format!("--help={argument}")], "tool").unwrap_err();
        assert!(error.contains(&format!("ignored explicit argument {expected}")));
    }

    for path in ["\u{00a0}", "\u{200b}", "\u{2028}", "\u{0001}", "O'Reilly"] {
        let runner = FakeRunner::returning(Ok(CommandResult::failure(7)));
        let mut output = Vec::new();
        msys_to_windows_path_with(path, &runner, &mut output).unwrap();
        let expected = jax::_src::deprecations::python_repr(path);
        assert!(
            String::from_utf8(output)
                .unwrap()
                .contains(&format!("['cygpath', '-w', {expected}]"))
        );
    }
}

#[test]
fn signal_conversion_matches_python_signal_enum_repr() {
    let runner = FakeRunner::returning(Ok(CommandResult::signal("<Signals.SIGTERM: 15>")));
    let mut output = Vec::new();
    msys_to_windows_path_with("/term", &runner, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "Error converting path: Command ['cygpath', '-w', '/term'] died with <Signals.SIGTERM: 15>.\n"
    );

    let runner = FakeRunner::returning(Ok(CommandResult::signal("unknown signal 127")));
    let mut output = Vec::new();
    msys_to_windows_path_with("/unknown", &runner, &mut output).unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "Error converting path: Command ['cygpath', '-w', '/unknown'] died with unknown signal 127.\n"
    );
}

#[test]
fn environment_order_empty_values_and_failed_none_are_source_shaped() {
    let runner = FakeRunner::returning(Err(RunnerError::NotFound));
    let mut output = Vec::new();
    convert_environment(
        vec![
            ("SKIP_EMPTY".into(), String::new()),
            ("FIRST".into(), "/first".into()),
            ("UNSELECTED".into(), "/other".into()),
            ("SECOND".into(), "/second".into()),
        ],
        &["FIRST".into(), "SECOND".into()],
        &runner,
        &mut output,
    )
    .unwrap();
    assert_eq!(
        String::from_utf8(output).unwrap(),
        "Error: cygpath not found. Make sure it's in your PATH.\nError: cygpath not found. Make sure it's in your PATH.\nexport FIRST=\"None\"\nexport SECOND=\"None\"\n"
    );
    assert_eq!(runner.paths.borrow().as_slice(), &["/first", "/second"]);
}

#[test]
fn empty_environment_still_prints_a_newline() {
    let runner = FakeRunner::returning(Ok(CommandResult::success("ignored")));
    let mut output = Vec::new();
    convert_environment(Vec::<(String, String)>::new(), &[], &runner, &mut output).unwrap();
    assert_eq!(output, b"\n");
}

#[test]
fn should_convert_none_preserves_source_type_error() {
    assert_eq!(should_convert("X", None), Err(ShouldConvertError));
    assert_eq!(
        should_convert("X", None).unwrap_err().to_string(),
        "argument of type 'NoneType' is not iterable"
    );
    assert_eq!(should_convert("X", Some(&["X".to_owned()])), Ok(true));
    assert_eq!(should_convert("Y", Some(&["X".to_owned()])), Ok(false));
}

#[test]
fn cli_help_and_errors_have_source_exit_codes() {
    let runner = FakeRunner::returning(Ok(CommandResult::success("unused")));
    let mut help = Vec::new();
    let mut help_errors = Vec::new();
    assert_eq!(
        run_with(
            vec!["--help".into()],
            "convert_msys_paths_to_win_paths.py",
            Vec::<(String, String)>::new(),
            &runner,
            &mut help,
            &mut help_errors
        )
        .unwrap(),
        0
    );
    assert!(
        String::from_utf8(help)
            .unwrap()
            .contains("Convert MSYS paths")
    );
    assert!(help_errors.is_empty());
    let mut missing = Vec::new();
    let mut missing_errors = Vec::new();
    assert_eq!(
        run_with(
            Vec::<String>::new(),
            "convert_msys_paths_to_win_paths.py",
            Vec::<(String, String)>::new(),
            &runner,
            &mut missing,
            &mut missing_errors
        )
        .unwrap(),
        2
    );
    assert!(missing.is_empty());
    assert!(
        String::from_utf8(missing_errors)
            .unwrap()
            .contains("the following arguments are required: --convert")
    );
}

#[test]
fn parse_args_collects_one_or_more_values() {
    let parsed = parse_args(
        ["--convert".to_owned(), "A".to_owned(), "B".to_owned()],
        "tool",
    )
    .unwrap();
    match parsed {
        utility::ParseResult::Arguments(arguments) => assert_eq!(arguments.convert, ["A", "B"]),
        utility::ParseResult::Help => panic!("expected arguments"),
    }
}

#[test]
fn parse_args_preserves_unique_abbreviations_attached_empty_and_negative_values() {
    match parse_args(["--con", "A"], "tool").unwrap() {
        utility::ParseResult::Arguments(arguments) => assert_eq!(arguments.convert, ["A"]),
        utility::ParseResult::Help => panic!("expected arguments"),
    }
    assert!(matches!(
        parse_args(["--hel"], "tool").unwrap(),
        utility::ParseResult::Help
    ));
    match parse_args(["--convert=", "--convert", "-1", "-"], "tool").unwrap() {
        utility::ParseResult::Arguments(arguments) => {
            assert_eq!(arguments.convert, ["-1", "-"]);
        }
        utility::ParseResult::Help => panic!("expected arguments"),
    }
}

#[test]
fn parse_args_respects_terminator_help_position_and_explicit_help_errors() {
    match parse_args(["--convert", "A", "--", "--help"], "tool") {
        Err(error) => assert!(error.contains("unrecognized arguments: --help")),
        _ => panic!("expected terminator positional error"),
    }
    match parse_args(["--convert", "--help"], "tool") {
        Err(error) => assert!(error.contains("argument --convert: expected at least one argument")),
        _ => panic!("help must not globally override a missing convert value"),
    }
    assert!(matches!(
        parse_args(["--convert", "A", "--help"], "tool").unwrap(),
        utility::ParseResult::Help
    ));
    for arguments in [["--help=detail"], ["-hdetail"], ["--hel=detail"]] {
        let error = parse_args(arguments, "tool").unwrap_err();
        assert!(error.contains("argument -h/--help: ignored explicit argument 'detail'"));
    }
    let missing = parse_args(["--unknown"], "tool").unwrap_err();
    assert!(missing.contains("the following arguments are required: --convert"));
    let unknown = parse_args(["--unknown", "--convert", "A"], "tool").unwrap_err();
    assert!(unknown.contains("unrecognized arguments: --unknown"));
}

#[test]
fn real_cli_process_preserves_help_errors_and_basename() {
    let binary = env!("CARGO_BIN_EXE_convert_msys_paths_to_win_paths");
    let output = std::process::Command::new(binary)
        .arg("--hel")
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.starts_with("usage: convert_msys_paths_to_win_paths"));
    assert!(!stdout.contains("target\\debug\\"));

    let output = std::process::Command::new(binary)
        .args(["--help=detail"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8(output.stdout).unwrap().is_empty());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("ignored explicit argument 'detail'")
    );

    let output = std::process::Command::new(binary)
        .args(["--convert", "--help"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8(output.stdout).unwrap().is_empty());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("argument --convert: expected at least one argument")
    );

    let output = std::process::Command::new(binary)
        .arg("--convert=")
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(output.stdout, b"\n");
}

#[test]
fn production_adapter_and_error_boundary_are_part_of_the_tested_surface() {
    let _production_adapter = utility::CygpathCommand;
    let _convenience_api: fn(&str) -> Option<String> = utility::msys_to_windows_path;
    let _basename_api: fn(&str) -> String = utility::argv0_basename;
    let invalid_utf8 = String::from_utf8(vec![0xff]).unwrap_err();
    let _ = RunnerError::OutputNotUtf8(invalid_utf8);
}

#[cfg(unix)]
#[test]
fn unix_signal_mapper_uses_host_libc_and_unknown_fallback() {
    assert_eq!(
        utility::format_signal(libc::SIGXCPU),
        format!("<Signals.SIGXCPU: {}>", libc::SIGXCPU)
    );
    assert_eq!(
        utility::format_signal(i32::MAX),
        "unknown signal 2147483647"
    );
}

#[cfg(any(target_os = "aix", target_os = "solaris", target_os = "illumos"))]
#[test]
fn unix_signal_mapper_includes_platform_sigpwr() {
    assert_eq!(
        utility::format_signal(libc::SIGPWR),
        format!("<Signals.SIGPWR: {}>", libc::SIGPWR)
    );
}

#[cfg(windows)]
#[test]
fn windows_status_conversion_preserves_unsigned_dword_exit_codes() {
    use std::os::windows::process::ExitStatusExt;

    let normal =
        utility::command_result_from_status(std::process::ExitStatus::from_raw(0), String::new());
    assert_eq!(normal.return_code, Some(0));
    let status_three =
        utility::command_result_from_status(std::process::ExitStatus::from_raw(3), String::new());
    assert_eq!(status_three.return_code, Some(3));
    let high_bit = utility::command_result_from_status(
        std::process::ExitStatus::from_raw(0xC0000005),
        String::new(),
    );
    assert_eq!(high_bit.return_code, Some(3_221_225_477));
    let all_bits = utility::command_result_from_status(
        std::process::ExitStatus::from_raw(0xFFFF_FFFF),
        String::new(),
    );
    assert_eq!(all_bits.return_code, Some(4_294_967_295));

    let runner = FakeRunner::returning(Ok(high_bit));
    let mut output = Vec::new();
    msys_to_windows_path_with("C:\\bad", &runner, &mut output).unwrap();
    assert!(
        String::from_utf8(output)
            .unwrap()
            .contains("returned non-zero exit status 3221225477.")
    );
}

#[cfg(windows)]
#[test]
fn windows_path_basename_uses_native_path_semantics() {
    assert_eq!(
        utility::argv0_basename(r"C:\\tools\\convert.exe"),
        "convert.exe"
    );
}

#[cfg(unix)]
#[test]
fn unix_path_basename_keeps_backslash_as_filename_text() {
    assert_eq!(
        utility::argv0_basename(r"C:\\tools\\convert"),
        r"C:\\tools\\convert"
    );
}
