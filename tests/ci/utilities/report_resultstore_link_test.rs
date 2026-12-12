#[path = "../../../ci/utilities/report_resultstore_link.rs"]
mod utility;
pub use utility::report_resultstore_link;

use num_bigint::BigInt;
use std::path::Path;
use std::process::{Command, Output};
use utility::{Arguments, ParseResult, parse_args, parse_python_int, run_with};

fn cli(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_report_resultstore_link"))
        .args(arguments)
        .output()
        .expect("report_resultstore_link executable")
}

fn executable_name() -> String {
    Path::new(env!("CARGO_BIN_EXE_report_resultstore_link"))
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

#[test]
fn zero_exit_emits_exact_notice_on_stderr_only() {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = run_with(
        ["CPU tests", "abc/123", "0"],
        "report_resultstore_link.py",
        &mut stdout,
        &mut stderr,
    )
    .unwrap();
    assert_eq!(code, 0);
    assert!(stdout.is_empty());
    assert_eq!(
        String::from_utf8(stderr).unwrap(),
        "::notice title=ResultStore Link: CPU tests::CPU tests passed (ResultStore: https://source.cloud.google.com/results/invocations/abc/123 visible to Googlers only)\n"
    );
}

#[test]
fn every_nonzero_exit_emits_exact_error_without_narrowing() {
    let huge = "-999999999999999999999999999999999999999999999999999999999";
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    assert_eq!(
        run_with(
            ["TPU tests", "id%2Fraw", huge],
            "tool",
            &mut stdout,
            &mut stderr,
        )
        .unwrap(),
        0
    );
    assert!(stdout.is_empty());
    assert_eq!(
        String::from_utf8(stderr).unwrap(),
        "::error title=ResultStore Link: TPU tests::TPU tests failed (ResultStore: https://source.cloud.google.com/results/invocations/id%2Fraw visible to Googlers only)%0A%0ATo view the Bazel output, expand the 'Bazel TPU tests' log group.\n"
    );
}

#[test]
fn source_strings_are_not_sanitized() {
    let code = BigInt::from(1_u8);
    assert_eq!(
        utility::report_resultstore_link("a%b\n", "id?x=1", &code),
        "::error title=ResultStore Link: a%b\n::a%b\n failed (ResultStore: https://source.cloud.google.com/results/invocations/id?x=1 visible to Googlers only)%0A%0ATo view the Bazel output, expand the 'Bazel a%b\n' log group.\n"
    );
}

#[test]
fn macro_forwards_to_the_same_core() {
    let code = BigInt::from(0_u8);
    fn report_resultstore_link(_: &str, _: &str, _: &BigInt) -> String {
        "shadowed".to_owned()
    }
    assert_eq!(report_resultstore_link("CPU", "id", &code), "shadowed");
    assert_eq!(
        report_resultstore_link!("CPU", "id", &code),
        utility::report_resultstore_link("CPU", "id", &code)
    );
    let mut evaluations = 0;
    let _ = report_resultstore_link!(
        {
            evaluations += 1;
            "CPU"
        },
        {
            evaluations += 1;
            "id"
        },
        &code
    );
    assert_eq!(evaluations, 2);
}

#[test]
fn argparse_help_and_errors_match_source_contract() {
    let mut help = Vec::new();
    let mut errors = Vec::new();
    assert_eq!(
        run_with(["--help"], "tool", &mut help, &mut errors,).unwrap(),
        0
    );
    assert!(
        String::from_utf8(help)
            .unwrap()
            .starts_with("usage: tool [-h]")
    );
    assert!(errors.is_empty());

    let mut output = Vec::new();
    let mut error = Vec::new();
    assert_eq!(
        run_with(["description"], "tool", &mut output, &mut error).unwrap(),
        2
    );
    assert!(output.is_empty());
    assert_eq!(
        String::from_utf8(error).unwrap(),
        "usage: tool [-h] description invocation_id bazel_exit_code\ntool: error: the following arguments are required: invocation_id, bazel_exit_code\n"
    );
}

#[test]
fn argparse_rejects_invalid_integer_and_extra_arguments() {
    let invalid = parse_args(["d", "i", "nope"], "tool").unwrap_err();
    assert_eq!(
        invalid,
        "tool: error: argument bazel_exit_code: invalid int value: 'nope'\n"
    );
    let extra = parse_args(["d", "i", "0", "extra"], "tool").unwrap_err();
    assert_eq!(extra, "tool: error: unrecognized arguments: extra\n");
    assert_eq!(
        parse_args(["-hfoo"], "tool").unwrap_err(),
        "tool: error: argument -h/--help: ignored explicit argument 'foo'\n"
    );
}

#[test]
fn real_cli_help_is_exact_and_uses_basename() {
    let output = cli(&["--hel"]);
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let expected = format!(
        "usage: {} [-h] description invocation_id bazel_exit_code\n\nReports a ResultStore link to GitHub Actions.\n\npositional arguments:\n  description       Description of the Bazel invocation (e.g. 'CPU tests').\n  invocation_id    The Bazel invocation ID.\n  bazel_exit_code  The exit code of the Bazel command.\n\noptions:\n  -h, --help       show this help message and exit\n",
        executable_name()
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn real_cli_preserves_argument_processing_order_and_terminator() {
    let invalid_before_help = cli(&["d", "i", "not-an-int", "--help"]);
    assert_eq!(invalid_before_help.status.code(), Some(2));
    let invalid_text = String::from_utf8(invalid_before_help.stderr).unwrap();
    assert!(invalid_text.contains("invalid int value: 'not-an-int'"));

    let help = cli(&["d", "i", "--h"]);
    assert!(help.status.success());

    let literal_help = cli(&["d", "i", "--", "-h"]);
    assert_eq!(literal_help.status.code(), Some(2));
    assert!(
        String::from_utf8(literal_help.stderr)
            .unwrap()
            .contains("invalid int value: '-h'")
    );
}

#[test]
fn real_cli_accepts_bare_dash_positionals_and_reports_help_values_canonically() {
    let description_dash = cli(&["-", "id", "0"]);
    assert!(description_dash.status.success());
    assert_eq!(String::from_utf8(description_dash.stdout).unwrap(), "");
    assert_eq!(
        String::from_utf8(description_dash.stderr).unwrap(),
        "::notice title=ResultStore Link: -::- passed (ResultStore: https://source.cloud.google.com/results/invocations/id visible to Googlers only)\n"
    );

    let id_dash = cli(&["d", "-", "0"]);
    assert!(id_dash.status.success());
    assert!(
        String::from_utf8(id_dash.stderr)
            .unwrap()
            .contains("invocations/- visible")
    );

    let exit_dash = cli(&["d", "i", "-"]);
    assert_eq!(exit_dash.status.code(), Some(2));
    assert!(
        String::from_utf8(exit_dash.stderr)
            .unwrap()
            .contains("invalid int value: '-'")
    );

    for argument in ["-hfoo", "--h=foo"] {
        let output = cli(&["d", "i", argument]);
        assert_eq!(output.status.code(), Some(2));
        assert_eq!(
            String::from_utf8(output.stderr).unwrap(),
            format!(
                "usage: {} [-h] description invocation_id bazel_exit_code\n{}: error: argument -h/--help: ignored explicit argument 'foo'\n",
                executable_name(),
                executable_name()
            )
        );
    }

    for (argument, repr) in [
        ("--h=", "''"),
        ("--h=a\nb", "'a\\nb'"),
        ("--h=a'b\\c", "\"a'b\\\\c\""),
        ("--h=a\u{2028}b", "'a\\u2028b'"),
    ] {
        let output = cli(&["d", "i", argument]);
        assert_eq!(output.status.code(), Some(2));
        assert_eq!(
            String::from_utf8(output.stderr).unwrap(),
            format!(
                "usage: {} [-h] description invocation_id bazel_exit_code\n{}: error: argument -h/--help: ignored explicit argument {repr}\n",
                executable_name(),
                executable_name()
            )
        );
    }

    let missing = cli(&["d", "i", "--unknown"]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(
        String::from_utf8(missing.stderr)
            .unwrap()
            .contains("the following arguments are required: bazel_exit_code")
    );
}

#[test]
fn real_cli_emits_exact_workflow_bytes_for_both_exit_branches() {
    let notice = cli(&["CPU tests", "abc/123", "0"]);
    assert!(notice.status.success());
    assert!(notice.stdout.is_empty());
    assert_eq!(
        String::from_utf8(notice.stderr).unwrap(),
        "::notice title=ResultStore Link: CPU tests::CPU tests passed (ResultStore: https://source.cloud.google.com/results/invocations/abc/123 visible to Googlers only)\n"
    );

    let error = cli(&["CPU tests", "abc/123", "7"]);
    assert!(error.status.success());
    assert!(error.stdout.is_empty());
    assert_eq!(
        String::from_utf8(error.stderr).unwrap(),
        "::error title=ResultStore Link: CPU tests::CPU tests failed (ResultStore: https://source.cloud.google.com/results/invocations/abc/123 visible to Googlers only)%0A%0ATo view the Bazel output, expand the 'Bazel CPU tests' log group.\n"
    );
}

#[test]
fn real_cli_matches_negative_option_and_python_integer_spelling() {
    let option = cli(&["d", "i", "-1_000"]);
    assert_eq!(option.status.code(), Some(2));
    assert!(
        String::from_utf8(option.stderr)
            .unwrap()
            .contains("the following arguments are required: bazel_exit_code")
    );

    let after_terminator = cli(&["d", "i", "--", "-1_000"]);
    assert!(after_terminator.status.success());
    assert!(
        String::from_utf8(after_terminator.stderr)
            .unwrap()
            .contains("failed (ResultStore:")
    );

    let c0 = cli(&["d", "i", "\u{1c}1\u{1f}"]);
    assert_eq!(c0.status.code(), Some(2));
    assert!(
        String::from_utf8(c0.stderr)
            .unwrap()
            .contains("invalid int value: '\\x1c1\\x1f'")
    );
}

#[test]
fn real_cli_uses_python_repr_for_invalid_values() {
    let output = cli(&["d", "i", "a\nb\\c'"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("invalid int value: \"a\\nb\\\\c'\""));
}

#[test]
fn integer_parser_preserves_python_unicode_and_arbitrary_precision_forms() {
    assert_eq!(parse_python_int("  +1_234  "), Some(BigInt::from(1234_u16)));
    assert_eq!(
        parse_python_int("\u{2003}123\u{202f}"),
        Some(BigInt::from(123_u16))
    );
    assert_eq!(parse_python_int("١٢٣"), Some(BigInt::from(123_u16)));
    assert_eq!(parse_python_int("१२३"), Some(BigInt::from(123_u16)));
    assert_eq!(
        parse_python_int("\u{1e951}\u{1e952}\u{1e953}"),
        Some(BigInt::from(123_u16))
    );
    assert_eq!(parse_python_int("1__0"), None);
    assert_eq!(parse_python_int("_10"), None);
    assert_eq!(parse_python_int("10_"), None);
    assert_eq!(parse_python_int("+_10"), None);
    let huge = "9".repeat(200);
    assert_eq!(parse_python_int(&huge).unwrap().to_string(), huge);
}

#[test]
fn parsed_arguments_keep_bigint_exit_code() {
    let parsed = parse_args(["desc", "id", "999999999999999999999"], "tool").unwrap();
    assert_eq!(
        parsed,
        ParseResult::Arguments(Arguments {
            description: "desc".into(),
            invocation_id: "id".into(),
            bazel_exit_code: BigInt::parse_bytes(b"999999999999999999999", 10).unwrap(),
        })
    );
}
