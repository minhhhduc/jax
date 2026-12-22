//! Python-free command contract for generated MLIR stubs.

use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StubgenOptions {
    pub module: String,
    pub output: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StubgenError {
    MissingOption(&'static str),
    UnexpectedArgument(String),
    NativeToolUnavailable,
}

pub fn parse_args<I>(args: I) -> Result<StubgenOptions, StubgenError>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut module = None;
    let mut output = None;
    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "-m" | "--module" => &mut module,
            "-O" | "--output" => &mut output,
            _ => return Err(StubgenError::UnexpectedArgument(arg)),
        };
        *slot = Some(args.next().ok_or(StubgenError::MissingOption("value"))?);
    }
    Ok(StubgenOptions {
        module: module.ok_or(StubgenError::MissingOption("module"))?,
        output: output
            .map(PathBuf::from)
            .ok_or(StubgenError::MissingOption("output"))?,
    })
}

pub fn run(_options: &StubgenOptions) -> Result<(), StubgenError> {
    Err(StubgenError::NativeToolUnavailable)
}

pub fn main() -> Result<(), StubgenError> {
    let options = parse_args(std::env::args().skip(1))?;
    run(&options)
}
