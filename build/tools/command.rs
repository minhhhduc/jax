//! Rust contract helpers for `jax/build/tools/command.py`.

use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommandBuilder {
    command: Vec<String>,
}

impl CommandBuilder {
    pub fn new(base_command: impl Into<String>) -> Self {
        Self {
            command: vec![base_command.into()],
        }
    }

    pub fn append(&mut self, parameter: impl Into<String>) -> &mut Self {
        self.command.push(parameter.into());
        self
    }

    pub fn get_command_as_string(&self) -> String {
        self.command.join(" ")
    }

    pub fn get_command_as_list(&self) -> Vec<String> {
        self.command.clone()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommandResult {
    pub command: String,
    pub return_code: i32,
    pub logs: String,
    pub start_time: SystemTime,
    pub end_time: Option<SystemTime>,
}

impl CommandResult {
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            return_code: 2,
            logs: String::new(),
            start_time: SystemTime::now(),
            end_time: None,
        }
    }

    pub fn start_seconds(&self) -> Option<u64> {
        self.start_time.duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs())
    }
}

#[derive(Debug)]
pub enum CommandError {
    Io(io::Error),
    OutputNotUtf8(std::string::FromUtf8Error),
}

impl fmt::Display for CommandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(formatter),
            Self::OutputNotUtf8(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for CommandError {}

#[derive(Clone, Debug)]
pub struct SubprocessExecutor {
    pub environment: BTreeMap<String, String>,
}

impl Default for SubprocessExecutor {
    fn default() -> Self {
        Self {
            environment: std::env::vars().collect(),
        }
    }
}

impl SubprocessExecutor {
    pub fn new(environment: Option<BTreeMap<String, String>>) -> Self {
        Self {
            environment: environment.unwrap_or_else(|| std::env::vars().collect()),
        }
    }

    /// Execute through the platform shell; `dry_run` preserves the source's
    /// no-side-effect success path.
    pub fn run(
        &self,
        command: &str,
        dry_run: bool,
        detailed_timestamped_log: bool,
    ) -> Result<CommandResult, CommandError> {
        let mut result = CommandResult::new(command);
        if dry_run {
            result.return_code = 0;
            return Ok(result);
        }

        let mut process = if cfg!(windows) {
            let mut process = Command::new("cmd");
            process.args(["/C", command]);
            process
        } else {
            let mut process = Command::new("sh");
            process.args(["-c", command]);
            process
        };
        process.env_clear().envs(&self.environment);
        if detailed_timestamped_log {
            let output = process
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
                .map_err(CommandError::Io)?;
            result.logs = format!(
                "{}{}",
                String::from_utf8(output.stdout).map_err(CommandError::OutputNotUtf8)?,
                String::from_utf8(output.stderr).map_err(CommandError::OutputNotUtf8)?
            );
            result.return_code = output.status.code().unwrap_or(-1);
        } else {
            result.return_code = process.status().map_err(CommandError::Io)?.code().unwrap_or(-1);
        }
        result.end_time = Some(SystemTime::now());
        Ok(result)
    }
}
