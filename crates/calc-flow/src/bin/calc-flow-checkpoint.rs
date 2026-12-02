use std::{
    ffi::{OsStr, OsString},
    io::{self, Write},
    path::Path,
    process::ExitCode,
};

use calc_flow::{CalcFlowError, inspect_checkpoint};
use serde_json::json;

const USAGE: &str = "Usage: calc-flow-checkpoint inspect <ROOT>";

enum Command<'a> {
    Help,
    Inspect(&'a Path),
}

fn main() -> ExitCode {
    // The argument is a local filesystem path. Preserve non-UTF-8 names
    // without panicking or printing the path.
    let args = std::env::args_os() // nosemgrep: args-os
        .skip(1)
        .collect::<Vec<_>>();
    match parse_command(&args) {
        Some(Command::Help) => print_line(USAGE),
        Some(Command::Inspect(root)) => match inspect_checkpoint(root) {
            Ok(report) => print_line(report),
            Err(error) => report_error(&error),
        },
        _ => {
            eprintln!("{}", json!({"error": "usage", "message": USAGE}));
            ExitCode::from(2)
        }
    }
}

fn parse_command(args: &[OsString]) -> Option<Command<'_>> {
    match args {
        [flag] if is_help(flag) => Some(Command::Help),
        [command, root] if command == "inspect" => Some(if is_help(root) {
            Command::Help
        } else {
            Command::Inspect(Path::new(root))
        }),
        _ => None,
    }
}

fn is_help(flag: &OsStr) -> bool {
    flag == "--help" || flag == "-h"
}

fn print_line(value: impl std::fmt::Display) -> ExitCode {
    match writeln!(io::stdout().lock(), "{value}") {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    }
}

fn report_error(error: &CalcFlowError) -> ExitCode {
    let (category, message) = match error {
        CalcFlowError::NotFound { .. } => (
            "missing_checkpoint",
            "No complete v4 checkpoint manifest was found.".into(),
        ),
        CalcFlowError::UnsupportedVersion { found: 3, .. } => (
            "legacy_checkpoint",
            "Checkpoint manifest v3 requires a new lineage.".into(),
        ),
        CalcFlowError::UnsupportedVersion { expected, found } => (
            "unsupported_checkpoint_version",
            format!("Checkpoint manifest version {found} is unsupported. Expected {expected}."),
        ),
        CalcFlowError::Format { message } => ("corrupt_checkpoint", message.clone()),
        CalcFlowError::InvalidArgument { message, .. } => ("unsafe_artifact", message.clone()),
        CalcFlowError::Io { .. } => (
            "checkpoint_io",
            "Could not read a checkpoint directory or manifest.".into(),
        ),
        _ => (
            "checkpoint_inspect_failed",
            "Checkpoint inspection failed.".into(),
        ),
    };
    eprintln!("{}", json!({"error": category, "message": message}));
    ExitCode::FAILURE
}
