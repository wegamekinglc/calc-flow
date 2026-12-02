use std::{
    ffi::{OsStr, OsString},
    io::{self, Write},
    path::Path,
    process::ExitCode,
};

use calc_flow::{CalcFlowError, Result, inspect_checkpoint, verify_checkpoint};
use serde_json::{Value, json};

const USAGE: &str =
    "Usage: calc-flow-checkpoint inspect <ROOT>\n       calc-flow-checkpoint verify <ROOT>";

enum Command<'a> {
    Help,
    Inspect(&'a Path),
    Verify(&'a Path),
}

fn main() -> ExitCode {
    // The argument is a local filesystem path. Preserve non-UTF-8 names
    // without panicking or printing the path.
    let args = std::env::args_os() // nosemgrep: args-os
        .skip(1)
        .collect::<Vec<_>>();
    match parse_command(&args) {
        Some(Command::Help) => print_line(USAGE),
        Some(Command::Inspect(root)) => print_result(inspect_checkpoint(root)),
        Some(Command::Verify(root)) => print_result(verify_checkpoint(root)),
        _ => {
            eprintln!("{}", json!({"error": "usage", "message": USAGE}));
            ExitCode::from(2)
        }
    }
}

fn parse_command(args: &[OsString]) -> Option<Command<'_>> {
    match args {
        [flag] if is_help(flag) => Some(Command::Help),
        [command, root] => parse_action(command, root),
        _ => None,
    }
}

fn parse_action<'a>(command: &OsStr, root: &'a OsStr) -> Option<Command<'a>> {
    match (command.to_str()?, is_help(root)) {
        ("inspect" | "verify", true) => Some(Command::Help),
        ("inspect", false) => Some(Command::Inspect(Path::new(root))),
        ("verify", false) => Some(Command::Verify(Path::new(root))),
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

fn print_result(result: Result<Value>) -> ExitCode {
    match result {
        Ok(report) => print_line(report),
        Err(error) => report_error(&error),
    }
}

fn report_error(error: &CalcFlowError) -> ExitCode {
    let (category, message) = match error {
        CalcFlowError::NotFound { resource, .. } if resource == "checkpoint object" => (
            "missing_checkpoint_object",
            "A referenced checkpoint object was not found.".into(),
        ),
        CalcFlowError::CheckpointMismatch { message } => {
            ("corrupt_checkpoint_object", message.clone())
        }
        _ => manifest_error(error),
    };
    eprintln!("{}", json!({"error": category, "message": message}));
    ExitCode::FAILURE
}

fn manifest_error(error: &CalcFlowError) -> (&'static str, String) {
    match error {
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
            "Could not read a checkpoint directory, manifest, or object.".into(),
        ),
        _ => (
            "checkpoint_inspect_failed",
            "Checkpoint inspection failed.".into(),
        ),
    }
}
