//! The `rr` binary, which searches a directory by query or regular expression.
//!
//! See [`repo_reaper_cli`] for usage and tested examples.

fn main() -> std::process::ExitCode {
    repo_reaper_cli::main()
}
