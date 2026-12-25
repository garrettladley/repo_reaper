//! The `repo-reaper-cli` binary, the same program as `rr` under its package name.
//!
//! Plain `cargo run -p repo-reaper-cli` starts this one. See [`repo_reaper_cli`] for usage.

fn main() -> std::process::ExitCode {
    repo_reaper_cli::main()
}
