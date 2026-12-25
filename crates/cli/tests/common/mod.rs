use std::{
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

pub fn run(root: &Path, args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_rr"))
        .current_dir(root)
        .env_remove("RR_TRACE")
        .env_remove("RR_THEME")
        .env_remove("COLORTERM")
        .env("RAYON_NUM_THREADS", "2")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}
