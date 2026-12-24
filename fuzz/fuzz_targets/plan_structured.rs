//! Input: a generated pattern and a text.
#![no_main]

use libfuzzer_sys::{arbitrary::Arbitrary, fuzz_target};
use repo_reaper_fuzz::{check, pattern::Node};

#[derive(Debug, Arbitrary)]
struct Input<'a> {
    choices: [u8; 12],
    text: &'a str,
    pattern: Node,
}

fuzz_target!(|input: Input| {
    check(&input.pattern.pattern(), input.text, &input.choices);
});
