//! Exercise byte offsets, CRLF and Unicode at production-sized read boundaries.
use std::{fs, path::Path};

use hegel::{Hegel, Settings, TestCase, generators as gs};
use repo_reaper_rg_input::{Scope, read};
use serde_json::json;

#[test]
fn connected_ranges_survive_chunking_and_row_order() {
    let mut settings = Settings::new()
        .database(Some(
            concat!(env!("CARGO_TARGET_TMPDIR"), "/hegel").to_owned(),
        ))
        .database_key("range-replay");
    if std::env::var_os("HEGEL_TEST_CASES").is_none() {
        settings = settings.test_cases(256);
    }
    let tmp = tempfile::tempdir().unwrap();
    let scope = Scope::new(tmp.path()).unwrap();
    let path = tmp.path().join("file.txt");
    Hegel::new(move |tc: TestCase| {
        let gap = tc.draw(gs::integers::<usize>().max_value(12));
        let flags = tc.draw(gs::integers::<u8>());
        let pad = "x".repeat(65536 - gap);
        let head = format!("{pad}🦀\r\n");
        let body = if flags & 1 == 0 { "音\n" } else { "β\r\n" };
        let tail = "final";
        fs::write(&path, format!("{head}{body}{tail}")).unwrap();

        let event = |first: usize, offset: usize, value: &str, bit: u8| {
            let mut data =
                json!({"path":{"text":path}, "line_number":first, "lines":{"text":value}});
            if flags & bit != 0 {
                data["absolute_offset"] = json!(offset);
            }
            let kind = if first == 2 { "match" } else { "context" };
            format!("{}\n", json!({"type":kind,"data":data}))
        };
        let mut events = vec![
            event(1, 0, &head, 2),
            event(2, head.len(), body, 4),
            event(3, head.len() + body.len(), tail, 8),
        ];
        if flags & 16 != 0 {
            events.push(event(2, head.len(), &format!("{body}{tail}"), 32));
        }
        if flags & 64 != 0 {
            events.reverse();
        }
        if flags & 128 != 0 {
            events.rotate_left(1);
        }
        let input = events.concat();
        let groups = read(input.as_bytes(), &scope).unwrap();
        let blocks = &groups[Path::new("file.txt")];
        assert_eq!(blocks.len(), 1);
        assert_eq!((blocks[0].start_byte, blocks[0].first_line.get()), (0, 1));
        assert_eq!(blocks[0].content, format!("{head}{body}{tail}"));
    })
    .settings(settings)
    .run();
}
