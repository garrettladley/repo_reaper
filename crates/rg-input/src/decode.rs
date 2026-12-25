//! Decode batches of complete events, keeping their source order across workers.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    io::{BufRead, Read},
};

use anyhow::{Context, Result, bail};
use base64::{Engine, engine::general_purpose::STANDARD};
use rayon::prelude::*;
use repo_reaper_one_indexed::OneIndexed;
use serde::Deserialize;

use super::{Pending, merge};

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Begin,
    Match,
    Context,
    End,
    Summary,
}

// Borrow paths without escapes directly from the current JSON record.
#[derive(Deserialize)]
struct Value<'a>(#[serde(borrow)] Cow<'a, str>);

#[derive(Deserialize)]
struct Field<'a> {
    #[serde(borrow)]
    text: Option<Value<'a>>,
    #[serde(borrow)]
    bytes: Option<Value<'a>>,
}

impl<'a> Field<'a> {
    fn unicode(self) -> Result<Cow<'a, str>> {
        match (self.text, self.bytes) {
            (Some(Value(text)), None) => Ok(text),
            (None, Some(Value(data))) => Ok(Cow::Owned(String::from_utf8(
                STANDARD.decode(data.as_bytes())?,
            )?)),
            _ => bail!("expected exactly one text or bytes field"),
        }
    }
}

#[derive(Deserialize)]
struct Data<'a> {
    #[serde(borrow)]
    path: Option<Field<'a>>,
    #[serde(borrow)]
    lines: Option<Field<'a>>,
    line_number: Option<OneIndexed>,
    absolute_offset: Option<usize>,
}

#[derive(Deserialize)]
struct Event<'a> {
    #[serde(rename = "type")]
    kind: Kind,
    #[serde(borrow)]
    data: Data<'a>,
}

#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "rr.rg.decode", skip_all)
)]
pub(super) fn decode(input: &mut impl BufRead) -> Result<(usize, BTreeMap<String, Pending>)> {
    const GROUP: usize = 64 << 10;
    const BUDGET: usize = 1 << 20;
    let mut pending = BTreeMap::new();
    let mut number = 0;
    let mut buffer = Vec::new();
    let mut groups = Vec::new();
    loop {
        buffer.clear();
        groups.clear();
        while buffer.len() < BUDGET {
            let start = buffer.len();
            let read = input.by_ref().take(GROUP as u64).read_to_end(&mut buffer)?;
            if read == 0 {
                break;
            }
            if buffer.last() != Some(&b'\n') {
                input.read_until(b'\n', &mut buffer)?;
            }
            groups.push((number, start..buffer.len()));
            number = event_count_after(number, &buffer[start..])?;
            if read < GROUP {
                break;
            }
        }
        let chunks = match groups.as_slice() {
            [] => break,
            [(base, _)] => vec![decode_chunk(std::str::from_utf8(&buffer)?, *base)],
            _ => groups
                .par_iter()
                .map(|(base, range)| {
                    let input = std::str::from_utf8(&buffer[range.clone()])?;
                    decode_chunk(input, *base)
                })
                .collect::<Vec<_>>(),
        };
        for chunk in chunks {
            if pending.is_empty() {
                pending = chunk?;
            } else {
                for (name, rows) in chunk? {
                    merge(&mut pending, name, rows);
                }
            }
        }
    }
    Ok((number, pending))
}

fn event_count_after(base: usize, chunk: &[u8]) -> Result<usize> {
    let records = memchr::memchr_iter(b'\n', chunk).count()
        + usize::from(!chunk.is_empty() && !chunk.ends_with(b"\n"));
    base.checked_add(records).context("too many ripgrep events")
}

fn decode_chunk(input: &str, base: usize) -> Result<BTreeMap<String, Pending>> {
    let mut pending = BTreeMap::new();
    let mut active: Option<(String, Pending)> = None;
    for (i, record) in input.split_terminator('\n').enumerate() {
        let Event { kind, data } = serde_json::from_str(record).with_context(|| {
            let number = OneIndexed::from_zero_indexed(base + i);
            format!("invalid ripgrep JSON at event {number}")
        })?;
        let matched = match kind {
            Kind::Begin | Kind::End | Kind::Summary => continue,
            Kind::Match => true,
            Kind::Context => false,
        };
        let raw = data.path.context("missing ripgrep path")?.unicode()?;
        if active.as_ref().is_none_or(|(seen, _)| seen != raw.as_ref()) {
            if let Some((name, rows)) = active.take() {
                pending.insert(name, rows);
            }
            active = Some(
                pending
                    .remove_entry(raw.as_ref())
                    .unwrap_or_else(|| (raw.into_owned(), Pending::default())),
            );
        }
        active.as_mut().expect("active input").1.push(
            data.line_number.context("missing ripgrep line_number")?,
            data.absolute_offset,
            &data.lines.context("missing ripgrep lines")?.unicode()?,
            matched,
        )?;
    }
    if let Some((name, rows)) = active {
        pending.insert(name, rows);
    }
    Ok(pending)
}

#[test]
fn event_numbers_include_an_unterminated_record_without_wrapping() {
    let base = usize::MAX - 2;
    assert_eq!(event_count_after(base, b"a\nb\n").unwrap(), usize::MAX);
    assert_eq!(event_count_after(base, b"a\nb").unwrap(), usize::MAX);
    assert!(event_count_after(base, b"a\nb\nc").is_err());
}

#[test]
fn borrow_plain_json_strings_and_unescape_when_needed() {
    let path: Field<'_> = serde_json::from_str(r#"{"text":"src/café.rs"}"#).unwrap();
    assert!(matches!(
        path.unicode().unwrap(),
        Cow::Borrowed("src/café.rs")
    ));
    let line: Field<'_> = serde_json::from_str(r#"{"text":"x\n"}"#).unwrap();
    assert!(matches!(line.unicode().unwrap(), Cow::Owned(line) if line == "x\n"));
}
