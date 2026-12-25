//! Fixed-string search suggestions derived solely from a request.

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
};

use repo_reaper_tokenizer::{Config, lexemes};

#[derive(Default)]
struct Mentions {
    first: usize,
    count: u8,
    quoted: bool,
    call: bool,
}

/// Returns up to `limit` words from `issue` worth searching for as fixed strings, best first.
///
/// Prefer the issue title and code-like names over long pasted logs. Return
/// literal strings for separate fixed searches, never a command line.
///
/// The title is the first line with text. Code-like names have an underscore or
/// camel case, stand in backticks, or precede `(`. Title words rank first, then
/// code-like names. Remaining ties go to repeated, then longer, then earlier words.
///
/// Results are distinct ignoring case. They keep their spelling, except that a
/// plain capitalized title word is lowercased. Stop words are skipped unless
/// they look like code or are all uppercase. Short words, numbers and long
/// hexadecimal IDs are skipped too.
///
/// ```
/// use repo_reaper_query::suggest_literals;
/// # use rust_stemmers::{Algorithm, Stemmer};
/// # use repo_reaper_tokenizer::Config;
/// # let config = Config {
/// #     n_grams: 1,
/// #     stemmer: Stemmer::create(Algorithm::English),
/// #     stop_words: ["the".to_owned()].into(),
/// # };
/// let issue = "# Parsing the `readPacket` header_field\nnoisyException noisyException L214";
/// assert_eq!(suggest_literals(issue, &config, 3), ["readPacket", "header_field", "parsing"]);
/// ```
#[cfg_attr(feature = "tracing", tracing::instrument(name = "rr.query.suggest", skip_all, fields(bytes = issue.len(), limit)))]
pub fn suggest_literals(issue: &str, config: &Config, limit: usize) -> Vec<String> {
    let Some(title) = issue
        .lines()
        .find(|line| !line.trim_matches([' ', '#', '\t']).is_empty())
    else {
        return vec![];
    };
    let start = title.as_ptr().addr() - issue.as_ptr().addr();
    let mut names = HashMap::<&str, Mentions>::new();
    for word in lexemes(issue)
        .flat_map(|s| s.split('-'))
        .filter(|word| plausible(word))
    {
        let at = word.as_ptr().addr() - issue.as_ptr().addr();
        let before = issue.as_bytes()[..at].last();
        let after = issue.as_bytes().get(at + word.len());
        let entry = names.entry(word).or_insert_with(|| Mentions {
            first: at,
            ..Default::default()
        });
        entry.count = entry.count.saturating_add(1).min(4);
        entry.quoted |= before == Some(&b'`') && after == Some(&b'`');
        entry.call |= after == Some(&b'(');
    }

    let mut candidates = Vec::with_capacity(names.len());
    for (word, entry) in names {
        let in_title = (start..start + title.len()).contains(&entry.first);
        let shape = word.contains('_')
            || word
                .as_bytes()
                .windows(2)
                .any(|pair| pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase());
        let code = shape || entry.quoted || entry.call;
        let lower = word.to_lowercase();
        if !code && config.stop_words.contains(&lower) && word.chars().any(char::is_lowercase) {
            continue;
        }
        let title_case =
            word.starts_with(char::is_uppercase) && !word.chars().skip(1).any(char::is_uppercase);
        let key = (
            in_title,
            code,
            entry.quoted,
            shape,
            entry.count,
            word.chars().count().min(32),
            Reverse(entry.first),
        );
        candidates.push((key, word, lower, in_title && !code && title_case));
    }
    candidates.sort_unstable_by_key(|c| Reverse(c.0));
    let mut seen = HashSet::new();
    candidates
        .iter()
        .filter(|(_, _, lower, _)| seen.insert(lower.as_str()))
        .map(|(_, word, lower, fold)| {
            if *fold && lower.chars().count() <= 64 {
                lower.clone()
            } else {
                (*word).to_owned()
            }
        })
        .take(limit)
        .collect()
}

fn plausible(word: &str) -> bool {
    // Avoid object IDs and references such as L227 in copied links.
    let length = word.chars().count();
    let minimum = if word.is_ascii() { 3 } else { 2 };
    (minimum..=64).contains(&length)
        && (word.starts_with(char::is_alphabetic) || word.starts_with('_'))
        && word.chars().any(char::is_alphabetic)
        && !(length >= 10 && word.bytes().all(|b| b.is_ascii_hexdigit()))
        && !word.chars().skip(1).all(|c| c.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use rust_stemmers::{Algorithm, Stemmer};

    use super::*;

    fn probes(issue: &str, limit: usize) -> Vec<String> {
        let config = Config {
            n_grams: 1,
            stemmer: Stemmer::create(Algorithm::English),
            stop_words: HashSet::from([String::from("the")]),
        };
        suggest_literals(issue, &config, limit)
    }

    #[test]
    fn title_and_inline_symbols_win_over_log_noise() {
        assert_eq!(
            probes(
                "\n# Parsing the `readPacket` header_field\n\
            noisyException noisyException fda99188583092c9 L214",
                3
            ),
            ["readPacket", "header_field", "parsing"]
        );
        assert_eq!(probes("missing `the`\nheader_field", 1), ["the"]);
        assert_eq!(probes("a 8 L384 9929324 _ ___", 3), Vec::<String>::new());
    }

    #[test]
    fn equal_weights_keep_first_mention_and_unicode_spelling() {
        assert_eq!(
            probes("baaa aaaa aaaa Baaa γδ λμ", 5),
            ["aaaa", "baaa", "γδ", "λμ"]
        );
        let long = format!("İ{}", "x".repeat(63));
        assert_eq!(probes(&long, 1), [long]);
    }

    quickcheck::quickcheck! {
        fn suggestions_are_distinct_bounded_and_grounded(issue: String, limit: u8) -> bool {
            let limit = usize::from(limit);
            let selected = probes(&issue, limit);
            let words: HashSet<_> = lexemes(&issue).flat_map(|w| w.split('-')).map(str::to_lowercase).collect();
            let chosen: HashSet<_> = selected.iter().map(|s| s.to_lowercase()).collect();
            selected.len() <= limit && selected.len() == chosen.len()
                && selected.iter().all(|s| (2..=64).contains(&s.chars().count()))
                && chosen.is_subset(&words)
                && selected == probes(&issue, usize::MAX).into_iter().take(limit).collect::<Vec<_>>()
        }
    }
}
