#![no_main]

use libfuzzer_sys::fuzz_target;
use repo_reaper_tokenizer::{
    Config, FieldAnalyzer, TokenBuffer, has_identifier_shape, identifier::is_lexeme_char,
    identifier_token_stream,
};
use rust_stemmers::{Algorithm, Stemmer};

fuzz_target!(|input: &[u8]| {
    if input.len() > 4096 {
        return;
    }
    let text = String::from_utf8_lossy(input);
    let config = Config {
        n_grams: 1,
        stemmer: Stemmer::create(Algorithm::English),
        stop_words: Default::default(),
    };
    let mut expected = text
        .split(|c| !is_lexeme_char(c))
        .filter(|s| !s.is_empty())
        .flat_map(|word| {
            let pos = word.as_ptr().addr() - text.as_ptr().addr();
            identifier_token_stream(word)
                .into_iter()
                .map(move |term| (pos, term))
        });
    FieldAnalyzer::Code.for_each_occurrence(&text, &config, |pos, term| {
        let (offset, token) = expected.next().unwrap();
        assert_eq!(offset, pos);
        assert_eq!(token, term);
        assert!(text.is_char_boundary(pos));
    });
    assert!(expected.next().is_none());
    let mut buffer = TokenBuffer::default();
    for fragment in text.split('\n') {
        let mut expected = fragment
            .split(|c| !is_lexeme_char(c))
            .filter(|s| !s.is_empty())
            .flat_map(|word| {
                let compound = has_identifier_shape(word);
                identifier_token_stream(word)
                    .into_iter()
                    .map(move |token| (token, compound))
            });
        buffer.code_tokens(fragment, |token, compound| {
            let (want, is_identifier) = expected.next().unwrap();
            assert_eq!(want, token);
            assert_eq!(is_identifier, compound);
        });
        assert!(expected.next().is_none());
    }
});
