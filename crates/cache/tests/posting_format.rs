//! Checks that cached postings keep the original counts, lengths and format.

use std::collections::HashMap;

use repo_reaper_documents::FieldLengths;
use repo_reaper_postings::TermDocument;
use repo_reaper_types::DocumentField;

#[test]
fn document_lengths_read_and_write_the_original_map_format() {
    for n in [0, 1, 65534, 65535, usize::MAX] {
        let map = HashMap::from([
            (DocumentField::Content, n),
            (DocumentField::Identifier, 0),
            (DocumentField::RelativePath, 17),
        ]);
        let bytes = postcard::to_stdvec(&map).unwrap();
        let lengths = postcard::from_bytes::<FieldLengths>(&bytes).unwrap();
        assert_eq!(lengths, map.clone().into());
        let bytes = postcard::to_stdvec(&lengths).unwrap();
        assert_eq!(
            postcard::from_bytes::<HashMap<DocumentField, usize>>(&bytes).unwrap(),
            map
        );
    }
}

#[test]
fn plain_counts_include_zero_and_machine_word_limits() {
    for count in [0, 1, usize::MAX] {
        let doc = TermDocument::unfielded(usize::MAX, count);
        let bytes = postcard::to_stdvec(&doc).unwrap();
        assert_eq!(postcard::from_bytes::<TermDocument>(&bytes).unwrap(), doc);
    }
}

#[test]
fn packed_frequencies_are_recovered_from_each_field() {
    // FileName positions [0, 2] and RelativePath position [1].
    let bytes = [1, 6, 4, 0xa0, 6, 0x80, 4, 0x91, 2, 1];
    let doc = postcard::from_bytes::<TermDocument>(&bytes).unwrap();
    assert_eq!(doc.term_freq(), 3);
    assert_eq!(doc.length(), 6);
    assert_eq!(
        doc.field_positions(DocumentField::FileName)
            .unwrap()
            .positions(),
        [0, 2]
    );
    assert_eq!(
        doc.field_positions(DocumentField::RelativePath)
            .unwrap()
            .positions(),
        [1]
    );
    assert_eq!(postcard::to_stdvec(&doc).unwrap(), bytes);
    for i in 0..bytes.len() {
        assert!(postcard::from_bytes::<TermDocument>(&bytes[..i]).is_err());
    }
    for bad in [&[1, 4, 0][..], &[0, 4, 0], &[1, 4, 2, 0xa0, 6, 0]] {
        assert!(postcard::from_bytes::<TermDocument>(bad).is_err());
    }
}
