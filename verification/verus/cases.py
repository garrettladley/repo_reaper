"""Bugs to introduce into the kernels, one at a time."""

from typing import NamedTuple


class Mutant(NamedTuple):
    """Replace `before`, which must occur exactly once in `function`, with `after`."""

    name: str
    function: str
    before: str
    after: str
    module: str = 'lib'


# The text kernel includes this module from its sibling crate.
ONE_INDEXED = '../../one-indexed/src/index'

MUTANTS = {
    'plan': [
        # Plans `abcd+efg` as if it were `abcdefg`.
        Mutant(
            'repetition-treated-as-its-body',
            'summarize',
            '            let prefixes = prefixes_of(&summary);',
            """            if let Summary::Exact(_) = &summary { return summary; }
            let prefixes = prefixes_of(&summary);""",
        ),
        Mutant('every-branch-required', 'any_of', 'Plan::Or(plans)', 'Plan::AllOf(plans)'),
        Mutant(
            'join-uses-wrong-side',
            'concat',
            'let right_prefixes = prefixes_of(&right);',
            'let right_prefixes = prefixes_of(&left);',
        ),
        Mutant(
            'unconstrained-branch-ignored',
            'any_of',
            'return Plan::All;',
            """let mut plans = plans;
            plans.remove(i);
            return Plan::Or(plans);""",
        ),
        # An exact side shorter than an edge: the whole starts with more than that side.
        Mutant(
            'short-side-extended-past-its-end',
            'concat',
            'suffixes(&join_all(&left_suffixes, r))',
            'suffixes(&join_all(r, &left_suffixes))',
        ),
        Mutant(
            'excess-edges-truncated',
            'capped',
            '        unknown_edges()',
            """        let mut edges = edges;
        edges.truncate(MAX_STRINGS);
        edges""",
        ),
        Mutant(
            'last-branch-skipped',
            'alternate',
            '    let mut plans = Vec::new();',
            """    let mut summaries = summaries;
    if summaries.len() > 1 { summaries.pop(); }
    let mut plans = Vec::new();""",
        ),
        Mutant(
            'trigram-window-overruns', 'string_plan', 'while i < string.len() - 2 {', 'while i < string.len() - 1 {'
        ),
        Mutant('drop-left-key', 'merge', 'out.push(a[i]);', 'if i != 0 { out.push(a[i]); }', 'union'),
        Mutant('keep-overlap-twice', 'merge', '!precedes(&next, &a[i])', 'false', 'union'),
        Mutant('batch-last-repeated', 'append_four', 'Trigram([d, e, f]),', 'Trigram([c, d, e]),', 'trigrams'),
        Mutant(
            'wrong-anchor', 'repeat_end', 'text[base + count..base + count + 16]', 'text[count..count + 16]', 'runs'
        ),
        Mutant('repeat-crosses-join', 'repeat_end', '    start + count - 2', '    start + count - 1', 'runs'),
        Mutant('trigram-key-loses-scalar', 'key', 'x.0[2] as u64', 'x.0[1] as u64', 'trigrams'),
        Mutant('compaction-repeats-first', 'compact', 'a[write] = x;', 'a[write] = a[0];', 'trigrams'),
        Mutant(
            'bulk-window-skipped', 'string_plan', 'trigrams.push(trigram);', 'if i % 2 == 0 { trigrams.push(trigram); }'
        ),
        Mutant(
            'edge-capped-early', 'alternate', 'all_prefixes.len() <= MAX_STRINGS', 'all_prefixes.len() < MAX_STRINGS'
        ),
        Mutant(
            'first-branch-is-required',
            'required_literal',
            'Shape::Opaque | Shape::Alternate(_) => empty,',
            """Shape::Opaque => empty,
        Shape::Alternate(arms) => if arms.is_empty() { empty } else { required_literal(&arms[0]) },""",
            'literal',
        ),
    ],
    'search': [
        Mutant('omit-transpose-stage', 'transpose64', 'exchange_8(rows);', 'exchange_4(rows);', 'bit_matrix'),
        Mutant('miss-exchange-row', 'exchange', 'rows[j] ^= changed;', 'rows[j] ^= 0;', 'bit_matrix'),
        Mutant('equal-key-skipped', 'lower_bound', 'rows[mid].0 < key', 'rows[mid].0 <= key', 'ordered'),
        Mutant('skip-common-key', 'next_common', 'a[i].0 < b[j].0', 'a[i].0 <= b[j].0', 'ordered'),
        Mutant('cross-smaller-key', 'next_common', 'b[j].0 < a[i].0', 'b[j].0 > a[i].0', 'ordered'),
        Mutant('update-wrong-key', 'upsert', 'rows[at] = (key, value)', 'rows[at] = (0, value)', 'ordered'),
        Mutant('remove-first-key', 'remove', 'rows.remove(at)', 'rows.remove(0)', 'ordered'),
        Mutant(
            'skip-equal-weight',
            'previous_at_least',
            'weights[p - 1] < weights[i]',
            'weights[p - 1] <= weights[i]',
            'neighbors',
        ),
        Mutant('discard-previous-link', 'previous_at_least', 'p = links[p - 1];', 'p = 0;', 'neighbors'),
        Mutant('drop-old-positions', 'record_bit', '    mask | (1u16 << bucket)', '    1u16 << bucket', 'mask'),
        Mutant('lose-vocabulary', 'insert', 'record_bit(self.rows[i], n)', 'record_bit(0, n)', 'vocabulary'),
        Mutant('wrong-vocabulary-bit', 'location', 'word.len() % 16', 'word.len() % 15', 'vocabulary'),
        Mutant('budget-stalls', 'batch_width', 'if i == 0 { 1 }', 'if i == 0 { 0 }', 'batch'),
        Mutant('waste-exact-fit', 'batch_width', 'sizes[i] > budget - used', 'sizes[i] >= budget - used', 'batch'),
        Mutant('misalign-mask', 'align_starts', 'doubled >> offset', 'doubled >> 1', 'mask'),
        Mutant(
            'off-center-focus', 'display_start', 'let leading = (lines / 4)', 'let leading = (lines / 3)', 'coverage'
        ),
        Mutant(
            'clip-end-focus',
            'display_start',
            'let last = count.saturating_sub(lines);',
            'let last = count.saturating_sub(lines + 1);',
            'coverage',
        ),
        Mutant('latest-tie', 'best_prefix', 'if sum > peak {', 'if sum >= peak {', 'coverage'),
        Mutant('repeated-credit', 'new_coverage_start', 'if previous > left', 'if previous < left', 'coverage'),
        Mutant('over-budget', 'shared_limit', '1 + extra - deferred', '2 + extra - deferred', 'context'),
        Mutant('starve-tail', 'shared_limit', 'return 1;', 'return 0;', 'context'),
        Mutant('wrong-weights', 'shared_limit', '(5 * hits as u128)', '(6 * hits as u128)', 'context'),
        Mutant('drop-remainder', 'consume', 'self.lines.saturating_sub(used)', '0', 'context'),
        Mutant('classify-single-keyword', 'code_weights', 'words, 2 | 3', 'words, 1 | 2 | 3', 'profile'),
        Mutant(
            'allow-structured-list', 'code_weights', 'multiline || structured', 'multiline && structured', 'profile'
        ),
        Mutant('overweight-declaration', 'code_weights', '{ 140 }', '{ 150 }', 'profile'),
        Mutant('expire-late', 'coverage_event', 'previous <= start', 'previous < start', 'coverage'),
        Mutant('drop-next-line', 'coverage_event', 'previous == end', 'previous + 1 == end', 'coverage'),
        Mutant('drop-collisions', 'push', 'let next = self.heads[slot];', 'let next = NONE;', 'terms'),
        Mutant('skip-tail-of-chain', 'get', 'id = entry.next;', 'id = NONE;', 'terms'),
        Mutant('ignore-word', 'get', 'if entry.word == term', 'if entry.word != term', 'terms'),
        Mutant('wrong-weight', 'total', '    self.total', '    self.total - 1', 'terms'),
        Mutant('reuse-unseen-row', 'assign', 'if prior != EMPTY', 'if prior == EMPTY', 'slots'),
        Mutant('include-next-position', 'in_lead', 'first < 32', 'first <= 32', 'profile'),
        Mutant('repeated-id', 'assign', 'self.used += 1;', 'self.used += 0;', 'slots'),
        Mutant('discard-fresh-id', 'assign', 'self.ids[slot] = row;', 'self.ids[slot] = EMPTY;', 'slots'),
        Mutant('clear-neighbor-bit', 'mark_key', 'record_bit(prior, key', 'record_bit(0, key', 'signature'),
        Mutant('ignore-last-triple', 'record_windows', 'i < bytes.len() - 2', 'i < bytes.len() - 3', 'signature'),
        Mutant('wrong-wide-history', 'record_windows', 'oldest = middle;', 'oldest = latest;', 'signature'),
        Mutant('wrong-wide-shift', 'six_key', 'wide << 5', 'wide << 4', 'signature'),
        Mutant('wrong-triple-byte', 'triple_key', '(c as u32)', '(b as u32)', 'signature'),
    ],
    'position': [
        Mutant('skip-a-position', 'advance', 'self.offset += 1;', 'self.offset += 2;', 'window'),
        Mutant('seek-misses-equal', 'seek', 'while self.current < target', 'while self.current <= target', 'window'),
        Mutant(
            'seek-wrong-extreme',
            'extremes',
            'rows[i].current < rows[first].current',
            'rows[i].current > rows[first].current',
            'window',
        ),
        Mutant('missed-adjacency', 'phrase_and_span', 'hits += 1;', 'hits += 0;', 'window'),
        Mutant('widen-cover', 'minimum_span', 'best = width;', 'best = u32::MAX;', 'window'),
        Mutant('zero-gap-rejected', 'push', 'position < self.last', 'position <= self.last'),
        Mutant('wrong-position-gap', 'push', 'position - self.last', 'position - self.first'),
        Mutant('pack-field-overlap', 'inline_field', 'last * 16 + field', 'last * 15 + field', 'packed'),
        Mutant('lost-flag', 'tag_count', 'count + FLAG', 'count', 'packed'),
        Mutant('include-flag-in-frequency', 'split_count', 'code % FLAG', 'code', 'packed'),
        Mutant('accept-zero-count', 'narrow_counts', 'frequency == 0', 'frequency == 1', 'packed'),
        Mutant(
            'swapped-counts',
            'narrow_counts',
            'length as u32, frequency as u32',
            'frequency as u32, length as u32',
            'packed',
        ),
        Mutant(
            'narrow-region-gap',
            'next_region',
            'Some(used + REGION_GAP as usize)',
            'Some(used + REGION_GAP as usize - 1)',
            'packed',
        ),
        Mutant('miscount-slots', 'hit_width', '3 => Some(HitWidth(8))', '3 => Some(HitWidth(13))', 'hits'),
        Mutant('overwrite-field', 'prepend_hit', '(u64::from(last) << 4)', '(u64::from(last) << 3)', 'hits'),
        Mutant('decode-shift', 'pop_hit', 'word >> (4 + w)', 'word >> (3 + w)', 'hits'),
        Mutant(
            'overwrite-low-position', 'prepend_extended', '((position & 255) << 12)', '((position & 255) << 11)', 'hits'
        ),
        Mutant('lose-high-length', 'prepend_extended', '(last >> 8)', '(last >> 9)', 'hits'),
        Mutant('mix-extensions', 'extend_hit', '((high >> 5) & 31)', '((high >> 4) & 31)', 'hits'),
        Mutant('extend-saturated-counter', 'extend_header', 'key / 16 >= 4095', 'key / 16 > 4095', 'packed'),
        Mutant('omit-first-position', 'short_header', '16 * (gaps + 1)', '16 * gaps', 'packed'),
        Mutant('swapped-header', 'header_parts', 'key % 16, key / 65536', 'key / 65536, key % 16', 'packed'),
        Mutant('strip-one-field-word', 'field_words', 'Some(4 + gaps as usize)', 'Some(3 + gaps as usize)', 'packed'),
        Mutant(
            'allow-zero-field-gap', 'valid_slice', 'gap == 0 || gap > last - current', 'gap > last - current', 'packed'
        ),
        Mutant(
            'decoder-drops-final-gap',
            'positions',
            'while i < self.gap_count()',
            'while i + 1 < self.gap_count()',
            'window',
        ),
        Mutant('packed-upper-shift', 'pack_run', 'words[at] * 65536', 'words[at] * 65535', 'packed'),
        Mutant('packed-first-omitted', 'from_pairs', 'first: words[0] % 65536', 'first: words[0] / 65536', 'window'),
        Mutant('packed-pair-index', 'gap', 'self.words[i / 2 + 1]', 'self.words[i / 2]', 'window'),
        Mutant('widen-last-digit', 'read_long_word', 'byte >= 16', 'byte >= 17', 'vbyte'),
        Mutant('skip-middle-digit', 'short_posting', 'if (a | b | c)', 'if (a | c)', 'vbyte'),
        Mutant('discard-low-bit', 'vbyte_head', 'value % 128', 'value % 127', 'vbyte'),
        Mutant('skip-start-offset', 'posting_range', 'count > size as u64 - offset', 'count > size as u64', 'vbyte'),
        Mutant('swap-adjacent-byte', 'transpose_pair', '0x0000_ff00', '0x0000_7f00', 'transpose'),
        Mutant('displaced-count', 'count_first', 'w.rotate_left(4)', 'w.rotate_left(3)', 'transpose'),
        Mutant('overflow-length', 'encode_length', 'length >= u16::MAX', 'length > u16::MAX', 'packed'),
        Mutant('count-absent', 'decode_length', 'if code == 0', 'if code == 1', 'packed'),
    ],
    'text': [
        Mutant(
            'leave-out-third-component',
            'join_shortens',
            'word.len() != a.len() + b.len() + c.len()',
            'word.len() != a.len() + b.len()',
            'segment',
        ),
        Mutant('skip-second-byte', 'component_end', 'let mut i = start + 1;', 'let mut i = start + 2;', 'segment'),
        Mutant('lowercase-acronym-split', 'component_end', 'a_upper && b_upper', 'a_lower && b_upper', 'segment'),
        Mutant('skip-word-separators', 'may_split', '0 | 1 | 2 | 4)', '0 | 1 | 2 | 4 | 8)', 'segment'),
        Mutant(
            'wrong-scalar-offset',
            'unicode_flags',
            'let shift = (scalar & 3) << 1;',
            'let shift = (scalar & 2) << 1;',
            'segment',
        ),
        Mutant(
            'lose-case-change',
            'unicode_flags',
            '((packed >> shift) & 3) << 4',
            '((packed >> shift) & 1) << 4',
            'segment',
        ),
        Mutant('miss-underscore', 'word_lanes', 'letters | digits | under', 'letters | digits', 'word'),
        Mutant('shift-delimiter', 'word_ends', 'bits >> 3)', 'bits >> 4)', 'word'),
        Mutant('skip-index-origin', 'from_zero_indexed', 'index + 1', 'index', ONE_INDEXED),
        Mutant('keep-one-based-offset', 'to_zero_indexed', 'self.get() - 1', 'self.get()', ONE_INDEXED),
        Mutant('ignore-position-overflow', 'checked_add', 'None => None', 'None => Some(self)', ONE_INDEXED),
        Mutant(
            'accept-offset-to-zero',
            'checked_sub',
            'Some(value) =>',
            'Some(0) => Some(self), Some(value) =>',
            ONE_INDEXED,
        ),
        Mutant('count-carriage-return', 'advance_line', 'if bytes[i] == 10 {', 'if bytes[i] == 13 {', 'lines'),
        Mutant('accept-one-past-block', 'line_in_block', 'if offset >= count {', 'if offset > count {', 'lines'),
        Mutant('discard-last-line', 'checked_line_range', 'count > total - lo', 'count >= total - lo', 'lines'),
        Mutant('fold-drops-z', 'header_marker', "b'A'..=b'Z' => c + 32", "b'A'..=b'Y' => c + 32", 'marker'),
        Mutant('ignore-marker-suffix', 'header_marker', 'if i == s.len()', 'if i <= s.len()', 'marker'),
        Mutant('missing-path-delimiter', 'path_size', 'record[n] != 0', 'record[n] == 0', 'record'),
        Mutant('reject-longest-path', 'path_size', 'n > limit', 'n >= limit', 'record'),
        Mutant('skip-exact-boundary', 'newline_block', 'if counts[mid] <= row', 'if counts[mid] < row', 'lines'),
        Mutant('one-based-ordinal', 'newline_block', 'row - prior', 'row - prior + 1', 'lines'),
        Mutant('escape-consumes-one', 'closing_quote', 'i += 2;', 'i += 1;', 'quote'),
        Mutant('skip-next-byte', 'next_delimiter', 'i += 8;', 'i += 9;', 'delimiters'),
        Mutant('drop-low-hit', 'detect', 'hits != 0', 'hits > 0x80', 'delimiters'),
        Mutant('keep-assignment', 'keyword_end', "b'=' => return None", "b'=' => return Some(i)", 'delimiters'),
        Mutant(
            'discard-last-lane',
            'possible',
            'let word = u64::from_le_bytes(block);',
            'block[7] = block[6]; let word = u64::from_le_bytes(block);',
            'delimiters',
        ),
        Mutant(
            'offset-without-anchor', 'adjacent_lines', '(None, Some(_)) => false', '(None, Some(_)) => true', 'lines'
        ),
        Mutant('join-skipped-lines', 'adjacent_lines', 'next - first != lines', 'next - first < lines', 'lines'),
        Mutant('split-touching-pieces', 'covered_bytes', 'next - first > length', 'next - first >= length', 'lines'),
        Mutant('unbounded-piece-prefix', 'covered_bytes', 'shared < incoming', 'shared > incoming', 'lines'),
        Mutant('duplicate-overlap', 'literal_frontier', 'available - through < width', 'available < width', 'literal'),
        Mutant('missed-split-literal', 'literal_frontier', 'available - width + 1', 'available - width + 2', 'literal'),
        Mutant('discard-final-line', 'line_prefix', 'if eof {', 'if !eof {', 'lines'),
        Mutant('skip-following-byte', 'line_body_end', '(end, stop + 1)', '(end, stop + 2)', 'lines'),
        Mutant(
            'remove-lone-carriage-return',
            'line_body_end',
            'return (stop, stop)',
            'return (stop.saturating_sub(1), stop)',
            'lines',
        ),
        Mutant('divide-at-nonseparator', 'line_prefix', 'bytes[end - 1] ==', 'bytes[end - 1] !=', 'lines'),
        Mutant('triple-closed-by-two', 'closing_quote', 's[i + 2] == quote', 's[i + 1] == quote', 'quote'),
        Mutant('accept-whole-numbers', 'dotted_version', '    digit && dot', '    digit || dot', 'marker'),
    ],
}
