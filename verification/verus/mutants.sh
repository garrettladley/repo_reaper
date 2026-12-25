#!/usr/bin/env bash
# Reintroduces kernel bugs one at a time and checks that Verus rejects each.
#
# Fails if a mutation no longer applies, if a mutant verifies, or if Verus stops
# for any reason other than a failed proof.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
kernel=$here/../../crates/plan-kernel/src
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

failures=0
fail() {
    echo "FAIL  $1: $2"
    failures=$((failures + 1))
}

# mutant NAME FUNCTION BEFORE AFTER
#
# Replaces BEFORE, which must occur exactly once in FUNCTION, with AFTER, and
# expects a failed proof.
mutant() {
    local name=$1 function=$2 source=$work/$1/${5:-lib}.rs output status=0
    mkdir "$work/$name"
    cp "$kernel"/*.rs "$work/$name/"

    if ! FUNCTION=$function BEFORE=$3 AFTER=$4 perl -0777 -i -pe '
        my ($function, $before, $after) = @ENV{qw(FUNCTION BEFORE AFTER)};
        /^([ \t]*)(?:pub(?:\(crate\))? )?fn \Q$function\E(?:<[^>]+>)?\(.*?^\1\}\n/ms or die "no function $function\n";
        my ($start, $body) = ($-[0], $&);
        my $count = () = $body =~ /\Q$before\E/g;
        $count == 1 or die "text to replace occurs $count times in $function\n";
        my $mutated = $body;
        $mutated =~ s/\Q$before\E/$after/;
        $mutated ne $body or die "mutation changes nothing\n";
        substr($_, $start, length $body) = $mutated;
    ' "$source"; then
        fail "$name" "mutation does not apply"
        return
    fi

    output=$("$here/run.sh" "$work/$name/lib.rs" --num-threads "${VERUS_THREADS:-3}" 2>&1) || status=$?
    if [[ $status -eq 0 ]]; then
        fail "$name" "mutant verifies"
    elif ! grep -Eq '^verification results:: [0-9]+ verified, [1-9][0-9]* errors' <<<"$output" ||
        ! grep -Eq '^error: (postcondition not satisfied|invariant not satisfied|precondition not (met|satisfied)|assertion failed|could not prove termination|possible arithmetic)' <<<"$output" ||
        grep -Eq '^error(\[E[0-9]+\]|: .*resource limit)' <<<"$output"; then
        fail "$name" "rejected, but not by a failed proof"
        printf '%s\n' "$output"
    else
        echo "ok    $name: $(grep -m1 '^error: ' <<<"$output")"
    fi
}

if ! "$here/run.sh"; then
    echo "the unmodified kernel does not verify" >&2
    exit 1
fi

# The original bug: `abcd+efg` planned as if it were `abcdefg`.
mutant repetition-treated-as-its-body summarize \
    '            let prefixes = prefixes_of(&summary);' \
    '            if let Summary::Exact(_) = &summary { return summary; }
            let prefixes = prefixes_of(&summary);'

mutant every-branch-required any_of \
    'Plan::Or(plans)' \
    'Plan::AllOf(plans)'

mutant join-uses-wrong-side concat \
    'let right_prefixes = prefixes_of(&right);' \
    'let right_prefixes = prefixes_of(&left);'

mutant unconstrained-branch-ignored any_of \
    'return Plan::All;' \
    'let mut plans = plans;
            plans.remove(i);
            return Plan::Or(plans);'

# An exact side shorter than an edge: the whole starts with more than that side.
mutant short-side-extended-past-its-end concat \
    'suffixes(&join_all(&left_suffixes, r))' \
    'suffixes(&join_all(r, &left_suffixes))'

mutant excess-edges-truncated capped \
    '        unknown_edges()' \
    '        let mut edges = edges;
        edges.truncate(MAX_STRINGS);
        edges'

mutant last-branch-skipped alternate \
    '    let mut plans = Vec::new();' \
    '    let mut summaries = summaries;
    if summaries.len() > 1 { summaries.pop(); }
    let mut plans = Vec::new();'

mutant trigram-window-overruns string_plan \
    'while i < string.len() - 2 {' \
    'while i < string.len() - 1 {'

mutant drop-left-key merge 'out.push(a[i]);' 'if i != 0 { out.push(a[i]); }' union
mutant keep-overlap-twice merge '!precedes(&next, &a[i])' 'false' union
mutant batch-last-repeated append_four 'Trigram([d, e, f]),' 'Trigram([c, d, e]),' trigrams
mutant wrong-anchor repeat_end 'text[base + count..base + count + 16]' 'text[count..count + 16]' runs
mutant repeat-crosses-join repeat_end '    start + count - 2' '    start + count - 1' runs
mutant trigram-key-loses-scalar key 'x.0[2] as u64' 'x.0[1] as u64' trigrams
mutant compaction-repeats-first compact 'a[write] = x;' 'a[write] = a[0];' trigrams
mutant bulk-window-skipped string_plan 'trigrams.push(trigram);' 'if i % 2 == 0 { trigrams.push(trigram); }'
mutant edge-capped-early alternate 'all_prefixes.len() <= MAX_STRINGS' 'all_prefixes.len() < MAX_STRINGS'

mutant first-branch-is-required required_literal \
    'Shape::Opaque | Shape::Alternate(_) => empty,' \
    'Shape::Opaque => empty,
        Shape::Alternate(arms) => if arms.is_empty() { empty } else { required_literal(&arms[0]) },' literal

kernel=$here/../../crates/search-kernel/src
mutant omit-transpose-stage transpose64 'exchange_8(rows);' 'exchange_4(rows);' bit_matrix
mutant miss-exchange-row exchange 'rows[j] ^= changed;' 'rows[j] ^= 0;' bit_matrix
mutant equal-key-skipped lower_bound 'rows[mid].0 < key' 'rows[mid].0 <= key' ordered
mutant skip-common-key next_common 'a[i].0 < b[j].0' 'a[i].0 <= b[j].0' ordered
mutant cross-smaller-key next_common 'b[j].0 < a[i].0' 'b[j].0 > a[i].0' ordered
mutant update-wrong-key upsert 'rows[at] = (key, value)' 'rows[at] = (0, value)' ordered
mutant remove-first-key remove 'rows.remove(at)' 'rows.remove(0)' ordered
mutant skip-equal-weight previous_at_least 'weights[p - 1] < weights[i]' 'weights[p - 1] <= weights[i]' neighbors
mutant discard-previous-link previous_at_least 'p = links[p - 1];' 'p = 0;' neighbors
mutant drop-old-positions record_bit '    mask | (1u16 << bucket)' '    1u16 << bucket' mask
mutant lose-vocabulary insert 'record_bit(self.rows[i], n)' 'record_bit(0, n)' vocabulary
mutant wrong-vocabulary-bit location 'word.len() % 16' 'word.len() % 15' vocabulary
mutant budget-stalls batch_width 'if i == 0 { 1 }' 'if i == 0 { 0 }' batch
mutant waste-exact-fit batch_width 'sizes[i] > budget - used' 'sizes[i] >= budget - used' batch
mutant misalign-mask align_starts 'doubled >> offset' 'doubled >> 1' mask
mutant off-center-focus display_start 'let leading = (lines / 4)' 'let leading = (lines / 3)' coverage
mutant clip-end-focus display_start 'let last = count.saturating_sub(lines);' 'let last = count.saturating_sub(lines + 1);' coverage
mutant latest-tie best_prefix 'if sum > peak {' 'if sum >= peak {' coverage
mutant repeated-credit new_coverage_start 'if previous > left' 'if previous < left' coverage
mutant over-budget shared_limit '1 + extra - deferred' '2 + extra - deferred' context
mutant starve-tail shared_limit 'return 1;' 'return 0;' context
mutant wrong-weights shared_limit '(5 * hits as u128)' '(6 * hits as u128)' context
mutant drop-remainder consume 'self.lines.saturating_sub(used)' '0' context
mutant classify-single-keyword code_weights 'words, 2 | 3' 'words, 1 | 2 | 3' profile
mutant allow-structured-list code_weights 'multiline || structured' 'multiline && structured' profile
mutant overweight-declaration code_weights '{ 140 }' '{ 150 }' profile
mutant expire-late coverage_event 'previous <= start' 'previous < start' coverage
mutant drop-next-line coverage_event 'previous == end' 'previous + 1 == end' coverage
mutant drop-collisions push 'let next = self.heads[slot];' 'let next = NONE;' terms
mutant skip-tail-of-chain get 'id = entry.next;' 'id = NONE;' terms
mutant ignore-word get 'if entry.word == term' 'if entry.word != term' terms
mutant wrong-weight total '    self.total' '    self.total - 1' terms
mutant reuse-unseen-row assign 'if prior != EMPTY' 'if prior == EMPTY' slots
mutant include-next-position in_lead 'first < 32' 'first <= 32' profile
mutant repeated-id assign 'self.used += 1;' 'self.used += 0;' slots
mutant discard-fresh-id assign 'self.ids[slot] = row;' 'self.ids[slot] = EMPTY;' slots
mutant clear-neighbor-bit mark_key "record_bit(prior, key" "record_bit(0, key" signature
mutant ignore-last-triple record_windows "i < bytes.len() - 2" "i < bytes.len() - 3" signature
mutant wrong-wide-history record_windows 'oldest = middle;' 'oldest = latest;' signature
mutant wrong-wide-shift six_key 'wide << 5' 'wide << 4' signature
mutant wrong-triple-byte triple_key "(c as u32)" "(b as u32)" signature

kernel=$here/../../crates/position-kernel/src
mutant skip-a-position advance 'self.offset += 1;' 'self.offset += 2;' window
mutant seek-misses-equal seek 'while self.current < target' 'while self.current <= target' window
mutant seek-wrong-extreme extremes 'rows[i].current < rows[first].current' 'rows[i].current > rows[first].current' window
mutant missed-adjacency phrase_and_span 'hits += 1;' 'hits += 0;' window
mutant widen-cover minimum_span 'best = width;' 'best = u32::MAX;' window
mutant zero-gap-rejected push 'position < self.last' 'position <= self.last'
mutant wrong-position-gap push 'position - self.last' 'position - self.first'
mutant pack-field-overlap inline_field 'last * 16 + field' 'last * 15 + field' packed
mutant lost-flag tag_count 'count + FLAG' 'count' packed
mutant include-flag-in-frequency split_count 'code % FLAG' 'code' packed
mutant accept-zero-count narrow_counts 'frequency == 0' 'frequency == 1' packed
mutant swapped-counts narrow_counts 'length as u32, frequency as u32' 'frequency as u32, length as u32' packed
mutant narrow-region-gap next_region 'Some(used + REGION_GAP as usize)' 'Some(used + REGION_GAP as usize - 1)' packed
mutant miscount-slots hit_width '3 => Some(HitWidth(8))' '3 => Some(HitWidth(13))' hits
mutant overwrite-field prepend_hit '(u64::from(last) << 4)' '(u64::from(last) << 3)' hits
mutant decode-shift pop_hit 'word >> (4 + w)' 'word >> (3 + w)' hits
mutant overwrite-low-position prepend_extended '((position & 255) << 12)' '((position & 255) << 11)' hits
mutant lose-high-length prepend_extended '(last >> 8)' '(last >> 9)' hits
mutant mix-extensions extend_hit '((high >> 5) & 31)' '((high >> 4) & 31)' hits
mutant extend-saturated-counter extend_header 'key / 16 >= 4095' 'key / 16 > 4095' packed
mutant omit-first-position short_header '16 * (gaps + 1)' '16 * gaps' packed
mutant swapped-header header_parts 'key % 16, key / 65536' 'key / 65536, key % 16' packed
mutant strip-one-field-word field_words 'Some(4 + gaps as usize)' 'Some(3 + gaps as usize)' packed
mutant allow-zero-field-gap valid_slice 'gap == 0 || gap > last - current' 'gap > last - current' packed
mutant decoder-drops-final-gap positions 'while i < self.gap_count()' 'while i + 1 < self.gap_count()' window
mutant packed-upper-shift pack_run 'words[at] * 65536' 'words[at] * 65535' packed
mutant packed-first-omitted from_pairs 'first: words[0] % 65536' 'first: words[0] / 65536' window
mutant packed-pair-index gap 'self.words[i / 2 + 1]' 'self.words[i / 2]' window
mutant widen-last-digit read_long_word 'byte >= 16' 'byte >= 17' vbyte
mutant skip-middle-digit short_posting 'if (a | b | c)' 'if (a | c)' vbyte
mutant discard-low-bit vbyte_head 'value % 128' 'value % 127' vbyte
mutant skip-start-offset posting_range 'count > size as u64 - offset' 'count > size as u64' vbyte
mutant swap-adjacent-byte transpose_pair '0x0000_ff00' '0x0000_7f00' transpose
mutant displaced-count count_first 'w.rotate_left(4)' 'w.rotate_left(3)' transpose
mutant overflow-length encode_length 'length >= u16::MAX' 'length > u16::MAX' packed
mutant count-absent decode_length 'if code == 0' 'if code == 1' packed

kernel=$here/../../crates/text-kernel/src
mutant leave-out-third-component join_shortens 'word.len() != a.len() + b.len() + c.len()' 'word.len() != a.len() + b.len()' segment
mutant skip-second-byte component_end 'let mut i = start + 1;' 'let mut i = start + 2;' segment
mutant lowercase-acronym-split component_end 'a_upper && b_upper' 'a_lower && b_upper' segment
mutant skip-word-separators may_split '0 | 1 | 2 | 4)' '0 | 1 | 2 | 4 | 8)' segment
mutant wrong-scalar-offset unicode_flags 'let shift = (scalar & 3) << 1;' 'let shift = (scalar & 2) << 1;' segment
mutant lose-case-change unicode_flags '((packed >> shift) & 3) << 4' '((packed >> shift) & 1) << 4' segment
mutant miss-underscore word_lanes "letters | digits | under" "letters | digits" word
mutant shift-delimiter word_ends "bits >> 3)" "bits >> 4)" word
mutant count-carriage-return advance_line 'if bytes[i] == 10 {' 'if bytes[i] == 13 {' lines
mutant accept-one-past-block line_in_block 'if offset >= count {' 'if offset > count {' lines
mutant discard-last-line checked_line_range 'count > total - lo' 'count >= total - lo' lines
mutant fold-drops-z header_marker "b'A'..=b'Z' => c + 32" "b'A'..=b'Y' => c + 32" marker
mutant ignore-marker-suffix header_marker 'if i == s.len()' 'if i <= s.len()' marker
mutant missing-path-delimiter path_size 'record[n] != 0' 'record[n] == 0' record
mutant reject-longest-path path_size 'n > limit' 'n >= limit' record
mutant skip-exact-boundary newline_block 'if counts[mid] <= row' 'if counts[mid] < row' lines
mutant one-based-ordinal newline_block 'row - prior' 'row - prior + 1' lines
mutant escape-consumes-one closing_quote 'i += 2;' 'i += 1;' quote
mutant skip-next-byte next_delimiter 'i += 8;' 'i += 9;' delimiters
mutant drop-low-hit detect 'hits != 0' 'hits > 0x80' delimiters
mutant keep-assignment keyword_end "b'=' => return None" "b'=' => return Some(i)" delimiters
mutant discard-last-lane possible 'let word = u64::from_le_bytes(block);' 'block[7] = block[6]; let word = u64::from_le_bytes(block);' delimiters
mutant offset-without-anchor adjacent_lines '(None, Some(_)) => false' '(None, Some(_)) => true' lines
mutant join-skipped-lines adjacent_lines 'next - first != lines' 'next - first < lines' lines
mutant split-touching-pieces covered_bytes 'next - first > length' 'next - first >= length' lines
mutant unbounded-piece-prefix covered_bytes 'shared < incoming' 'shared > incoming' lines
mutant duplicate-overlap literal_frontier 'available - through < width' 'available < width' literal
mutant missed-split-literal literal_frontier 'available - width + 1' 'available - width + 2' literal
mutant discard-final-line line_prefix 'if eof {' 'if !eof {' lines
mutant skip-following-byte line_body_end '(end, stop + 1)' '(end, stop + 2)' lines
mutant remove-lone-carriage-return line_body_end 'return (stop, stop)' 'return (stop.saturating_sub(1), stop)' lines
mutant divide-at-nonseparator line_prefix 'bytes[end - 1] ==' 'bytes[end - 1] !=' lines
mutant triple-closed-by-two closing_quote 's[i + 2] == quote' 's[i + 1] == quote' quote
mutant accept-whole-numbers dotted_version '    digit && dot' '    digit || dot' marker

if [[ $failures -gt 0 ]]; then
    echo "$failures mutant checks failed"
    exit 1
fi
echo "every mutant was rejected"
