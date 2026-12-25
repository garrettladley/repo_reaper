import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchmarks.common.data import decode
from benchmarks.public import cosqa

A = 'def first():\r\n    return "\u03b1"\r\n'
B = 'def last():\n    pass'
QUESTIONS: list[cosqa.JsonObject] = [
    {'idx': 'b', 'doc': '  Get \u03b1?\n', 'code': A, 'retrieval_idx': 0, 'label': 1, 'code_tokens': 'unused'},
    {'idx': 'a', 'doc': 'Do nothing', 'code': B, 'retrieval_idx': 42},
]
FIRST = QUESTIONS[0]


class Bundle:
    """Raw inputs in a temporary directory and the output path that prepare creates."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.output = root / 'out'
        self.mapping = self.write('map.txt', {B: 42, A: 0})
        self.test = self.write('test.json', QUESTIONS)

    def write(self, name: str, data: object) -> Path:
        path = self.root / name
        if path.suffix == '.jsonl':
            path.write_text(''.join(json.dumps(row) + '\n' for row in decode(list[object], data)))
        else:
            path.write_text(json.dumps(data))
        return path

    def prepare(self, manifest: Path | None = None, order: list[str] | None = None) -> cosqa.Receipt:
        return cosqa.prepare(self.mapping, self.test, self.output, manifest=manifest, order=order, split='sample')


@pytest.fixture
def bundle(tmp_path: Path) -> Bundle:
    return Bundle(tmp_path)


@pytest.mark.parametrize('split', ['dev', 'test'])
def test_original_splits_require_the_full_code_map(bundle: Bundle, split: cosqa.Split) -> None:
    with pytest.raises(ValueError, match='6,267'):
        cosqa.prepare(bundle.mapping, bundle.test, bundle.output, split=split)
    assert not bundle.output.exists()


def test_raw_sources_and_questions_preserved_and_separate(bundle: Bundle) -> None:
    receipt = bundle.prepare()
    assert (receipt.files, receipt.queries) == (2, 2)
    assert not receipt.matching_manifest
    files, queries, labels = cosqa.verify(bundle.output)
    assert list(files) == ['000000.py', '000001.py']
    assert list(queries) == ['b', 'a']
    assert cosqa.read(bundle.output / 'queries.jsonl') == [{'id': q['idx'], 'query': q['doc']} for q in QUESTIONS]
    corpus = bundle.output / 'corpus'
    assert {p.name for p in corpus.iterdir()} == set(files)
    for row in QUESTIONS:
        code = decode(str, row['code']).encode()
        name = labels[decode(str, row['idx'])]
        assert (corpus / name).read_bytes() == code
        assert files[name].dump() == {'sha256': hashlib.sha256(code).hexdigest()}
    with pytest.raises(FileExistsError):
        bundle.prepare()


def test_receipt_hashes_are_stable(bundle: Bundle) -> None:
    # Pinned from the dictionary-based implementation, to keep prepared bundles comparable.
    receipt = bundle.prepare()
    assert receipt.dump() == {
        'split': 'sample',
        'files': 2,
        'queries': 2,
        'distinct_targets': 2,
        'manifest_sha256': 'a700a066d4918ba031b318096c9d94921e3f6613558febd09c5be7322ab858e3',
        'queries_sha256': '78a9d9febbc4ed3639d46e0cec4a6e89257253eb63e4123f4eca1dd43b104909',
        'labels_sha256': 'c4caab5c6408f86dce8763389220cbbf0f94dbee2fff11dc92ed608525ef0a21',
        'matching_test_order': False,
        'matching_manifest': False,
    }


@pytest.mark.parametrize('order', [['a'], ['a', 'a'], ['a', 'other'], ['ab']])
def test_incomplete_permutations_are_invalid(bundle: Bundle, order: list[str]) -> None:
    with pytest.raises(ValueError, match='order'):
        bundle.prepare(order=order)


def test_complete_permutations_set_query_order(bundle: Bundle) -> None:
    bundle.prepare(order=['a', 'b'])
    _, queries, labels = cosqa.verify(bundle.output)
    assert list(queries) == ['a', 'b']
    assert (bundle.output / 'corpus' / labels['a']).read_bytes() == B.encode()


def test_jsonl_supplied_layout_and_shared_answer(bundle: Bundle) -> None:
    bundle.mapping = bundle.write('code.jsonl', [{'id': 'x', 'code': A}, {'id': 0, 'code': B}])
    bundle.test = bundle.write(
        'test.jsonl',
        [{'id': 'q', 'query': 'a', 'code_id': '0'}, {'id': 'r', 'query': 'a', 'code_id': 0, 'code': B}],
    )
    original = {
        name: {'sha256': hashlib.sha256(code.encode()).hexdigest(), 'source': i}
        for i, (name, code) in enumerate([('one.py', B), ('two.py', A)])
    }
    receipt = bundle.prepare(manifest=bundle.write('names.json', original))
    assert receipt.manifest_sha256 == hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    files, _, labels = cosqa.verify(bundle.output)
    assert {name: meta.dump() for name, meta in files.items()} == original
    assert labels == {'q': 'one.py', 'r': 'one.py'}


@pytest.mark.parametrize(
    'rows',
    [
        [],
        [FIRST, FIRST],
        [{**FIRST, 'label': 0}],
        [{**FIRST, 'code_id': 42}],
        [{**FIRST, 'query': 'changed'}],
        [{**FIRST, 'id': 'changed'}],
        [{**FIRST, 'retrieval_idx': 42}],
        [{**FIRST, 'retrieval_idx': False}],
        [{**FIRST, 'retrieval_idx': '0'}],
        [{**FIRST, 'retrieval_idx': -1}],
        [{**FIRST, 'code': A.rstrip()}],
        [{'id': 'x', 'query': '?', 'code_id': 1}],
        [{'id': 'x', 'query': '?'}],
        [{**FIRST, 'doc': ''}],
    ],
)
def test_ambiguous_or_invalid_labels(bundle: Bundle, rows: list[cosqa.JsonObject]) -> None:
    with pytest.raises(ValueError):
        cosqa.prepare(bundle.mapping, bundle.write('bad.json', rows), bundle.output, split='sample')
    assert not bundle.output.exists()


@pytest.mark.parametrize('data', [{A: 0, B: '0'}, [{'code': A, 'id': i} for i in range(2)]])
def test_duplicate_snippets(data: object) -> None:
    with pytest.raises(ValueError):
        cosqa.snippets(data)


def test_duplicate_json_keys(bundle: Bundle) -> None:
    bundle.mapping.write_text('{"same": 0, "same": 1}')
    with pytest.raises(ValueError, match='duplicate JSON'):
        bundle.prepare()


def test_jsonl_diagnostics_and_release_checks(bundle: Bundle) -> None:
    path = bundle.write('rows.jsonl', [{'id': 'a'}, None])
    with pytest.raises(ValueError, match=r'rows.jsonl:2: expected a JSON object'):
        list(cosqa.jsonl(path))
    bundle.prepare()
    files, queries, labels = cosqa.verify(bundle.output)
    splits: list[cosqa.Split] = ['dev', 'test']
    for split in splits:
        with pytest.raises(ValueError, match='unexpected'):
            cosqa.fingerprint(files, queries, labels, split)


@pytest.mark.parametrize('name', ['../escape.py', '/x.py', 'd/x.py', '.config', 'absent.py'])
def test_bad_manifest_never_writes_sources(bundle: Bundle, name: str) -> None:
    with pytest.raises(ValueError):
        bundle.prepare(manifest=bundle.write('manifest.json', {name: {'sha256': 'f' * 64}}))
    assert not bundle.output.exists()


def test_distinct_file_ranks_failures_and_cutoffs(bundle: Bundle) -> None:
    bundle.mapping = bundle.write('code.jsonl', [{'id': i, 'code': f'x = {i}'} for i in range(11)])
    ids = ['one', 'five', 'ten', 'eleven', 'miss', 'error', 'timeout']
    bundle.test = bundle.write('test.jsonl', [{'id': q, 'query': q, 'code_id': 0} for q in ids])
    bundle.prepare()
    files, _, labels = cosqa.verify(bundle.output)
    target = labels['one']
    others = sorted(set(files) - {target})
    absolute = str((bundle.output / 'corpus' / others[0]).resolve())
    repeated = ['./' + others[0], absolute] * 10
    predictions: list[cosqa.JsonObject] = [
        {'id': 'one', 'paths': [target]},
        {'id': 'five', 'paths': [*others[:4], target]},
        {'id': 'ten', 'paths': repeated + others[:9] + [target, target]},
        {'id': 'eleven', 'paths': [*others, target]},
        {'id': 'miss', 'paths': []},
        {'id': 'error', 'status': 'error'},
        {'id': 'timeout', 'status': 'timeout', 'paths': [target]},
    ]
    summary, rows = cosqa.score(bundle.output, reversed(predictions))
    assert [row.id for row in rows] == ids
    assert [row.rank for row in rows] == [1, 5, 10, 11, None, None, None]
    assert summary.dump() == {
        'n': 7,
        'errors': 2,
        'statuses': {'complete': 5, 'error': 1, 'timeout': 1},
        'hit1': 1 / 7,
        'hit5': 2 / 7,
        'hit10': 3 / 7,
        'hit100': 4 / 7,
        'mrr10': 1.3 / 7,
    }


def test_predictions_must_cover_every_id_and_only_real_files(bundle: Bundle) -> None:
    bundle.prepare()
    target = cosqa.verify(bundle.output)[2]['b']
    a: cosqa.JsonObject = {'id': 'a', 'paths': []}
    b: cosqa.JsonObject = {'id': 'b', 'paths': [target]}
    invalid: list[list[cosqa.JsonObject]] = [
        [a],
        [a, b, a],
        [a, b, {'id': 'z', 'paths': []}],
        [a, {**b, 'query': 'other'}],
        [a, {**b, 'query_sha256': 'f' * 64}],
        [a, {**b, 'status': 'typo'}],
        [a, {**b, 'paths': target}],
    ]
    for rows in invalid:
        with pytest.raises(ValueError):
            cosqa.score(bundle.output, rows)
    for bad in ('missing.py', 'other/' + target, '../' + target, str(bundle.root / target)):
        with pytest.raises(ValueError):
            cosqa.score(bundle.output, [a, {**b, 'paths': [target, bad]}])


def test_verify_rejects_changed_inputs_and_symlinks(bundle: Bundle) -> None:
    bundle.prepare()
    path = bundle.output / 'corpus' / '000000.py'
    for name in ('queries.jsonl', 'labels.json', 'manifest.json', 'receipt.json', path):
        file = bundle.output / name
        data = file.read_bytes()
        file.write_bytes(data.replace(b'Do nothing', b'Changed') if name == 'queries.jsonl' else b'{}')
        with pytest.raises(ValueError):
            cosqa.verify(bundle.output)
        file.write_bytes(data)
    extra = bundle.output / 'corpus' / 'config.txt'
    extra.write_text('extra')
    with pytest.raises(ValueError):
        cosqa.verify(bundle.output)
    extra.unlink()
    moved = path.rename(bundle.root / 'moved')
    path.symlink_to(moved)
    with pytest.raises(ValueError):
        cosqa.verify(bundle.output)


def test_latency_panel_selection_and_round_order() -> None:
    ids = [f'q{i}' for i in range(61)]
    chosen = cosqa.panel(reversed(ids))
    assert chosen[:4] == ['q60', 'q38', 'q18', 'q7']
    assert set(ids) - set(chosen) == {'q22'}
    for repeat, start in [(-1, 'q50'), (0, 'q32'), (5, 'q28')]:
        ordered = cosqa.panel(ids, repeat)
        assert ordered[0] == start
        assert sorted(ordered) == sorted(chosen)
    with pytest.raises(ValueError):
        cosqa.panel(ids, 6)


def test_cli_prepares_panels_and_scores(bundle: Bundle) -> None:
    runner = CliRunner()
    prepared = runner.invoke(cosqa.app, ['prepare', str(bundle.mapping), str(bundle.test), str(bundle.output)])
    assert prepared.exit_code == 2
    assert 'error: expected the 6,267 original snippets' in prepared.stderr
    args = ['prepare', str(bundle.mapping), str(bundle.test), str(bundle.output), '--split', 'sample']
    prepared = runner.invoke(cosqa.app, args)
    assert prepared.exit_code == 0
    receipt = json.loads(prepared.stdout)
    assert receipt == json.loads((bundle.output / 'receipt.json').read_text())
    panel = runner.invoke(cosqa.app, ['panel', str(bundle.output), '--repeat', '0'])
    assert panel.exit_code == 0
    assert sorted(panel.stdout.splitlines()) == [
        '{"id": "a", "query": "Do nothing"}',
        '{"id": "b", "query": "  Get \\u03b1?\\n"}',
    ]
    assert runner.invoke(cosqa.app, ['panel', str(bundle.output), '--repeat', '6']).exit_code == 2
    labels = cosqa.verify(bundle.output)[2]
    run = bundle.write('run.jsonl', [{'id': 'a', 'paths': [labels['a']]}, {'id': 'b', 'status': 'error'}])
    ranks = bundle.root / 'ranks.jsonl'
    scored = runner.invoke(cosqa.app, ['score', str(bundle.output), str(run), '--rows', str(ranks)])
    assert scored.exit_code == 0
    assert ranks.read_text() == (
        '{"id": "b", "status": "error", "rank": null}\n{"id": "a", "status": "complete", "rank": 1}\n'
    )
    summary = json.loads(scored.stdout)
    assert list(summary)[:3] == ['split', 'receipt_sha256', 'n']
    assert (summary['split'], summary['n'], summary['hit1']) == ('sample', 2, 0.5)
    assert runner.invoke(cosqa.app, ['-h']).exit_code == 0
