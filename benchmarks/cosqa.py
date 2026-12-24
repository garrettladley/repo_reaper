#!/usr/bin/env python3
"""Prepare and score a local CoSQA retrieval split, using only the standard library.

    python3 -B benchmarks/cosqa.py prepare code_idx_map.txt cosqa-retrieval-dev-500.json OUT --split dev
    python3 -B benchmarks/cosqa.py score OUT RUN.jsonl

The map is a JSON object from raw code to snippet ID. The query array supplies
idx, doc, code, retrieval_idx and label=1. Equivalent .jsonl files use {id, code}
and {id, query, code_id}. The default split is test. Use --split sample for fixtures.

Search only OUT/corpus. Pass query text from OUT/queries.jsonl unchanged.
Return one {id, paths} JSON object per query, in any query order. Paths are
ordered filenames, with duplicates allowed. Use {id, status: "error", paths: []}
for failed searches. Missing or duplicate IDs invalidate a run. Only final
file ranks are scored. Validate any excerpts against source before converting
native output to paths. Save per-query ranks with score --rows RANKS.jsonl.

The original filename assignment is unavailable. Supply --manifest with a
JSON object mapping filenames to {sha256, ...} to recover a specific layout.
Otherwise filenames follow source digest order, independent of labels. Keep
the supplied query order or pass --order with a JSON array of all query IDs.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile


# Pins for the source ID to byte digest map and the development queries and
# answers. The test split has public text digests only for the latency panel.
CODE_MAP = 'fbed0c6e419c46ab5c245ae52d448711a3afb8fe33cb96823d13ad8e0339b21f'
DEV = '876d3807f883afd617ad594497f1a11d23ddbebe8940b288e78819ad3836ac0d'
QUERY_IDS = '9143060451147e0ac75c352733d98a3aadefd9e9ab9f0b5e758e6d2ff8cedc5d'
QUERY_ORDER = 'f86e190a471872fafd595fae967264f525e95ea13dcd3b2e5725c5935f85d74b'
PANEL_TEXT = '0af891373aae7bf7622d8430de01ba74fd5221b36afadd2287842eb706b294f6'
MANIFEST = '2ae7f6e62521e4e5a3f8f24b58fb94bf6f861450b992e199165e62731157f527'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return digest(json.dumps(data, sort_keys=True).encode())


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def jsonl(path):
    with path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique)
                if not isinstance(row, dict):
                    raise ValueError('expected a JSON object')
            except ValueError as error:
                raise ValueError(f'{path}:{number}: {error}') from error
            yield row


def read(path):
    if path.suffix == '.jsonl':
        return list(jsonl(path))
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def text(value):
    if not isinstance(value, str) or not value.strip() or '\0' in value:
        raise ValueError('expected nonempty text')
    return value


def snippet_id(value):
    return str(value) if type(value) is int else text(value)


def snippets(data):
    if isinstance(data, dict):
        data = [dict(code=code, id=ident) for code, ident in data.items()]
    if not isinstance(data, list) or not data:
        raise ValueError('empty or invalid snippet map')
    sources, ids = {}, {}
    for row in data:
        ident = snippet_id(row['id'])
        source = text(row['code']).encode()
        key = digest(source)
        if ident in ids or key in sources:
            raise ValueError('duplicate snippet ID or source')
        sources[key] = source
        ids[ident] = key
    return sources, ids


def filenames(manifest):
    """One ordinary file per distinct snippet. Never use an input path as a directory."""
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError('expected a nonempty file manifest')
    names = {}
    for path, meta in manifest.items():
        if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*\.py', path):
            raise ValueError(f'invalid snippet filename {path!r}')
        key = text(meta['sha256'])
        if key in names or not re.fullmatch('[0-9a-f]{64}', key):
            raise ValueError('duplicate or invalid source digest')
        names[key] = path
    return names


def questions(rows, ids, names):
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected a nonempty list of questions')
    queries, labels = {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('expected a question object')
        ident = text(row.get('id', row.get('idx')))
        query = text(row.get('query', row.get('doc')))
        if row.get('idx', ident) != ident or row.get('doc', query) != query:
            raise ValueError(f'conflicting question fields for {ident}')
        if ident in queries:
            raise ValueError(f'duplicate query ID {ident!r}')
        if 'label' in row and (type(row['label']) is not int or row['label'] != 1):
            raise ValueError(f'expected one positive label for {ident}')
        targets = set()
        if 'code' in row:
            targets.add(digest(text(row['code']).encode()))
        if 'retrieval_idx' in row:
            if type(row['retrieval_idx']) is not int or row['retrieval_idx'] < 0:
                raise ValueError(f'invalid retrieval index for {ident}')
            targets.add(ids.get(str(row['retrieval_idx'])))
        if 'code_id' in row:
            targets.add(ids.get(snippet_id(row['code_id'])))
        if len(targets) != 1 or not targets <= names.keys():
            raise ValueError(f'missing, unknown or conflicting label for {ident}')
        queries[ident] = query
        labels[ident] = names[targets.pop()]
    return queries, labels


def panel(queries, repeat=None):
    """Select by ID alone. Round -1 is preparation, rounds 0 through 5 are warm."""
    selected = sorted(queries, key=lambda q: digest(q.encode()))[:60]
    if repeat is None:
        return selected
    if repeat not in range(-1, 6):
        raise ValueError('expected a repeat in -1..5')
    return sorted(selected, key=lambda q: digest(f'{repeat}/{q}'.encode()))


def fingerprint(manifest, queries, labels, split):
    def sequence(items):
        return digest('\n'.join(items).encode())

    manifest_hash = canonical(manifest)
    if split == 'test':
        sample = sequence(digest(queries[q].encode()) for q in panel(queries))
        if len(queries) != 500 or sequence(sorted(queries)) != QUERY_IDS or sample != PANEL_TEXT:
            raise ValueError('unexpected test IDs or latency queries')
    elif split == 'dev':
        answers = {q: [queries[q], manifest[labels[q]]['sha256']] for q in queries}
        if canonical(answers) != DEV:
            raise ValueError('unexpected development questions or answers')
    elif split != 'sample':
        raise ValueError('unknown split')
    return dict(split=split, files=len(manifest), queries=len(queries),
                distinct_targets=len(set(labels.values())), manifest_sha256=manifest_hash,
                queries_sha256=canonical(list(queries.items())), labels_sha256=canonical(labels),
                matching_test_order=sequence(queries) == QUERY_ORDER,
                matching_manifest=manifest_hash == MANIFEST)


def prepare(code_map, test, output, *, manifest=None, order=None, split='test'):
    sources, ids = snippets(read(code_map))
    if split != 'sample' and (len(sources) != 6267 or canonical(ids) != CODE_MAP):
        raise ValueError('expected the 6,267 original snippets (use --split sample for fixtures)')
    files = (read(manifest) if manifest is not None else
             {f'{i:06}.py': dict(sha256=key) for i, key in enumerate(sorted(sources))})
    names = filenames(files)
    if names.keys() != sources.keys():
        raise ValueError('manifest and code map disagree')
    queries, labels = questions(read(test), ids, names)
    if order is not None:
        if not isinstance(order, list) or len(order) != len(queries) or set(order) != queries.keys():
            raise ValueError('order must contain each query ID once')
        queries = {q: queries[q] for q in order}
    receipt = fingerprint(files, queries, labels, split)
    if output.exists():
        raise FileExistsError(f'output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        write_bundle(stage, names, sources, queries, files, labels, receipt)
        stage.rename(output)
    return receipt


def write_bundle(output, names, sources, queries, files, labels, receipt):
    corpus = output / 'corpus'
    corpus.mkdir()
    for key, name in names.items():
        with (corpus / name).open('xb') as stream:
            stream.write(sources[key])
    with (output / 'queries.jsonl').open('w', encoding='utf8') as stream:
        for ident, query in queries.items():
            print(json.dumps(dict(id=ident, query=query)), file=stream)
    for name, data in [('manifest', files), ('labels', labels), ('receipt', receipt)]:
        (output / f'{name}.json').write_text(json.dumps(data) + '\n', encoding='utf8')


def verify(output):
    manifest = read(output / 'manifest.json')
    names = filenames(manifest)
    corpus = output / 'corpus'
    if corpus.is_symlink() or {p.name for p in corpus.iterdir()} != manifest.keys():
        raise ValueError('corpus file list changed')
    for key, name in names.items():
        path = corpus / name
        if path.is_symlink() or not path.is_file() or digest(path.read_bytes()) != key:
            raise ValueError(f'snippet changed: {name}')
    rows = read(output / 'queries.jsonl')
    if any(set(row) != {'id', 'query'} for row in rows):
        raise ValueError('unexpected query fields')
    queries = {text(row['id']): text(row['query']) for row in rows}
    labels = read(output / 'labels.json')
    receipt = read(output / 'receipt.json')
    if (not isinstance(receipt, dict) or not isinstance(labels, dict)
            or len(rows) != len(queries) or queries.keys() != labels.keys()
            or not set(labels.values()) <= manifest.keys()
            or fingerprint(manifest, queries, labels, receipt.get('split')) != receipt):
        raise ValueError('prepared inputs changed')
    return manifest, queries, labels


def rank(paths, target, files, corpus):
    """Rank distinct files in their first-seen order, checking the entire output."""
    if not isinstance(paths, list):
        raise ValueError('expected an array of ranked paths')
    seen = set()
    first = None
    for raw in paths:
        name = text(raw).removeprefix('./')
        if name.startswith('/'):
            name = str(Path(name).relative_to(corpus))
        if name not in files:
            raise ValueError(f'out-of-corpus result {raw!r}')
        if name not in seen:
            seen.add(name)
            if name == target:
                first = len(seen)
    return first


def score(output, predictions):
    files, queries, labels = verify(output)
    corpus = (output / 'corpus').resolve()
    results = {}
    for row in predictions:
        ident = text(row['id'])
        if ident in results or ident not in queries:
            raise ValueError(f'duplicate or unknown prediction ID {ident!r}')
        if (row.get('query', queries[ident]) != queries[ident]
                or 'query_sha256' in row and row['query_sha256'] != digest(queries[ident].encode())):
            raise ValueError(f'changed query for {ident}')
        status = row.get('status', 'complete')
        if status not in ('complete', 'error', 'timeout'):
            raise ValueError(f'unknown status for {ident}')
        paths = row['paths'] if status == 'complete' else row.get('paths', [])
        position = rank(paths, labels[ident], files, corpus)
        results[ident] = dict(id=ident, status=status, rank=position if status == 'complete' else None)
    if results.keys() != queries.keys():
        raise ValueError('missing predictions, use explicit error rows for failed searches')
    rows = [results[ident] for ident in queries]
    ranks = [row['rank'] for row in rows if row['rank'] is not None]
    statuses = Counter(row['status'] for row in rows)
    n = len(rows)
    summary = dict(n=n, statuses=dict(statuses), errors=n - statuses['complete'],
                   mrr10=sum(1 / r for r in ranks if r <= 10) / n)
    for k in (1, 5, 10, 100):
        summary[f'hit{k}'] = sum(r <= k for r in ranks) / n
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare')
    build.add_argument('code_map', type=Path)
    build.add_argument('questions', type=Path)
    build.add_argument('output', type=Path)
    build.add_argument('--manifest', type=Path, help='original filename to snippet hash mapping')
    build.add_argument('--order', type=Path, help='JSON array of query IDs in run order')
    build.add_argument('--split', choices=('dev', 'test', 'sample'), default='test')
    subset = commands.add_parser('panel', help='emit the latency queries as JSONL')
    subset.add_argument('output', type=Path)
    subset.add_argument('--repeat', type=int, choices=range(-1, 6))
    evaluate = commands.add_parser('score')
    evaluate.add_argument('output', type=Path)
    evaluate.add_argument('run', type=Path, help='predictions in JSONL')
    evaluate.add_argument('--rows', type=Path, help='save per-query ranks in JSONL')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            order = read(args.order) if args.order else None
            print(json.dumps(prepare(args.code_map, args.questions, args.output, manifest=args.manifest,
                                     order=order, split=args.split)))
        elif args.command == 'panel':
            _, queries, _ = verify(args.output)
            for ident in panel(queries, args.repeat):
                print(json.dumps(dict(id=ident, query=queries[ident])))
        else:
            summary, rows = score(args.output, jsonl(args.run))
            if args.rows:
                with args.rows.open('x', encoding='utf8') as stream:
                    for row in rows:
                        print(json.dumps(row), file=stream)
            receipt = read(args.output / 'receipt.json')
            print(json.dumps(dict(split=receipt['split'], receipt_sha256=canonical(receipt), **summary)))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
