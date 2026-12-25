"""Prepare and score a local CoSQA retrieval split, using only the standard library.

    uv run --locked -m benchmarks.public.cosqa prepare code_idx_map.txt cosqa-retrieval-dev-500.json OUT --split dev
    uv run --locked -m benchmarks.public.cosqa score OUT RUN.jsonl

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
import json
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal, TypedDict

from benchmarks.common.data import decode, is_json_object, json_sha256, sha256

Split = Literal['dev', 'test', 'sample']
# Pins for the source ID to byte digest map and the development queries and
# answers. The test split has public text digests only for the latency panel.
CODE_MAP = 'fbed0c6e419c46ab5c245ae52d448711a3afb8fe33cb96823d13ad8e0339b21f'
DEV = '876d3807f883afd617ad594497f1a11d23ddbebe8940b288e78819ad3836ac0d'
QUERY_IDS = '9143060451147e0ac75c352733d98a3aadefd9e9ab9f0b5e758e6d2ff8cedc5d'
QUERY_ORDER = 'f86e190a471872fafd595fae967264f525e95ea13dcd3b2e5725c5935f85d74b'
PANEL_TEXT = '0af891373aae7bf7622d8430de01ba74fd5221b36afadd2287842eb706b294f6'
MANIFEST = '2ae7f6e62521e4e5a3f8f24b58fb94bf6f861450b992e199165e62731157f527'

JsonObject = dict[str, object]


class SnippetFile(TypedDict):
    sha256: str


# Snippet files by name. Other metadata from a supplied manifest is preserved.
Manifest = dict[str, SnippetFile]


class Receipt(TypedDict):
    split: Split
    files: int
    queries: int
    distinct_targets: int
    manifest_sha256: str
    queries_sha256: str
    labels_sha256: str
    matching_test_order: bool
    matching_manifest: bool


class Rank(TypedDict):
    id: str
    status: str
    rank: int | None


class RequiredSummary(TypedDict):
    n: int
    statuses: dict[str, int]
    errors: int
    mrr10: float


class Summary(RequiredSummary):
    hit1: float
    hit5: float
    hit10: float
    hit100: float


class Args(argparse.Namespace):
    command: Literal['prepare', 'panel', 'score']
    code_map: Path
    questions: Path
    output: Path
    manifest: Path | None
    order: Path | None
    split: Split
    repeat: int | None
    run: Path
    rows: Path | None


def unique(pairs: Iterable[tuple[str, object]]) -> JsonObject:
    obj: JsonObject = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def jsonl(path: Path) -> Iterator[JsonObject]:
    with path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row: object = json.loads(line, object_pairs_hook=unique)
                if not is_json_object(row):
                    raise ValueError('expected a JSON object')
            except ValueError as error:
                raise ValueError(f'{path}:{number}: {error}') from error
            yield row


def read(path: Path) -> object:
    """Read either format, rejecting repeated keys that json.loads would silently merge."""
    if path.suffix == '.jsonl':
        return list(jsonl(path))
    value: object = json.loads(path.read_bytes(), object_pairs_hook=unique)
    return value


def text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or '\0' in value:
        raise ValueError('expected nonempty text')
    return value


def snippet_id(value: object) -> str:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else text(value)


def snippets(data: object) -> tuple[dict[str, bytes], dict[str, str]]:
    """Return the source bytes by digest and the digests by snippet ID."""
    if isinstance(data, dict):
        data = [{'code': code, 'id': ident} for code, ident in data.items()]
    rows = decode(list[JsonObject], data, 'snippet map')
    if not rows:
        raise ValueError('empty snippet map')
    sources: dict[str, bytes] = {}
    ids: dict[str, str] = {}
    for row in rows:
        ident = snippet_id(row['id'])
        source = text(row['code']).encode()
        key = sha256(source)
        if ident in ids or key in sources:
            raise ValueError('duplicate snippet ID or source')
        sources[key] = source
        ids[ident] = key
    return sources, ids


def filenames(manifest: Manifest) -> dict[str, str]:
    """One ordinary file per distinct snippet. Never use an input path as a directory."""
    if not manifest:
        raise ValueError('expected a nonempty file manifest')
    names: dict[str, str] = {}
    for path, meta in manifest.items():
        if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*\.py', path):
            raise ValueError(f'invalid snippet filename {path!r}')
        key = meta['sha256']
        if key in names or not re.fullmatch('[0-9a-f]{64}', key):
            raise ValueError('duplicate or invalid source digest')
        names[key] = path
    return names


def questions(data: object, ids: Mapping[str, str], names: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Return the query text and the target filename for each question ID."""
    rows = decode(list[JsonObject], data, 'questions')
    if not rows:
        raise ValueError('expected a nonempty list of questions')
    queries: dict[str, str] = {}
    labels: dict[str, str] = {}
    for row in rows:
        ident = text(row.get('id', row.get('idx')))
        query = text(row.get('query', row.get('doc')))
        if row.get('idx', ident) != ident or row.get('doc', query) != query:
            raise ValueError(f'conflicting question fields for {ident}')
        if ident in queries:
            raise ValueError(f'duplicate query ID {ident!r}')
        if 'label' in row and (type(row['label']) is not int or row['label'] != 1):
            raise ValueError(f'expected one positive label for {ident}')
        targets: set[str | None] = set()
        if 'code' in row:
            targets.add(sha256(text(row['code'])))
        if 'retrieval_idx' in row:
            index = decode(int, row['retrieval_idx'], 'retrieval_idx')
            if index < 0:
                raise ValueError(f'invalid retrieval index for {ident}')
            targets.add(ids.get(str(index)))
        if 'code_id' in row:
            targets.add(ids.get(snippet_id(row['code_id'])))
        target = targets.pop() if len(targets) == 1 else None
        if target is None or target not in names:
            raise ValueError(f'missing, unknown or conflicting label for {ident}')
        queries[ident] = query
        labels[ident] = names[target]
    return queries, labels


def panel(queries: Iterable[str], repeat: int | None = None) -> list[str]:
    """Select by ID alone. Round -1 is preparation, rounds 0 through 5 are warm."""
    selected = sorted(queries, key=sha256)[:60]
    if repeat is None:
        return selected
    if repeat not in range(-1, 6):
        raise ValueError('expected a repeat in -1..5')
    return sorted(selected, key=lambda q: sha256(f'{repeat}/{q}'))


def fingerprint(manifest: Manifest, queries: Mapping[str, str], labels: Mapping[str, str], split: Split) -> Receipt:
    """Hash the prepared inputs and compare them with the pins for their split."""

    def sequence(items: Iterable[str]) -> str:
        return sha256('\n'.join(items))

    manifest_hash = json_sha256(manifest)
    if split == 'test':
        sample = sequence(sha256(queries[q]) for q in panel(queries))
        if len(queries) != 500 or sequence(sorted(queries)) != QUERY_IDS or sample != PANEL_TEXT:
            raise ValueError('unexpected test IDs or latency queries')
    elif split == 'dev':
        answers = {q: [queries[q], manifest[labels[q]]['sha256']] for q in queries}
        if json_sha256(answers) != DEV:
            raise ValueError('unexpected development questions or answers')
    return {
        'split': split,
        'files': len(manifest),
        'queries': len(queries),
        'distinct_targets': len(set(labels.values())),
        'manifest_sha256': manifest_hash,
        'queries_sha256': json_sha256(list(queries.items())),
        'labels_sha256': json_sha256(labels),
        'matching_test_order': sequence(queries) == QUERY_ORDER,
        'matching_manifest': manifest_hash == MANIFEST,
    }


def prepare(
    code_map: Path,
    test: Path,
    output: Path,
    *,
    manifest: Path | None = None,
    order: Sequence[str] | None = None,
    split: Split = 'test',
) -> Receipt:
    sources, ids = snippets(read(code_map))
    if split != 'sample' and (len(sources) != 6267 or json_sha256(ids) != CODE_MAP):
        raise ValueError('expected the 6,267 original snippets (use --split sample for fixtures)')
    files = (
        decode(Manifest, read(manifest), 'manifest')
        if manifest is not None
        else {f'{i:06}.py': SnippetFile(sha256=key) for i, key in enumerate(sorted(sources))}
    )
    names = filenames(files)
    if names.keys() != sources.keys():
        raise ValueError('manifest and code map disagree')
    queries, labels = questions(read(test), ids, names)
    if order is not None:
        if len(order) != len(queries) or set(order) != queries.keys():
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


def write_bundle(
    output: Path,
    names: Mapping[str, str],
    sources: Mapping[str, bytes],
    queries: Mapping[str, str],
    files: Manifest,
    labels: Mapping[str, str],
    receipt: Receipt,
) -> None:
    corpus = output / 'corpus'
    corpus.mkdir()
    for key, name in names.items():
        with (corpus / name).open('xb') as stream:
            stream.write(sources[key])
    with (output / 'queries.jsonl').open('w', encoding='utf8') as stream:
        for ident, query in queries.items():
            print(json.dumps({'id': ident, 'query': query}), file=stream)
    for name, data in [('manifest', files), ('labels', labels), ('receipt', receipt)]:
        (output / f'{name}.json').write_text(json.dumps(data) + '\n', encoding='utf8')


def verify(output: Path) -> tuple[Manifest, dict[str, str], dict[str, str]]:
    """Reload a prepared bundle and require that nothing changed since its receipt."""
    manifest = decode(Manifest, read(output / 'manifest.json'), 'manifest')
    names = filenames(manifest)
    corpus = output / 'corpus'
    if corpus.is_symlink() or {p.name for p in corpus.iterdir()} != manifest.keys():
        raise ValueError('corpus file list changed')
    for key, name in names.items():
        path = corpus / name
        if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()) != key:
            raise ValueError(f'snippet changed: {name}')
    rows = list(jsonl(output / 'queries.jsonl'))
    if any(set(row) != {'id', 'query'} for row in rows):
        raise ValueError('unexpected query fields')
    queries = {text(row['id']): text(row['query']) for row in rows}
    labels = decode(dict[str, str], read(output / 'labels.json'), 'labels')
    receipt = decode(Receipt, read(output / 'receipt.json'), 'receipt')
    if (
        len(rows) != len(queries)
        or queries.keys() != labels.keys()
        or not set(labels.values()) <= manifest.keys()
        or fingerprint(manifest, queries, labels, receipt['split']) != receipt
    ):
        raise ValueError('prepared inputs changed')
    return manifest, queries, labels


def rank(paths: object, target: str, files: Manifest, corpus: Path) -> int | None:
    """Rank distinct files in their first-seen order, checking the entire output."""
    seen: set[str] = set()
    first = None
    for raw in decode(list[str], paths, 'paths'):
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


def score(output: Path, predictions: Iterable[JsonObject]) -> tuple[Summary, list[Rank]]:
    files, queries, labels = verify(output)
    corpus = (output / 'corpus').resolve()
    results: dict[str, Rank] = {}
    for row in predictions:
        ident = text(row['id'])
        if ident in results or ident not in queries:
            raise ValueError(f'duplicate or unknown prediction ID {ident!r}')
        if row.get('query', queries[ident]) != queries[ident] or (
            'query_sha256' in row and row['query_sha256'] != sha256(queries[ident])
        ):
            raise ValueError(f'changed query for {ident}')
        status = text(row.get('status', 'complete'))
        if status not in ('complete', 'error', 'timeout'):
            raise ValueError(f'unknown status for {ident}')
        paths = row['paths'] if status == 'complete' else row.get('paths', [])
        position = rank(paths, labels[ident], files, corpus)
        results[ident] = Rank(id=ident, status=status, rank=position if status == 'complete' else None)
    if results.keys() != queries.keys():
        raise ValueError('missing predictions, use explicit error rows for failed searches')
    rows = [results[ident] for ident in queries]
    ranks = [row['rank'] for row in rows if row['rank'] is not None]
    statuses = Counter(row['status'] for row in rows)
    n = len(rows)

    def hit(k: int) -> float:
        return sum(r <= k for r in ranks) / n

    return Summary(
        n=n,
        statuses=dict(statuses),
        errors=n - statuses['complete'],
        mrr10=sum(1 / r for r in ranks if r <= 10) / n,
        hit1=hit(1),
        hit5=hit(5),
        hit10=hit(10),
        hit100=hit(100),
    ), rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    args = parser.parse_args(namespace=Args())
    try:
        if args.command == 'prepare':
            order = decode(list[str], read(args.order), 'order') if args.order else None
            print(
                json.dumps(
                    prepare(
                        args.code_map,
                        args.questions,
                        args.output,
                        manifest=args.manifest,
                        order=order,
                        split=args.split,
                    )
                )
            )
        elif args.command == 'panel':
            _, queries, _ = verify(args.output)
            for ident in panel(queries, args.repeat):
                print(json.dumps({'id': ident, 'query': queries[ident]}))
        else:
            summary, rows = score(args.output, jsonl(args.run))
            if args.rows:
                with args.rows.open('x', encoding='utf8') as stream:
                    for row in rows:
                        print(json.dumps(row), file=stream)
            receipt = decode(Receipt, read(args.output / 'receipt.json'), 'receipt')
            print(json.dumps(dict(split=receipt['split'], receipt_sha256=json_sha256(receipt), **summary)))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
