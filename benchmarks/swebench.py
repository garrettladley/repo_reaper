#!/usr/bin/env python3
"""Local issue-to-code retrieval. No builds, installs or tests in the target repositories."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import agent
import task_sources
import trajectories
from issues import ripgrep, searches, targets
from passages import attach, budget_args

DATASETS = {
    'verified': ('princeton-nlp/SWE-bench_Verified',
                 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a',
                 'a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd'),
    'multi': ('SWE-bench/SWE-bench_Multilingual',
              '846e647b9f33c0b51b739d005d13d85493c9af09',
              '92abca7cb527b41a9f66d03a26ce441ff7319e3a49f985998fd56be4bb9b08b2'),
}
PER_REPO = 6
MAX_BYTES = 1024 * 1024
CORPUS_POLICY = 'isolated-text-v1'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def split(repo):
    return 'dev' if int(digest(repo), 16) % 3 == 0 else 'test'


def cohort(group, sample):
    ordered = sorted(group, key=lambda row: digest(row[1]))
    if len({row[1] for row in ordered}) != len(ordered):
        raise ValueError('duplicate issue identifier')
    if sample == 'balanced':
        return ordered[:PER_REPO]
    if sample == 'remaining':
        return ordered[PER_REPO:]
    if sample == 'all':
        return ordered
    raise ValueError('unknown sampling rule')


def cases(cache, fetch=False, sample='balanced', suite='swe'):
    if suite != 'swe':
        excluded = {row['repo'].lower() for row in cases(cache, fetch, 'all')}
        yield from task_sources.extra(cache, fetch, sample, excluded, suite)
        return
    import duckdb

    with duckdb.connect(config={'threads': 1}) as db:
        for name, (dataset, revision, checksum) in DATASETS.items():
            parquet = cache / (name + '.parquet')
            if fetch and not parquet.exists():
                url = f'https://huggingface.co/datasets/{dataset}/resolve/{revision}/data/test-00000-of-00001.parquet'
                subprocess.run(['curl', '-fsSL', '--retry', '3', url, '-o', parquet], check=True)
            if hashlib.sha256(parquet.read_bytes()).hexdigest() != checksum:
                raise ValueError(f'unexpected dataset hash for {parquet}')
            rows = db.execute('SELECT repo, instance_id, base_commit, problem_statement, patch '
                              'FROM read_parquet(?) ORDER BY repo, instance_id', [str(parquet)]).fetchall()
            for repo, group in itertools.groupby(rows, key=lambda row: row[0]):
                for _, ident, base, issue, patch in cohort(group, sample):
                    if not re.fullmatch(r'[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+', repo) or not re.fullmatch('[0-9a-f]{40}', base):
                        raise ValueError('invalid repository or base revision')
                    yield dict(dataset=name, repo=repo, id=ident, base=base, issue=issue, patch=patch)


def git_dir(cache, repo):
    return cache / 'sources' / (repo.replace('/', '__') + '.git')


def fetch_bases(cache, repo, tasks):
    dest = git_dir(cache, repo)
    if not dest.exists():
        subprocess.run(['git', 'init', '--bare', '-q', dest], check=True)
    git = ['git', '-C', dest]
    known = subprocess.check_output([*git, 'for-each-ref', '--format=%(objectname)', 'refs/tasks/'],
                                    text=True).splitlines()
    missing = sorted({task['base'] for task in tasks}.difference(known))
    if not missing:
        return
    source = task_sources.MIRRORS.get(repo, repo)
    print(f'{repo}: fetching {len(missing)} base revisions', file=sys.stderr, flush=True)
    subprocess.run([*git, '-c', 'fetch.fsckObjects=true', '-c', 'pack.threads=2', 'fetch',
                    '-q', '--depth=1', '--no-tags', '--no-recurse-submodules',
                    f'https://github.com/{source}.git',
                    *(f'{sha}:refs/tasks/{sha}' for sha in missing)],
                   check=True, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})


def materialize(repo, base, root):
    """Write regular UTF-8 source blobs without checkout filters, links or executable bits."""
    git = ['git', '-C', repo]
    tree = subprocess.check_output([*git, 'ls-tree', '-rlz', base])
    count = size = 0
    with subprocess.Popen([*git, 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        for entry in tree.split(b'\0'):
            if not entry:
                continue
            meta, path = entry.split(b'\t', 1)
            mode, kind, sha, length = meta.split()
            if kind != b'blob' or mode not in (b'100644', b'100755') or int(length) > MAX_BYTES:
                continue
            try:
                relative = path.decode('utf8')
            except UnicodeDecodeError:
                continue
            if any(part.lower() in ('', '.', '..', '.git') for part in relative.split('/')):
                raise ValueError('invalid tree entry')
            reader.stdin.write(sha + b'\n')
            reader.stdin.flush()
            if reader.stdout.readline().split() != [sha, kind, length]:
                raise ValueError('unexpected blob header')
            data = reader.stdout.read(int(length))
            if len(data) != int(length) or reader.stdout.read(1) != b'\n':
                raise ValueError('incomplete blob')
            if b'\0' in data:
                continue
            try:
                data.decode('utf8')
            except UnicodeDecodeError:
                continue
            if Path(relative).name in {'.gitignore', '.ignore', '.rgignore'}:
                continue
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as file:
                file.write(data)
            count += 1
            size += len(data)
        reader.stdin.close()
        if reader.wait() != 0:
            raise RuntimeError('git cat-file failed')
    return count, size


def task_dir(cache, task):
    return cache / f'trees-{MAX_BYTES}' / task['base']


def prepare(cache, task, dest=None):
    dest = dest or task_dir(cache, task)
    root = dest / 'tree'
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            staging = Path(work)
            (staging / 'tree').mkdir()
            count, size = materialize(git_dir(cache, task['repo']), task['base'], staging / 'tree')
            (staging / 'size.json').write_text(json.dumps({'files': count, 'bytes': size}))
            staging.rename(dest)
    queries, literals = searches(task['issue'])
    candidates = ripgrep(root, literals)
    labels = task['evidence'] if 'evidence' in task else targets(task['patch'])
    data = dict(queries=queries, literals=literals, relevant=labels, rg=candidates[:10],
                candidates=len(candidates), candidate_hits=len(set(candidates) & labels.keys()),
                missing=sorted(path for path in labels if not (root / path).is_file()),
                **json.loads((dest / 'size.json').read_text()))
    if not labels:
        raise ValueError(f"no pre-existing patch targets for {task['id']}")
    (dest / f"{task['id']}.json").write_text(json.dumps(data))
    print(task['id'], data['files'], data['bytes'], 'excluded targets:', data['missing'], flush=True)


@contextmanager
def evaluation_tree(cache, task, transient):
    """Reuse a prepared input or materialize one private revision for all variants."""
    dest = task_dir(cache, task)
    if not transient or (dest / f"{task['id']}.json").is_file():
        yield dest
        return
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        dest = Path(temporary) / task['base']
        prepare(cache, task, dest)
        yield dest


def session(cache, task, strategy, binary, timeout, formats=False):
    queries, literals = searches(task['issue'], formats=formats)
    elapsed = 0.0
    if strategy == 'recorded':
        literals = trajectories.probes(trajectories.checked(cache, task['id']))
        inputs = dict(issue=task['issue'], probes=strategy, literals=literals,
                      source=trajectories.DIGESTS[task['id']])
    elif strategy == 'suggested':
        start = time.perf_counter()
        literals = agent.suggest(binary, task['issue'], timeout)
        elapsed = time.perf_counter() - start
        inputs = dict(issue=task['issue'], probes=strategy, literals=literals)
    else:
        inputs = queries
    return literals, digest(json.dumps(inputs, sort_keys=True)), elapsed


def isolated_environment(dest):
    """Stop ancestor Git discovery outside the input and suppress global excludes."""
    # Older binaries always enable Git ignores in evaluation mode, even
    # with the flag disabled. An empty sibling of tree is a walk boundary.
    boundary = (dest / '.git').absolute()
    boundary.mkdir(exist_ok=True)
    if boundary.is_symlink() or any(boundary.iterdir()):
        raise ValueError('expected an empty benchmark boundary')
    return {**os.environ, 'HOME': str(boundary), 'XDG_CONFIG_HOME': str(boundary)}


def direct_probes(root, selection):
    """Run the candidate-count baseline once for the shared set of arguments."""
    words, fingerprint, elapsed = selection
    paths = ripgrep(root, words) if words else []
    return dict(queries=dict(first_probe=words[0] if words else '', literals=' '.join(words)),
                query_hash=fingerprint, suggest_seconds=elapsed, literals=words,
                probe_count=len(words), rg=paths[:10], candidates=len(paths), pool=set(paths))


def evaluate(cache, task, binary, algo, timeout, lines=None, pipeline=False, strategy='fixed',
             transport='lines', context_lines=None, dest=None, selection=None, formats=False):
    dest = dest or task_dir(cache, task)
    data = json.loads((dest / f"{task['id']}.json").read_text())
    if 'language' in task:
        data['language'] = task['language']
    if 'evidence' in task and data['relevant'] != task['evidence']:
        raise ValueError('prepared evidence differs from pinned input')
    if 'issue' in task and data['queries']['issue'] != task['issue']:
        raise ValueError('prepared issue differs from pinned input')
    if formats:
        if searches(task['issue']) != (data['queries'], data['literals']):
            raise ValueError('prepared queries differ from pinned input')
        data['queries'], _ = searches(task['issue'], formats=True)
    if pipeline or strategy != 'fixed':
        data['issue_hash'] = digest(task['issue'])
        data['probes'] = strategy
    if pipeline:
        words, fingerprint, elapsed = session(cache, task, strategy, binary, timeout)
        data.update(literals=words, query_hash=fingerprint, suggest_seconds=elapsed)
        agent.evaluate(cache, dest / 'tree', task, data, binary, algo, timeout, lines, transport,
                       context_lines)
        data['seconds'] += elapsed
        data.pop('queries')
        data.pop('literals')
        data.pop('rg')
        return {**{k: task[k] for k in ('id', 'repo', 'base', 'dataset')}, **data}
    if strategy != 'fixed':
        # Search the whole repository with just the arguments. The issue
        # is used only for probe selection, never supplied to the scorer.
        data.update(selection)
        data['candidate_hits'] = len(data.pop('pool') & data['relevant'].keys())
    # Do not expose the patch, changed paths or hunk lines to the ranker.
    request = {
        'local_root': str((dest / 'tree').resolve()),
        'examples': [{'query': query, 'query_shape': 'conceptual', 'narrative': '', 'results': []}
                     for query in data['queries'].values()],
    }
    with tempfile.NamedTemporaryFile(mode='w', dir=cache) as payload:
        json.dump(request, payload)
        payload.flush()
        args = [binary, '--evaluate', '--eval-data', payload.name, '--eval-format', 'json',
                '--top-n', '10', '--respect-gitignore', 'false']
        if lines or context_lines:
            args += ['--eval-passages', *budget_args(lines, context_lines)]
        if algo:
            args += ['--ranking-algorithm', algo]
        env = isolated_environment(dest)
        start = time.perf_counter()
        output = subprocess.check_output(args, timeout=timeout, env=env)
        elapsed = time.perf_counter() - start
    report = json.loads(output)
    if 'corpus' in report:
        coverage = report['corpus']
        if (coverage['indexed_documents'] != data['files'] or coverage['skipped_documents'] != 0
                or coverage['respect_gitignore'] is not False):
            raise ValueError(f"unexpected corpus coverage for {task['id']}")
        data['checked_count'] = True
    results = report['file_retrieval']['queries']
    if [r['query'] for r in results] != list(data['queries'].values()):
        raise ValueError('query count or order changed')
    ranked = {key: r['retrieved_docs'] for key, r in zip(data['queries'], results)}
    ranked['rg'] = data.pop('rg')
    for paths in ranked.values():
        if len(set(paths)) != len(paths) or len(paths) > 10:
            raise ValueError('duplicate paths or cutoff exceeded')
    if lines or context_lines:
        attach(report['passages'], ranked, dest / 'tree', data, task, lines, context_lines)
    queries = data.pop('queries')
    if strategy == 'fixed':
        data['query_hash'] = digest(json.dumps(queries, sort_keys=True))
    elif not data['probe_count'] and any(ranked.values()):
        raise ValueError('a session with no probes must be a miss')
    data.pop('literals')
    return {**{k: task[k] for k in ('id', 'repo', 'base', 'dataset')}, **data,
            'seconds': elapsed, 'ranked': ranked}


def open_run(args, selected, streams):
    if not args.output:
        raise ValueError('--output is required for run')
    tag = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    previous = {}
    if args.resume and args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            if (row['binary'], row['algo'], row['split']) != (tag, args.algo, args.split):
                raise ValueError('resume requires the same binary, algorithm and split')
            if row.get('mode', 'run') != args.action:
                raise ValueError('different evaluation mode')
            if args.action == 'run' and row.get('corpus_policy') != CORPUS_POLICY:
                raise ValueError('different corpus policy, use a fresh output')
            if row.get('probes', 'fixed') != args.probes:
                raise ValueError('different agent probe strategy')
            if row.get('transport', 'lines') != args.transport:
                raise ValueError('different agent input format')
            if row.get('lines') != args.lines or row.get('context_lines') != args.context_lines:
                raise ValueError('different passage budget')
            if row['id'] in previous:
                raise ValueError('duplicate task in previous run')
            previous[row['id']] = row
        if not previous.keys() <= {task['id'] for task in selected}:
            raise ValueError('incompatible task list')
    output = streams.enter_context(args.output.open('a' if args.resume else 'x'))
    return args, tag, previous, output


def run(args, selected):
    jobs = [args]
    if args.reference:
        binary, output = args.reference
        if not args.output or output.resolve() == args.output.resolve():
            raise ValueError('reference and candidate require distinct outputs')
        ref = argparse.Namespace(**vars(args))
        ref.binary, ref.output = binary, output
        ref.algo = ref.lines = ref.context_lines = None
        jobs.append(ref)
    for job in jobs:
        if job.output and not job.resume and job.output.exists():
            raise FileExistsError(job.output)
    with ExitStack() as streams:
        runs = [open_run(job, selected, streams) for job in jobs]
        for turn, task in enumerate(selected):
            pending = []
            # A paired direct run shares one selector, even if the reference
            # predates suggestion support or has different heuristics.
            selection = None
            if args.action == 'run' and args.probes != 'fixed':
                selection = session(args.cache, task, args.probes, args.binary, args.timeout)
            for job, tag, previous, output in runs:
                old = previous.get(task['id'])
                if old is None:
                    pending.append((job, tag, output))
                    continue
                _, fingerprint, _ = selection or session(job.cache, task, job.probes, job.binary,
                                                         job.timeout, job.formats)
                if old['base'] != task['base'] or old['query_hash'] != fingerprint:
                    raise ValueError('cannot resume a different benchmark')
            if not pending:
                continue
            with evaluation_tree(args.cache, task, args.transient) as dest:
                probes = direct_probes(dest / 'tree', selection) if selection else None
                for job, tag, output in pending[::1 if turn % 2 == 0 else -1]:
                    row = evaluate(job.cache, task, job.binary, job.algo, job.timeout, job.lines,
                                   job.action == 'agent', job.probes, job.transport, job.context_lines, dest,
                                   probes, job.formats)
                    row.update(binary=tag, algo=job.algo, split=job.split, mode=job.action)
                    if job.action == 'run':
                        row['corpus_policy'] = CORPUS_POLICY
                    print(json.dumps(row), file=output, flush=True)
                    print(task['id'], job.output.name, f"{row['seconds']:.3f}s", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fetch', 'list', 'prepare', 'run', 'agent'])
    parser.add_argument('--cache', type=Path, default=Path('target/swe'))
    parser.add_argument('--split', choices=['dev', 'test'], required=True)
    parser.add_argument('--suite', choices=['swe', 'fixes', 'qa'], default='swe',
                        help='original issues, additional fix tasks, or repository Q&A')
    parser.add_argument('--sample', choices=['balanced', 'remaining', 'all'], default='balanced',
                        help='use capped issues per repo, the disjoint remainder, or their union')
    parser.add_argument('--repo', action='append', default=[])
    parser.add_argument('--binary', type=Path, default=Path('target/release/rr'))
    parser.add_argument('--algo')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--formats', action='store_true',
                        help='also search five presentations of each issue in the same index')
    parser.add_argument('--transient', action='store_true',
                        help='materialize missing pre-fix trees one at a time and release them after scoring')
    parser.add_argument('--reference', nargs=2, type=Path, metavar=('BINARY', 'OUTPUT'),
                        help='also run a default file-only reference against the same input')
    parser.add_argument('--probes', choices=['fixed', 'recorded', 'suggested'], default='fixed',
                        help='fixed issue-only literals, archived searches or CLI suggestions')
    parser.add_argument('--transport', choices=['lines', 'paths'], default='lines',
                        help='rank matching lines and context or whole files from rg -l -0')
    parser.add_argument('--timeout', type=int, default=240)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--lines', type=int, help='measure predicted ranges at this per-file line budget')
    budget.add_argument('--context-lines', type=int, help='measure ranges sharing this many lines per query')
    args = parser.parse_args()
    if args.formats and (args.action != 'run' or args.probes != 'fixed'):
        parser.error('--formats requires run with fixed probes')
    if args.transient and args.action not in ('run', 'agent'):
        parser.error('--transient requires run or agent')
    if args.reference and args.action != 'run':
        parser.error('--reference requires run')
    if args.transport != 'lines' and args.action != 'agent':
        parser.error('--transport paths requires agent')
    if args.probes != 'fixed' and args.action not in ('fetch', 'run', 'agent'):
        parser.error('--probes is only valid with fetch, run and agent')
    if args.probes == 'suggested' and args.action == 'fetch':
        parser.error('--probes suggested requires run or agent')
    if args.probes == 'recorded' and args.suite != 'swe':
        parser.error('recorded trajectories exist only for the original suite')
    if args.suite == 'qa':
        if args.action == 'run' and (args.lines or args.context_lines):
            parser.error('Q&A provides file references only, without edit locations')
        if args.sample == 'remaining':
            parser.error('Q&A always uses every eligible question')
    if args.action == 'agent' and args.lines is None and args.context_lines is None:
        args.lines = 21
    if args.lines is not None and args.lines < 1:
        parser.error('expected positive --lines')
    if args.context_lines is not None and args.context_lines < 1:
        parser.error('expected positive --context-lines')
    args.cache.mkdir(exist_ok=True, parents=True)
    selected = [case for case in cases(args.cache, args.action == 'fetch', args.sample, args.suite)
                if split(case['repo']) == args.split and (not args.repo or case['repo'] in args.repo)]
    if args.suite == 'qa' and args.action != 'fetch':
        selected = task_sources.questions(selected, lambda repo: git_dir(args.cache, repo))
    if args.probes == 'recorded':
        selected = trajectories.recorded_tasks(selected)
    if not selected:
        parser.error('no tasks selected')
    if args.action == 'fetch':
        failed = []
        for repo, group in itertools.groupby(selected, key=lambda row: row['repo']):
            try:
                fetch_bases(args.cache, repo, group)
            except subprocess.CalledProcessError:
                failed.append(repo)
        if failed:
            raise SystemExit(f'failed to fetch {failed}')
        if args.probes == 'recorded':
            for task in selected:
                trajectories.checked(args.cache, task['id'], fetch=True)
    elif args.action == 'prepare':
        for case in selected:
            prepare(args.cache, case)
    elif args.action in ('run', 'agent'):
        run(args, selected)
    else:
        for case in selected:
            print(case['dataset'], case['repo'], case['id'], case['base'])


if __name__ == '__main__':
    main()
