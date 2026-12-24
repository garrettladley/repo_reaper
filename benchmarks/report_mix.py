#!/usr/bin/env python3
"""Audit a mixed-source fixture and score the same searches at several cutoffs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import statistics

from issues import metrics
from report import means


def labels(manifest, data):
    projects = {row['name'] for row in manifest['projects']}
    if (len(projects) != len(manifest['projects']) or
            sum(row['files'] for row in manifest['projects']) != manifest['files']):
        raise ValueError('invalid project inventory')
    bank = {}
    lines = 0
    for sample in data['examples']:
        query = sample['query']
        files = set()
        for result in sample['results']:
            name = result['path']
            if (name in files or name.count('/') < 2 or '/'.join(name.split('/', 2)[:2]) not in projects
                    or not result['relevant'] or not result['evidence']):
                raise ValueError('invalid labeled file')
            files.add(name)
            lines += len(result['evidence'])
        if not files or not query or query in bank:
            raise ValueError('empty or duplicate query or targets')
        bank[query] = (sample['query_shape'], files)
    if not bank or len(bank) != manifest['queries']:
        raise ValueError('incorrect query count')
    return bank, dict(projects=len(projects), extensions=len(manifest['extensions']),
                      targets=sum(len(files) for _, files in bank.values()),
                      multi_target=sum(len(files) > 1 for _, files in bank.values()),
                      lines=lines, shapes=Counter(s for s, _ in bank.values()),
                      **{k: manifest[k] for k in ('seed', 'queries', 'files', 'bytes', 'tree_blake3')})


def results(data, bank, summary, k):
    coverage = dict(indexed_documents=summary['files'], skipped_documents=0, respect_gitignore=False)
    run = data['file_retrieval']
    if data.get('corpus') != coverage or not 0 < k <= run['k']:
        raise ValueError('corpus coverage or cutoff mismatch')
    ranked = {}
    for item in run['queries']:
        query, docs = item['query'], item['retrieved_docs']
        relevant = item['relevant_docs']
        if (query in ranked or bank.get(query) != (item['query_shape'], set(relevant))
                or len(relevant) != len(set(relevant)) or len(docs) > run['k']
                or len(docs) != len(set(docs))):
            raise ValueError('mismatched query, labels or ranking')
        ranked[query] = docs
    if ranked.keys() != bank.keys():
        raise ValueError('incomplete query set')
    return ranked


def grouped_hits(groups):
    return {key: dict(hits=h, labels=n, recall=h/n) for key, (h, n) in sorted(groups.items())}


def evaluate(bank, ranked, k, seen):
    projects = defaultdict(lambda: [0, 0])
    extensions = defaultdict(lambda: [0, 0])
    slices = defaultdict(list)
    for query, (shape, files) in bank.items():
        docs = ranked[query]
        scores = metrics(docs, files, k)
        slices['all'].append(scores)
        slices[shape].append(scores)
        if seen is not None:
            slices['seen' if query.casefold() in seen else 'unseen'].append(scores)
        top = set(docs[:k])
        for path in files:
            project = '/'.join(path.split('/', 2)[:2])
            suffix = PurePosixPath(path).suffix[1:].lower()
            for bucket in (projects[project], extensions[suffix]):
                bucket[0] += int(path in top)
                bucket[1] += 1
    by_project = grouped_hits(projects)
    return dict(cutoff=k, queries={s: dict(count=len(rows), **means(rows)) for s, rows in slices.items()},
                project_mean_file_recall=statistics.mean(r['recall'] for r in by_project.values()),
                projects=by_project, extensions=grouped_hits(extensions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('result', type=Path, help='ranked --eval-format json output')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('-k', action='append', type=int, help='repeatable, default 1, 5 and 10')
    parser.add_argument('--seen', action='append', type=Path, help='earlier eval.json bank, repeatable')
    args = parser.parse_args()
    bank, summary = labels(json.loads((args.fixture / 'mix.json').read_bytes()),
                           json.loads((args.fixture / 'eval.json').read_bytes()))
    seen = None
    if args.seen:
        seen = {q['query'].casefold() for path in args.seen
                for q in json.loads(path.read_bytes())['examples']}
    cutoffs = sorted(set(args.k or [1, 5, 10]))
    if cutoffs[0] < 1:
        parser.error('positive cutoffs required')
    report = dict(corpus=summary)
    for name, path in [('result', args.result), ('baseline', args.baseline)]:
        if path:
            ranking = results(json.loads(path.read_bytes()), bank, summary, cutoffs[-1])
            report[name] = [evaluate(bank, ranking, k, seen) for k in cutoffs]
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
