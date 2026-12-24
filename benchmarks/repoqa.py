"""Offline RepoQA retrieval adapter for the 2024-06-23 release.

    python3 benchmarks/repoqa.py prepare DATA.json.gz CACHE [--order IDS.json] > tasks.jsonl
    python3 benchmarks/repoqa.py score CACHE < results.jsonl > scores.jsonl

Prepare emits {id, language, root, query}. Search only the given root. Preserve
the release order or supply a JSON permutation of all task IDs. Optional --pins
accepts {sources: {scope: sha256}, queries: {id: sha256}} for independent checks.
Both commands accept --ids FILE (JSON array) or repeated --language NAME to
select output in task order. Prepare always caches the full release.

Submit one JSON object per line with id, status (complete by default, incomplete
for partial results, error for failure) and ranked results. Each passage has
path (relative or absolute under root), start and end (one-based, inclusive)
and content. Missing and failed searches score zero. Scores follow task order,
with overall and per-language summaries on stderr. Scoring requires tiktoken
with o200k_base already cached locally.

Rank distinct files in the first 50 passages. Charge each unique source line
in arrival order, including whitespace and its LF if present. A line exceeding
a budget ends that prefix. Coverage counts distinct target lines, including
blank ones. Half requires at least 50% and full requires every line.
"""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile


BUDGETS = (2000, 8000)
PASSAGES = 50


@dataclass(frozen=True)
class Task:
    id: str
    language: str
    root: str
    query: str
    path: str
    start: int
    end: int

    def request(self, cache):
        return dict(id=self.id, language=self.language, query=self.query,
                    root=str(cache / "corpus" / self.root))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def relative_path(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe source path {name!r}")
    return str(path)


def source_lines(text):
    """Normalize CRLF and avoid a phantom line after a final newline."""
    *lines, tail = text.replace("\r\n", "\n").split("\n")
    return [line + "\n" for line in lines] + ([tail] if tail else [])


def target_span(needle, text):
    # Both release coordinate systems are zero-based and half-open.
    if "start_line" in needle or "end_line" in needle:
        start, end = needle["start_line"], needle["end_line"]
        size = text.count("\n") + int(bool(text) and not text.endswith("\n"))
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= size:
            raise ValueError("invalid target line range")
        return start + 1, end
    data = text.encode()
    start, end = needle["start_byte"], needle["end_byte"]
    if not 0 <= start < end <= len(data):
        raise ValueError("invalid target byte range")
    data[start:end].decode()
    return data.count(b"\n", 0, start) + 1, data.count(b"\n", 0, end - 1) + 1


def parse_release(data, order=None):
    snapshots, tasks = {}, {}
    for language, repos in data.items():
        for repo in repos:
            owner, name = repo["repo"].rstrip("/").removesuffix(".git").split("/")[-2:]
            scope = relative_path(f"{language}-{owner}__{name}")
            if "/" in scope or scope in snapshots:
                raise ValueError(f"invalid or duplicate scope {scope}")
            files = repo["content"]
            for path, text in files.items():
                if path != relative_path(path) or not isinstance(text, str):
                    raise ValueError(f"invalid source {path!r}")
            snapshots[scope] = files
            for index, needle in enumerate(repo["needles"]):
                ident = f"{scope}-{index:02d}"
                path = relative_path(needle["path"])
                query = needle["description"]
                if not isinstance(query, str) or not query.strip():
                    raise ValueError(f"empty description for {ident}")
                start, end = target_span(needle, files[path])
                tasks[ident] = Task(ident, language, scope, query, path, start, end)
    if not tasks:
        raise ValueError("empty release")
    if order is None:
        order = list(tasks)
    if not isinstance(order, list) or len(order) != len(tasks) or set(order) != tasks.keys():
        raise ValueError("order must contain each task ID exactly once")
    return snapshots, [tasks[ident] for ident in order]


def prepare(dataset, cache, order=None, pins=None):
    raw = dataset.read_bytes()
    content = gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw
    snapshots, tasks = parse_release(json.loads(content), order)
    hashes = {scope: digest(files) for scope, files in snapshots.items()}
    if pins is not None:
        if hashes != pins["sources"]:
            raise ValueError("release differs from pinned source hashes")
        queries = {task.id: sha256(task.query.encode()).hexdigest() for task in tasks}
        for ident, expected in pins["queries"].items():
            if queries.get(ident) != expected:
                raise ValueError(f"query differs from pin for {ident}")
    labels = [asdict(task) for task in tasks]
    manifest = dict(dataset_sha256=sha256(raw).hexdigest(), queries_sha256=digest(labels),
                    repositories=[dict(root=k, sha256=v) for k, v in hashes.items()])
    if cache.exists() and any(cache.iterdir()):
        if json.loads((cache / "manifest.json").read_bytes()) != manifest:
            raise ValueError("cache was prepared for different data or task order")
        load_cache(cache)
        return tasks

    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        staging = Path(tmp)
        for scope, files in snapshots.items():
            for path, text in files.items():
                dest = staging / "corpus" / scope / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(text.encode())
        (staging / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (staging / "queries.json").write_text(json.dumps(labels), encoding="utf-8")
        staging.rename(cache)
    return tasks


def load_cache(cache):
    manifest = json.loads((cache / "manifest.json").read_bytes())
    labels = json.loads((cache / "queries.json").read_bytes())
    if digest(labels) != manifest["queries_sha256"]:
        raise ValueError("cached tasks have changed")
    sources = {}
    corpus = cache / "corpus"
    for repo in manifest["repositories"]:
        scope = relative_path(repo["root"])
        root = corpus / scope
        if "/" in scope or corpus.is_symlink() or root.is_symlink():
            raise ValueError(f"invalid cached root {scope}")
        files = {}
        for entry in root.rglob("*"):
            if entry.is_symlink():
                raise ValueError(f"unexpected symlink {entry}")
            if entry.is_file():
                files[str(entry.relative_to(root))] = entry.read_bytes().decode()
        if digest(files) != repo["sha256"]:
            raise ValueError(f"source snapshot changed for {scope}")
        sources[scope] = files
    return [Task(**label) for label in labels], sources


def token_counter():
    try:
        import tiktoken.load
    except ImportError as exc:
        raise RuntimeError("install tiktoken and cache o200k_base before scoring") from exc
    # The tokenizer normally fetches missing vocabulary files on first use.
    from unittest.mock import patch
    missing = RuntimeError("o200k_base missing from local tokenizer cache")
    with patch.object(tiktoken.load, "read_file", side_effect=missing):
        encoding = tiktoken.get_encoding("o200k_base")

    @lru_cache(maxsize=32768)
    def count(line):
        return len(encoding.encode_ordinary(line))

    return count


def passage_lines(passage, root, files, lines):
    path = Path(passage["path"])
    if path.is_absolute():
        path = path.relative_to(root)
    name = relative_path(path)
    if name not in files:
        raise ValueError(f"path outside snapshot {name!r}")
    if name not in lines:
        lines[name] = source_lines(files[name])
    start, end = passage["start"], passage["end"]
    if (type(start) is not int or type(end) is not int
            or not 1 <= start <= end <= len(lines[name])):
        raise ValueError(f"invalid passage bounds in {name}")
    if not isinstance(passage["content"], str):
        raise ValueError(f"missing passage text in {name}")
    actual = passage["content"].replace("\r\n", "\n")
    expected = "".join(lines[name][start - 1:end])
    # A renderer may add or omit the terminator of the last returned line.
    alternate = expected[:-1] if expected.endswith("\n") else expected + "\n"
    if actual not in (expected, alternate):
        raise ValueError(f"passage differs from source at {name}:{start}-{end}")
    return name, range(start, end + 1)


def score_task(task, root, files, prediction, count_tokens):
    """Charge each source coordinate once, stopping each prefix at its first overflow."""
    status = prediction.get("status", "complete")
    if status not in ("complete", "incomplete", "error"):
        raise ValueError(f"invalid status for {task.id}")
    passages = [] if status == "error" else prediction["results"]
    if not isinstance(passages, list):
        raise ValueError(f"expected ranked results for {task.id}")
    total = task.end - task.start + 1
    used = covered = 0
    hits, lines, ranks = {}, {}, {}
    seen = set()

    def record(budget):
        hits[str(budget)] = dict(tokens=used, coverage=covered / total,
                                 half=2 * covered >= total, full=covered == total)

    for passage in passages[:PASSAGES]:
        path, indices = passage_lines(passage, root, files, lines)
        ranks.setdefault(path, len(ranks) + 1)
        for number in indices:
            if len(hits) == len(BUDGETS):
                break
            key = path, number
            if key in seen:
                continue
            seen.add(key)
            cost = count_tokens(lines[path][number - 1])
            while len(hits) < len(BUDGETS) and used + cost > BUDGETS[len(hits)]:
                record(BUDGETS[len(hits)])
            if len(hits) < len(BUDGETS):
                used += cost
                if path == task.path and task.start <= number <= task.end:
                    covered += 1
    for budget in BUDGETS[len(hits):]:
        record(budget)
    return dict(dataset="repoqa", id=task.id, language=task.language, status=status,
                rank=ranks.get(task.path), hits=hits)


def select(tasks, ids=None, languages=None):
    if ids is not None:
        if (not isinstance(ids, list) or len(ids) != len(set(ids))
                or set(ids) - {task.id for task in tasks}):
            raise ValueError("selection must contain distinct known task IDs")
        wanted = set(ids)
        tasks = [task for task in tasks if task.id in wanted]
    if languages is not None:
        if set(languages) - {task.language for task in tasks}:
            raise ValueError("unknown language in selection")
        tasks = [task for task in tasks if task.language in languages]
    if not tasks:
        raise ValueError("empty selection")
    return tasks


def score(cache, predictions, count_tokens, ids=None, languages=None):
    tasks, snapshots = load_cache(cache)
    expected = {task.id for task in tasks}
    selected = {t.id: t for t in select(tasks, ids, languages)}
    received = {}
    for row in predictions:
        ident = row["id"]
        if ident not in expected:
            raise ValueError(f"unknown or duplicate prediction {ident!r}")
        expected.remove(ident)
        if ident in selected:
            task = selected[ident]
            received[ident] = score_task(task, cache / "corpus" / task.root,
                                         snapshots[task.root], row, count_tokens)
    for ident in expected.intersection(selected):
        task = selected[ident]
        received[ident] = score_task(task, cache / "corpus" / task.root,
                                     snapshots[task.root], {"status": "error"}, count_tokens)
    return [received[ident] for ident in selected]


def aggregate(rows):
    n = len(rows)
    statuses = Counter(row["status"] for row in rows)
    ranks = [row["rank"] for row in rows if row["rank"] is not None]
    result = dict(n=n, statuses=dict(statuses), errors=statuses["error"],
                  incomplete=statuses["incomplete"],
                  mrr10=sum(1 / rank for rank in ranks if rank <= 10) / n)
    for cutoff in (1, 5, 10, 100):
        result[f"hit{cutoff}"] = sum(rank <= cutoff for rank in ranks) / n
    for budget, metric in (("2000", "half"), ("8000", "half"), ("8000", "full")):
        result[metric + budget] = sum(row["hits"][budget][metric] for row in rows) / n
    return result


def option_json(path, required_type):
    if path is None:
        return None
    value = json.loads(path.read_bytes())
    if not isinstance(value, required_type):
        raise ValueError(f"expected JSON {required_type.__name__} in {path}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("dataset", type=Path)
    prep.add_argument("cache", type=Path)
    prep.add_argument("--order", type=Path)
    prep.add_argument("--pins", type=Path)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("cache", type=Path)
    evaluate.add_argument("results", nargs="?", type=argparse.FileType("r", encoding="utf-8"),
                          default=sys.stdin)
    for command in (prep, evaluate):
        subset = command.add_mutually_exclusive_group()
        subset.add_argument("--ids", type=Path)
        subset.add_argument("--language", action="append")
    args = parser.parse_args()
    cache = args.cache.resolve()
    try:
        ids = option_json(args.ids, list)
        if args.command == "prepare":
            order = option_json(args.order, list)
            pins = option_json(args.pins, dict)
            tasks = prepare(args.dataset, cache, order, pins)
            for task in select(tasks, ids, args.language):
                print(json.dumps(task.request(cache)))
        else:
            predictions = (json.loads(line) for line in args.results if line.strip())
            rows = score(cache, predictions, token_counter(), ids, args.language)
            for row in rows:
                print(json.dumps(row))
            languages = sorted({row["language"] for row in rows})
            groups = {lang: aggregate([row for row in rows if row["language"] == lang])
                      for lang in languages}
            print(json.dumps(dict(summary=aggregate(rows), by_language=groups)), file=sys.stderr)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
