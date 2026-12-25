import math
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchmarks.common.metrics import metrics
from benchmarks.issues import report
from benchmarks.issues.models import Row, Span
from benchmarks.issues.patches import targets
from benchmarks.issues.queries import ripgrep, searches
from benchmarks.issues.report import summarize
from benchmarks.tests.support import changed, issue_row


def test_old_side_hunks_and_no_files_created_by_fix() -> None:
    patch = """diff --git a/src/a file.rb b/src/a file.rb
--- a/src/a file.rb
+++ b/src/a file.rb
@@ -7,4 +7,3 @@
 before
-deleted
--- a/literal
+new
 after
@@ -30,2 +29,3 @@
 before
+inserted
 after
diff --git a/new b/new
--- /dev/null
+++ b/new
@@ -0,0 +1 @@
+only in fix
"""
    assert targets(patch) == {'src/a file.rb': [(8, 9), (30, 30)]}


def test_query_derivation_is_stable_and_uses_issue_literals() -> None:
    issue = 'Report failure in `readPacket`\nDATA_PATH, flag_set and readPacket()'
    queries, literals = searches(issue)
    assert queries['issue'] == issue
    assert literals == ['readPacket', 'DATA_PATH', 'flag_set']
    assert queries['literals'] == ' '.join(literals)


@pytest.mark.skipif(shutil.which('rg') is None, reason='needs ripgrep')
def test_rg_is_literal_and_breaks_ties_by_path(tmp_path: Path) -> None:
    for path, content in [('c', 'a.b'), ('a\nx', 'a.b'), ('d', 'axb'), ('b', 'a.b a.b')]:
        (tmp_path / path).write_text(content)
    assert ripgrep(tmp_path, ['a.b']) == ['b', 'a\nx', 'c']
    assert ripgrep(tmp_path, ['missing']) == []


def test_f1_uses_fixed_cutoff_and_multiple_gold_files() -> None:
    score = metrics(['x', 'a', 'b'], ['a', 'b'], 2)
    assert score['recall'] == 0.5
    assert score['f1'] == 0.5
    assert score['map'] == 0.25
    assert metrics([], ['a'], 5)['f1'] == 0
    assert metrics(['a'], ['a'], 10)['f1'] == pytest.approx(2 / 11)


def test_unpaired_comparison_fails() -> None:
    with pytest.raises(ValueError, match='different task sets'):
        summarize({'task': issue_row({'issue': []})}, {})


def probe_row() -> Row:
    return changed(
        issue_row({'agent': ['a'], 'count': []}),
        mode='agent',
        query_hash='new',
        issue_hash='issue',
        context=3,
        transport='paths',
        rg_seconds=0.2,
        rerank_seconds=0.8,
        candidate_counts=[1],
    )


def test_probe_comparisons_require_identical_queries_unless_compared() -> None:
    row = probe_row()
    old = changed(row, query_hash='old')
    with pytest.raises(ValueError, match='different query'):
        summarize({'x': row}, {'x': old})
    assert summarize({'x': row}, {'x': old}, compare_probes=True).changed_sessions == 1


@pytest.mark.parametrize(
    'change',
    [
        {'context': 2},
        {'transport': 'lines'},
        {'issue_hash': 'other'},
        {'mode': 'run'},
        {'issue_hash': None},
        {'base': 'other'},
        {'corpus_policy': 'other'},
    ],
)
def test_probe_comparisons_require_identical_issue_and_transport(change: dict[str, object]) -> None:
    row = probe_row()
    old = changed(row, query_hash='old')
    with pytest.raises(ValueError, match='different'):
        summarize({'x': row}, {'x': changed(old, **change)}, compare_probes=True)


def passage_row(line: int) -> Row:
    span = Span(start=line, end=line, start_byte=line, end_byte=line + 1)
    return changed(issue_row({'issue': ['a']}), edits={'a': [(1, 2)]}, lines=21, windows={'issue': {'rr': [span]}})


def test_edit_recall_pairs_spans_and_checks_labels_and_budget() -> None:
    rows, old = {'x': passage_row(2)}, {'x': passage_row(3)}
    passages = summarize(rows, old).passages
    assert passages is not None
    result = passages.queries['issue']['rr_vs_baseline']
    assert isinstance(result, dict)
    assert result['edit_recall_delta_ci95'] == [1, 1]
    assert (result['wins'], result['losses']) == (1, 0)
    changes: list[dict[str, object]] = [{'lines': 20}, {'edits': {'a': [(2, 3)]}}]
    for change in changes:
        with pytest.raises(ValueError, match='different'):
            summarize(rows, {'x': changed(passage_row(3), **change)})


def test_allocation_comparisons_require_the_same_ranking_and_cutoff() -> None:
    old = {'x': passage_row(3)}
    shared = {'x': changed(passage_row(2), lines=None, context_lines=210)}
    with pytest.raises(ValueError, match='different passage allocation'):
        summarize(shared, old)
    passages = summarize(shared, old, compare_allocation=True).passages
    assert passages is not None
    summary = passages.queries['issue']
    assert summary['short_rankings'] == 1
    baseline = summary['baseline']
    assert isinstance(baseline, dict)
    assert baseline['edit_recall'] == 0
    changes: list[dict[str, object]] = [{'lines': 22}, {'ranked': {'issue': ['b']}}]
    for change in changes:
        with pytest.raises(ValueError, match='different'):
            summarize(shared, {'x': changed(passage_row(3), **change)}, compare_allocation=True)
    with pytest.raises(ValueError, match='comparing allocation'):
        summarize(shared, old, 5, compare_allocation=True)
    old['x'] = Row.model_validate(old['x'].model_dump(exclude_unset=True, exclude={'windows'}))
    with pytest.raises(ValueError, match='comparing allocation'):
        summarize(shared, old, compare_allocation=True)
    passages = summarize({'x': passage_row(2)}, old).passages
    assert passages is not None
    assert 'rr_vs_baseline' not in passages.queries['issue']


def test_repo_weighting_and_pairing_by_task_id() -> None:
    def case(repo: str, ranking: list[str]) -> Row:
        return issue_row({'issue': ranking}, repo)

    rows = {'one': case('big', ['a']), 'two': case('big', ['a']), 'three': case('small', [])}
    baseline = {key: case(rows[key].repo, []) for key in reversed(rows)}
    summary = summarize(rows, baseline, 1).queries['issue']
    assert summary['recall'] == pytest.approx(2 / 3)
    assert summary['ndcg_delta'] == pytest.approx(2 / 3)
    repo_mean = summary['repo_mean']
    assert isinstance(repo_mean, dict)
    assert repo_mean['recall'] == 0.5
    assert repo_mean['recall_delta'] == 0.5
    assert repo_mean['map_delta_ci95'] == [0, 1]
    assert repo_mean['wins'] == 1
    assert summary['wins'] == 2
    assert summary['f1_delta_ci95'] == [0, 1]
    rows['one'].binary = 'other'
    with pytest.raises(ValueError, match='mixed run settings'):
        summarize(rows, baseline)
    rows['one'] = case('big', ['a', 'a'])
    with pytest.raises(ValueError, match='invalid labels or ranking'):
        summarize(baseline, rows)


def test_positions_are_not_compacted_or_credited_twice() -> None:
    partial = metrics(['a', 'a', 'b'], ['a', 'b', 'b'], 2)
    assert partial['precision'] == 0.5
    assert partial['recall'] == 0.5
    assert partial['ndcg'] == pytest.approx(1 / (1 + 1 / math.log2(3)))
    full = metrics(['a', 'a', 'b'], ['a', 'b'], 3)
    assert full['ndcg'] == pytest.approx(1.5 / (1 + 1 / math.log2(3)))
    assert metrics(['a'], ['a', 'b'], 1)['ndcg'] == 1
    assert metrics([], ['a'], 1)['ndcg'] == 0


@pytest.mark.parametrize(('k', 'gold'), [(0, ['a']), (1, [])])
def test_invalid_cutoffs_and_labels_rejected(k: int, gold: list[str]) -> None:
    with pytest.raises(ValueError, match='expected positive cutoff'):
        metrics(['a'], gold, k)


def test_report_cli_flattens_queries_and_rejects_bad_cutoffs(tmp_path: Path) -> None:
    run = tmp_path / 'run.jsonl'
    run.write_text(passage_row(2).model_dump_json() + '\n')
    runner = CliRunner()
    result = runner.invoke(report.app, [str(run)])
    assert result.exit_code == 0, result.output
    assert result.stdout.startswith('{\n  "tasks": 1,\n')
    assert '"issue": {' in result.stdout
    assert '"queries"' not in result.stdout
    assert runner.invoke(report.app, ['--help']).exit_code == 0
    assert runner.invoke(report.app, [str(run), '-k', '11']).exit_code == 2
