"""Small complete rows shared by the issue tests."""

from benchmarks.issues.models import Row


def issue_row(ranked: dict[str, list[str]], repo: str = 'r') -> Row:
    return Row(
        id='task',
        repo=repo,
        dataset='multi',
        base='rev',
        files=1,
        bytes=18,
        relevant={'a': []},
        query_hash='hash',
        ranked=ranked,
        seconds=0.01,
        candidates=1,
        candidate_hits=1,
        missing=[],
    )


def changed(row: Row, **changes: object) -> Row:
    """Copy a row with some fields replaced, validated again as a whole."""
    return Row.model_validate(row.dump() | changes)
