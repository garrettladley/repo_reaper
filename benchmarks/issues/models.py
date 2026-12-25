"""Rows exchanged between dataset loading, evaluation and reporting."""

from pathlib import Path
from typing import Literal, Self

from pydantic import ConfigDict, PositiveInt, model_validator
from pydantic.dataclasses import dataclass

from benchmarks.common.data import Record

LineRange = tuple[int, int]
Labels = dict[str, list[LineRange]]
Split = Literal['dev', 'test']
SampleMode = Literal['balanced', 'remaining', 'all']
Suite = Literal['swe', 'fixes', 'qa']
Strategy = Literal['fixed', 'recorded', 'suggested']
Transport = Literal['lines', 'paths']


class Span(Record):
    """One-based inclusive lines and the half-open byte range that they show."""

    start: int
    end: int
    start_byte: int
    end_byte: int


# Selected spans by query, then by method, in rank order.
Windows = dict[str, dict[str, list[Span | None]]]


class Revision(Record):
    id: str
    repo: str
    base: str
    dataset: str


class Task(Revision):
    """A fix has a patch. A repository question has an answer, then its cited files."""

    issue: str
    language: str | None = None
    patch: str | None = None
    answer: str | None = None
    evidence: Labels | None = None


class TreeSize(Record):
    files: int
    bytes: int


class CorpusLabels(TreeSize):
    relevant: Labels
    candidates: int
    candidate_hits: int
    missing: list[str]


class Prepared(CorpusLabels):
    """Queries, labels and the ripgrep baseline saved next to a materialized tree."""

    queries: dict[str, str]
    literals: list[str]
    rg: list[str]


class Row(Revision, CorpusLabels):
    """One scored task. Older runs omit settings that did not exist yet."""

    seconds: float
    ranked: dict[str, list[str]]
    language: str | None = None
    query_hash: str | None = None
    binary: str | None = None
    algo: str | None = None
    split: str | None = None
    mode: str | None = None
    corpus_policy: str | None = None
    checked_count: bool | None = None
    # Passage selection
    lines: int | None = None
    context_lines: int | None = None
    edits: Labels | None = None
    windows: Windows | None = None
    # Probe selection
    issue_hash: str | None = None
    probes: str | None = None
    probe_count: int | None = None
    suggest_seconds: float | None = None
    # Agent sessions
    context: int | None = None
    transport: str | None = None
    candidate_counts: list[int] | None = None
    input_bytes: int | None = None
    json_bytes: int | None = None
    count_rg_seconds: float | None = None
    rg_seconds: float | None = None
    rerank_seconds: float | None = None


@dataclass(frozen=True, config=ConfigDict(strict=True, extra='forbid'))
class RunConfig:
    """Settings for one binary and its output, validated again by dataclasses.replace."""

    cache: Path
    binary: Path
    output: Path
    split: Split
    action: Literal['run', 'agent'] = 'run'
    algo: str | None = None
    lines: PositiveInt | None = None
    context_lines: PositiveInt | None = None
    probes: Strategy = 'fixed'
    transport: Transport = 'lines'
    timeout: PositiveInt = 240
    resume: bool = False
    transient: bool = False
    formats: bool = False
    reference: tuple[Path, Path] | None = None

    @model_validator(mode='after')
    def one_budget(self) -> Self:
        if self.lines is not None and self.context_lines is not None:
            raise ValueError('choose a per-file or a shared line budget, not both')
        return self
