"""Rows exchanged between dataset loading, evaluation and reporting."""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, TypedDict

LineRange = tuple[int, int]
Labels = dict[str, list[LineRange]]
Split = Literal['dev', 'test']
SampleMode = Literal['balanced', 'remaining', 'all']
Suite = Literal['swe', 'fixes', 'qa']
Strategy = Literal['fixed', 'recorded', 'suggested']
Transport = Literal['lines', 'paths']


class Span(TypedDict):
    """One-based inclusive lines and the half-open byte range that they show."""
    start: int
    end: int
    start_byte: int
    end_byte: int


# Selected spans by query, then by method, in rank order.
Windows = dict[str, dict[str, list[Optional[Span]]]]


class Revision(TypedDict):
    id: str
    repo: str
    base: str
    dataset: str


class RequiredTask(Revision):
    issue: str


class Task(RequiredTask, total=False):
    """A fix has a patch. A repository question has an answer, then its cited files."""
    language: str
    patch: str
    answer: str
    evidence: Labels


class TreeSize(TypedDict):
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


class RequiredRow(Revision, CorpusLabels):
    seconds: float
    ranked: dict[str, list[str]]


class Row(RequiredRow, total=False):
    """One scored task. Older runs omit settings that did not exist yet."""
    language: str
    query_hash: str
    binary: str
    algo: Optional[str]
    split: str
    mode: str
    corpus_policy: str
    checked_count: bool
    # Passage selection
    lines: Optional[int]
    context_lines: Optional[int]
    edits: Labels
    windows: Windows
    # Probe selection
    issue_hash: Optional[str]
    probes: str
    probe_count: int
    suggest_seconds: float
    # Agent sessions
    context: int
    transport: str
    candidate_counts: list[int]
    input_bytes: int
    json_bytes: int
    count_rg_seconds: float
    rg_seconds: float
    rerank_seconds: float


@dataclass(frozen=True)
class RunConfig:
    """Settings for one binary and its output."""
    cache: Path
    binary: Path
    output: Path
    split: Split
    action: Literal['run', 'agent'] = 'run'
    algo: Optional[str] = None
    lines: Optional[int] = None
    context_lines: Optional[int] = None
    probes: Strategy = 'fixed'
    transport: Transport = 'lines'
    timeout: int = 240
    resume: bool = False
    transient: bool = False
    formats: bool = False
    reference: Optional[tuple[Path, Path]] = None
