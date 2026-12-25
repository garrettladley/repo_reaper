"""Time independent processes, including startup and teardown."""
from collections.abc import Mapping, Sequence
import os
import statistics
import subprocess
import sys
import time
from typing import Optional, TypedDict, TypeVar

T = TypeVar('T')
Command = list[str]
Sample = dict[str, float]


class Measurement(TypedDict):
    samples: list[Sample]
    median: Sample


def run(command: Command, input_fd: Optional[int] = None, first_byte: bool = False, *,
        env: Optional[Mapping[str, str]] = None) -> Sample:
    """Run one process. With first_byte, time and drain stdout instead of discarding it."""
    read, write = os.pipe() if first_byte else (-1, -1)
    actions: list[tuple[object, ...]] = [
        (os.POSIX_SPAWN_DUP2, write, 1) if first_byte else
        (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0)]
    if input_fd is not None:
        actions.append((os.POSIX_SPAWN_DUP2, input_fd, 0))
    first_ms = None
    try:
        start = time.perf_counter_ns()
        pid = os.posix_spawnp(command[0], command, os.environ if env is None else env, file_actions=actions)
        if first_byte:
            os.close(write)
            write = -1
            if os.read(read, 1):
                first_ms = (time.perf_counter_ns() - start) / 1e6
            while os.read(read, 1 << 16):
                pass
        _, status, usage = os.wait4(pid, 0)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    finally:
        for fd in (read, write):
            if fd >= 0:
                os.close(fd)
    if status != 0:
        raise SystemExit(f'{command[0]!r} failed with wait status {status}')
    rss = usage.ru_maxrss / (1024 * 1024 if sys.platform == 'darwin' else 1024)
    sample = {'ms': elapsed_ms, 'rss_mib': rss, 'cpu_ms': (usage.ru_utime + usage.ru_stime) * 1000}
    if first_byte:
        if first_ms is None:
            raise ValueError('no stdout for first-byte timing')
        sample['first_ms'] = first_ms
    return sample


def alternate(items: Sequence[T], turn: int) -> Sequence[T]:
    """Reverse the order on every other turn."""
    return items[::1 if turn % 2 == 0 else -1]


def measurement(samples: list[Sample]) -> Measurement:
    return dict(samples=samples, median={key: statistics.median(row[key] for row in samples) for key in samples[0]})


def interleave(commands: Sequence[Command], runs: int, input_fd: Optional[int] = None,
               first_byte: bool = False, *, env: Optional[Mapping[str, str]] = None) -> list[Measurement]:
    """Collect independent process samples after the caller's discarded warm-up."""
    if runs < 1:
        raise ValueError('expected a positive run count')
    results: list[list[Sample]] = [[] for _ in commands]
    for turn in range(runs):
        for i in alternate(range(len(commands)), turn):
            if input_fd is not None:
                os.lseek(input_fd, 0, os.SEEK_SET)
            results[i].append(run(commands[i], input_fd, first_byte, env=env))
    return [measurement(rows) for rows in results]


def check_search(result: 'subprocess.CompletedProcess[bytes]', name: str) -> bool:
    """Return whether a grep-like command matched. Any status other than 0 or 1 is a failure."""
    if result.returncode not in (0, 1):
        raise RuntimeError(f'{name} failed with {result.returncode}')
    return result.returncode == 0
