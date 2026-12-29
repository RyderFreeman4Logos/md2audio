"""Bounded scheduling for ordinary Edge dialogue synthesis on this host."""

import fcntl
import json
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from typing import BinaryIO, TypeVar

__all__ = ["EdgePacer", "ordered_pairs"]
_T = TypeVar("_T")
_START_INTERVAL = 1.5
_RECOVERY_TURNS = 3


def ordered_pairs(count: int, render: Callable[[int], _T], pacer: "EdgePacer") -> Iterator[_T]:
    """Run two workers and retain at most four results behind a slow turn."""
    # Signal the other worker before the executor starts waiting for shutdown.
    with ThreadPoolExecutor(max_workers=2) as workers, pacer.stop_on_error():
        pending = {}
        ready: dict[int, _T] = {}
        submit = emit = 0
        while emit < count:
            while submit < min(count, emit + 4) and len(pending) < 2:
                pending[workers.submit(render, submit)] = submit
                submit += 1
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            # A cancelled waiter can finish before the original failing worker.
            if pacer.failure is not None:
                raise pacer.failure
            for future in completed:
                ready[pending.pop(future)] = future.result()
            while emit in ready:
                yield ready.pop(emit)
                emit += 1


def _reserve(first: BinaryIO, second: BinaryIO, *, both: bool) -> bool:
    for slot in (first, second):
        try:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if both:
                fcntl.flock(first, fcntl.LOCK_UN)
                return False
        else:
            if not both or slot is second:
                return True
    return False


@dataclass
class _Schedule:
    next_start: float = 0.0
    recovery_turns: int = 0


def _read_schedule(path: Path) -> tuple[_Schedule, bool]:
    """Repair damaged state under the scheduler lock while retaining a usable deadline."""
    try:
        # No schedule integer needs more than 13 digits. Invalidate oversize
        # fields individually so Python's integer limit cannot hide a good deadline.
        data = json.loads(
            path.read_text(encoding="utf-8"),
            parse_int=lambda digits: int(digits) if len(digits) <= 13 else None,
        )
    except FileNotFoundError:
        return _Schedule(), False
    except (ValueError, RecursionError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    deadline = data.get("next_start")
    turns = data.get("recovery_turns")
    # _retry_delay accepts at most 12 digits of seconds. That upper bound
    # also covers any representable HTTP date through the end of year 9999.
    now = time.time()
    valid_deadline = type(deadline) in (int, float) and 0 <= deadline <= now + 999_999_999_999
    if (valid_deadline and type(turns) is int and 0 <= turns <= _RECOVERY_TURNS
            and len(data) == 2):
        return _Schedule(deadline, turns), False
    return _Schedule(max(now + 5, deadline if valid_deadline else 0), _RECOVERY_TURNS), True


class EdgePacer:
    """Coordinate retries and two in-flight turns across CLI processes.

    Flocks release automatically on process exit. The next permitted wall-clock
    start and recovery count survive short-lived batches, even if a job uses a
    separate audio cache for forced regeneration.
    """

    def __init__(self) -> None:
        state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
        self.root = Path(state) / "md2audio" / "edge"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.failure: BaseException | None = None
        self._stopped = Event()

    @contextmanager
    def stop_on_error(self) -> Iterator[None]:
        """Cancel pending work in this invocation, leaving active turns to checkpoint."""
        self.pause(0)
        try:
            yield
        except BaseException as error:
            if not self._stopped.is_set():
                self.failure = error
                self._stopped.set()
            raise

    def pause(self, delay: float) -> None:
        """Wait for a retry, slot or lock unless this invocation has failed."""
        if self._stopped.wait(delay):
            raise RuntimeError("Dialogue synthesis cancelled")

    @contextmanager
    def key(self, digest: str) -> Iterator[None]:
        """Serialize identical cache misses with a bounded number of lock files."""
        with (self.root / f"turn-{digest[:2]}").open("ab") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.pause(0.1)
            yield

    @contextmanager
    def _state(self) -> Iterator[_Schedule]:
        with (self.root / "lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            file = self.root / "pacing.json"
            state, repaired = _read_schedule(file)
            previous = asdict(state)
            yield state
            if repaired or previous != asdict(state):
                temp = self.root / "pacing.tmp"
                with temp.open("w", encoding="utf-8") as stream:
                    json.dump(asdict(state), stream, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                temp.replace(file)

    def cooldown(self, delay: float) -> None:
        """Slow all participating callers before releasing a failed slot."""
        with self._state() as state:
            state.next_start = max(state.next_start, time.time() + delay)
            state.recovery_turns = _RECOVERY_TURNS

    def recovered(self) -> None:
        """Credit one successful attempt that had both slots reserved."""
        with self._state() as state:
            state.recovery_turns = max(0, state.recovery_turns - 1)

    @contextmanager
    def attempt(self) -> Iterator[bool]:
        """Reserve one slot normally, both during recovery, without sleeping under lock."""
        with (self.root / "a").open("ab") as first, (self.root / "b").open("ab") as second:
            while True:
                with self._state() as state:
                    now = time.time()
                    delay = state.next_start - now
                    recovering = state.recovery_turns > 0
                    if delay <= 0:
                        if _reserve(first, second, both=recovering):
                            state.next_start = now + _START_INTERVAL * (2 if recovering else 1)
                            break
                        delay = 0.1
                if delay > 300:
                    raise RuntimeError("Edge cooldown exceeds five minutes; resume later")
                self.pause(delay)
            self.pause(0)
            yield recovering
