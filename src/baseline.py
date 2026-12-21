"""Learned behaviour baseline: remember what recurs so routine work stops alerting.

The autoencoder scores how unusual an event *looks*, but it has no memory of how
often it has already happened. A command that sets an indicator flag lands above
tau every time, so an agent restarting a service hundreds of times a day keeps
alerting forever. The baseline adds that memory.

A behaviour is identified by who did it, where, through which entry point and
with which risk indicators: ``(agent, user, command template, indicators)``.
The template keeps the program and its first positional arguments and masks
the volatile parts (numbers, ids, paths), so different payloads through the
same entry point share one behaviour, while a new risk indicator on a known
entry point is a new behaviour.

A behaviour is *established* once seen on enough distinct days within a
sliding window; behaviours carrying a critical indicator need a longer history.
Counting distinct days, not raw hits, means one noisy afternoon never teaches
the detector that something is normal.
"""

from __future__ import annotations

import os
import re
import shlex
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, FrozenSet, Optional

from src.features import matched_indicators, read_agent_id, read_command, read_user

# Indicators whose behaviours must recur for longer before they stop alerting.
CRITICAL_INDICATORS: FrozenSet[str] = frozenset(
    {
        "security_tooling_disabled",
        "log_tampering",
        "credential_access",
        "raw_socket_redirect",
        "interactive_shell_spawn",
        "encoded_payload",
        "pipe_to_interpreter",
        "container_escape",
    }
)

# Programs that only launch another program; the behaviour is what they launch.
_WRAPPERS = frozenset(
    {"sudo", "env", "nice", "ionice", "nohup", "timeout", "stdbuf", "time", "chrt", "taskset"}
)
_POSITIONAL_TOKENS = 2
_MAX_TOKEN_LENGTH = 40
_SHELL_OPERATORS = frozenset({"|", "||", "&&", ";", "&", ">", ">>", "<"})
_URL = re.compile(r"^([a-z][a-z0-9+.-]*://[^/\s]*)", re.IGNORECASE)
_HEX_ID = re.compile(r"[0-9a-f]{8,}(?:-[0-9a-f]{4,})*", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")


@dataclass(frozen=True)
class BehaviourKey:
    agent: str
    user: str
    template: str
    indicators: tuple[str, ...]


def _split(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return command.split()


def _is_wrapper_argument(token: str) -> bool:
    return token.startswith("-") or token.isdigit() or "=" in token


def _normalize_token(token: str) -> str:
    url = _URL.match(token)
    if url:
        token = url.group(1)
    elif "/" in token:
        token = os.path.basename(token.rstrip("/")) or "/"
    token = _HEX_ID.sub("H", token)
    return _DIGITS.sub("N", token)[:_MAX_TOKEN_LENGTH]


def command_template(command: str) -> str:
    """Reduce a command line to its program and first positional arguments."""
    tokens = _split(command.strip())
    while tokens and ("=" in tokens[0] and not tokens[0].startswith("-")):
        tokens.pop(0)
    while tokens and os.path.basename(tokens[0]) in _WRAPPERS:
        tokens.pop(0)
        while tokens and _is_wrapper_argument(tokens[0]):
            tokens.pop(0)
    if not tokens:
        return ""

    parts = [os.path.basename(tokens[0])]
    for token in tokens[1:]:
        if token in _SHELL_OPERATORS or len(parts) > _POSITIONAL_TOKENS:
            break
        if token.startswith("-"):
            continue
        parts.append(_normalize_token(token))
    return " ".join(parts)


def behaviour_key(event: Dict[str, Any]) -> BehaviourKey:
    """Identify the behaviour a sanitized event belongs to."""
    data = event.get("data") if isinstance(event, dict) else None
    data = data if isinstance(data, dict) else {}
    command = read_command(data)
    return BehaviourKey(
        agent=read_agent_id(event),
        user=read_user(data),
        template=command_template(command),
        indicators=matched_indicators(command),
    )


class BehaviourBaseline:
    """Distinct-day counts per behaviour, persisted in SQLite."""

    def __init__(
        self,
        path: str = ":memory:",
        *,
        min_days: int = 3,
        min_count: int = 5,
        window_days: int = 30,
        critical_min_days: int = 7,
        critical_indicators: FrozenSet[str] = CRITICAL_INDICATORS,
    ) -> None:
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS behaviour ("
            " agent TEXT, user TEXT, template TEXT, indicators TEXT, day TEXT, hits INTEGER,"
            " PRIMARY KEY (agent, user, template, indicators, day)) WITHOUT ROWID"
        )
        self.min_days = min_days
        self.min_count = min_count
        self.window_days = window_days
        self.critical_min_days = critical_min_days
        self.critical_indicators = critical_indicators
        self.suppressed = 0
        self._pending: Counter = Counter()

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> Optional["BehaviourBaseline"]:
        """Build the baseline described by ``config['behaviour_baseline']``, if enabled."""
        settings = config.get("behaviour_baseline", {})
        if not settings.get("enabled", True):
            return None
        return cls(
            settings.get("path", "models/behaviour_baseline.sqlite"),
            min_days=int(settings.get("min_days", 3)),
            min_count=int(settings.get("min_count", 5)),
            window_days=int(settings.get("window_days", 30)),
            critical_min_days=int(settings.get("critical_min_days", 7)),
        )

    def observe(self, key: BehaviourKey, day: str) -> None:
        """Record one occurrence of ``key`` on ``day`` (YYYY-MM-DD)."""
        self._pending[(key.agent, key.user, key.template, ",".join(key.indicators), day)] += 1

    def flush(self) -> None:
        """Persist buffered observations."""
        if not self._pending:
            return
        self._db.executemany(
            "INSERT INTO behaviour VALUES (?, ?, ?, ?, ?, ?)"
            " ON CONFLICT DO UPDATE SET hits = hits + excluded.hits",
            [(*row, hits) for row, hits in self._pending.items()],
        )
        self._db.commit()
        self._pending.clear()

    def _window_start(self, today: str) -> str:
        return (date.fromisoformat(today) - timedelta(days=self.window_days)).isoformat()

    def _history(self, key: BehaviourKey, today: str) -> tuple[int, int]:
        self.flush()
        days, hits = self._db.execute(
            "SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM behaviour"
            " WHERE agent = ? AND user = ? AND template = ? AND indicators = ?"
            " AND day >= ? AND day <= ?",
            (key.agent, key.user, key.template, ",".join(key.indicators),
             self._window_start(today), today),
        ).fetchone()
        return int(days), int(hits)

    def seen_days(self, key: BehaviourKey, today: str) -> int:
        """Distinct days ``key`` was seen within the window ending ``today``."""
        return self._history(key, today)[0]

    def is_established(self, key: BehaviourKey, today: str) -> bool:
        """Whether ``key`` recurs often enough to be treated as routine."""
        days, hits = self._history(key, today)
        required = (
            self.critical_min_days
            if self.critical_indicators.intersection(key.indicators)
            else self.min_days
        )
        return days >= required and hits >= self.min_count

    def prune(self, today: str) -> None:
        """Forget days that fell out of the window."""
        self.flush()
        self._db.execute("DELETE FROM behaviour WHERE day < ?", (self._window_start(today),))
        self._db.commit()

    def close(self) -> None:
        self.flush()
        self._db.close()
