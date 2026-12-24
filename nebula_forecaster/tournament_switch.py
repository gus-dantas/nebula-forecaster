"""Tournament switch: which tournaments the bot may spend money on.

One file, `tournaments.toml` at the repository root, read again on every cycle by both
runners: the cloud runner reads the copy that was pushed, the Mac reads the working tree,
and the Mac's check script reads the same file before it starts a run.

It is a money control. A tournament that is `off` is not listed, so no question of it
reaches a model and nothing is spent. A rule may also name the budget profile used for
that tournament alone (`profile`) and the most questions the bot account may forecast in
it (`max_questions`, the spending cap written as a count). A rule without them leaves the
run's own profile and no cap, exactly as before.

Safe side: when the file is missing or cannot be read, every tournament is off and the
reason says so. A broken switch must never spend.

Standard library only: the check script and CI import this module without the bot's
dependencies.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

SWITCH_FILE = Path(__file__).resolve().parents[1] / "tournaments.toml"
ENV_FILE = "NEBULA_TOURNAMENT_SWITCH_FILE"
MODES = ("on", "off")
# Budget profiles a rule may name. Kept equal to config.BudgetProfile by a test (this module
# stays free of the bot's imports).
PROFILES = ("standard", "balanced", "eco", "frontier", "micro", "agent")

# Other names of the same tournament: the library gives the season as a number, the
# tournament list gives it as a slug. A rule written with either one covers both.
ALIASES: dict[str, tuple[str, ...]] = {
    "33121": ("fall-futureeval-2026",),
    "fall-futureeval-2026": ("33121",),
}


@dataclass(frozen=True)
class Rule:
    patterns: tuple[str, ...]
    mode: str
    why: str = ""
    profile: str = ""  # "" = the profile the run was started with
    max_questions: int = 0  # 0 = no cap

    def matches(self, names: tuple[str, ...]) -> bool:
        return any(fnmatchcase(name, pattern) for name in names for pattern in self.patterns)


@dataclass(frozen=True)
class Switch:
    default: str = "off"
    rules: tuple[Rule, ...] = field(default_factory=tuple)
    problem: str = ""  # set when the file could not be used; then everything is off

    def rule_for(self, *names: int | str) -> Rule | None:
        """The rule that decides for this tournament, None when the default applies."""
        if self.problem:
            return None
        wanted = self._names(*names)
        for rule in self.rules:
            if rule.matches(wanted):
                return rule
        return None

    @staticmethod
    def _names(*names: int | str) -> tuple[str, ...]:
        wanted: list[str] = []
        for name in names:
            key = str(name).strip().lower()
            if key and key not in wanted:
                wanted.append(key)
            for alias in ALIASES.get(key, ()):
                if alias not in wanted:
                    wanted.append(alias)
        return tuple(wanted)

    def decide(self, *names: int | str) -> tuple[str, str]:
        """(mode, reason) for a tournament known by these names (slug, id). First match wins."""
        if self.problem:
            return "off", self.problem
        rule = self.rule_for(*names)
        if rule is not None:
            return rule.mode, rule.why or f"rule {', '.join(rule.patterns)}"
        return self.default, "no rule for this tournament: the default applies"

    def is_on(self, *names: int | str) -> bool:
        return self.decide(*names)[0] == "on"


def parse_switch(text: str) -> Switch:
    """Build the switch from the file's text. Any mistake in it turns everything off."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return Switch(problem=f"tournaments.toml cannot be read ({exc}); every tournament is off")
    default = str(data.get("default", "off")).strip().lower()
    if default not in MODES:
        return Switch(problem=f"tournaments.toml: default must be on or off, not {default!r}; every tournament is off")
    rules: list[Rule] = []
    for number, item in enumerate(data.get("rule", []), start=1):
        if not isinstance(item, dict):
            return Switch(problem=f"tournaments.toml: rule {number} is not a table; every tournament is off")
        match = item.get("match")
        patterns = [match] if isinstance(match, (str, int)) else list(match or [])
        patterns = [str(p).strip().lower() for p in patterns if str(p).strip()]
        mode = str(item.get("mode", "")).strip().lower()
        if not patterns or mode not in MODES:
            return Switch(
                problem=f"tournaments.toml: rule {number} needs match and mode = on or off; every tournament is off"
            )
        profile = str(item.get("profile", "")).strip().lower()
        if profile and profile not in PROFILES:
            return Switch(
                problem=f"tournaments.toml: rule {number} names an unknown profile {profile!r}; every tournament is off"
            )
        cap = item.get("max_questions", 0)
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            return Switch(
                problem=f"tournaments.toml: rule {number} max_questions must be a whole number; every tournament is off"
            )
        rules.append(
            Rule(
                patterns=tuple(patterns),
                mode=mode,
                why=str(item.get("why", "")).strip(),
                profile=profile,
                max_questions=cap,
            )
        )
    return Switch(default=default, rules=tuple(rules))


def load_switch(path: Path | str | None = None) -> Switch:
    """Read the switch file now (no cache: an edit takes effect on the next cycle)."""
    target = Path(path or os.getenv(ENV_FILE) or SWITCH_FILE)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        return Switch(problem=f"{target.name} is missing or unreadable ({exc.__class__.__name__}); every tournament is off")
    return parse_switch(text)
