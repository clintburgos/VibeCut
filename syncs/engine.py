"""Minimal declarative When / Where / Then synchronization bus for WYSIWID concepts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class SyncRule:
    """Single declarative rule mediating independent concepts without direct coupling."""
    name: str
    when: str
    where: Callable[[Dict[str, Any]], bool]
    then: Callable[[Dict[str, Any]], Optional[str]]


class SyncBus:
    """Execute matching declarative rules and record an explicit runtime trace."""

    def __init__(self, rules: List[SyncRule]) -> None:
        self.rules = list(rules)

    def run(
        self,
        initial_event: str,
        ctx: Dict[str, Any],
        max_steps: int = 64,
        on_rule_start: Optional[Callable[[SyncRule, str, Dict[str, Any]], None]] = None,
        on_rule_complete: Optional[Callable[[SyncRule, str, Optional[str], Dict[str, Any]], None]] = None,
    ) -> List[str]:
        """Dispatch initial_event and follow emitted events until quiescent."""
        trace: List[str] = []
        queue: List[str] = [initial_event]
        steps = 0
        while queue:
            ev = queue.pop(0)
            matched = [r for r in self.rules if r.when == ev and r.where(ctx)]
            for rule in matched:
                if steps >= max_steps:
                    raise RuntimeError(
                        f"SyncBus exceeded max_steps={max_steps} at event={ev!r} (rule={rule.name!r})"
                    )
                steps += 1
                trace.append(f"{ev} -> [{rule.name}]")
                if on_rule_start is not None:
                    on_rule_start(rule, ev, ctx)
                next_ev = rule.then(ctx)
                if on_rule_complete is not None:
                    on_rule_complete(rule, ev, next_ev, ctx)
                if next_ev:
                    queue.append(next_ev)
        ctx["sync_trace"] = trace
        return trace
