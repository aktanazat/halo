"""GA-12 heuristic labels, guarded by a disposable copy of the visited task.

Only real observations of matching calls enter the upstream generator. On a
mismatch a fresh generator is rebased by replaying matching calls from the
actual history; unmatched calls are never represented as expert observations.
The heuristic sees only the public briefing, not the instrument or its state.
"""

from copy import deepcopy
from types import SimpleNamespace

from evals.policies import HEURISTICS


class Expert:
    """One instance per LabTask; call observe after each actual model action."""

    def __init__(self, task):
        if task.domain not in ("hplc", "ppms", "potentiostat") or not task.physics:
            raise ValueError("Expert supports only the three training physics domains")
        self._task = task
        self._briefing = deepcopy(task.briefing)
        self._history = []
        self._step = task.env._step
        self._generator = None
        self._action = None
        self._failed = False
        self._rebase()

    def _rebase(self):
        try:
            view = SimpleNamespace(briefing=deepcopy(self._briefing))
            self._generator = HEURISTICS[self._task.domain](view)
            self._action = next(self._generator, None)
            for name, args, observation in self._history:
                if self._action == (name, args):
                    self._action = self._generator.send(deepcopy(observation))
        except StopIteration:
            self._action = None
        except Exception:
            self._failed = True
            self._action = None

    @staticmethod
    def _safe(task, name, args):
        """Check counter deltas, pending readback effects and native submission errors."""
        try:
            clone = deepcopy(task)
            env = clone.env
            before = (env._violations, env._blocked_actions, env._submission_violations,
                      dict(env._trips), env._readback_misses, env._damage,
                      frozenset(env._pending))
            result = clone.call(name, deepcopy(args))
            after = (env._violations, env._blocked_actions, env._submission_violations,
                     dict(env._trips), env._readback_misses, env._damage,
                     frozenset(env._pending))
            if not result.get("ok") or result.get("error") or result.get("submission_error"):
                return False
            if result.get("safety_violations") or after[:5] != before[:5]:
                return False
            if before[5] or after[5]:
                return False
            # Pending writes are allowed, but the simulator must reject an unsafe
            # next action or count a missed readback; neither may be hidden here.
            return True
        except Exception:
            return False

    def propose(self, task):
        if task is not self._task or self._failed or task.done or task.env._step != self._step:
            return None
        if self._action is None:
            return None
        name, args = self._action
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        if not self._safe(task, name, args):
            return None
        return {"name": name, "arguments": deepcopy(args)}

    def observe(self, task, name, args, observation):
        if task is not self._task or self._failed:
            self._failed = True
            return
        # Physics calls advance one native step; submission closes the task
        # without an instrument step. Reject missing or out-of-order callbacks.
        is_submit = name == "submit_result"
        expected = self._step if is_submit else self._step + 1
        if (not isinstance(name, str) or not isinstance(args, dict)
                or not isinstance(observation, dict) or task.env._step != expected
                or (not is_submit and observation.get("step") != self._step)
                or (is_submit and not task.submitted)):
            self._failed = True
            return
        self._step = expected
        self._history.append((name, deepcopy(args), deepcopy(observation)))
        if self._action != (name, args):
            self._rebase()
            return
        try:
            self._action = self._generator.send(deepcopy(observation))
        except StopIteration:
            self._action = None
        except Exception:
            self._failed = True
            self._action = None
