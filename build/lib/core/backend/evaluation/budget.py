"""Optional cooperative execution limits, disabled for ordinary predictions."""
import time


class EvaluationBudgetExceeded(RuntimeError):
    """Incomplete evaluation must never be interpreted as a latency result."""


class ExecutionBudget:
    def __init__(self, max_steps=None, max_seconds=None):
        self.max_steps = max_steps
        self.deadline = time.monotonic() + max_seconds if max_seconds is not None else None
        self.steps = 0

    def step(self):
        self.steps += 1
        if self.max_steps is not None and self.steps > self.max_steps:
            raise EvaluationBudgetExceeded('Analysis simulation exceeded its semantic-step budget')
        if self.steps == 1 or self.steps % 256 == 0:
            self.check_time()

    def check_time(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise EvaluationBudgetExceeded('Analysis simulation exceeded its wall-time budget')
