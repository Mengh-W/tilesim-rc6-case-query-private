"""Online L2 policy on the source-independent event graph scheduler."""
from core.backend.evaluation.graph_scheduler import GraphEventEvaluator
from core.backend.evaluation.cache_tracker import CacheMode


class SDCMEventEvaluator(GraphEventEvaluator):
    def _reset_runtime_state(self):
        super()._reset_runtime_state()
        if self.cache_mode != CacheMode.OFF:
            raise ValueError("Online SDCM cannot combine with local cache occupancy scheduling")

    def _finish_event_preparation(self):
        super()._finish_event_preparation()
        # Preserve the existing SDCM diagnostics at the policy boundary.
        for key, value in list(self.online_profile.items()):
            if key.startswith('graph_'):
                self.online_profile['l2_' + key[6:]] = value
