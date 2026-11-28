"""Public entry point for microarchitecture performance prediction."""

from core.arch.performance.bandwidth import (
    BandwidthPrediction,
    BandwidthRequest,
    ConfiguredBandwidthPredictor,
    SharedHBMConfig,
)
from core.arch.performance.cube import CubePrediction, CubeRequest, ConfiguredCubePredictor
from core.arch.performance.vector import ConfiguredVectorPredictor, VectorPrediction, VectorRequest


class ArchitecturePerformance:
    """Own and invoke all performance models for one microarchitecture."""

    def __init__(
        self,
        models,
        vec_intrinsics,
        vec_no_conflict,
        aic_clock_mhz,
        aiv_clock_mhz,
        vec_states=None,
    ):
        bandwidth_config = models.get("bandwidth", {})
        shared_hbm = bandwidth_config.get("shared_hbm")
        self.shared_hbm = (
            SharedHBMConfig(**shared_hbm) if shared_hbm is not None else None
        )
        cube_config = models.get("cube", {})
        vector_config = models.get("vector", {})
        if not bandwidth_config or not cube_config:
            raise ValueError("Architecture requires bandwidth and cube performance models")
        self._bandwidth = ConfiguredBandwidthPredictor(bandwidth_config)
        self._cube = ConfiguredCubePredictor(cube_config, aic_clock_mhz)
        self._vector = ConfiguredVectorPredictor(
            vector_config,
            vec_intrinsics,
            vec_no_conflict,
            aiv_clock_mhz,
            states=vec_states,
        )

    def supports_bandwidth(self, src_mem, dst_mem):
        return self._bandwidth.supports(src_mem, dst_mem)

    def predict_bandwidth(self, request):
        return self._bandwidth.predict(request)

    def copy_service_us(self, request):
        return self._bandwidth.copy_service_us(request)

    def predict_bandwidth_many(self, requests):
        return self._bandwidth.predict_many(requests)

    def predict_cube(self, request):
        return self._cube.predict(request)

    def predict_vector(self, request):
        return self._vector.predict(request)

    def set_bandwidth_scale(self, scale):
        self._bandwidth.set_bandwidth_scale(scale)

    def set_l2_hit_rate(self, hit_rate):
        """§84: set global L2 hit rate for equivalent-bandwidth MTE2 adjustment."""
        self._bandwidth.set_l2_hit_rate(hit_rate)

    @property
    def l2_hit_rate(self):
        return self._bandwidth.l2_hit_rate

    def set_compute_clocks(self, aic_clock_mhz, aiv_clock_mhz):
        self._cube.set_clock_mhz(aic_clock_mhz)
        self._vector.set_clock_mhz(aiv_clock_mhz)

__all__ = [
    "ArchitecturePerformance",
    "BandwidthPrediction",
    "BandwidthRequest",
    "CubePrediction",
    "CubeRequest",
    "VectorPrediction",
    "VectorRequest",
]
