"""Inverse-power curve used to fit and replay archived 9599 measurements."""

MODEL = 'percore_inverse_power_saturation_v1'


def inverse_power_gbps(data_size, cores, b0, alpha, d0, beta):
    """Return aggregate GB/s for physical bytes per core."""
    if beta <= 0:
        raise ValueError('inverse-power calibration requires positive data_beta')
    data_term = 1.0 + (max(d0, 0.0) / data_size) ** beta
    return b0 / (cores ** alpha * data_term) * cores
