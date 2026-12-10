"""Shift-invariant dispersion scaling and polarization weighting for ion flux."""

from .contracts import (
    AlignedFluxBatch,
    AlignedIonCell,
    ChannelDispersion,
    FluxAlignmentConfig,
)
from .service import (
    IonFluxAlignService,
    compute_shifted_dispersion,
    stabilized_polarization_weights,
)

__all__ = [
    "AlignedFluxBatch",
    "AlignedIonCell",
    "ChannelDispersion",
    "FluxAlignmentConfig",
    "IonFluxAlignService",
    "compute_shifted_dispersion",
    "stabilized_polarization_weights",
]
