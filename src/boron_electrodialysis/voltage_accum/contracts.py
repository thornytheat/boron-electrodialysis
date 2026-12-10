"""Contracts for microbatch voltage/desalination gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VoltageAccumConfig:
    """Hyperparameters for gradient clipping, polarity decay, and revision gating."""

    base_learning_rate: float = 0.08
    max_grad_norm: float = 0.50
    polarity_decay_factor: float = 0.85
    weight_decay: float = 0.01
    target_desalination_rate: float = 0.75
    quantize_scale: int = 1_000_000_000

    def __post_init__(self) -> None:
        if self.base_learning_rate <= 0.0:
            raise ValueError("base_learning_rate must be positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if not (0.0 < self.polarity_decay_factor <= 1.0):
            raise ValueError("polarity_decay_factor must lie in (0, 1]")


@dataclass(frozen=True)
class VoltageWeightState:
    """Snapshot of calibrated electrodialysis desalination model weights."""

    membrane_revision: int
    weights: tuple[float, float, float]
    reversal_count: int
    effective_lr: float
    staged_cell_count: int = 0

    def to_dict(self) -> dict[str, object]:
        """Serialize weight state for storage and API responses."""
        return {
            "membrane_revision": self.membrane_revision,
            "weights": list(self.weights),
            "reversal_count": self.reversal_count,
            "effective_lr": self.effective_lr,
            "staged_cell_count": self.staged_cell_count,
        }


@dataclass(frozen=True)
class AccumulatedStepResult:
    """Diagnostics emitted when staged microbatch gradients commit a step."""

    membrane_revision: int
    total_cells: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    polarity_reversed: bool
    effective_lr: float
    gradient: tuple[float, float, float]
    updated_weights: tuple[float, float, float]

    def to_dict(self) -> dict[str, object]:
        """Serialize gradient step diagnostics."""
        return {
            "membrane_revision": self.membrane_revision,
            "total_cells": self.total_cells,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "polarity_reversed": self.polarity_reversed,
            "effective_lr": self.effective_lr,
            "gradient": list(self.gradient),
            "updated_weights": list(self.updated_weights),
        }
