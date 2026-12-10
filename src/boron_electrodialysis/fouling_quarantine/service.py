"""Outlier membrane-stack fouling attenuation, quarantine, and score scaling."""

from __future__ import annotations

import math
from statistics import median
from typing import Iterable, Mapping, Sequence

from boron_electrodialysis.brine_cell_ingest.contracts import BrineCellReading
from boron_electrodialysis.ion_flux_align.contracts import AlignedIonCell

from .contracts import (
    FoulingAssessment,
    FoulingPolicy,
    QuarantineDecision,
    StaleRevisionError,
)


def stabilized_conductivity_scores(
    raw_scores: Mapping[str, float],
    temperature: float = 10.0,
) -> dict[str, float]:
    """Normalize extreme conductivity health scores without overflow or underflow.

    Works stably across extreme score magnitudes (for example +1500 or -1500)
    by shifting exponents relative to the maximum finite scaled score.
    """
    if not raw_scores:
        return {}
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    ordered_keys = sorted(raw_scores.keys())
    scaled: dict[str, float] = {}
    for key in ordered_keys:
        val = float(raw_scores[key])
        if not math.isfinite(val):
            raise ValueError(f"non-finite conductivity score for {key}")
        scaled[key] = val / temperature

    peak = max(scaled.values())
    shifted = {
        key: math.exp(max(-700.0, val - peak))
        for key, val in scaled.items()
    }
    denom = math.fsum(shifted[key] for key in ordered_keys)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(ordered_keys))
        return {key: uniform for key in ordered_keys}
    return {key: shifted[key] / denom for key in ordered_keys}


def _robust_scale(values: Sequence[float]) -> tuple[float, float]:
    """Return robust center (median) and scaled median absolute deviation."""
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    med = float(median(ordered))
    abs_devs = sorted(abs(v - med) for v in ordered)
    mad = float(median(abs_devs))
    # 1.4826 aligns MAD with normal dispersion while remaining outlier-resistant.
    scaled_mad = 1.4826 * mad
    return med, scaled_mad


class FoulingQuarantineService:
    """Evaluates membrane stacks for scaling/fouling and fences revisions."""

    def __init__(self, policy: FoulingPolicy | None = None) -> None:
        self._policy = policy or FoulingPolicy()
        self._active_revision = 0
        self._active_holds: dict[str, QuarantineDecision] = {}
        self._revision_history: dict[int, dict[str, QuarantineDecision]] = {0: {}}

    @property
    def policy(self) -> FoulingPolicy:
        """Return immutable fouling policy."""
        return self._policy

    @property
    def active_revision(self) -> int:
        """Return highest accepted membrane revision."""
        return self._active_revision

    def get_active_holds(self) -> dict[str, QuarantineDecision]:
        """Return copy of currently quarantined membrane stacks."""
        return dict(self._active_holds)

    def _check_revision(self, membrane_revision: int) -> None:
        if membrane_revision < self._active_revision:
            raise StaleRevisionError(
                f"stale membrane revision {membrane_revision} < active {self._active_revision}"
            )

    def _aggregate_stack_profiles(
        self,
        items: Iterable[tuple[str, float, float]],
    ) -> dict[str, tuple[float, float]]:
        grouped: dict[str, list[tuple[float, float]]] = {}
        for stack_id, resistance, conductivity in items:
            grouped.setdefault(stack_id, []).append((resistance, conductivity))
        profiles: dict[str, tuple[float, float]] = {}
        for stack_id in sorted(grouped.keys()):
            pairs = grouped[stack_id]
            n = float(len(pairs))
            mean_res = math.fsum(p[0] for p in pairs) / n
            mean_cond = math.fsum(p[1] for p in pairs) / n
            profiles[stack_id] = (mean_res, mean_cond)
        return profiles

    def evaluate_readings(
        self,
        readings: Iterable[BrineCellReading],
        membrane_revision: int,
    ) -> FoulingAssessment:
        """Evaluate fouling status directly from active BrineCellReadings."""
        active_tuples = [
            (r.stack_id, r.membrane_resistance_ohm_cm2, r.conductivity_ms_cm)
            for r in readings
            if r.active_mask and not r.is_padding and not r.acid_wash
        ]
        return self._evaluate_profiles(
            self._aggregate_stack_profiles(active_tuples),
            membrane_revision=membrane_revision,
        )

    def evaluate_aligned_cells(
        self,
        cells: Iterable[AlignedIonCell],
        membrane_revision: int,
    ) -> FoulingAssessment:
        """Evaluate fouling status from aligned ion-flux cells."""
        active_tuples = [
            (c.stack_id, c.membrane_resistance_ohm_cm2, c.conductivity_ms_cm)
            for c in cells
        ]
        return self._evaluate_profiles(
            self._aggregate_stack_profiles(active_tuples),
            membrane_revision=membrane_revision,
        )

    def _evaluate_profiles(
        self,
        profiles: Mapping[str, tuple[float, float]],
        membrane_revision: int,
    ) -> FoulingAssessment:
        self._check_revision(membrane_revision)

        if not profiles:
            self._active_revision = membrane_revision
            self._revision_history[membrane_revision] = dict(self._active_holds)
            return FoulingAssessment(
                membrane_revision=membrane_revision,
                decisions=(),
                attenuations={},
                quarantined_stacks=(),
                attenuated_stacks=(),
            )

        resistances = [profiles[sid][0] for sid in sorted(profiles.keys())]
        med_res, scale_res = _robust_scale(resistances)

        raw_cond_scores = {
            sid: profiles[sid][1] - (2.0 * profiles[sid][0])
            for sid in sorted(profiles.keys())
        }
        cond_weights = stabilized_conductivity_scores(
            raw_cond_scores,
            temperature=self._policy.score_temperature,
        )

        decisions: list[QuarantineDecision] = []
        attenuations: dict[str, float] = {}
        quarantined: list[str] = []
        attenuated: list[str] = []

        for stack_id in sorted(profiles.keys()):
            mean_res, mean_cond = profiles[stack_id]
            if scale_res > 1e-9:
                robust_z = (mean_res - med_res) / scale_res
            else:
                robust_z = 0.0 if abs(mean_res - med_res) <= 1e-9 else (
                    (mean_res - med_res) / max(1.0, abs(med_res) * 0.1)
                )

            if (
                mean_res >= self._policy.hard_resistance_ohm_cm2
                or mean_cond < self._policy.min_conductivity_ms_cm
                or robust_z >= self._policy.quarantine_z_threshold
            ):
                status = "quarantined"
                att_factor = 0.0
                reason = "severe_membrane_fouling_outlier"
                quarantined.append(stack_id)
            elif robust_z >= self._policy.attenuate_z_threshold:
                status = "attenuated"
                excess = robust_z - self._policy.attenuate_z_threshold
                att_factor = max(
                    self._policy.min_attenuation_factor,
                    1.0 / (1.0 + excess),
                )
                reason = "moderate_scaling_attenuated"
                attenuated.append(stack_id)
            else:
                status = "healthy"
                att_factor = 1.0
                reason = "within_nominal_bounds"

            decision = QuarantineDecision(
                stack_id=stack_id,
                membrane_revision=membrane_revision,
                status=status,
                attenuation=att_factor,
                mean_resistance_ohm_cm2=mean_res,
                mean_conductivity_ms_cm=mean_cond,
                robust_zscore=robust_z,
                conductivity_weight=cond_weights[stack_id],
                reason=reason,
            )
            decisions.append(decision)
            attenuations[stack_id] = att_factor
            if status == "quarantined":
                self._active_holds[stack_id] = decision
            elif stack_id in self._active_holds:
                del self._active_holds[stack_id]

        self._active_revision = membrane_revision
        self._revision_history[membrane_revision] = dict(self._active_holds)
        return FoulingAssessment(
            membrane_revision=membrane_revision,
            decisions=tuple(decisions),
            attenuations=attenuations,
            quarantined_stacks=tuple(quarantined),
            attenuated_stacks=tuple(attenuated),
        )

    def rollback_to_revision(self, target_revision: int) -> dict[str, QuarantineDecision]:
        """Restore quarantine holds to target_revision and drop newer revisions."""
        if target_revision not in self._revision_history:
            raise KeyError(f"unknown fouling revision snapshot: {target_revision}")
        self._active_holds = dict(self._revision_history[target_revision])
        self._active_revision = target_revision
        for rev in list(self._revision_history.keys()):
            if rev > target_revision:
                del self._revision_history[rev]
        return dict(self._active_holds)

    def rebuild_from_decision_rows(
        self,
        decision_rows: Iterable[Mapping[str, object]],
        timeline_revisions: Sequence[int],
        terminal_revision: int,
    ) -> dict[str, QuarantineDecision]:
        """Reconstruct the merged hard-hold set from persisted ledger decision rows.

        After a batch retraction the ledger has deactivated that batch's hold
        rows; replaying the surviving revisions' quarantine/attenuation rows in
        revision order applies the same merge rule as live evaluation
        (``quarantined`` adds a hard hold; a later ``attenuated`` verdict clears
        it). A revision with only healthy stacks has no persisted rows but still
        gets an empty history checkpoint so later rollbacks to that revision
        work. Revision history is rebuilt and the terminal retraction revision
        stamps the resulting hold map, making this service agree with the WAL
        ledger.
        """
        self._active_holds: dict[str, QuarantineDecision] = {}
        self._revision_history = {0: {}}
        grouped: dict[int, list[Mapping[str, object]]] = {}
        for row in decision_rows:
            grouped.setdefault(int(row["revision"]), []).append(row)

        for revision in sorted(int(rev) for rev in timeline_revisions):
            for row in grouped.get(revision, ()):
                stack_id = str(row["stack_id"])
                status = str(row["status"])
                if status == "quarantined":
                    self._active_holds[stack_id] = QuarantineDecision(
                        stack_id=stack_id,
                        membrane_revision=revision,
                        status="quarantined",
                        attenuation=float(row.get("attenuation", 0.0) or 0.0),
                        mean_resistance_ohm_cm2=0.0,
                        mean_conductivity_ms_cm=0.0,
                        robust_zscore=0.0,
                        conductivity_weight=0.0,
                        reason=str(row.get("reason", "severe_membrane_fouling_outlier")),
                    )
                elif stack_id in self._active_holds:
                    # A later moderate verdict supersedes a hard hold; healthy
                    # revisions simply carry no persisted decision rows.
                    del self._active_holds[stack_id]
            self._active_revision = revision
            self._revision_history[revision] = dict(self._active_holds)

        self._active_revision = int(terminal_revision)
        self._revision_history[int(terminal_revision)] = dict(self._active_holds)
        return dict(self._active_holds)
