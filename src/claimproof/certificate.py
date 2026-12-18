"""Deterministic Claim-Proof Certificate issuance and independent verification."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from claimproof.models import (
    ClaimSpec,
    HazardFinding,
    HazardType,
    InvariantResult,
    Severity,
    Verdict,
)

if TYPE_CHECKING:
    from claimproof.runtime import ClaimProofSession

CERTIFICATE_VERSION = "1.0.0"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _values_match(a: Any, b: Any, tolerance: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        fa = float(a)
        fb = float(b)
        return abs(fa - fb) <= tolerance
    except (TypeError, ValueError):
        return str(a) == str(b)


class ClaimProofCertificate(BaseModel):
    """Machine-checkable provenance and verification certificate for a numeric/data claim."""

    certificate_version: str = CERTIFICATE_VERSION
    session_id: str
    verdict: Verdict
    claim: ClaimSpec
    execution_graph_digest: str
    steps: list[dict[str, Any]] = Field(default_factory=list)
    invariants: list[InvariantResult] = Field(default_factory=list)
    hazards: list[HazardFinding] = Field(default_factory=list)
    issued_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    certificate_hash: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        """Return the canonical dict hashed into certificate_hash (excludes issued_at & certificate_hash)."""
        data = self.model_dump(mode="json")
        data.pop("issued_at", None)
        data.pop("certificate_hash", None)
        return data

    def compute_hash(self) -> str:
        return _sha256_hex(_canonical_json(self.canonical_payload()))


class VerificationReport(BaseModel):
    """Result of independently verifying a ClaimProofCertificate."""

    valid: bool
    hash_valid: bool
    verdict_consistent: bool
    replay_checked: bool = False
    replay_matched: bool | None = None
    expected_hash: str
    actual_hash: str
    expected_verdict: Verdict
    actual_verdict: Verdict
    errors: list[str] = Field(default_factory=list)


def compute_expected_verdict(
    invariants: list[InvariantResult],
    hazards: list[HazardFinding],
) -> Verdict:
    """Deterministic verdict rule from invariants and hazard severities."""
    has_error_hazard = any(h.severity == Severity.ERROR for h in hazards)
    has_failed_critical_inv = any(inv.critical and not inv.passed for inv in invariants)
    if has_error_hazard or has_failed_critical_inv:
        return Verdict.REJECT

    has_warn_hazard = any(h.severity == Severity.WARN for h in hazards)
    has_failed_noncritical_inv = any((not inv.critical) and (not inv.passed) for inv in invariants)
    if has_warn_hazard or has_failed_noncritical_inv:
        return Verdict.WARN

    return Verdict.VERIFIED


def _evaluate_invariants(
    hazards: list[HazardFinding],
    claim: ClaimSpec,
) -> list[InvariantResult]:
    """Evaluate the five explicit ClaimProof verification invariants."""
    invariants: list[InvariantResult] = []

    # 1. Row conservation
    row_hazards = [
        h
        for h in hazards
        if h.hazard_type in (HazardType.JOIN_FANOUT, HazardType.NULL_ATTRITION)
        and h.severity == Severity.ERROR
    ]
    invariants.append(
        InvariantResult(
            name="row_conservation",
            passed=len(row_hazards) == 0,
            critical=True,
            message=(
                "No silent row multiplication or critical row attrition detected."
                if not row_hazards
                else f"Row conservation violated by {len(row_hazards)} error hazard(s)."
            ),
            details={"violating_hazards": [h.hazard_type.value for h in row_hazards]},
        )
    )

    # 2. Key uniqueness
    dup_hazards = [
        h
        for h in hazards
        if h.hazard_type == HazardType.DUPLICATE_KEYS and h.severity == Severity.ERROR
    ]
    invariants.append(
        InvariantResult(
            name="key_uniqueness",
            passed=len(dup_hazards) == 0,
            critical=True,
            message=(
                "All checked primary and lookup join keys are unique."
                if not dup_hazards
                else f"Key uniqueness violated by {len(dup_hazards)} duplicate-key finding(s)."
            ),
            details={"violating_step_ids": [h.step_id for h in dup_hazards]},
        )
    )

    # 3. Measure conservation
    measure_hazards = [
        h
        for h in hazards
        if h.hazard_type
        in (HazardType.JOIN_FANOUT, HazardType.GRAIN_MISMATCH, HazardType.NULL_ATTRITION)
        and h.severity == Severity.ERROR
    ]
    invariants.append(
        InvariantResult(
            name="measure_conservation",
            passed=len(measure_hazards) == 0,
            critical=True,
            message=(
                "Aggregated measures are free of silent fan-out, grain-mismatch, or NULL-loss distortion."
                if not measure_hazards
                else f"Measure conservation violated by {len(measure_hazards)} error hazard(s)."
            ),
            details={"violating_hazards": [h.hazard_type.value for h in measure_hazards]},
        )
    )

    # 4. Temporal validity (SCD2)
    scd2_hazards = [
        h
        for h in hazards
        if h.hazard_type == HazardType.SCD2_LEAKAGE and h.severity == Severity.ERROR
    ]
    invariants.append(
        InvariantResult(
            name="temporal_validity",
            passed=len(scd2_hazards) == 0,
            critical=True,
            message=(
                "No SCD Type-2 historical version leakage detected."
                if not scd2_hazards
                else f"Temporal validity violated by {len(scd2_hazards)} SCD2 leakage finding(s)."
            ),
            details={"violating_step_ids": [h.step_id for h in scd2_hazards]},
        )
    )

    # 5. Claim-value binding
    if claim.claimed_value is None:
        invariants.append(
            InvariantResult(
                name="claim_value_binding",
                passed=True,
                critical=True,
                message=(
                    f"Claim bound directly to query result value: {claim.query_result_value!r}."
                ),
                details={"query_result_value": claim.query_result_value},
            )
        )
    else:
        matched = _values_match(claim.claimed_value, claim.query_result_value, claim.tolerance)
        invariants.append(
            InvariantResult(
                name="claim_value_binding",
                passed=matched,
                critical=True,
                message=(
                    f"Claimed value {claim.claimed_value!r} matches query result "
                    f"{claim.query_result_value!r} within tolerance {claim.tolerance}."
                    if matched
                    else f"Claim mismatch: claimed {claim.claimed_value!r} != query result "
                    f"{claim.query_result_value!r} (tolerance={claim.tolerance})."
                ),
                details={
                    "claimed_value": claim.claimed_value,
                    "query_result_value": claim.query_result_value,
                    "tolerance": claim.tolerance,
                },
            )
        )

    return invariants


def issue_certificate(
    session: ClaimProofSession,
    claim_description: str,
    claimed_value: float | int | str | None = None,
    step_id: str | None = None,
    tolerance: float = 1e-6,
) -> ClaimProofCertificate:
    """Issue a deterministic ClaimProofCertificate for a target (or latest) step."""
    target_step = (
        session.graph.get_step(step_id) if step_id else session.graph.latest_step()
    )
    if target_step is None:
        raise ValueError(
            f"No execution step found in session '{session.session_id}'"
            + (f" for step_id='{step_id}'." if step_id else ".")
        )

    if session.config.get("disable_multi_step_graph"):
        causal_steps = [target_step]
    else:
        causal_steps = session.graph.upstream_steps(target_step.step_id)
    step_ids = [s.step_id for s in causal_steps]
    digest = session.graph.compute_digest(step_ids=step_ids)

    all_hazards: list[HazardFinding] = []
    for s in causal_steps:
        all_hazards.extend(s.hazards)

    # Extract query result value from target step's DataFrame
    from claimproof.runtime import _extract_scalar_claim_value

    df = session.get_step_dataframe(target_step.step_id)
    query_val = _extract_scalar_claim_value(df)

    claim = ClaimSpec(
        description=claim_description,
        claimed_value=claimed_value,
        query_result_value=query_val,
        tolerance=tolerance,
        step_id=target_step.step_id,
    )
    invariants = _evaluate_invariants(all_hazards, claim)
    verdict = compute_expected_verdict(invariants, all_hazards)

    cert = ClaimProofCertificate(
        certificate_version=CERTIFICATE_VERSION,
        session_id=session.session_id,
        verdict=verdict,
        claim=claim,
        execution_graph_digest=digest,
        steps=[s.canonical_summary() for s in causal_steps],
        invariants=invariants,
        hazards=all_hazards,
    )
    cert.certificate_hash = cert.compute_hash()
    return cert


def verify_certificate(
    cert: ClaimProofCertificate | str | dict[str, Any],
    session: ClaimProofSession | None = None,
) -> VerificationReport:
    """Independently verify a ClaimProofCertificate's hash, verdict consistency, and optional live replay."""
    if isinstance(cert, str):
        parsed = ClaimProofCertificate.model_validate_json(cert)
    elif isinstance(cert, dict):
        parsed = ClaimProofCertificate.model_validate(cert)
    else:
        parsed = cert

    errors: list[str] = []

    # 1. Structural checks
    if not parsed.session_id:
        errors.append("Missing session_id.")
    if not parsed.execution_graph_digest:
        errors.append("Missing execution_graph_digest.")
    if not parsed.steps:
        errors.append("Certificate contains zero provenance steps.")

    # 2. Canonical hash check
    expected_hash = parsed.compute_hash()
    actual_hash = parsed.certificate_hash
    hash_valid = bool(actual_hash) and (expected_hash == actual_hash)
    if not hash_valid:
        errors.append(
            f"Certificate hash mismatch: expected {expected_hash}, got {actual_hash}."
        )

    # 3. Verdict consistency check
    expected_verdict = compute_expected_verdict(parsed.invariants, parsed.hazards)
    verdict_consistent = parsed.verdict == expected_verdict
    if not verdict_consistent:
        errors.append(
            f"Verdict inconsistency: certificate states {parsed.verdict.value}, "
            f"but invariants/hazards require {expected_verdict.value}."
        )

    # 4. Optional live replay against session
    replay_checked = False
    replay_matched: bool | None = None
    if session is not None:
        replay_checked = True
        cert_step_ids = [s["step_id"] for s in parsed.steps if "step_id" in s]
        live_digest = session.graph.compute_digest(step_ids=cert_step_ids)
        if live_digest != parsed.execution_graph_digest:
            replay_matched = False
            errors.append(
                f"Live execution_graph_digest mismatch: expected {parsed.execution_graph_digest}, "
                f"live graph has {live_digest}."
            )
        else:
            target_step_id = parsed.claim.step_id or (cert_step_ids[-1] if cert_step_ids else None)
            target_step = session.graph.get_step(target_step_id) if target_step_id else None
            if target_step and target_step.sql and target_step.analysis and target_step.analysis.statement_type == "SELECT":
                from claimproof.runtime import _extract_scalar_claim_value

                try:
                    replayed_df = session.adapter.execute_df(target_step.sql)
                    replayed_val = _extract_scalar_claim_value(replayed_df)
                    if _values_match(replayed_val, parsed.claim.query_result_value, parsed.claim.tolerance):
                        replay_matched = True
                    else:
                        replay_matched = False
                        errors.append(
                            f"Live replay value mismatch: certificate recorded "
                            f"{parsed.claim.query_result_value!r}, live replay produced {replayed_val!r}."
                        )
                except Exception as exc:
                    replay_matched = False
                    errors.append(f"Live replay failed with error: {exc}")
            else:
                replay_matched = True

    valid = (
        len(errors) == 0
        and hash_valid
        and verdict_consistent
        and (replay_matched is not False)
    )
    return VerificationReport(
        valid=valid,
        hash_valid=hash_valid,
        verdict_consistent=verdict_consistent,
        replay_checked=replay_checked,
        replay_matched=replay_matched,
        expected_hash=expected_hash,
        actual_hash=actual_hash,
        expected_verdict=expected_verdict,
        actual_verdict=parsed.verdict,
        errors=errors,
    )
