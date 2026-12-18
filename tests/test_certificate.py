"""Tests for ClaimProofCertificate canonicalization, tamper detection, and live replay."""

from __future__ import annotations

import json

import pandas as pd

from claimproof import ClaimProofSession, Verdict, verify_certificate


def _build_clean_session(session_id: str = "cert_sess") -> ClaimProofSession:
    sess = ClaimProofSession(session_id=session_id)
    sess.register_dataframe(
        "sales",
        pd.DataFrame({"sale_id": [1, 2, 3], "amount": [10.0, 20.0, 30.0]}),
    )
    sess.execute_sql("SELECT SUM(amount) AS total_sales FROM sales")
    return sess


def test_certificate_deterministic_hash_across_runs() -> None:
    s1 = _build_clean_session("same_session_id")
    s2 = _build_clean_session("same_session_id")
    try:
        c1 = s1.issue_certificate("Total sales", claimed_value=60.0)
        c2 = s2.issue_certificate("Total sales", claimed_value=60.0)
        assert c1.verdict == Verdict.VERIFIED
        assert c1.execution_graph_digest == c2.execution_graph_digest
        assert c1.certificate_hash == c2.certificate_hash
        report = verify_certificate(c1, session=s1)
        assert report.valid is True
        assert report.hash_valid is True
        assert report.verdict_consistent is True
        assert report.replay_checked is True
        assert report.replay_matched is True
    finally:
        s1.close()
        s2.close()


def test_certificate_tampering_detected() -> None:
    sess = _build_clean_session()
    try:
        cert = sess.issue_certificate("Total sales", claimed_value=60.0)
        assert verify_certificate(cert).valid is True

        # Tamper with claimed_value in JSON
        tampered = json.loads(cert.model_dump_json())
        tampered["claim"]["claimed_value"] = 999.0
        report = verify_certificate(tampered)
        assert report.valid is False
        assert report.hash_valid is False
        assert any("hash mismatch" in e.lower() for e in report.errors)

        # Tamper with verdict AND recompute hash -> verdict consistency check still catches it!
        tampered2 = json.loads(cert.model_dump_json())
        tampered2["verdict"] = "REJECT"
        from claimproof.certificate import ClaimProofCertificate

        parsed2 = ClaimProofCertificate.model_validate(tampered2)
        parsed2.certificate_hash = parsed2.compute_hash()
        report2 = verify_certificate(parsed2)
        assert report2.valid is False
        assert report2.hash_valid is True
        assert report2.verdict_consistent is False
    finally:
        sess.close()


def test_claim_value_mismatch_rejects_certificate() -> None:
    sess = _build_clean_session()
    try:
        cert = sess.issue_certificate("Total sales", claimed_value=99.0)
        assert cert.verdict == Verdict.REJECT
        binding = next(i for i in cert.invariants if i.name == "claim_value_binding")
        assert binding.passed is False
        assert verify_certificate(cert, session=sess).valid is True
    finally:
        sess.close()


def test_live_replay_detects_mutated_table() -> None:
    sess = _build_clean_session()
    try:
        cert = sess.issue_certificate("Total sales", claimed_value=60.0)
        assert verify_certificate(cert, session=sess).replay_matched is True

        # Mutate underlying data without changing graph steps -> live replay catches drift
        sess.adapter.register_dataframe(
            "sales",
            pd.DataFrame({"sale_id": [1, 2, 3], "amount": [10.0, 20.0, 999.0]}),
        )
        report = verify_certificate(cert, session=sess)
        assert report.valid is False
        assert report.replay_checked is True
        assert report.replay_matched is False
        assert any("replay value mismatch" in e.lower() for e in report.errors)
    finally:
        sess.close()
