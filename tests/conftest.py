"""Shared pytest fixtures for ClaimProof tests."""

from __future__ import annotations

import pytest

from claimproof import ClaimProofSession


@pytest.fixture
def session() -> ClaimProofSession:
    sess = ClaimProofSession(session_id="test_session")
    yield sess
    sess.close()
