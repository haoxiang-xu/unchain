import cryptography
import pytest

from unchain._crypto_runtime import crypto_runtime_proof


def test_actual_crypto_preserves_legacy_aes_gcm_and_rejects_tampering():
    proof = crypto_runtime_proof()
    assert proof["cryptography_version"] == cryptography.__version__
    assert proof["legacy_aes_gcm_decrypt"] is True
    assert proof["aes_gcm_round_trip"] is True
    assert proof["tampered_aad_rejected"] is True
    assert proof["runtime_manifest"]["runtime"] == "unchain"


@pytest.mark.parametrize("version", ["48.0.1", "49.0.0", "50.0.2", "51.0.0rc1"])
def test_crypto_proof_rejects_legacy_or_prerelease_runtime(version, monkeypatch):
    monkeypatch.setattr(cryptography, "__version__", version)
    with pytest.raises(RuntimeError, match="legacy fallback is forbidden"):
        crypto_runtime_proof()
