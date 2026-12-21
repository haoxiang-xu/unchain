import base64
import csv
import hashlib
import io
import zipfile

import pytest

from unchain import _crypto_build as build


def test_download_rejects_changed_source_before_extraction(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def geturl(self):
            return "https://example.test/source"

    monkeypatch.setattr(build.urllib.request, "urlopen", lambda *a, **k: Response(b"changed"))
    destination = tmp_path / "source.tar.gz"
    with pytest.raises(RuntimeError, match="SHA-256"):
        build.download_verified("https://example.test/source", "0" * 64, destination)
    assert not destination.exists()


def test_download_rejects_insecure_redirect(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        def geturl(self):
            return "http://example.test/source"

    monkeypatch.setattr(build.urllib.request, "urlopen", lambda *a, **k: Response(b"source"))
    with pytest.raises(RuntimeError, match="HTTPS"):
        build.download_verified("https://example.test/source", "0" * 64, tmp_path / "source")


def test_static_license_is_installed_metadata_and_every_record_hash_matches(tmp_path):
    wheel = tmp_path / "cryptography.whl"
    prefix = "cryptography-51.0.0.dist-info/"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(prefix + "METADATA", "Metadata-Version: 2.4\nName: cryptography\nVersion: 51.0.0\n\nbody\n")
        archive.writestr(prefix + "RECORD", "old\n")
        archive.writestr("cryptography/__init__.py", "__version__ = '51.0.0'\n")
    license_path = tmp_path / "LICENSE.txt"
    license_path.write_text("OpenSSL test license")
    build.add_openssl_license(wheel, license_path)
    with zipfile.ZipFile(wheel) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert archive.read(prefix + "licenses/openssl/LICENSE.txt") == license_path.read_bytes()
        assert b"License-File: openssl/LICENSE.txt" in archive.read(prefix + "METADATA")
        for name, digest, length in csv.reader(io.StringIO(archive.read(prefix + "RECORD").decode())):
            if name.endswith("/RECORD"):
                assert digest == length == ""
            else:
                data = archive.read(name)
                expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                assert digest == "sha256=" + expected and int(length) == len(data)


def test_wrong_architecture_fails_before_any_download(tmp_path, monkeypatch):
    monkeypatch.setattr(build.sys, "platform", "darwin")
    monkeypatch.setattr(build.platform, "machine", lambda: "arm64")
    with pytest.raises(RuntimeError, match="x86_64"):
        build.build_intel_wheel(tmp_path / "output")
    assert not (tmp_path / "output").exists()
