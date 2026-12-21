"""Build the patched Intel macOS dependency used by self-contained apps.

Upstream no longer publishes Intel wheels. This is an explicit build tool; it
never runs during ordinary imports or installs and never falls back to 48.x.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile


CRYPTOGRAPHY_VERSION = "51.0.0"
OPENSSL_VERSION = "3.5.10"
SOURCES = {
    "cryptography": (
        "https://files.pythonhosted.org/packages/11/47/8efef61675188cc7d2c2aa1198510e945f09da25be72865373a39fc6e8d6/cryptography-51.0.0.tar.gz",
        "e0de4d4939458eb3e8efac86b398959959930babc6931572792f9ba8e5c5d47d",
    ),
    "openssl": (
        "https://github.com/openssl/openssl/releases/download/openssl-3.5.10/openssl-3.5.10.tar.gz",
        "809c73022dfbda5dc7c6c6908cb838d59cbbace61c02f4e6b5cbf0b3c456ca03",
    ),
}


def download_verified(url: str, digest: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response:
        if not response.geturl().startswith("https://"):
            raise RuntimeError("source download must remain HTTPS")
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output)
    if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
        destination.unlink()
        raise RuntimeError("source archive SHA-256 mismatch")


def add_openssl_license(wheel: Path, license_path: Path) -> None:
    """Retain the statically linked dependency's license in the wheel RECORD."""
    with zipfile.ZipFile(wheel) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    metadata = next(name for name in files if name.endswith(".dist-info/METADATA"))
    prefix = metadata.rsplit("/", 1)[0]
    record = prefix + "/RECORD"
    files[prefix + "/licenses/openssl/LICENSE.txt"] = license_path.read_bytes()
    header, separator, body = files[metadata].partition(b"\n\n")
    if not separator:
        raise RuntimeError("wheel metadata has no header boundary")
    files[metadata] = header + b"\nLicense-File: openssl/LICENSE.txt\n\n" + body
    rows = []
    for name, content in sorted(files.items()):
        if name == record:
            continue
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        rows.append((name, "sha256=" + digest, str(len(content))))
    rows.append((record, "", ""))
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(rows)
    files[record] = output.getvalue().encode()
    replacement = wheel.with_suffix(".tmp")
    with zipfile.ZipFile(replacement, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    replacement.replace(wheel)


def build_intel_wheel(output_dir: Path, *, deployment_target: str = "12.0") -> dict:
    if sys.platform != "darwin" or platform.machine() != "x86_64":
        raise RuntimeError("Intel crypto build requires an x86_64 macOS Python process")
    if not re.fullmatch(r"[0-9]+\.[0-9]+", deployment_target):
        raise ValueError("deployment target must be major.minor")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    def run(arguments: list[str], *, cwd: Path, environment: dict) -> None:
        subprocess.run(arguments, cwd=cwd, env=environment, check=True, stdout=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="intel-crypto-", dir=output_dir) as temporary:
        root = Path(temporary)
        for name, (url, digest) in SOURCES.items():
            archive_path = root / (name + ".tar.gz")
            download_verified(url, digest, archive_path)
            with tarfile.open(archive_path) as archive:
                archive.extractall(root, filter="data")
        openssl = root / ("openssl-" + OPENSSL_VERSION)
        prefix = root / "openssl-static"
        environment = dict(os.environ)
        environment.update({
            "MACOSX_DEPLOYMENT_TARGET": deployment_target,
            "ARCHFLAGS": "-arch x86_64",
            "CARGO_BUILD_TARGET": "x86_64-apple-darwin",
            "CARGO_TARGET_DIR": str(root / "cargo-target"),
            "OPENSSL_DIR": str(prefix),
            "OPENSSL_STATIC": "1",
            # rustc <1.99 can produce unloadable stripped proc-macros on macOS
            # 27 (rust-lang/rust#157750). These are build-time libraries only.
            "CARGO_PROFILE_RELEASE_STRIP": "none",
        })
        run(["./Configure", "darwin64-x86_64-cc", "no-shared", "no-tests", "no-module", "--prefix=" + str(prefix)], cwd=openssl, environment=environment)
        run(["make", "-j4"], cwd=openssl, environment=environment)
        run(["make", "install_sw"], cwd=openssl, environment=environment)
        wheel_dir = root / "wheelhouse"
        run([
            sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir",
            "--no-binary=cryptography", "--wheel-dir", str(wheel_dir),
            str(root / "cryptography.tar.gz"),
        ], cwd=root, environment=environment)
        wheels = list(wheel_dir.glob("cryptography-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError("expected exactly one built cryptography wheel")
        add_openssl_license(wheels[0], openssl / "LICENSE.txt")
        destination = output_dir / wheels[0].name
        shutil.copy2(wheels[0], destination)
        result = {
            "schema": "unchain.intel-crypto-build.v1",
            "cryptography_version": CRYPTOGRAPHY_VERSION,
            "openssl_version": OPENSSL_VERSION,
            "architecture": "x86_64",
            "deployment_target": deployment_target,
            "source_sha256": {name: digest for name, (_url, digest) in SOURCES.items()},
            "wheel": str(destination),
            "wheel_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }
        (output_dir / "crypto-build-evidence.json").write_text(json.dumps(result, indent=2) + "\n")
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--deployment-target", default="12.0")
    args = parser.parse_args()
    print(json.dumps(build_intel_wheel(args.output_dir, deployment_target=args.deployment_target)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
