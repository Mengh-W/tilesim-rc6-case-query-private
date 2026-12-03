#!/usr/bin/env python3
"""Rebuild the HiVM VFSim wheel from the checked-in upstream wheel and patch."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE_SHA256 = "14566b8df87c9440039d5e708512a29428925b48fa58c0e0dd57c496ea872fe0"
VERSION = "0.3.0+tilesim.hivm2"


def main():
    source = ROOT / "third_party/wheels/vfsimulator-0.3.0-py3-none-any.whl"
    if hashlib.sha256(source.read_bytes()).hexdigest() != BASE_SHA256:
        raise SystemExit("Unexpected upstream VFSim wheel; refusing to apply patch")
    with zipfile.ZipFile(source) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for name, content in files.items():
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        subprocess.run(["patch", "--batch", "-p1", "-i", str(ROOT /
                        "third_party/patches/vfsimulator_0.3_hivm_support.patch")],
                       cwd=directory, check=True)
        files = {name: (directory / name).read_bytes() for name in files}
    # Normalize the catalog for a deterministic wheel; keep the review patch small.
    catalog = "vfsimulator/configs/instruction_catalog.json"
    files[catalog] = (json.dumps(json.loads(files[catalog]), indent=2) + "\n").encode()
    packaged = {}
    for name, content in files.items():
        if name.endswith("/RECORD"):
            continue
        name = name.replace("vfsimulator-0.3.0.dist-info", f"vfsimulator-{VERSION}.dist-info")
        if name.endswith("/METADATA"):
            content = content.replace(b"Version: 0.3.0\n", f"Version: {VERSION}\n".encode())
        packaged[name] = content
    record = f"vfsimulator-{VERSION}.dist-info/RECORD"
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    for name, content in packaged.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        writer.writerow([name, "sha256=" + digest, len(content)])
    writer.writerow([record, "", ""])
    packaged[record] = buffer.getvalue().encode()
    output = ROOT / f"third_party/wheels/vfsimulator-{VERSION}-py3-none-any.whl"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(packaged.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 13, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, content)
    print(output)
    print("sha256:", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
