"""Fetch the optional Qwen3-0.6B Q4_K_M GGUF and its Apache-2.0 notices.

Read six pinned npm archives as data. No npm client, scripts, runtime,
or model downloads are involved during import or inference.
"""

import argparse
import base64
import hashlib
import json
import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path

STEM = "Qwen3-0.6B-Q4_K_M"
MODEL = STEM + ".gguf"
SIZE = 396_705_472
SHA256 = "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"
VERSION = "0.1.0-alpha.1"
NOTICES = ("LICENSE", "NOTICE", "provenance.json")
# Registry dist.integrity (SHA-512) in order, manifest then five fragments.
PINS = (
    "8n13QVrHDJ8Lij0ilicRhvGeWm3DtUVGqUHSgkUD6kQmgyniQ6zRpuc30ty4lhwaGd081P3mCBN40T1Gzhdo7Q==",
    "rlpP8nYliuSFp9um7J7q/8K5R/TbEpXdJ6ReyKEVPg+IelZniSBLBGfrJI5OxAr8c/1QCp5k+LBiNjwGZ2yyxw==",
    "XTcxtBOQj7y1IdfxdSCH2EyUYl7S3jCOhjEBA8q2o+ACJtS6fYDctBeMlURovsW2rvyWddVzOZWcBBDpA1vAdQ==",
    "lx9x+rUh36P20bdJup9zqdDIn0S+WQ+npYUb/Xh64Xyu+WFqzQtMeisH2kSE/RSqAF5bMtFa2x5YiIJv4+83MA==",
    "isM9b0BIo5UZRjanMfDEzo+yeLKyDA/jtnTOTML9yKG1zu1x3TRJwHTgQtY4p1AYeS1wa17hFAiqle3KvOutVg==",
    "74RjVXnHI90wyomYBcGQYaxZWKXam0JDa69KIsbzrdt4bLpNhrh0JY9qU2K7Zb+s7jXx2/nWVY8Lwn4AIaPPug==",
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _fetch(index, dest):
    name = "tripilot-model-qwen" + (f"-part-{index}" if index else "")
    url = f"https://registry.npmjs.org/{name}/-/{name}-{VERSION}.tgz"
    digest = hashlib.sha512()
    opener = urllib.request.build_opener(_NoRedirect)
    with opener.open(url, timeout=90) as response, dest.open("wb") as out:
        while chunk := response.read(1024**2):
            digest.update(chunk)
            out.write(chunk)
            if out.tell() > 85_000_000:
                raise ValueError(f"{name} exceeds download limit")
    if digest.digest() != base64.b64decode(PINS[index]):
        raise ValueError(f"{name} SHA-512 mismatch")


def _member(archive, name, limit):
    # No archive paths or links are materialized in the filesystem.
    item = archive.getmember("package/" + name)
    if not item.isfile() or item.size > limit:
        raise ValueError(f"unexpected archive entry for {name}")
    return archive.extractfile(item)


def _assemble(stage):
    archive = stage / "package.tgz"
    _fetch(0, archive)
    with tarfile.open(archive, "r:gz") as package:
        for name in NOTICES:
            with _member(package, name, 32_768) as file:
                (stage / f"{STEM}.{name}").write_bytes(file.read())
    manifest = json.loads((stage / f"{STEM}.provenance.json").read_bytes())["model"]
    if manifest["bytes"] != SIZE or manifest["sha256"] != SHA256:
        raise ValueError("unexpected model identity")
    digest = hashlib.sha256()
    with (stage / MODEL).open("wb") as out:
        for index, part in zip(range(1, len(PINS)), manifest["parts"], strict=True):
            _fetch(index, archive)
            start = out.tell()
            fragment = hashlib.sha256()
            with (
                tarfile.open(archive, "r:gz") as package,
                _member(package, "artifacts/weights.part", 80_000_000) as file,
            ):
                while chunk := file.read(1024**2):
                    fragment.update(chunk)
                    digest.update(chunk)
                    out.write(chunk)
            if out.tell() - start != part["bytes"] or fragment.hexdigest() != part["sha256"]:
                raise ValueError(f"invalid fragment {index}")
        if out.tell() != SIZE or digest.hexdigest() != SHA256:
            raise ValueError("assembled GGUF size or SHA-256 mismatch")


def download(directory: Path) -> Path:
    """Stage on the target volume and publish the verified model last."""
    directory.mkdir(parents=True, exist_ok=True)
    names = [*(f"{STEM}.{notice}" for notice in NOTICES), MODEL]
    for name in names:
        if os.path.lexists(directory / name):
            raise FileExistsError(f"refusing to overwrite {directory / name}")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        _assemble(stage)
        for name in names:
            os.link(stage / name, directory / name)
    return directory / MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path.cwd(), help="output directory")
    args = parser.parse_args()
    try:
        print(download(args.out), SHA256)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
