"""Link the offline host adapter in isolation and ship just its executable and checksum."""

import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def install():
    root = Path(__file__).resolve().parents[1]
    target = root / "src/tfcd/bin"
    target.mkdir(exist_ok=True)
    with TemporaryDirectory() as work:
        folder = Path(work) / "artifacts"
        subprocess.run(["bash", root / "tools/onboard_native.sh", folder], cwd=root, check=True)
        name = "tfcd-onboard-send"
        original = folder / name
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        shutil.copy(original, target / name)
        (target / "onboard.sha256").write_text(f"{digest}  bin/{name}\n", encoding="ascii")


if __name__ == "__main__":
    install()
