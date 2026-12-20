"""Build host-matched Linux binaries and a Python-ABI-independent platform wheel."""

import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class Build(build_py):
    def run(self):
        root = Path(__file__).resolve().parent
        subprocess.run(["bash", "tools/compile.sh"], cwd=root, check=True)
        super().run()


class Wheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


setup(distclass=NativeDistribution, cmdclass={"build_py": Build, "bdist_wheel": Wheel})
