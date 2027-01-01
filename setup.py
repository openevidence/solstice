"""Optional ordered CPU kernels; NumPy and SciPy also work without a compiler."""
import os
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

# The scalar result of each sum is part of the contract. The SIMD pragmas
# let the compiler vectorize independent outputs; no OpenMP runtime is used.
flags = ["/fp:strict"] if sys.platform == "win32" else ["-ffp-contract=off", "-fno-fast-math", "-fno-math-errno"]
link = []
if sys.platform.startswith("linux"):
    flags += ["-fopenmp-simd", "-pthread"]
    link += ["-pthread", "-Wl,-s"]                                                          # no symbols of functions that only this file knows
elif sys.platform == "darwin":
    link += ["-Wl,-S,-x"]

setup(
    # A portable wheel complements the native wheels on unsupported platforms.
    # Source installs still try the extension and work without it.
    ext_modules=[] if os.environ.get("SOLSTICE_PURE_WHEEL") == "1" else [
        Pybind11Extension(
            "solstice._ordered",
            ["src/solstice/_ordered.cpp"],
            cxx_std=17,
            optional=True,
            extra_compile_args=flags,
            extra_link_args=link,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
