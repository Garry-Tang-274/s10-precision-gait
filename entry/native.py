"""Build the small testing bridge or use a prebuilt bridge. One controller per process."""

import ctypes as c
import hashlib
from pathlib import Path
import os, sys, subprocess, shutil
import numpy as np

BASE = Path(__file__).resolve().parent
NAME = (
    "precision.dll"
    if sys.platform == "win32"
    else "libprecision.dylib"
    if sys.platform == "darwin"
    else "libprecision.so"
)
SO = BASE / "build" / NAME
STAMP = SO.with_suffix(".sha256")


def build_digest():
    h = hashlib.sha256()
    for f in (BASE / "native.py", BASE / "bridge.cpp", BASE / "s10_precision_gait.hpp", SO):
        h.update(f.read_bytes())
    return h.hexdigest()


def check_build():
    if (
        not SO.is_file()
        or not STAMP.is_file()
        or STAMP.read_text(encoding="ascii").strip() != build_digest()
    ):
        raise RuntimeError("Missing or stale test library. Run python entry/native.py")


def compile_bridge():
    SO.parent.mkdir(parents=True, exist_ok=True)
    if "CXX" in os.environ:
        cmd = [os.environ["CXX"]]
    elif shutil.which("c++"):
        cmd = ["c++"]
    else:
        cmd = [sys.executable, "-m", "ziglang", "cc", "-nostdlib++", "-lc"]
    cmd += [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-exceptions",
        "-fno-rtti",
        "-shared",
    ]
    if sys.platform != "win32":
        cmd += ["-fPIC"]
    cmd += ["-o", str(SO), "bridge.cpp"]
    subprocess.run(cmd, cwd=BASE, check=True)
    STAMP.write_text(build_digest() + "\n", encoding="ascii")
    return SO


class Native:
    """Single live instance in one process. The ONNX hidden history stays upstream."""

    def __init__(self):
        check_build()
        self.lib = c.CDLL(str(SO))
        arr = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
        self.lib.tick_gait.argtypes = [arr, c.c_double, c.c_int, arr]
        self.lib.tick_gait.restype = c.c_double
        self.lib.reset_gait.restype = None
        self.lib.reset_gait()
        self.f = 0
        self.prev = np.zeros(16, dtype=np.float32)
        self.weights = []
        self.heading = 0.0

    def __call__(self, net, obs):
        obs[41:] = self.prev
        orig = net.run(["actions"], {"obs": obs[None]})[0][0]
        self.prev = orig
        patched = orig.copy()
        self.weights.append(self.lib.tick_gait(obs, self.heading, self.f, patched))
        self.f += 1
        return patched


if __name__ == "__main__":
    print(compile_bridge())
