"""Apply in a temporary repo, compare the controller byte for byte; optional cross-compile."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SUB = Path("src/S10_sdk_deploy")
SDK = Path(os.environ.get("S10_SDK", ROOT / "upstream" / SUB)).resolve()
PIN = "603206852b92bdc9c7214ce55c9b5b28efe434b5"
MODEL = "92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d"
PATCH = BASE / "s10-precision.patch"
HEADER = Path("run_policy/s10_precision_gait.hpp")
RUNNER = Path("run_policy/s10_policy_runner.hpp")
CMAKE = Path("CMakeLists.txt")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def from_git(*args):
    return subprocess.check_output(["git", "-C", str(SDK), *args])


def check(dest):
    if from_git("rev-parse", "HEAD").decode().strip() != PIN:
        raise RuntimeError("Required sdk_deploy revision: " + PIN)
    if sha(SDK / "policy/policy.onnx") != MODEL:
        raise RuntimeError("Unexpected model. Check the pinned checkout.")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        (root / SUB / RUNNER.parent).mkdir(parents=True, exist_ok=True)
        for f in (CMAKE, RUNNER):
            clean = from_git("show", "HEAD:" + (SUB / f).as_posix())
            if (SDK / f).read_bytes().replace(b"\r\n", b"\n") != clean.replace(b"\r\n", b"\n"):
                raise RuntimeError("Modified SDK source: " + str(f))
            (root / SUB / f).write_bytes(clean)
        for mode in (["--check"], []):
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "apply", *mode, "--whitespace=error", str(PATCH)],
                cwd=root,
                check=True,
            )
        if (root / SUB / HEADER).read_bytes() != (BASE / HEADER.name).read_bytes().replace(
            b"\r\n", b"\n"
        ):
            raise RuntimeError("Embedded header and tested header differ")
        if (root / SUB / RUNNER).read_text(encoding="utf8").count("precision_gait_.apply(") != 1:
            raise RuntimeError("Expected exactly one hook")
        generated = dest / "patched" / SUB
        for f in (CMAKE, RUNNER, HEADER):
            p = generated / f
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists() and p.read_bytes() != (root / SUB / f).read_bytes():
                raise RuntimeError("Choose a new --out folder to preserve existing files: " + str(p))
            if not p.exists():
                shutil.copyfile(root / SUB / f, p)
    return generated


def cross(build, folder):
    report = {}
    for arch, triple in [("arm", "aarch64-linux-gnu.2.31"), ("x86", "x86_64-linux-gnu.2.31")]:
        obj = build / ("smoke-" + arch + ".o")
        env = dict(os.environ)
        env.update(
            ZIG_LOCAL_CACHE_DIR=str(build / ".zig-local"),
            ZIG_GLOBAL_CACHE_DIR=str(build / ".zig-global"),
        )
        cmd = [
            sys.executable,
            "-m",
            "ziglang",
            "c++",
            "-std=c++17",
            "-target",
            triple,
            "-c",
            "-O2",
            "-DNDEBUG",
            "-DS10_PRECISION_GAIT=1",
        ]
        for p in (
            folder / "run_policy",
            SDK / "run_policy",
            SDK / "include/utils",
            SDK / "include/types",
            SDK / "third_party/eigen",
            SDK / "third_party/onnxruntime" / arch / "include",
        ):
            cmd += ["-I", str(p)]
        subprocess.run(cmd + [str(BASE / "runner_smoke.cpp"), "-o", str(obj)], check=True, env=env)
        buf = obj.read_bytes()
        machine = int.from_bytes(buf[18:20], "little")
        if buf[:6] != b"\x7fELF\x02\x01" or machine != {"arm": 183, "x86": 62}[arch]:
            raise RuntimeError("Unexpected output object")
        report[arch] = dict(
            target=triple, elf_machine=machine, object_bytes=len(buf), linked=False, executed=False
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "tmp-build")
    p.add_argument("--cross", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    overlay = check(out)
    record = dict(
        upstream=PIN,
        policy_sha256=MODEL,
        patch_sha256=sha(PATCH),
        gait_sha256=sha(overlay / HEADER),
        runner_sha256=sha(overlay / RUNNER),
        cmake_sha256=sha(overlay / CMAKE),
    )
    if args.cross:
        record["objects"] = cross(out, overlay)
    text = json.dumps(record, indent=2) + "\n"
    (out / "patch-check.json").write_text(text, encoding="utf8")
    print(text)
