"""Build a Windows-only, offline copy of the stock and candidate SDK runners."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SDK = Path(os.environ.get("S10_SDK", ROOT / "upstream/src/S10_sdk_deploy")).resolve()
PATCHED = Path(os.environ.get("S10_PATCHED", ROOT / "tmp-build/patched/src/S10_sdk_deploy")).resolve()
BUILD = HERE / "build"
GENERATED = BUILD / "generated"
LIB = BUILD / "runner_check.dll"
DLL = Path(sys.prefix) / "Lib/site-packages/onnxruntime/capi/onnxruntime.dll"
ORT = SDK / "third_party/onnxruntime/x86/include"
POLICY = SDK / "policy/policy.onnx"
SOURCES = {
    "stock_runner.hpp": SDK / "run_policy/s10_policy_runner.hpp",
    "candidate_runner.hpp": PATCHED / "run_policy/s10_policy_runner.hpp",
    "s10_precision_gait.hpp": PATCHED / "run_policy/s10_precision_gait.hpp",
    "common_types.h": SDK / "include/types/common_types.h",
    "custom_types.h": SDK / "include/types/custom_types.h",
    "basic_function.hpp": SDK / "include/utils/basic_function.hpp",
    "policy_runner_base.hpp": SDK / "run_policy/policy_runner_base.hpp",
}
SKIP = ("sys/timerfd.h", "sys/epoll.h", "sys/socket.h", "arpa/inet.h", "netinet/in.h", "pthread.h")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs():
    return {
        name: sha(path)
        for name, path in {
            **SOURCES,
            "runner_check.cpp": HERE / "runner_check.cpp",
            "build_check.py": HERE / "build_check.py",
            "onnxruntime_c_api.h": ORT / "onnxruntime_c_api.h",
            "onnxruntime_cxx_api.h": ORT / "onnxruntime_cxx_api.h",
            "onnxruntime.dll": DLL,
            "policy.onnx": POLICY,
        }.items()
    }


def one(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Header changed, inspect this adaptation: {old}")
    return s.replace(old, new)


def prepare():
    GENERATED.mkdir(parents=True, exist_ok=True)
    for name, p in SOURCES.items():
        text = p.read_text(encoding="utf-8")
        if name == "common_types.h":
            for hdr in SKIP:
                text = one(text, "#include <" + hdr + ">", "// not used in the runner: " + hdr)
        if name in ("stock_runner.hpp", "candidate_runner.hpp"):
            wide = "std::filesystem::u8path(policy_path_).c_str()"
            text = one(text, "access(policy_path_.c_str(), F_OK)", "_waccess(" + wide + ", 0)")
            text = one(
                text,
                "Ort::Session(env_, policy_path_.c_str(), session_options_)",
                "Ort::Session(env_, " + wide + ", session_options_)",
            )
        (GENERATED / name).write_bytes(text.encode("utf-8"))


def build():
    if sys.platform != "win32":
        raise SystemExit("This check is specifically for Windows.")
    baseline = inputs()
    prepare()
    env = os.environ.copy()
    for key, subdir in {
        "ZIG_LOCAL_CACHE_DIR": "zig-local",
        "ZIG_GLOBAL_CACHE_DIR": "zig-global",
        "TEMP": "temp",
        "TMP": "temp",
    }.items():
        directory = BUILD / subdir
        directory.mkdir(exist_ok=True)
        env[key] = str(directory)
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "ziglang",
        "c++",
        "-std=gnu++17",
        "-O2",
        "-DNDEBUG",
        "-DEIGEN_DONT_VECTORIZE",
        "-D_USE_MATH_DEFINES",
        "-shared",
        "-Wno-inconsistent-missing-override",
        "-Wno-macro-redefined",
        "-I",
        str(GENERATED),
        "-I",
        str(SDK / "third_party/eigen"),
        "-I",
        str(ORT),
        "-o",
        str(LIB),
        "runner_check.cpp",
    ]
    print("Building SDK runners in", BUILD, flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=HERE)
    if inputs() != baseline:
        raise RuntimeError("A source file changed while compiling. Rebuild.")
    (BUILD / "sources.json").write_text(
        json.dumps({"inputs": baseline, "library": sha(LIB)}, indent=2), encoding="utf-8"
    )
    print("Built", LIB.name, sha(LIB))


if __name__ == "__main__":
    build()
