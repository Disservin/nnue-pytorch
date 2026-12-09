"""Tests for the `capture_accept` skip option of the data loader.

Builds tests/capture_accept_check.cpp against the loader sources and runs it on
.pgo/small.binpack. Needs only g++, not torch.
"""

import ctypes
import hashlib
import importlib.util
import os
import subprocess
import tempfile

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPP_DIR = os.path.join(REPO_ROOT, "data_loader", "cpp")
CHECK_SRC = os.path.join(REPO_ROOT, "tests", "capture_accept_check.cpp")
SOURCES = [
    CHECK_SRC,
    os.path.join(CPP_DIR, "training_data_loader.cpp"),
    os.path.join(CPP_DIR, "training_data_loader_abi.cpp"),
]
SMALL_BINPACK = os.path.join(REPO_ROOT, ".pgo", "small.binpack")


def _load_config_module():
    # Load data_loader/config.py on its own: the package __init__ imports torch.
    spec = importlib.util.spec_from_file_location(
        "_dl_config", os.path.join(REPO_ROOT, "data_loader", "config.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker():
    h = hashlib.sha1()
    for path in SOURCES + [
        os.path.join(CPP_DIR, "training_data_loader_structs.h"),
        os.path.join(CPP_DIR, "training_data_loader_internal.h"),
    ]:
        with open(path, "rb") as f:
            h.update(f.read())
    exe = os.path.join(tempfile.gettempdir(), f"capture_accept_check_{h.hexdigest()[:12]}")
    if not os.path.exists(exe):
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++20",
                "-march=native",
                "-pthread",
                f"-I{CPP_DIR}",
                f"-I{os.path.join(CPP_DIR, 'lib')}",
                *SOURCES,
                "-o",
                exe,
            ],
            check=True,
        )
    return exe


def test_ctypes_layout_matches_cpp(checker):
    cfg = _load_config_module()
    out = subprocess.run([checker, "--layout"], check=True, capture_output=True, text=True)
    size, decided_off, capture_off = map(int, out.stdout.split())
    C = cfg.CDataloaderSkipConfig
    assert ctypes.sizeof(C) == size
    assert C.decided_accept.offset == decided_off
    assert C.capture_accept.offset == capture_off
    assert cfg.DataloaderSkipConfig().capture_accept == 0.0
    c = C(cfg.DataloaderSkipConfig(capture_accept=0.25))
    assert c.capture_accept == 0.25


@pytest.mark.skipif(not os.path.exists(SMALL_BINPACK), reason="needs .pgo/small.binpack")
def test_capture_accept_filtering(checker):
    out = subprocess.run([checker, SMALL_BINPACK], capture_output=True, text=True)
    print(out.stdout)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "FAIL" not in out.stdout
