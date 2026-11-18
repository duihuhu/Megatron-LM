#!/usr/bin/env python3
"""Build script for Concord native module (pybind11 + Boost.Asio + RDMA verbs)."""

import os
from pathlib import Path
import sys

import pybind11

# This directory also contains the checkpoint strategy named torch.py. Keep it
# out of the module search path while importing the installed PyTorch package.
build_directory = Path(__file__).resolve().parent
original_sys_path = sys.path[:]
try:
    sys.path[:] = [
        entry for entry in sys.path
        if Path(entry or os.getcwd()).resolve() != build_directory
    ]
    import torch
finally:
    sys.path[:] = original_sys_path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

print(f"PyTorch version: {torch.__version__}")

torch_path = torch.__file__
torch_dir = os.path.dirname(torch_path)

possible_torch_includes = [
    os.path.join(torch_dir, "include"),
    os.path.join(torch_dir, "include", "torch", "csrc", "api", "include"),
    os.path.join(torch_dir, "..", "include"),
    os.path.join(torch_dir, "..", "include", "torch", "csrc", "api", "include"),
]

torch_include = []
for path in possible_torch_includes:
    if os.path.exists(path):
        torch_include.append(path)
        print(f"Found torch include: {path}")

if not torch_include:
    print("Warning: No torch include paths found, using fallback")
    torch_include = [torch_dir]

cuda_include = []
cuda_lib_dirs = []
for cuda_root in ("/usr/local/cuda", os.environ.get("CUDA_HOME", "")):
    if not cuda_root:
        continue
    inc = os.path.join(cuda_root, "include")
    lib64 = os.path.join(cuda_root, "lib64")
    if os.path.exists(os.path.join(inc, "cuda_runtime.h")):
        cuda_include.append(inc)
        if os.path.isdir(lib64):
            cuda_lib_dirs.append(lib64)
        break

pybind11_include = pybind11.get_include()
print(f"PyBind11 include: {pybind11_include}")
if cuda_include:
    print(f"CUDA include: {cuda_include[0]}")

ext_modules = [
    Pybind11Extension(
        "concord_native",
        sources=["concord_native.cpp"],
        include_dirs=[*torch_include, *cuda_include, pybind11_include],
        libraries=["ibverbs", "isal", "pthread", "cudart"],
        library_dirs=cuda_lib_dirs,
        cxx_std=17,
        language="c++",
        extra_compile_args=[
            "-O2",
            "-g",
            "-std=c++17",
            "-fPIC",
            "-pthread",
        ],
        extra_link_args=[
            "-fPIC",
            "-pthread",
        ],
    ),
]

from fabric_build import configure as configure_fabric
for extension in ext_modules:
    configure_fabric(extension)

setup(
    name="concord_native",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
