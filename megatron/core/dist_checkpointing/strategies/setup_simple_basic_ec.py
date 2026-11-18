#!/usr/bin/env python3
"""
Simple setup script for BasicEC native C++ module (minimal dependencies).
"""

from setuptools import setup, Extension
from pybind11.setup_helpers import Pybind11Extension, build_ext
import pybind11
import os
import sys
from pathlib import Path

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

import os

print(f"PyTorch version: {torch.__version__}")

# Get include directories manually
isa_available = False
isa_lib_dirs = []
isa_libs = []
isa_include_dirs = []

boost_include_dirs = []
# Common library paths to check for libisal
isa_lib_paths = [
    "/usr/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/lib",
    "/lib",
    "/lib64",
    "/usr/lib64",
]

boost_header_paths = [
    "/usr/include/boost",
    "/usr/local/include/boost",
    "/usr/include",
    "/usr/local/include",
]

for path in boost_header_paths:
    if os.path.exists(os.path.join(path, "boost/filesystem.hpp")):
        boost_include_dirs.append(path)
        print(f"Found boost include at: {path}")
        break

for path in isa_lib_paths:
    if os.path.exists(os.path.join(path, "libisal.so")) or os.path.exists(os.path.join(path, "libisal.a")):
        isa_lib_dirs.append(path)
        isa_libs.append("isal")
        isa_available = True
        print(f"Found isa-l library at: {path}")
        break

# Common include paths for isa-l headers
isa_header_paths = [
    "/usr/include/isa-l",
    "/usr/include",
    "/usr/local/include",
]

for path in isa_header_paths:
    # prefer directory that contains isa-l headers
    if os.path.isdir(path) and (os.path.exists(os.path.join(path, "isa-l.h")) or os.path.exists(os.path.join(path, "isa-l", "isa-l.h"))):
        isa_include_dirs.append(path)
        print(f"Found isa-l include at: {path}")
        break

if not isa_available:
    print("Warning: isa-l not found, building without isa-l support")

# Check for RDMA availability
rdma_available = False
rdma_lib_dirs = []
rdma_libs = []

# Try to find RDMA libraries
rdma_lib_paths = [
    "/usr/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/lib",
    "/lib",
    "/lib64",
    "/usr/lib64",
]

for path in rdma_lib_paths:
    # Check for libibverbs (could be libibverbs.so or libibverbs.so.1)
    if (os.path.exists(os.path.join(path, "libibverbs.so")) or
        os.path.exists(os.path.join(path, "libibverbs.so.1")) or
        os.path.exists(os.path.join(path, "libibverbs"))):
        rdma_lib_dirs.append(path)
        rdma_libs.extend(["ibverbs", "rdmacm"])
        rdma_available = True
        print(f"Found RDMA library at: {path}")
        break

if not rdma_available:
    print("Warning: RDMA libraries not found, building without RDMA support")

# Wrap setuptools.setup so we can inject isa-l and rdma include/libs into ext_modules at call time.
_original_setup = setup

def setup(*args, **kwargs):
    ext_modules = kwargs.get("ext_modules")
    if ext_modules:
        for ext in ext_modules:
            # Pybind11Extension exposes include_dirs, libraries, library_dirs attributes
            try:
                if isa_include_dirs:
                    existing = list(getattr(ext, "include_dirs", []) or [])
                    # avoid duplicates
                    for p in isa_include_dirs:
                        if p not in existing:
                            existing.append(p)
                    ext.include_dirs = existing
                if isa_libs:
                    existing = list(getattr(ext, "libraries", []) or [])
                    for lib in isa_libs:
                        if lib not in existing:
                            existing.append(lib)
                    ext.libraries = existing
                if isa_lib_dirs:
                    existing = list(getattr(ext, "library_dirs", []) or [])
                    for d in isa_lib_dirs:
                        if d not in existing:
                            existing.append(d)
                    ext.library_dirs = existing
                if boost_include_dirs:
                    existing = list(getattr(ext, "include_dirs", []) or [])
                    for p in boost_include_dirs:
                        if p not in existing:
                            existing.append(p)
                    ext.include_dirs = existing
                if rdma_libs:
                    existing = list(getattr(ext, "libraries", []) or [])
                    for lib in rdma_libs:
                        if lib not in existing:
                            existing.append(lib)
                    ext.libraries = existing
                if rdma_lib_dirs:
                    existing = list(getattr(ext, "library_dirs", []) or [])
                    for d in rdma_lib_dirs:
                        if d not in existing:
                            existing.append(d)
                    ext.library_dirs = existing
                if rdma_available:
                    existing = list(getattr(ext, "define_macros", []) or [])
                    existing.append(("RDMA_AVAILABLE", "1"))
                    ext.define_macros = existing
            except Exception:
                # If anything goes wrong, fall back to original behavior
                pass
    return _original_setup(*args, **kwargs)

torch_path = torch.__file__
torch_dir = os.path.dirname(torch_path)

# Try different possible include paths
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

pybind11_include = pybind11.get_include()
print(f"PyBind11 include: {pybind11_include}")

# Define the extension
ext_modules = [
    Pybind11Extension(
        "basic_ec_native",
        sources=["basic_ec_native.cpp"],
        include_dirs=[
            *torch_include,
            pybind11_include,
            *boost_include_dirs,
        ],
        libraries=isa_libs + rdma_libs,
        library_dirs=isa_lib_dirs + rdma_lib_dirs,
        define_macros=[
            ("RDMA_AVAILABLE", "1") if rdma_available else ("RDMA_AVAILABLE", "0"),
        ],
        cxx_std=17,
        language='c++',
        extra_compile_args=[
            "-O3",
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
    name="basic_ec_native",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
