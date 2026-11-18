"""Optional libfabric flags shared by the native checkpoint builds."""
import os
from pathlib import Path
import shlex
import subprocess


def options():
    enabled = os.environ.get("CKPT_WITH_LIBFABRIC", "auto")
    if enabled not in ("auto", "0", "1"):
        raise RuntimeError("CKPT_WITH_LIBFABRIC must be auto, 0 or 1")
    flags = []
    prefix = os.environ.get("CKPT_LIBFABRIC_PREFIX")
    if enabled != "0":
        if prefix:
            root = Path(prefix).resolve()
            if not (root / "include/rdma/fabric.h").is_file():
                raise RuntimeError(f"No libfabric headers under {root}")
            lib = root / "lib64" if (root / "lib64/libfabric.so").exists() else root / "lib"
            flags = [f"-I{root / 'include'}", f"-L{lib}", f"-Wl,-rpath,{lib}", "-lfabric"]
        else:
            try:
                flags = shlex.split(subprocess.check_output(
                    ["pkg-config", "--cflags", "--libs", "libfabric"], text=True,
                    stderr=subprocess.DEVNULL))
            except (OSError, subprocess.CalledProcessError):
                if enabled == "1":
                    raise RuntimeError("Install libfabric development files or set CKPT_LIBFABRIC_PREFIX")
    compile_flags = [f for f in flags if not f.startswith(("-l", "-L", "-Wl,"))]
    link_flags = [f for f in flags if f not in compile_flags]
    compile_flags.append(f"-DCKPT_LIBFABRIC_ENABLED={int(bool(flags))}")
    return compile_flags, link_flags


def configure(extension):
    compile_flags, link_flags = options()
    extension.sources.append("fabric_transport.cpp")
    extension.depends = list(extension.depends or []) + ["fabric_transport.h", "fabric_build.py"]
    extension.extra_compile_args = list(extension.extra_compile_args or []) + compile_flags
    extension.extra_link_args = list(extension.extra_link_args or []) + link_flags


if __name__ == "__main__":
    # One literal flag per line, consumed as a Bash array by the Gemini build.
    for flag in sum(options(), []):
        print(flag)
