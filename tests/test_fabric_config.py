"""Transport selection and optional build failures must fail explicitly."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

STRATEGIES = Path(__file__).resolve().parents[1] / "megatron/core/dist_checkpointing/strategies"


def load(name):
    spec = importlib.util.spec_from_file_location(name, STRATEGIES / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


config, build = load("fabric_config"), load("fabric_build")


class TestFabricConfig(unittest.TestCase):
    def test_default_verbs_and_invalid_selection(self):
        with patch.dict(os.environ, {}, clear=True):
            config.validate_transport(False, gdr=True)
            os.environ["CKPT_RDMA_BACKEND"] = "typo"
            with self.assertRaises(ValueError):
                config.validate_transport(True)

    def test_fabric_requires_rdma_and_host_buffers(self):
        with patch.dict(os.environ, {"CKPT_RDMA_BACKEND": "libfabric"}, clear=True):
            config.validate_transport(True)
            with self.assertRaisesRegex(ValueError, "use-rdma"):
                config.validate_transport(False)
            for scheme in ("Gemini", "Concord training"):
                with self.assertRaisesRegex(ValueError, "FI_HMEM"):
                    config.validate_transport(True, gdr=True, scheme=scheme)

    def test_optional_build_and_explicit_missing_dependency(self):
        with patch.dict(os.environ, {"CKPT_WITH_LIBFABRIC": "0"}, clear=True):
            self.assertEqual(build.options(), (["-DCKPT_LIBFABRIC_ENABLED=0"], []))
        with patch.dict(os.environ, {}, clear=True), patch.object(
                build.subprocess, "check_output", side_effect=FileNotFoundError):
            self.assertEqual(build.options(), (["-DCKPT_LIBFABRIC_ENABLED=0"], []))
            os.environ["CKPT_WITH_LIBFABRIC"] = "1"
            with self.assertRaisesRegex(RuntimeError, "Install libfabric"):
                build.options()

    def test_compiler_and_linker_flags_stay_separate(self):
        with patch.dict(os.environ, {"CKPT_WITH_LIBFABRIC": "1"}, clear=True), patch.object(
                build.subprocess, "check_output", return_value="-I/opt/efa/include -L/opt/efa/lib -lfabric\n"):
            compile_flags, link_flags = build.options()
            self.assertEqual(compile_flags, ["-I/opt/efa/include", "-DCKPT_LIBFABRIC_ENABLED=1"])
            self.assertEqual(link_flags, ["-L/opt/efa/lib", "-lfabric"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
