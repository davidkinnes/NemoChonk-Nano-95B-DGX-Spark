"""Offline profile selection and checkpoint preflight tests."""

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from check_checkpoint import check


class Profiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "scripts").mkdir()
        repo = Path(__file__).resolve().parents[1]
        for name in ("start.sh", "scripts/config.sh"):
            shutil.copy(repo / name, self.root / name)
        shutil.copy(repo / ".env.sample", self.root / ".env")

    def launch(self, **settings):
        env = dict(HOME=str(self.root), PATH=os.environ["PATH"], DRY_RUN="1", **settings)
        return shlex.split(subprocess.check_output(["./start.sh"], cwd=self.root, env=env, text=True))

    def test_default_and_original(self):
        for sample in (True, False):
            if not sample:
                (self.root / ".env").unlink()
            default = self.launch()
            original = self.launch(MODEL_VARIANT="original")
            self.assertIn("/nvfp4/tensorfold-mistral5", default[1])
            self.assertTrue(default[2].endswith("-NVFP4"))
            self.assertIn("/original/tensorfold-mistral5", original[1])
            self.assertTrue(original[2].endswith("-Preview"))
            self.assertEqual(default[4:], original[4:])
            self.assertEqual(default[-1], "6")
            self.assertEqual(default[0], "TENSORFOLD_LEARNED_DSA=1")

    def test_vllm(self):
        default = self.launch(BACKEND="vllm")
        original = self.launch(BACKEND="vllm", MODEL_VARIANT="original")
        for args, backend, depth in ((default, "flashinfer_cutlass", 1), (original, "humming", 3)):
            self.assertEqual(args[args.index("--moe-backend")+1], backend)
            spec = json.loads(args[args.index("--speculative-config")+1])
            self.assertEqual(spec["num_speculative_tokens"], depth)
            self.assertEqual(args[args.index("--served-model-name")+1], "NemoChonk-Nano-95B-A7B-Preview")
        self.assertIn("NEMO_TRUNK=fp8", default)
        self.assertIn("NEMO_FP8_HEAD=1", default)
        self.assertNotIn("NEMO_TRUNK=fp8", original)
        self.assertNotIn("--speculative-config", self.launch(BACKEND="vllm", MTP_TOKENS="0"))

    def test_wrong_or_partial_checkpoint(self):
        (self.root / "params.json").write_text('{"quantization":{"routed_experts_qformat":"nvfp4"}}')
        with self.assertRaises(ValueError):
            check(self.root, "original")
        (self.root / "tekken.json").write_text("{}")
        index = {"metadata": {"total_size": 3}, "weight_map": {"layer": "test.safetensors"}}
        (self.root / "consolidated.safetensors.index.json").write_text(json.dumps(index))
        with self.assertRaises(FileNotFoundError):
            check(self.root, "nvfp4")
        shard = self.root / "test.safetensors"
        shard.write_bytes((2).to_bytes(8, "little") + b"{}12")
        with self.assertRaises(ValueError):
            check(self.root, "nvfp4")
        shard.write_bytes(shard.read_bytes() + b"3")
        check(self.root, "nvfp4")


if __name__ == "__main__":
    unittest.main()
