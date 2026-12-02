import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from carry import main


class CarryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "models--example--voice"
        self.snap = self.repo / "snapshots" / "revision-a"
        self.snap.mkdir(parents=True)
        self.bundle = self.root / "trip"
        (self.snap / "config.json").write_text("{}")

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stderr(out), contextlib.redirect_stdout(out):
            code = main(list(map(str, args)))
        return code, out.getvalue()

    def test_dereferences_two_level_blob_and_detects_changed_bytes(self):
        shared = self.root / "blobs/ab/abc"
        shared.parent.mkdir(parents=True)
        shared.write_bytes(b"demo weights")
        (self.repo / "blobs").mkdir()
        (self.repo / "blobs/etag").symlink_to("../../blobs/ab/abc")
        weight = self.snap / "weights.bin"
        weight.symlink_to("../../blobs/etag")
        self.assertEqual(self.run_cli("pack", self.snap, self.bundle)[0], 0)
        copied = self.bundle / "model/weights.bin"
        self.assertFalse(copied.is_symlink())
        shared.unlink()
        self.assertEqual(self.run_cli("verify", self.bundle)[0], 0)
        copied.write_bytes(b"demo WEIGHTS")
        self.assertEqual(self.run_cli("verify", self.bundle)[0], 1)

    def test_missing_nested_shard_blocks_export(self):
        folder = self.snap / "encoder"
        folder.mkdir()
        (folder / "weights.index.json").write_text(json.dumps({"weight_map": {"layer": "part.bin"}}))
        self.assertIn("missing shard encoder/part.bin", self.run_cli("inspect", self.snap)[1])
        self.assertEqual(self.run_cli("pack", self.snap, self.bundle)[0], 1)
        self.assertFalse(self.bundle.exists())
        (folder / "part.bin").write_bytes(b"model")
        self.assertEqual(self.run_cli("inspect", self.snap)[0], 0)

    def test_foreign_and_dangling_links(self):
        other = self.root / "unrelated"
        other.write_text("private")
        (self.snap / "outside").symlink_to(other)
        (self.snap / "missing").symlink_to("absent")
        code, text = self.run_cli("inspect", self.snap)
        self.assertEqual(code, 1)
        self.assertIn("outside", text)
        self.assertIn("missing", text)

    def test_no_overwrite_and_extra_files(self):
        self.assertEqual(self.run_cli("pack", self.snap, self.bundle)[0], 0)
        self.assertEqual(self.run_cli("pack", self.snap, self.bundle)[0], 1)
        (self.bundle / "model/extra").write_text("new")
        self.assertIn("Unexpected: extra", self.run_cli("verify", self.bundle)[1])

    def test_relocated_directory_link_is_rejected(self):
        self.assertEqual(self.run_cli("pack", self.snap, self.bundle)[0], 0)
        (self.bundle / "model/nested").symlink_to(self.root, target_is_directory=True)
        self.assertEqual(self.run_cli("verify", self.bundle)[0], 1)
        self.assertEqual(self.run_cli("pack", self.snap, self.snap / "export")[0], 1)

if __name__ == "__main__":
    unittest.main()
