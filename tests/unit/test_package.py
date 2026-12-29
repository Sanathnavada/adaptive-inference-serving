import io
import os
import tarfile
import tempfile
import unittest
from pathlib import Path

from adaptive_inference_serving.errors import ValidationError
from adaptive_inference_serving.observe.package import CHECKSUM_FILE, pack, unpack, verify


class PackageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, True))
        self.runs = self.tmp / "runs"
        (self.runs / "a").mkdir(parents=True)
        (self.runs / "a" / "events.jsonl").write_text('{"k":1}\n')
        (self.runs / "a" / "manifest.json").write_text("{}")

    def make(self):
        out = self.tmp / "r.tar.gz"
        digests = pack([self.runs], out, base=self.tmp)
        return out, digests

    def test_round_trip_restores_identical_files(self):
        out, digests = self.make()
        self.assertEqual(set(digests), {"runs/a/events.jsonl", "runs/a/manifest.json"})
        unpack(out, self.tmp / "back")
        self.assertEqual((self.tmp / "back/runs/a/events.jsonl").read_text(), '{"k":1}\n')
        self.assertFalse((self.tmp / "back" / CHECKSUM_FILE).exists())

    def test_a_flipped_byte_is_caught(self):
        out, _ = self.make()
        tampered = self.tmp / "t.tar.gz"
        with tarfile.open(out) as src, tarfile.open(tampered, "w:gz") as dst:
            for m in src.getmembers():
                data = src.extractfile(m).read()
                if m.name.endswith("events.jsonl"):
                    data = data.replace(b"1", b"2")
                m.size = len(data)
                dst.addfile(m, io.BytesIO(data))
        with self.assertRaisesRegex(ValidationError, "checksum mismatch"):
            verify(tampered)
        with self.assertRaises(ValidationError):
            unpack(tampered, self.tmp / "never")
        self.assertFalse((self.tmp / "never").exists())

    def test_existing_archive_and_nonempty_target_are_never_overwritten(self):
        out, _ = self.make()
        with self.assertRaisesRegex(ValidationError, "already exists"):
            pack([self.runs], out, base=self.tmp)
        (self.tmp / "full").mkdir()
        (self.tmp / "full" / "x").write_text("keep")
        with self.assertRaisesRegex(ValidationError, "not empty"):
            unpack(out, self.tmp / "full")
        self.assertEqual((self.tmp / "full" / "x").read_text(), "keep")

    def test_symlinks_and_empty_input_are_refused(self):
        os.symlink("/etc/hostname", self.runs / "a" / "link")
        with self.assertRaisesRegex(ValidationError, "symlink"):
            pack([self.runs], self.tmp / "s.tar.gz", base=self.tmp)
        empty = self.tmp / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValidationError, "nothing to pack"):
            pack([empty], self.tmp / "e.tar.gz", base=self.tmp)

    def test_path_escape_and_links_inside_an_archive_are_refused(self):
        evil = self.tmp / "evil.tar.gz"
        with tarfile.open(evil, "w:gz") as tar:
            info = tarfile.TarInfo("../escape.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        with self.assertRaisesRegex(ValidationError, "unsafe archive member"):
            verify(evil)
        link = self.tmp / "link.tar.gz"
        with tarfile.open(link, "w:gz") as tar:
            info = tarfile.TarInfo("l")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tar.addfile(info)
        with self.assertRaisesRegex(ValidationError, "unsafe archive member"):
            verify(link)

    def test_a_file_missing_from_the_listing_is_caught(self):
        out = self.tmp / "m.tar.gz"
        with tarfile.open(out, "w:gz") as tar:
            for name, data in (("a.txt", b"hello"), (CHECKSUM_FILE, b"")):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        with self.assertRaisesRegex(ValidationError, "not in SHA256SUMS"):
            verify(out)


if __name__ == "__main__":
    unittest.main()
