"""Focused refusal cases for the storage guard used by the new services."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("guard", Path(__file__).with_name("check-storage.py"))
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.config = {"mount": "/ci/private", "image": "/disk/ci.ext4",
                       "image_bytes": 137438953472,
                       "filesystem_uuid": "20972c3e-6091-4479-a276-2361da043942"}
        self.record = {"target": "/ci/private", "source": "/dev/loop7", "fstype": "ext4",
                       "uuid": self.config["filesystem_uuid"], "options": "rw,nosuid,nodev,relatime"}

    def check(self, available=60 * 1024**3, backing="/disk/ci.ext4"):
        return guard.validate_mount(self.config, self.record, backing, 137438953472, available)

    def test_verified_mount_is_admitted(self):
        self.assertFalse(self.check())

    def test_root_directory_fallback_is_rejected(self):
        self.record["target"] = "/"
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_filesystem_uuid_is_rejected(self):
        self.record["uuid"] = "00000000-0000-0000-0000-000000000000"
        with self.assertRaises(ValueError):
            self.check()

    def test_other_loop_image_is_rejected(self):
        with self.assertRaises(ValueError):
            self.check(backing="/disk/other.ext4")

    def test_missing_identity_is_rejected(self):
        self.config["filesystem_uuid"] = None
        with self.assertRaises(ValueError):
            self.check()

    def test_exfat_and_unsafe_mount_options_are_rejected(self):
        for field, value in (("fstype", "exfat"), ("options", "rw,nodev"),
                             ("options", "rw,nosuid,nodev,noexec")):
            original = self.record[field]
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.record[field] = value
                self.check()
            self.record[field] = original

    def test_existing_space_floor_and_warning_are_preserved(self):
        with self.assertRaises(ValueError):
            self.check(available=15 * 1024**3 - 1)
        self.assertTrue(self.check(available=15 * 1024**3))


if __name__ == "__main__":
    unittest.main()
