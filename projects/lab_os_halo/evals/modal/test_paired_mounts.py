"""Local regression tests for the tuned server Volume mount plan."""

import unittest

from modal_paired_holdout import tuned_mount_plan


class TunedMountTests(unittest.TestCase):
    def test_same_volume_is_mounted_once(self):
        mounts, base_cache = tuned_mount_plan("shared", "shared", None)
        self.assertEqual(mounts, {"/checkpoint": ("shared", None)})
        self.assertEqual(base_cache, "/checkpoint/huggingface")
        self.assertEqual(len({volume for volume, _ in mounts.values()}), len(mounts))

    def test_distinct_volumes_and_staging(self):
        mounts, base_cache = tuned_mount_plan("staged", "cache", "run1")
        self.assertEqual(
            mounts, {"/checkpoint": ("staged", "/run1"), "/hf-cache": ("cache", "/huggingface")}
        )
        self.assertEqual(base_cache, "/hf-cache")
        with self.assertRaises(ValueError):
            tuned_mount_plan("shared", "shared", "run1")


if __name__ == "__main__":
    unittest.main()
