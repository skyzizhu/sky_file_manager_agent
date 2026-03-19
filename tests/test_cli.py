import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class FolderCliTests(unittest.TestCase):
    def test_create_then_list_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "folder_cli.cli",
                    "--base",
                    tmpdir,
                    "create",
                    "Demo",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            list_completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "folder_cli.cli",
                    "--base",
                    tmpdir,
                    "list",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn("Created:", create_completed.stdout)
            self.assertEqual(list_completed.stdout.strip(), "Demo")

    def test_rejects_path_like_folder_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "folder_cli.cli",
                    "--base",
                    tmpdir,
                    "create",
                    "../escape",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn("single directory name", completed.stdout)
            self.assertFalse((Path(tmpdir).parent / "escape").exists())


if __name__ == "__main__":
    unittest.main()
