"""Exercise the publication boundary without a GPU or a game capture."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import prepare_metal_archive


class ArchivePublication(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.archive = self.root / 'local.verified.metallib'
        self.archive.write_bytes(b'previous')
        self.calls = []

    def prepare(self, *, warm=False, failure=None, test_only=False):
        def worker(cmd, **kwargs):
            _, mode, path, _ = cmd
            self.calls.append(mode)
            if mode == 'path':
                return str(self.archive)
            if mode == 'record':
                self.assertEqual(kwargs['env']['KYTY_METAL_READONLY_ARCHIVE'], str(self.archive))
                Path(path).write_bytes(b'candidate')
                if failure == 'record':
                    raise subprocess.CalledProcessError(-11, cmd)
            else:
                self.assertEqual(mode, 'verify')
                self.assertEqual(kwargs['env']['KYTY_METAL_READONLY_ARCHIVE'], path)
                if (Path(path) == self.archive and not warm) or failure == 'verify':
                    raise subprocess.CalledProcessError(8, cmd)
            return ''

        argv = ['prepare', 'worker', str(self.root), 'fixture', '--test-only' if test_only else '--if-needed']
        with patch.object(sys, 'argv', argv), patch.object(subprocess, 'check_output', worker):
            prepare_metal_archive.main()

    def test_retains_previous_on_failure(self):
        for stage in ('record', 'verify'):
            with self.subTest(stage=stage), self.assertRaises(subprocess.CalledProcessError):
                self.prepare(failure=stage)
            self.assertEqual(self.archive.read_bytes(), b'previous')
            self.assertEqual(list(self.root.iterdir()), [self.archive])

    def test_warm_restart(self):
        self.prepare(warm=True)
        self.assertEqual(self.calls, ['path', 'verify'])
        self.assertEqual(self.archive.read_bytes(), b'previous')

    def test_verified_replacement(self):
        self.prepare()
        self.assertEqual(self.calls, ['path', 'verify', 'record', 'verify'])
        self.assertEqual(self.archive.read_bytes(), b'candidate')

    def test_dry_run(self):
        self.prepare(test_only=True)
        self.assertEqual(self.archive.read_bytes(), b'previous')


if __name__ == '__main__':
    unittest.main()
