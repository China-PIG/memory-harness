"""Exercise interruption, reuse, corruption recovery and the final archive hash."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import subprocess
import download


class RecoveryTests(TestCase):
    def test_interruption_resumes_and_corrupt_chunk_is_replaced(self):
        repo = Path(__file__).resolve().parent
        real_run = subprocess.run
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            def interrupt(args, **kwargs):
                if args[-1] == 'HEAD:chunks/part-003':
                    return subprocess.CompletedProcess(args, 1)
                return real_run(args, **kwargs)
            with redirect_stdout(StringIO()), patch('download.subprocess.run', side_effect=interrupt):
                with self.assertRaises(RuntimeError):
                    download.download(repo, out, attempts=1, delay=0)
            cached = {p.name:p.stat().st_mtime_ns for p in (out/'chunks').glob('part-*')}
            self.assertEqual(len(cached), 3)
            with redirect_stdout(StringIO()):
                archive = download.download(repo, out, delay=0)
            self.assertEqual(download.digest(archive), download.ARCHIVE_SHA)
            for name, mtime in cached.items():
                self.assertEqual((out/'chunks'/name).stat().st_mtime_ns, mtime)
            other_mtime = (out/'chunks/part-001').stat().st_mtime_ns
            (out/'chunks/part-000').write_bytes(b'corrupt')
            archive.unlink()
            with redirect_stdout(StringIO()):
                archive = download.download(repo, out, delay=0)
            self.assertEqual(download.digest(archive), download.ARCHIVE_SHA)
            self.assertEqual((out/'chunks/part-001').stat().st_mtime_ns, other_mtime)
            mtime = archive.stat().st_mtime_ns
            with redirect_stdout(StringIO()):
                download.download(repo, out, delay=0)
            self.assertEqual(archive.stat().st_mtime_ns, mtime)


if __name__ == '__main__':
    main()
