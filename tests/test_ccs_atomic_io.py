"""Bounded retry checks for transient Windows atomic-replace sharing failures."""
import errno
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ccs_batch as batch


def sharing_error(winerror=None, error_number=errno.EACCES):
    error = PermissionError(error_number, 'synthetic atomic-replace sharing violation')
    if winerror is not None:
        error.winerror = winerror
    return error


class AtomicReplaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ccs_atomic_', dir=None)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / 'progress.json.tmp'
        self.destination = self.directory / 'progress.json'
        self.source.write_bytes(b'new committed progress')
        self.destination.write_bytes(b'previous committed progress')
        self.original_replace = batch.os.replace

    def tearDown(self):
        self.temporary.cleanup()

    def test_transient_sharing_error_twice_then_atomic_success(self):
        errors = [sharing_error(5), sharing_error(32)]
        calls = []

        def replacement(source, destination):
            calls.append((source, destination))
            if errors:
                raise errors.pop(0)
            return self.original_replace(source, destination)

        with patch.object(batch.os, 'replace', side_effect=replacement) as replace:
            with patch.object(batch.time, 'sleep') as sleep:
                batch.atomic_replace(self.source, self.destination)
        self.assertEqual(replace.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertTrue(all(0 < args[0] <= 0.2 for args, _ in sleep.call_args_list))
        self.assertEqual(len({(str(s), str(d)) for s, d in calls}), 1)
        self.assertEqual(self.destination.read_bytes(), b'new committed progress')
        self.assertFalse(self.source.exists())

    def test_each_approved_windows_code_or_errno_is_retryable(self):
        errors = [sharing_error(code, errno.EPERM) for code in (5, 32, 33)]
        errors.append(sharing_error(error_number=errno.EACCES))
        for error in errors:
            with self.subTest(winerror=getattr(error, 'winerror', None), errno=error.errno):
                with patch.object(batch.os, 'replace', side_effect=[error, None]) as replace:
                    with patch.object(batch.time, 'sleep') as sleep:
                        batch.atomic_replace(self.source, self.destination, attempts=2)
                self.assertEqual(replace.call_count, 2)
                self.assertEqual(sleep.call_count, 1)

    def test_exhausted_retries_raise_and_preserve_both_files(self):
        error = sharing_error(5)
        with patch.object(batch.os, 'replace', side_effect=error) as replace:
            with patch.object(batch.time, 'sleep') as sleep:
                with self.assertRaises(PermissionError) as caught:
                    batch.atomic_replace(self.source, self.destination, attempts=4)
        self.assertIs(caught.exception, error)
        self.assertEqual(replace.call_count, 4)
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(self.source.read_bytes(), b'new committed progress')
        self.assertEqual(self.destination.read_bytes(), b'previous committed progress')

    def test_arbitrary_oserror_is_not_retried_and_preserves_files(self):
        error = OSError(errno.ENOSPC, 'synthetic disk full')
        with patch.object(batch.os, 'replace', side_effect=error) as replace:
            with patch.object(batch.time, 'sleep') as sleep:
                with self.assertRaises(OSError) as caught:
                    batch.atomic_replace(self.source, self.destination)
        self.assertIs(caught.exception, error)
        replace.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual(self.source.read_bytes(), b'new committed progress')
        self.assertEqual(self.destination.read_bytes(), b'previous committed progress')

    def test_other_permission_error_is_not_retried(self):
        error = sharing_error(winerror=123, error_number=errno.EPERM)
        with patch.object(batch.os, 'replace', side_effect=error) as replace:
            with patch.object(batch.time, 'sleep') as sleep:
                with self.assertRaises(PermissionError):
                    batch.atomic_replace(self.source, self.destination)
        replace.assert_called_once()
        sleep.assert_not_called()

    def test_json_writer_uses_retry_without_losing_serialized_new_state(self):
        output = self.directory / 'new_progress.json'
        output.write_text('{"epoch": 4}\n', encoding='utf-8')
        failures = [sharing_error(32)]

        def replacement(source, destination):
            if failures:
                raise failures.pop()
            return self.original_replace(source, destination)

        with patch.object(batch.os, 'replace', side_effect=replacement) as replace:
            with patch.object(batch.time, 'sleep') as sleep:
                batch.write_json(output, {'epoch': 5, 'resume_sha256': 'fixture_hash'})
        self.assertEqual(replace.call_count, 2)
        sleep.assert_called_once()
        self.assertEqual(batch.load_json(output), {'epoch': 5, 'resume_sha256': 'fixture_hash'})
        self.assertFalse(output.with_suffix('.json.tmp').exists())

    def test_checkpoint_writer_uses_same_retry_path(self):
        output = self.directory / 'resume.pt'
        failures = [sharing_error(33)]

        def replacement(source, destination):
            if failures:
                raise failures.pop()
            return self.original_replace(source, destination)

        state = {'epoch': 5, 'fixture': batch.torch.tensor([1.0, 2.0])}
        with patch.object(batch.os, 'replace', side_effect=replacement) as replace:
            with patch.object(batch.time, 'sleep') as sleep:
                batch.save_torch(output, state)
        self.assertEqual(replace.call_count, 2)
        sleep.assert_called_once()
        actual = batch.torch.load(str(output), map_location='cpu')
        self.assertEqual(actual['epoch'], 5)
        self.assertTrue(batch.torch.equal(actual['fixture'], state['fixture']))
        self.assertFalse(output.with_suffix('.tmp').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
