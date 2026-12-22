"""Synthetic suspension evidence and the read-only D-012 authorization boundary."""
import unittest
from unittest.mock import patch
from src import pm_clock as clock, pm_batch as pm, ccs_batch as b


class ClockChecks(unittest.TestCase):
    @unittest.skipUnless((pm.base('PM-a')/'clock_review.json').is_file(), "Historical D-012 suspension proof required")
    def test_time_stop_is_unique(self):
        run=pm.segment('PM-a',3)
        incident=b.load_json(run/'INCIDENT.json')
        self.assertTrue(clock.authorized(run))
        self.assertFalse(clock.authorized(pm.segment('PM-b',3)))
        self.assertAlmostEqual(clock.charge(run,incident),11503.328)
        self.assertEqual(clock.charge(pm.segment('PM-a',2),incident),incident['elapsed_seconds'])
        with self.assertRaises(ValueError):
            clock.charge(run,dict(incident,epoch=28))
        before=b.load_json(run/'manifest.json')['source_sha256']
        self.assertTrue(clock.sources_match(run,before,pm.source_manifest()))
        self.assertFalse(clock.sources_match(run,before,dict(pm.source_manifest(),other='new')))
        self.assertFalse(clock.sources_match(pm.segment('PM-a',2),before,pm.source_manifest()))

    def test_paired_clocks_and_no_double_count(self):
        c=clock.Clock('PM-b',50,50)
        c.paired=True
        with patch.object(clock,'awake',side_effect=[5,5,6,6,7,7,8,8]), \
                patch.object(clock.time,'monotonic',side_effect=[51,52,353,354]):
            self.assertEqual([c.seconds() for _ in range(4)],[51,52,54,55])
        proof=c.evidence()
        self.assertEqual(clock.verify(proof,50,55),299)
        with self.assertRaises(ValueError):
            clock.verify(dict(proof,excluded_seconds=300),50,55)
        with self.assertRaises(ValueError):
            clock.verify(dict(proof,events=proof['events']*2),50,55)

    def test_no_inference_from_slow_steps_or_sampling_delay(self):
        self.assertEqual(clock.deduction((1,10,1),(101,110,101)),0)
        self.assertEqual(clock.deduction((1,10,1),(2,110,102)),0)
        self.assertEqual(clock.deduction((1,10,1),(2,17,2)),0)
        with self.assertRaises(ValueError):
            clock.deduction((1,10,1),(2,9,2))
        c=clock.Clock('PM-a',0,0)
        with patch.object(clock.time,'monotonic',return_value=300):
            self.assertEqual(c.seconds(),300)
        self.assertEqual(clock.verify(c.evidence(),0,300),0)
