"""No dataset, training process or scheduler registration needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments import local_supervisor as local
from src.runtime_guard import Monitor, GIB, PRESSURE
from src.local_recovery import check_pressure, check_lineage
from src import ccs_batch as b, pm_batch as pm, pm_recovery

POLICY=local.load_job('PM-b')


class Check(unittest.TestCase):
    def setUp(self):
        self.m=Monitor(POLICY)

    def step(self,at,a=2,free=4,rate=0):
        row=dict(available_bytes=int(a*GIB),commit_free_bytes=int(free*GIB),
                 pages_input_sec=rate,pages_output_sec=0)
        reason,pause=self.m.update(row,at)
        if pause:
            self.assertTrue(check_pressure(dict(message=PRESSURE,resource_sample=dict(row,cause=pause))))
        return reason,pause

    def test_gate_stable(self):
        for i in range(15):
            self.assertTrue(self.step(i)[0])
        self.assertEqual(self.step(15),('',None))
        self.assertTrue(self.step(16,1.99)[0])
        self.assertTrue(self.step(17,free=2.99)[0])
        self.assertFalse(self.step(18,1)[1])

    def test_short_dip_and_sleep_gap(self):
        for i in range(5):
            self.assertIsNone(self.step(i,.92)[1])
        self.assertIsNone(self.step(5,1.1)[1])
        self.assertIsNone(self.step(6,.91)[1])
        for t in range(20,25):
            self.assertIsNone(self.step(t,.91)[1])
        self.assertEqual(self.step(25,.91)[1],'sustained_physical')

    def test_critical_or_thrashing(self):
        self.assertEqual(self.step(0,.48)[1],'critical_physical')
        self.assertEqual(self.step(1,2,.8)[1],'critical_commit')
        for i in range(2,20):
            pair=self.step(i,1.3,4,5000)
        self.assertEqual(pair[1],'paging_pressure')
        self.assertFalse(self.step(21,2.6,5,5000)[1])
        self.assertTrue(self.step(22,2.6,5,5000)[0])

    def test_missing_paging(self):
        self.assertTrue(self.m.update(dict(available_bytes=2*GIB,commit_free_bytes=4*GIB),10)[0])

    def test_duplicate_and_publish(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)/'test'
            with p.open('a+b') as f, p.open('a+b') as other:
                self.assertTrue(local.acquired(f))
                self.assertFalse(local.acquired(other))
            local.publish(p,dict(test=True))
            self.assertEqual(local.read(p),dict(test=True))
            with self.assertRaises(RuntimeError):
                local.load_job('../PM-b')

    @unittest.skipUnless(pm.segment('PM-b',2).is_dir(), "Historical PM-b segment archive required")
    def test_prior_evidence(self):
        run=pm.segment('PM-b',2)
        tasks=b.tasks(pm.config_frozen('PM-b'))
        self.assertEqual(check_lineage(run,tasks),pm_recovery.check_lineage(run,tasks))
