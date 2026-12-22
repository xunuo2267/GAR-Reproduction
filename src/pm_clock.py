"""D-012. Record raw elapsed time and explicit suspension evidence separately."""
import ctypes
import hashlib
import json
import math
import os
import time
from datetime import datetime


APPROVED = 'a76c3ed1699f28b796c80bf705589ce489f6fbf949f12d2497aafeb4350856d5'
PROOF = '0b4b2380dc154d425bf54fb327b0132ea902a8ea2921ec19fdfca65691e558d6'
SOURCE = '6b31dbf00818c56551170ee118b3a73579cde5d624518b84b4d1f2bbf6f2d7f2'
HISTORIC = {
    'src/pm_batch.py':'adec2b79501f63f9d60004c596dd6f1f57703d3fa1a36072f79d449954afbe77',
    'experiments/run_pm.py':'58bd1e57e525ed99fc56ec8c090f088ba2675c9124ac17b303442e3b906ffa3d',
    'experiments/pm_sequence.py':'21e22589af1877e1a18ae78123449e4acad04687f5e030785cb9c5d755d55b11'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def authorized(origin):
    return (origin.name=='pm_a_d011_r003' and origin.parent.parent.name=='PM-a'
            and digest(origin/'INCIDENT.json')==APPROVED and digest(origin/'manifest.json')==SOURCE
            and digest(origin.parent/'clock_review.json')==PROOF)


def sources_match(origin,old,new):
    if not authorized(origin):
        return old==new
    expected = dict(new,**HISTORIC)
    del expected['src/pm_clock.py']
    del expected['tests/test_pm_clock.py']
    return old==expected


def charge(origin, incident):
    if not authorized(origin):
        return incident['elapsed_seconds']
    evidence = json.loads((origin.parent/'clock_review.json').read_text(encoding='utf8'))
    if (incident['elapsed_seconds']!=evidence['observed_seconds'] or incident['epoch']!=27
            or incident['message']!='Training time budget exhausted'
            or incident['processed_fits']!=509 or incident['task']['task_id']!=evidence['task']
            or evidence['charged_seconds']!=incident['elapsed_seconds']-30300):
        raise ValueError('Unrecognized clock incident')
    return evidence['charged_seconds']


def awake():
    ticks=ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise OSError('Unbiased interrupt time unavailable')
    return ticks.value/10**7


def deduction(before,after):
    # Each monotonic reading is bracketed by two Windows awake clock readings.
    # Charge both sampling intervals and at least one extra second conservatively.
    wall=after[1]-before[1]
    awake_upper=after[2]-before[0]
    if not (0<=before[0]<=before[2]<=after[0]<=after[2] and wall>=0):
        raise ValueError('Clock regression')
    return math.floor(wall-awake_upper-1) if wall-awake_upper>=10 else 0


class Clock:
    def __init__(self,batch,start,prior):
        self.paired=batch=='PM-b' and os.name=='nt'
        self.start,self.prior=start,prior
        self.last=None
        self.excluded=0
        self.events=[]
        self.current=start

    def seconds(self):
        if self.paired:
            sample=(awake(),time.monotonic(),awake())
            delta=deduction(self.last,sample) if self.last else 0
            if delta:
                self.excluded+=delta
                self.events.append(dict(at=datetime.now().astimezone().isoformat(),before=self.last,
                                        after=sample,excluded_seconds=delta))
            self.last=sample
            self.current=sample[1]
        else:
            self.current=time.monotonic()
        return self.prior+(self.current-self.start)-self.excluded

    def evidence(self):
        return dict(approval='D-012',prior_charged=self.prior,segment_raw_seconds=self.current-self.start,
                    excluded_seconds=self.excluded,events=self.events,paired=self.paired,
                    cumulative_charged=self.prior+(self.current-self.start)-self.excluded)


def verify(record,prior,total):
    checked=0
    last=0
    for event in record['events']:
        n=deduction(event['before'],event['after'])
        if not (n>0 and n==event['excluded_seconds'] and event['before'][1]>=last):
            raise ValueError('Inconsistent suspension record')
        last=event['after'][1]
        checked+=n
    if not (record['approval']=='D-012' and prior==record['prior_charged']
            and record['excluded_seconds']==checked and (record['paired'] or not checked)
            and total==record['cumulative_charged']==prior+record['segment_raw_seconds']-checked
            and total>=prior):
        raise ValueError('Inconsistent training clock')
    return checked
