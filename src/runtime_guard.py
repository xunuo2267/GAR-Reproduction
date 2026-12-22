"""Windows memory and paging sampler. No ML imports or project-specific paths."""
import ctypes as c
import os
import time
from collections import deque
from ctypes import wintypes as w

GIB=1<<30
PRESSURE='Sustained or critical resource pressure (D-013M)'


class Performance(c.Structure):
    _fields_=[('cb',w.DWORD)]+[(name,c.c_size_t) for name in
        'commit limit peak total available cache kernel paged nonpaged page'.split()]+[
        (name,w.DWORD) for name in ('handles','procs','threads')]


class Value(c.Structure):
    _fields_=[('status',w.DWORD),('rate',c.c_double)]


def memory():
    data=Performance()
    if not c.windll.psapi.GetPerformanceInfo(c.byref(data),c.sizeof(data)):
        raise c.WinError()
    return dict(available_bytes=data.available*data.page,
                commit_free_bytes=(data.limit-data.commit)*data.page,
                commit_limit_bytes=data.limit*data.page)


class Sampler:
    def __init__(self):
        self.query=w.HANDLE()
        self.counters=[]
        self.last=0
        self.rates={}
        self.dll=c.windll.pdh
        if self.dll.PdhOpenQueryW(None,0,c.byref(self.query))==0:
            for key,label in (('pages_input_sec','Input'),('pages_output_sec','Output')):
                handle=w.HANDLE()
                path='\\Memory\\Pages '+label+'/sec'
                if not self.dll.PdhAddEnglishCounterW(self.query,path,0,c.byref(handle)):
                    self.counters.append((key,handle))
            self.dll.PdhCollectQueryData(self.query)
            self.last=time.monotonic()

    def close(self):
        if self.query:
            self.dll.PdhCloseQuery(self.query)
            self.query=w.HANDLE()

    def read(self):
        now=time.monotonic()
        if now-self.last>=1:
            self.last=now
            self.rates={}
            if self.query and not self.dll.PdhCollectQueryData(self.query):
                for key,handle in self.counters:
                    val=Value()
                    if (not self.dll.PdhGetFormattedCounterValue(handle,0x200,None,c.byref(val))
                            and val.status in (0,1) and val.rate>=0):
                        self.rates[key]=round(val.rate,2)
        return dict(memory(),**self.rates)


class Monitor:
    def __init__(self,policy):
        self.cfg=policy
        self.page=deque()
        self.low=self.ready=None
        self.last=None

    def update(self,reading,now):
        p=self.cfg
        if self.last is not None and now-self.last>3:
            self.low=self.ready=None
            self.page.clear()
        self.last=now
        a=reading['available_bytes']/GIB
        free=reading['commit_free_bytes']/GIB
        if a>=p['stop_gib']:
            self.low=None
        elif self.low is None:
            self.low=now
        sustained=0 if self.low is None else now-self.low
        valid='pages_input_sec' in reading and 'pages_output_sec' in reading
        if not valid:
            self.page.clear()
        elif not self.page or now-self.page[-1][0]>=1:
            self.page.append((now,reading['pages_input_sec']+reading['pages_output_sec']))
        while self.page and now-self.page[0][0]>p['page_window_seconds']+1:
            self.page.popleft()
        avg=sum(x[1] for x in self.page)/max(1,len(self.page))
        hot=bool(self.page) and now-self.page[0][0]>=p['page_window_seconds']-1 and avg>=p['page_limit_sec']
        reading.update(page_avg=round(avg,2),low_seconds=round(sustained,3),paging_valid=valid)
        pause=None
        if a<p['critical_available_gib']:
            pause='critical_physical'
        elif free<p['critical_commit_free_gib']:
            pause='critical_commit'
        elif sustained>=p['low_seconds']:
            pause='sustained_physical'
        elif hot and (a<1.5 or free<2):
            pause='paging_pressure'
        elif not valid and a<2:
            pause='no_page_counter'
        reason=''
        if a<(p['startup_gib'] if valid else 3):
            reason='等待可用内存达到 2 GiB' if valid else '分页计数不可用，等待可用内存达到 3 GiB'
        elif free<p['startup_commit_free_gib']:
            reason='等待提交余量达到 3 GiB'
        elif avg>=p['page_limit_sec']:
            reason='等待分页读写回落'
        if reason:
            self.ready=None
        else:
            if self.ready is None:
                self.ready=now
            if now-self.ready<p['stable_seconds']:
                reason='等待资源条件连续稳定 15 秒'
        return reason,pause


def prevent_idle(enabled):
    """Thread-scoped idle inhibition on AC. No display, wake or persistent power settings."""
    if os.name!='nt':
        return False
    power=(c.c_ubyte*12)()
    active=enabled and c.windll.kernel32.GetSystemPowerStatus(c.byref(power)) and power[0]==1
    result=c.windll.kernel32.SetThreadExecutionState(w.DWORD(0x80000001 if active else 0x80000000))
    return bool(result and active)
