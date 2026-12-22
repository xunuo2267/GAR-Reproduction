"""Policy validation and atomic publication helpers. No OS scheduler."""
import argparse
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.pm_sequence import exclusive, read, require, digest, stamp
from src.runtime_guard import Sampler, Monitor, prevent_idle, GIB


def resolve(relative):
    p=(ROOT/relative).resolve()
    require(ROOT in p.parents,'Path escapes project')
    return p


def load_job(job):
    require(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,47}',job),'Invalid job')
    p=ROOT/'configs/local_jobs'/(job+'.json')
    cfg=read(p)
    require(cfg['job']==job and cfg['approval'] and cfg['approval_training'],'Unapproved job')
    if job=='PM-b':
        require(digest(p)=='9a3f83bac3181af38f0308401d04d9c6a5749f9066f1e6dab1cf7f593c2e7bcf',
                'D-013M policy changed')
    for path in [cfg['worker'],cfg['audit']]+[s[1] for s in cfg['final_steps']]:
        require(resolve(path).is_file() and resolve(path).parent==ROOT/'experiments' and path.endswith('.py'),
                'Missing job adapter')
    return cfg


def publish(path,value):
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    for attempt in range(20):
        try:
            os.replace(str(tmp),str(path))
            return
        except PermissionError:
            if attempt==19:
                raise
            time.sleep(.05)


def append(path,row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def acquired(handle):
    try:
        exclusive(handle)
        return True
    except OSError:
        return False


def safe_read(path):
    try:
        return read(path)
    except (OSError,ValueError):
        return {}


def latest_event(folder):
    path=folder/'supervision.jsonl'
    if not path.exists():
        return {}
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-32768))
        lines=f.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            pass
    return {}
