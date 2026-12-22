"""D-011 serial supervisor. No torch import while waiting for memory."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

import psutil


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import pm_clock
GIB = 2**30


def stamp():
    return datetime.now().astimezone().isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def require(value, message):
    if not value:
        raise RuntimeError(message)


def exclusive(handle):
    # Released by the OS on process exit. Keep the file as a permanent marker.
    handle.seek(0)
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def event(directory, kind, **data):
    line = json.dumps(dict(at=stamp(), event=kind, **data), allow_nan=False)
    with (directory/'supervision.jsonl').open('a', encoding='utf8') as target:
        target.write(line+'\n')
    print(directory.parent.name, line, flush=True)


def wait_memory(directory):
    started = time.monotonic()
    count = 0
    while True:
        available = psutil.virtual_memory().available
        if available >= 3*GIB:
            event(directory,'ready',available=available,wait_seconds=time.monotonic()-started)
            return
        if count % 60 == 0:
            event(directory,'waiting',available=available,wait_seconds=time.monotonic()-started)
        count += 1
        time.sleep(10)


def launch(directory, label, arguments):
    wait_memory(directory)
    command = [sys.executable,'-B','-X','utf8','-u'] + arguments
    with (directory/(label+'_'+str(time.time_ns())+'.log')).open('xb') as stream:
        with subprocess.Popen(command, cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT) as proc:
            event(directory,'started',pid=proc.pid,command=command,log=Path(stream.name).name)
            result = proc.wait()
    event(directory,'exited',code=result,stage=label)
    return result


def memory_incident(run):
    path = run/'INCIDENT.json'
    inc = read(path)
    if pm_clock.authorized(run):
        require(pm_clock.charge(run,inc)<28800 and not (run/'COMPLETE.json').exists(),'D-012 mismatch')
        return digest(path)
    require(inc.get('automatic_restart') and inc['type']=='ResourceStop' and
            inc['message']=='Available memory below 2.0 GiB' and inc['min_available_bytes'] < 2*GIB
            and not (run/'COMPLETE.json').exists(), 'Manual inspection required at '+str(run))
    return digest(path)


def batch(name):
    directory = ROOT/'results/A'/name/'paper5'
    directory.mkdir(parents=True,exist_ok=True)
    prefix = 'pm_'+name[-1]+'_d011_r'
    segments = sorted(p for p in directory.glob(prefix+'*') if p.is_dir())
    require([p.name for p in segments]==[prefix+'%03d'%n for n in range(len(segments))],
            'Invalid segment order')
    run = segments[-1] if segments else None
    number = len(segments)
    while run is None or not (run/'COMPLETE.json').exists():
        args = ['experiments/run_pm.py',name,'--segment',str(number)]
        if run is not None:
            args += ['--incident-sha256',memory_incident(run)]
        run = directory/(prefix+'%03d'%number)
        require(not run.exists(),'Conflicting run')
        result = launch(directory,'train_%03d'%number,args)
        if result:
            require((run/'INCIDENT.json').exists(),'Worker failed outside a verified stop. Inspect log.')
            event(directory,'stopped',segment=number,incident_sha256=memory_incident(run))
        else:
            require((run/'COMPLETE.json').is_file(),'Missing batch completion')
        number += 1
    audit = directory/'audit'
    if not audit.exists():
        require(launch(directory,'audit',['experiments/audit_pm.py','--run-dir',str(run),
                                           '--output',str(audit)])==0,'Validation audit failed')
    record = read(audit/'RUN_AUDIT.json')
    n = 675 if name=='PM-a' else 1350
    size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
    require(Path(record['directory'])==run and record['batch']==name and record['checks_passed']
            and record['planned']==n==record['completed']+record['failed']
            and record['unrun']==record['interrupted']==record['checkpoint_max_abs_diff']==0
            and record['verified_positions']==record['selection_slots']==(n//225)*20
            and not record['test_arrays_accessed'] and not record['test_evaluated']
            and size+64*2**20 <= (6 if name=='PM-a' else 12)*GIB, 'Batch audit gate failed')
    event(directory,'verified',run=run.name,sha256=digest(audit/'RUN_AUDIT.json'),bytes=size)


def main():
    require(len(sys.argv)==1,'No arguments accepted')
    with (ROOT/'results/A/PM-a/paper5/sequence.lock').open('a+b') as lock:
        exclusive(lock)
        batch('PM-a')
        batch('PM-b')


if __name__ == "__main__":
    raise SystemExit("Historical multi-run automation disabled. Use the explicit steps in docs/REPRODUCE_A.md.")
