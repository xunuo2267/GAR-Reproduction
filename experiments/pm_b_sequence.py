"""D-011 PM-b only. Continue the reviewed exit and any later verified memory stops."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.pm_sequence import ROOT, GIB, digest, event, launch, read, require, exclusive, memory_incident
from experiments.review_pm_exit import FIRST, verify_exit


def recovery(run):
    if run!=FIRST:
        return memory_incident(run)
    path=run/'INCIDENT.json'
    require(digest(path)=='df148e6a1162e864580f31dc13c16430a48fefce7c0ca37b5936e666f226de38',
            'Initial post-event report changed')
    verify_exit(run,read(path))
    return digest(path)


def batch(name):
    require(name=='PM-b' and (FIRST/'INCIDENT.json').is_file(),'PM-b continuation only')
    directory = ROOT/'results/A'/name/'paper5'
    directory.mkdir(parents=True,exist_ok=True)
    prefix = 'pm_'+name[-1]+'_d011_r'
    segments = sorted(p for p in directory.glob(prefix+'*') if p.is_dir())
    require([p.name for p in segments]==[prefix+'%03d'%n for n in range(len(segments))],
            'Invalid segment order')
    run = segments[-1] if segments else None
    number = len(segments)
    while run is None or not (run/'COMPLETE.json').exists():
        args = ['experiments/resume_pm_b.py',name,'--segment',str(number)]
        if run is not None:
            args += ['--incident-sha256',recovery(run)]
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
        require(launch(directory,'audit',['experiments/audit_pm_b.py','--run-dir',str(run),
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
        batch('PM-b')
        directory=FIRST.parent
        for label,output,script in [('merge','nine_audit/SELECTION_AUDIT.json','merge_pm'),
                                    ('compare','comparison/comparison.json','compare_parkinson')]:
            if not (directory/output).exists():
                require(launch(directory,label,['experiments/'+script+'.py'])==0,
                        'Post-training step failed: '+label)
            require((directory/output).is_file(),'Missing result: '+label)
            event(directory,label+'_complete',sha256=digest(directory/output))


if __name__ == "__main__":
    raise SystemExit("Historical multi-run automation disabled. Use the explicit steps in docs/REPRODUCE_A.md.")
