"""Use complete, immutable D-009 fits in their owning run, never a partial fit."""
import hashlib
import json
from pathlib import Path


def origins(run):
    index = run/'fit_origins.json'
    if not index.is_file():
        return {}
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256(index.read_bytes()).hexdigest() != manifest['origins_sha256']:
        raise ValueError('Archived fit index changed')
    archived = json.loads(index.read_text(encoding='utf-8'))
    for task_id, owner in archived.items():
        if (not owner.startswith('pt_20261215_d009') or Path(owner).name != owner
                or task_id != Path(task_id).name or owner == run.name or (run/'fits'/task_id).exists()):
            raise ValueError('Unsafe or duplicated fit owner')
        path = run.parent/owner/'fits'/task_id
        if (path/'COMPLETE.json').is_file() == (path/'FAILED.json').is_file():
            raise ValueError('Referenced job is not terminal')
    return archived


def locate(run, archived, task_id):
    return run.parent/archived.get(task_id,run.name)/'fits'/task_id
