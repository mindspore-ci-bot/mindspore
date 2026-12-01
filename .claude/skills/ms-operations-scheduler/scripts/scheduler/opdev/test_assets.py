"""One operator test commit, isolated preparation and serialized publication."""
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile

from opdev.artifact import source_snapshot, readonly
from opdev.util import clean, digest, git, lock, resource_path, save


def receipt_path(config, task_id):
    return Path(config['state'])/'tasks'/task_id/'test-assets.json'


def task_config(config, task_id):
    path = receipt_path(config, task_id)
    if not config.get('test_assets') or not path.exists(): return config
    receipt = json.loads(path.read_text())
    effective = copy.deepcopy(config)
    effective.setdefault('source_snapshots', {})['parity'] = receipt['snapshot']
    return effective


def blob(repo, commit, path):
    exists = subprocess.run(['git','-C',str(repo),'cat-file','-e',commit+':'+path],capture_output=True)
    if exists.returncode: return None
    return subprocess.check_output(['git','-C',str(repo),'show',commit+':'+path])


def sha(data):
    return hashlib.sha256(data).hexdigest() if data is not None else None


def snapshot(config, repo, base, commit):
    final = Path(config['state'])/'sources/parity'/commit
    if final.exists(): return str(final)
    if base == commit: return source_snapshot(config['state'], 'parity', str(repo), base)
    origin = source_snapshot(config['state'], 'parity', str(repo), base)
    temporary = Path(tempfile.mkdtemp(prefix=commit+'.',dir=final.parent))
    try:
        # Immutable unchanged files are shared; only changed blobs are copied.
        shutil.copytree(origin, temporary, dirs_exist_ok=True, copy_function=os.link)
        paths = subprocess.check_output(['git','-C',str(repo),'diff','--no-renames','--name-only','-z',base,commit]).decode().split('\0')
        for name in filter(None, paths):
            target=temporary/name
            if not target.resolve().is_relative_to(temporary.resolve()): raise ValueError('invalid test snapshot path')
            for parent in reversed([target.parent, *target.parent.parents]):
                if parent.is_relative_to(temporary):
                    parent.mkdir(exist_ok=True);parent.chmod(0o700)
            if target.exists():target.unlink()
            data=blob(repo,commit,name)
            if data is not None:
                mode=git(repo,'ls-tree',commit,'--',name).split()[0]
                if mode not in ('100644','100755'):raise ValueError('test assets must be plain files')
                target.write_bytes(data);target.chmod(0o755 if mode=='100755' else 0o644)
        readonly(temporary);temporary.rename(final)
    except BaseException:
        # Do not chmod shared hard-linked files when cleaning up.
        for directory, _, _ in os.walk(temporary):Path(directory).chmod(0o700)
        shutil.rmtree(temporary)
        raise
    return str(final)


def prepare(config, task):
    cfg=config['test_assets'];repo=Path(cfg['repo']);root=Path(config['state'])/'tasks'/task['id']
    plan_path=root/'test-assets-plan.json'
    if not plan_path.exists():raise ValueError('develop must prepare test-assets-plan.json, including an explicit no-change reason')
    plan=json.loads(plan_path.read_text());changes=plan.get('changes')
    if not isinstance(changes,list) or (not changes and not plan.get('reason')):raise ValueError('invalid test asset plan')
    old_path=receipt_path(config,task['id']);old=json.loads(old_path.read_text()) if old_path.exists() else {}
    if old.get('plan_sha256')==digest(plan_path):return old
    if old.get('published_commit'):raise ValueError('published operator test commit changed; reconcile the shared test branch explicitly')
    base=old.get('base') or git(repo,'rev-parse',cfg['branch']+'^{commit}')
    planned={}
    for item in changes:
        name=item['path'];relative=PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or not any(name.startswith(p) for p in cfg['allowed_prefixes']):
            raise ValueError('test change outside configured test scope: '+name)
        if name in planned:raise ValueError('duplicate test asset path')
        current=blob(repo,base,name)
        if sha(current)!=item.get('before_sha256'):raise ValueError('test asset base changed: '+name)
        source=(root/item['source']).resolve() if item.get('source') else None
        if source and (not source.is_relative_to(root.resolve()) or not source.is_file()):raise ValueError('test payload must be a task-owned file')
        data=source.read_bytes() if source else None
        if sha(data)!=item.get('sha256'):raise ValueError('test payload digest changed: '+name)
        planned[name]=data
    draft=Path(config['state'])/'test-worktrees'/task['id']
    branch='codex/opdev-tests-'+task['id']
    fd=lock(resource_path(config['locks'],'test-git:'+str(repo.resolve())))
    if fd is None:raise ValueError('test Git administration busy; retry test_assets')
    try:
        if not draft.exists():git(repo,'worktree','add','-b',branch,str(draft),base)
        clean(draft)
        # A revision plan describes the complete patch against base.
        all_paths=set(planned)|set(old.get('paths',{}))
        for name in all_paths:
            target=draft/name;data=planned.get(name,blob(repo,base,name))
            if target.is_symlink() or not target.resolve().is_relative_to(draft.resolve()):raise ValueError('unsafe test worktree path')
            if data is None:
                if target.exists():target.unlink()
            else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        if all_paths:
            git(draft,'add','-A','--',*sorted(all_paths))
        changed=git(draft,'diff','--cached','--name-only')
        if changed:
            if old.get('changed'):git(draft,'commit','--amend','--no-edit')
            else:git(draft,'commit','-m','test: add PTA parity coverage for '+task['operator'])
        commit=git(draft,'rev-parse','HEAD')
        count=int(git(draft,'rev-list','--count',base+'..'+commit))
        if count not in (0,1):raise ValueError('operator test branch must contain at most one commit')
        result={'task':task['id'],'base':base,'commit':commit,'draft_commit':commit,'draft_repo':str(draft),
                'changed':count==1,'plan_sha256':digest(plan_path),'paths':{k:sha(v) for k,v in planned.items()},
                'snapshot':snapshot(config,repo,base,commit), 'published_commit':None}
        save(old_path,result);return result
    finally:os.close(fd)


def publish(config, task_id):
    cfg=config.get('test_assets')
    if not cfg:return False
    path=receipt_path(config,task_id)
    if not path.exists():raise ValueError('missing operator test-assets receipt')
    receipt=json.loads(path.read_text())
    if not receipt['changed'] or receipt.get('published_commit'):return False
    repo=Path(cfg['repo']);fd=lock(resource_path(config['locks'],'test-git:'+str(repo.resolve())))
    if fd is None:raise ValueError('test branch busy; retry final review')
    try:
        if git(repo,'symbolic-ref','--short','HEAD')!=cfg['branch']:raise ValueError('test repository is not on the configured branch')
        clean(repo)
        head=git(repo,'rev-parse','HEAD')
        # Crash recovery: the operator commit may already have landed locally.
        matches=[]
        for commit in git(repo,'log','--format=%H','--fixed-strings','--grep=Opdev-Test-Task: '+task_id+' '+receipt['draft_commit']).splitlines():
            matches.append(commit)
        if len(matches)>1:raise ValueError('duplicate operator test commits')
        if matches:
            commit=matches[0]
        elif head==receipt['base']:
            git(repo,'merge','--ff-only',receipt['draft_commit']);commit=receipt['draft_commit']
        elif subprocess.run(['git','-C',str(repo),'merge-base','--is-ancestor',receipt['draft_commit'],head],capture_output=True).returncode==0:
            commit=receipt['draft_commit']
        else:
            for name in receipt['paths']:
                if sha(blob(repo,head,name))!=sha(blob(repo,receipt['base'],name)):
                    raise ValueError('concurrent test asset edit requires reconciliation: '+name)
            patch=subprocess.check_output(['git','-C',str(repo),'diff','--binary',receipt['base'],receipt['draft_commit']])
            subprocess.run(['git','-C',str(repo),'apply','--index','--check','-'],input=patch,check=True)
            subprocess.run(['git','-C',str(repo),'apply','--index','-'],input=patch,check=True)
            message=git(repo,'show','-s','--format=%B',receipt['draft_commit'])
            git(repo,'commit','-m',message+'\n\nOpdev-Test-Task: '+task_id+' '+receipt['draft_commit'])
            commit=git(repo,'rev-parse','HEAD')
        for name,expected in receipt['paths'].items():
            if sha(blob(repo,commit,name))!=expected:raise ValueError('published test blob differs from validated draft')
        needs_retest=git(repo,'rev-parse',commit+'^{tree}')!=git(repo,'rev-parse',receipt['commit']+'^{tree}')
        receipt.update(commit=commit,published_commit=commit,snapshot=snapshot(config,repo,receipt['base'],commit))
        save(path,receipt);return needs_retest
    finally:os.close(fd)


def main():
    request=json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())
    try:
        result=prepare(request['config'],request['spec'])
        save(os.environ['OPDEV_RESULT'],{'status':'passed','summary':'operator test assets committed separately',
             'test_commit':result['commit'],'evidence':[str(receipt_path(request['config'],request['spec']['id']))]})
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        save(os.environ['OPDEV_RESULT'],{'status':'blocked','failure_kind':'environment','summary':str(exc)})


if __name__=='__main__':main()
