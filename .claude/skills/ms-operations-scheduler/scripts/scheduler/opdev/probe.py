"""A queued host device job returns evidence to the original operator session."""
import json
import os
from pathlib import Path
import subprocess

from opdev import artifact, lifecycle
from opdev.util import digest, format_argv, git, save


def main():
    request = json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())
    config, task, spec = request['config'], request['task'], request['spec']
    root = lifecycle.root_for(config, task)
    job = lifecycle.read_json(root/'queued-probe.json')
    if job['revision'] != task['revision'] or job['source_commit'] != git(spec['worktree'],'rev-parse','HEAD'):
        raise ValueError('probe source changed after queueing')
    plan = job['plan']
    for ref in plan['inputs']:
        if lifecycle.file_hash(ref['path']) != ref['sha256']:
            raise ValueError('probe input changed')
    env = dict(os.environ)
    third = spec.get('task_kind') == 'thirdparty'
    if plan.get('requires_artifact'):
        if third:
            from opdev.thirdparty_build import verify
            verify(task['artifact'], task, spec)
        else:
            artifact.verify(task['artifact'], task)
        env['OPDEV_ARTIFACT'] = task['artifact']
        env['PYTHONPATH'] = str(Path(task['artifact'])/'runtime') + os.pathsep + env.get('PYTHONPATH','')
    directory=Path(request['directory'])
    values={'attempt':directory,'worktree':spec['worktree'],'artifact':task.get('artifact') or '',
            'python':config.get('python','python'),'device':0 if third else request['device'],
            'physical_device':request['device']}
    argv=format_argv(plan['argv'],values)
    cwd=format_argv([plan.get('cwd','{attempt}')],values)[0]
    with (directory/'probe.log').open('wb') as log:
        completed=subprocess.run(argv,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=plan.get('timeout',300),check=False)
    # This is a diagnostic observation, never an acceptance pass.
    result={'status':'passed','summary':'Host probe completed; inspect observations in the original session',
            'probe_exit_code':completed.returncode,'acceptance_pass':False,
            'evidence':[str(directory/'probe.log')], 'return_stage':job['return_stage']}
    summary=Path(format_argv([plan['summary']],values)[0]) if plan.get('summary') else None
    if summary and summary.is_file():
        result['evidence'].append(str(summary))
    save(os.environ['OPDEV_RESULT'],result)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
