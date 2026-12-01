"""MindSpore skill bridge. Agent stages and deterministic gates use the same task.json."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from opdev.util import save
from opdev import lifecycle
from opdev.gitcode_issue import IssueError, ensure_issue
from opdev.gitcode_pr import PullRequestError, ensure_pr
from opdev.admission import AdmissionBlocked, inspect_plan


def main():
    handoff = json.loads(Path(os.environ['OPDEV_HANDOFF']).read_text())
    request = lifecycle.read_json(os.environ.get('OPDEV_REQUEST', '/nonexistent'), {})
    spec = request.get('spec') or {}
    from opdev import thirdparty
    if thirdparty.is_thirdparty(spec):
        # Explicit thirdparty route: its own record and gates, no native task.json/PTA.
        from opdev import thirdparty_stage
        return thirdparty_stage.main()
    task_path = Path(handoff['operator_task_json'])
    skill = Path(handoff['skill'])
    tool = skill / 'scripts/operator_task.py'
    stage = handoff['stage']
    python = sys.executable
    if not request:
        request = lifecycle.read_json(os.environ.get('OPDEV_REQUEST', '/nonexistent'), {})
    def cache_identity():
        task = request.get('task', {})
        return {'inputs': lifecycle.inputs(request['config'], task),
                'pr': lifecycle.file_hash(task_path.parent / 'pr.md'),
                'semantic_plan': lifecycle.file_hash(task_path.parent / 'implementation-plan.json'),
                'issue': lifecycle.file_hash(task_path.parent / 'issue.md')} if request.get('config', {}).get('workflow_v2') else None
    def run(*args):
        subprocess.run([python, str(tool), *args], check=True)
    def check_or_revise(stage_name):
        completed = subprocess.run([python, str(tool), 'check', '--task', str(task_path),
                                    '--stage', stage_name], check=False)
        if completed.returncode:
            report = task_path.parent / ('check-' + stage_name + '.json')
            from opdev.delivery import select_failure
            detail = select_failure(lifecycle.read_json(report, {}), handoff['stage'])
            detail['evidence'] = [str(report)]
            save(os.environ['OPDEV_RESULT'], detail)
            return False
        return True
    initialized = stage == 'analyze' and not task_path.exists()
    if initialized:
        run('init', '--repo', handoff['task']['worktree'], '--base', handoff['task']['base'],
            '--operator', handoff['task']['operator'], '--mode', handoff['task']['mode'],
            '--target-repo', handoff['task'].get('target_repo', 'mindspore/mindspore'),
            '--target-branch', handoff['task'].get('target_branch', 'next_gen'),
            '--directory', str(task_path.parent))
        if request.get('config', {}).get('workflow_v2'):
            document = lifecycle.read_json(task_path)
            document.setdefault('workflow_contract', {})['material_schema'] = 2
            document.pop('analysis', None)
            document.pop('manual_review', None)
            for key in ('behavior_contract', 'support_matrix', 'output_memory', 'documentation'):
                document['quality'][key] = {'from_plan': key}
            save(task_path, document)
    if stage=='analyze' and request.get('config',{}).get('machine_acceptance',{}).get('enabled') is False:
        document=lifecycle.read_json(task_path,{})
        document.setdefault('tests',{}).setdefault('atk',{}).update(required=False,verdict='not_applicable',reason='本批机器配置明确不执行 ATK；PTA 与 MS 回归仍按任务验收。')
        save(task_path,document)
    if stage in ('analyze', 'develop', 'review', 'triage'):
        material_v2 = lifecycle.read_json(task_path, {}).get('workflow_contract', {}).get('material_schema') == 2
        if stage == 'review' and material_v2:
            from opdev.delivery import prepare_logs, host_failure
            try:
                prepare_logs(task_path.parent, skill)
            except (ValueError, KeyError, OSError) as exc:
                save(os.environ['OPDEV_RESULT'], host_failure(exc, 'LOG_INDEX'))
                return 0
        review_cache = task_path.parent / 'review-agent-result.json'
        cached = None
        if stage == 'review' and handoff.get('commit') and review_cache.is_file():
            candidate = json.loads(review_cache.read_text())
            try:
                previous = json.loads(handoff.get('previous_error') or '{}')
            except ValueError:
                previous = {}
            if (candidate.get('identity') == cache_identity() and candidate.get('commit') == handoff.get('commit') and
                    candidate.get('test_attempt') == handoff.get('test_attempt') and
                    previous.get('failure_kind') != 'review_material' and
                    candidate.get('result', {}).get('status') == 'passed'):
                cached = candidate['result']
        if cached is None:
            subprocess.run([python, '-m', 'opdev.agent'], check=True)
            result = json.loads(Path(os.environ['OPDEV_RESULT']).read_text())
            if stage == 'review' and handoff.get('commit') and result.get('status') == 'passed':
                save(review_cache, {'identity': cache_identity(), 'commit': handoff['commit'], 'test_attempt': handoff.get('test_attempt'), 'result': result})
        else:
            result = cached
            save(os.environ['OPDEV_RESULT'], result)
        if result['status'] != 'passed':
            return 0
        if stage == 'analyze':
            run('check', '--task', str(task_path), '--stage', 'before-code')
            if 'admit' in handoff.get('configured_stages', []):
                plan = task_path.parent / 'admission-plan.json'
                try:
                    if not plan.is_file():
                        raise ValueError('analyze must prepare admission-plan.json before development')
                    inspect_plan(json.loads(plan.read_text()), handoff['source_snapshots'])
                except (AdmissionBlocked, KeyError, TypeError, ValueError) as exc:
                    save(os.environ['OPDEV_RESULT'], {'status': 'failed', 'failure_kind': 'review_material',
                         'summary': 'invalid admission plan: ' + str(exc), 'evidence': [str(plan)]})
                    return 0
        elif stage == 'review':
            if material_v2:
                from opdev.delivery import render
                spec = handoff['task']
                context = {'chip': spec.get('chip'), 'artifact': request.get('task', {}).get('artifact'),
                           'sources': request.get('config', {}).get('sources', {})}
                try:
                    render(task_path.parent, skill, context)
                except (ValueError, KeyError, OSError) as exc:
                    save(os.environ['OPDEV_RESULT'], host_failure(exc, 'PR_RENDER'))
                    return 0
                save(review_cache, {'identity': cache_identity(), 'commit': handoff['commit'],
                                    'test_attempt': handoff.get('test_attempt'), 'result': result})
            try:
                issue = ensure_issue(task_path)
            except IssueError as exc:
                save(os.environ['OPDEV_RESULT'], {'status': 'blocked', 'failure_kind': 'delivery', 'phase': 'issue',
                     'summary': str(exc), 'evidence': [str(task_path.parent / 'issue.md')]})
                return 0
            if material_v2:
                try:
                    render(task_path.parent, skill, context)
                except (ValueError, KeyError, OSError) as exc:
                    save(os.environ['OPDEV_RESULT'], host_failure(exc, 'PR_RENDER'))
                    return 0
            result['summary'] += ' Feature Issue #' + str(issue['number']) + ' verified by host.'
            save(os.environ['OPDEV_RESULT'], result)
            if handoff.get('commit'):
                save(review_cache, {'identity': cache_identity(), 'commit': handoff['commit'],
                                    'test_attempt': handoff.get('test_attempt'), 'result': result})
            if not check_or_revise('pre-push'):
                return 0
    elif stage == 'deliver':
        if not check_or_revise('pre-push'):
            return 0
        try:
            ensure_pr(task_path, handoff['task'].get('existing_pr_target'))
        except PullRequestError as exc:
            save(os.environ['OPDEV_RESULT'], {'status': 'blocked', 'failure_kind': 'delivery', 'phase': 'pr',
                 'summary': str(exc), 'evidence': [str(task_path.parent / 'pr.md')]})
            return 0
        run('check', '--task', str(task_path), '--stage', 'delivered')
        verified = json.loads((task_path.parent / 'remote-delivered.json').read_text())
        pr = verified['pr']
        save(os.environ['OPDEV_RESULT'], {'status': 'passed', 'failure_kind': 'unclassified',
             'summary': 'host pushed and verified ready PR #' + str(pr['number']),
             'head': pr['head']['sha'], 'pr_url': pr['html_url'], 'remote_verified': True,
             'evidence': [str(task_path.parent / 'remote-delivered.json')]})
    elif stage == 'check':
        # Cheap gate before occupying a build slot; compile/test gates happen after execution.
        run('check', '--task', str(task_path), '--stage', 'before-code')
        run('check', '--task', str(task_path), '--stage', 'behavior')
        lint_started = time.time()
        lint_run = subprocess.run([python, str(tool), 'lint', '--task', str(task_path), '--python', python],
                                  check=False)
        if lint_run.returncode:
            receipts = [p for p in (task_path.parent / 'runs').glob('*-lint.json')
                        if json.loads(p.read_text()).get('created_at', 0) >= lint_started]
            if receipts:
                report = max(receipts, key=lambda p: p.stat().st_mtime_ns)
                lint = json.loads(report.read_text())
                unformatted = lint.get('details', {}).get('unformatted_cpp', [])
                if unformatted:
                    save(os.environ['OPDEV_RESULT'], {'status': 'failed', 'failure_kind': 'implementation',
                         'summary': 'unformatted C/C++ source: ' + ', '.join(unformatted),
                         'evidence': [str(report)]})
                    return 0
            raise subprocess.CalledProcessError(lint_run.returncode, lint_run.args)
        plan = json.loads((task_path.parent / 'test-plan.json').read_text())
        if request.get('config',{}).get('workflow_v2'):
            from opdev.workflow import validate_test_inputs
            validate_test_inputs(request['config'],request['task'],plan)
        if not plan.get('runs') or not (task_path.parent / 'build-evidence.json').exists():
            raise ValueError('development must provide test plan and generated-source evidence plan')
        save(os.environ['OPDEV_RESULT'], {'status':'passed','summary':'before-code and final-source lint passed'})
    else:
        raise ValueError('build/test use explicit project runner profiles')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
