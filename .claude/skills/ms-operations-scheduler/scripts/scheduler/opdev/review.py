"""Primary format review; host guards bind existing evidence without rerunning tests."""
import hashlib
import json
import os
from pathlib import Path

from opdev.store import connect
from opdev import lifecycle
from opdev.util import digest, git, save
from opdev.ownership import event


def material(config, db, task_id):
    row=db.execute('SELECT * FROM tasks WHERE id=?',(task_id,)).fetchone()
    if not row:raise ValueError('unknown task')
    task=dict(row);spec=json.loads(task['spec']);root=Path(config['state'])/'tasks'/task_id
    if git(spec['worktree'],'rev-parse','HEAD')!=task['commit_sha']:raise ValueError('source changed after review')
    paths=set()
    for name in ('task.json','implementation-plan.json','pr.md','issue.md','test-plan.json','test-assets.json','review-agent-result.json','acceptance-facts.json','acceptance-facts.md'):
        path=root/name
        if path.exists():paths.add(path)
    def references(value):
        if isinstance(value,dict):
            if value.get('path') and value.get('sha256'):
                path=(root/value['path']).resolve()
                if path.is_file() and path not in {(root/'final-review.json').resolve(),(root/'primary-review-approval.json').resolve(),(root/'review-agent-result.json').resolve()}:paths.add(path)
            for item in value.values():references(item)
        elif isinstance(value,list):
            for item in value:references(item)
    if (root/'task.json').exists():references(json.loads((root/'task.json').read_text()).get('quality',{}))
    if (root/'implementation-plan.json').exists():references(json.loads((root/'implementation-plan.json').read_text()))
    if task['artifact']:paths.add(Path(task['artifact'])/'manifest.json')
    attempts={}
    for stage in ('test','review'):
        if config.get('workflow_v2'):
            attempt_id=lifecycle.latest_valid(db,config,task,stage)
        else:
            a=db.execute("SELECT id FROM attempts WHERE task_id=? AND stage=? AND revision=? AND state='passed' ORDER BY started DESC LIMIT 1",
                         (task_id,stage,task['revision'])).fetchone()
            attempt_id=a['id'] if a else None
        if not attempt_id:raise ValueError('final review needs current-revision passed '+stage+' with verified inputs')
        if config.get('workflow_v2') and stage=='test':
            result=json.loads(db.execute('SELECT result FROM attempts WHERE id=?',(attempt_id,)).fetchone()[0])
            receipt=result.get('fact_receipt')
            if receipt and digest(receipt)!=digest(root/'acceptance-facts.json'):
                raise ValueError('generated acceptance facts changed; restore from immutable test receipt')
        attempts[stage]=attempt_id
        path=Path(config['state'])/'attempts'/attempt_id/'completion.json'
        if path.exists():paths.add(path)
    hashes={str(p):digest(p) for p in sorted(paths)}
    if root/'task.json' in paths:
        document=json.loads((root/'task.json').read_text())
        delivery=dict(document.get('delivery',{}))
        for key in ('pr','pr_url'):
            delivery.pop(key,None)
        document['delivery']=delivery
        hashes[str(root/'task.json')]=lifecycle.fingerprint(document)
    return {'task':task_id,'revision':task['revision'],'commit':task['commit_sha'],'artifact':task['artifact'],
            'attempts':attempts,'files':hashes,
            'engine_inputs':config.get('input_hashes',{}),
            'primary_review_scope':config.get('primary_review_scope','implementation_and_delivery')}


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def prepare_packet(config,db,task_id):
    data=material(config,db,task_id)
    scope = config.get('primary_review_scope', 'implementation_and_delivery')
    review = {'scope': scope}
    if scope == 'pr_issue_format':
        root = Path(config['state']) / 'tasks' / task_id
        documents = {name: str(root / name) for name in ('pr.md', 'issue.md')}
        if any(not Path(path).is_file() or not Path(path).read_text().strip() for path in documents.values()):
            raise ValueError('format review needs nonempty pr.md and issue.md')
        review.update(documents=documents, instructions=[
            '按算子开发 skill 核对 PR 固定栏目、顺序、中文正文、签名展示、自检清单和 Issue 关联。',
            '按 Feature 模板核对 Issue 栏目、必要内容和关联链接，不新增重复材料。',
            '仅使用已有验收结果核对正文表述；不重复执行测试、不重做实现或根因审核。',
            '格式问题退回 review；测试、构建、来源和独立代码复核仍由原流水线负责。'])
        if config.get('skill'):
            review['skill'] = str(Path(config['skill']) / 'references/pr-delivery.md')
    packet={'material':data,'fingerprint':fingerprint(data),'status':'pending_primary_review', 'review':review}
    save(Path(config['state'])/'tasks'/task_id/'final-review.json',packet)
    return {'path':str(Path(config['state'])/'tasks'/task_id/'final-review.json'),
            'fingerprint':packet['fingerprint'], 'review':review}


def decide(config,db,task_id,decision,report,reason,return_to='review'):
    if os.environ.get('OPDEV_TASK'):
        raise ValueError('operator workers cannot approve their own final review')
    if (config.get('primary_review_scope') == 'pr_issue_format' and
            decision != 'approve' and return_to != 'review'):
        raise ValueError('format-only primary review can return to review, not develop')
    row=db.execute('SELECT * FROM tasks WHERE id=?',(task_id,)).fetchone()
    if not row or row['status']!='awaiting_review':raise ValueError('task is not awaiting primary review')
    report=Path(report).resolve()
    if not report.is_file() or not report.read_text().strip():raise ValueError('primary review report is required')
    root=Path(config['state'])/'tasks'/task_id
    packet=json.loads((root/'final-review.json').read_text())
    current=material(config,db,task_id)
    if fingerprint(current)!=packet['fingerprint']:raise ValueError('review materials changed; refresh the packet and review again')
    audit={'decision':decision,'reason':reason,'reviewer':'primary_agent','report':str(report),
           'report_sha256':digest(report),'fingerprint':packet['fingerprint'],
           'review_scope':config.get('primary_review_scope','implementation_and_delivery')}
    if decision=='approve':
        from opdev.test_assets import publish
        needs_retest=publish(config,task_id)
        if needs_retest:
            with db:
                db.execute("UPDATE tasks SET stage='test',status='queued',last_error=? WHERE id=?",
                           (json.dumps({'failure_kind':'review_material','summary':'test branch advanced during publication; validate the integrated test commit'}),task_id))
                event(db,task_id,'integrated_tests_require_validation',audit)
            save(root/'primary-review-before-test-publication.json',audit)
            return {'stage':'test','reason':'integrated test tree changed; approval requires renewed tests and review'}
        current=material(config,db,task_id)
        audit.update(fingerprint=fingerprint(current),material=current)
        save(root/'primary-review-approval.json',audit)
        stage='deliver'
    else:
        if return_to not in ('develop','review'):raise ValueError('review return stage must be develop or review')
        stage=return_to
        (root/'primary-review-approval.json').unlink(missing_ok=True)
        (root/'review-agent-result.json').unlink(missing_ok=True)
    with db:
        db.execute('UPDATE tasks SET stage=?,status=\'queued\',last_error=? WHERE id=?',
                   (stage,json.dumps({'failure_kind':'review_material','summary':reason}) if decision!='approve' else None,task_id))
        event(db,task_id,'primary_review_'+decision,audit)
    return {'stage':stage,'decision':decision}


def verify_approval(config,task_id):
    root=Path(config['state'])/'tasks'/task_id
    audit=json.loads((root/'primary-review-approval.json').read_text())
    db=connect(config['state'])
    try:current=material(config,db,task_id)
    finally:db.close()
    if audit.get('decision')!='approve' or audit.get('reviewer')!='primary_agent':raise ValueError('missing primary Agent approval')
    if fingerprint(current)!=audit['fingerprint']:raise ValueError('source/test/PR evidence changed after primary review')
    if digest(audit['report'])!=audit['report_sha256']:raise ValueError('primary review report changed')
