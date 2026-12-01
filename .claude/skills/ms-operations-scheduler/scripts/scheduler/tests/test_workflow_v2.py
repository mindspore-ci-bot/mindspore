"""Regression scenarios from the batch: no hardware, no provider or remote writes."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from opdev import lifecycle, facts, build_checkpoint, workflow, project_stage
from opdev.failure import classify, boundary
from opdev.store import connect
from opdev.util import git, save
from tests import test_owned_pipeline as fixture


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.config={'state':str(self.root),'stages':{},'input_hashes':{}}
        self.task={'id':'op','spec':json.dumps({'mode':'repair','operator':'mint.op','worktree':str(self.root),'chip':'A2'}),'commit_sha':'one','artifact':'frozen','revision':1}
        self.dir=self.root/'tasks/op';self.dir.mkdir(parents=True)
        save(self.dir/'task.json',{'tests':{'pta':{'required':True}},'analysis':{}})

    def test_evidence_and_remote_metadata_do_not_invalidate_execution(self):
        before=lifecycle.inputs(self.config,self.task)
        save(self.dir/'pr.md',{'text':'new explanation'})
        save(self.dir/'acceptance-facts.json',{'total':5})
        doc=lifecycle.read_json(self.dir/'task.json');doc['delivery']={'pr':'123'};doc['analysis']={'root_cause':'clarified'}
        save(self.dir/'task.json',doc)
        self.assertEqual(before,lifecycle.inputs(self.config,self.task))

    def test_runner_change_invalidates_results(self):
        before=lifecycle.inputs(self.config,self.task)
        (self.dir/'runner.py').write_text('assert False')
        self.assertNotEqual(before['runner'],lifecycle.inputs(self.config,self.task)['runner'])

    def test_checkpoint_survives_new_attempt_but_not_changed_evidence(self):
        item={'kind':'pta','argv':['python','runner.py','{attempt}/out.json']}
        key=lifecycle.checkpoint_key(self.config,self.task,item,{'attempt':'first'})
        self.assertEqual(key,lifecycle.checkpoint_key(self.config,self.task,item,{'attempt':'second'}))
        evidence=self.dir/'report.json';evidence.write_text('verified')
        lifecycle.write_checkpoint(self.dir,'pta',key,{'path':str(evidence)},[evidence])
        self.assertIsNotNone(lifecycle.read_checkpoint(self.dir,'pta',key))
        evidence.write_text('changed')
        self.assertIsNone(lifecycle.read_checkpoint(self.dir,'pta',key))

    def test_different_category_plan_does_not_invalidate_checkpoint(self):
        item={'kind':'pta','argv':['python','runner.py']}
        key=lifecycle.checkpoint_key(self.config,self.task,item,{})
        save(self.dir/'test-plan.json',{'runs':[item,{'kind':'api','argv':['new-api.py']}]})
        self.assertEqual(key,lifecycle.checkpoint_key(self.config,self.task,item,{}))
        self.assertNotEqual(key,lifecycle.checkpoint_key(self.config,self.task,dict(item,argv=['changed.py']),{}))

    def test_typed_recovery_does_not_restart_development(self):
        task={'stage':'review'}
        self.assertEqual(lifecycle.recovery_stage(task,{'failure_kind':'agent_timeout'}),'review')
        self.assertEqual(lifecycle.recovery_stage(task,{'failure_kind':'delivery','phase':'issue'}),'review')
        self.assertEqual(lifecycle.recovery_stage(task,{'failure_kind':'delivery'}),'deliver')
        self.assertEqual(lifecycle.recovery_stage(task,{'failure_kind':'artifact_freeze'}),'build')
        with self.assertRaises(ValueError):lifecycle.recovery_stage(task,{'failure_kind':'unclassified'})

    def test_material_failure_in_check_never_skips_to_pr_review(self):
        self.assertEqual(lifecycle.recovery_stage({'stage': 'triage'},
                         {'failure_kind': 'review_material', 'failed_stage': 'check'}), 'check')
        self.assertEqual(lifecycle.recovery_stage({'stage': 'check'},
                         {'failure_kind': 'review_material'}), 'check')
        self.assertEqual(lifecycle.recovery_stage({'stage': 'triage'},
                         {'failure_kind': 'review_material', 'failed_stage': 'analyze'}), 'analyze')
        self.assertEqual(lifecycle.recovery_stage({'stage': 'review'},
                         {'failure_kind': 'review_material'}), 'review')

    def test_adapter_import_is_not_an_operator_public_mechanism(self):
        (self.root/'error.log').write_text("ModuleNotFoundError: No module named 'tests.st.pta_parity'")
        self.assertEqual(classify({},self.root),'test_adapter')
        self.assertEqual(boundary('review','command exited 124',124),'agent_timeout')

    def test_expected_memory_text_does_not_reclassify_operator_failure(self):
        (self.root/'error.log').write_text('expected input: available memory\nvalue mismatch')
        self.assertEqual(classify({},self.root),'unclassified')

    def row(self,**kwargs):
        row={'source_repo':'pta','upstream':'test_op.py','upstream_sha256':'hash','method':'Test.test_x[param]',
             'mode':'PyNative','chip':'A2','status':'passed','checks':[{'kind':'numeric','passed':True}]}
        row.update(kwargs);return row

    def test_full_method_identity_avoids_cross_file_collision(self):
        counts=facts.validate_rows([self.row(),self.row(upstream='other/test_op.py')])
        self.assertEqual(counts['passed'],2)
        with self.assertRaisesRegex(ValueError,'duplicate'):facts.validate_rows([self.row(),self.row()])

    def test_exceptions_and_exclusions_do_not_inflate_numeric_passes(self):
        counts=facts.validate_rows([self.row(checks=[{'kind':'exception','passed':True}]),self.row(method='other',status='deferred',checks=[])])
        self.assertEqual(counts['passed'],1);self.assertEqual(counts['deferred'],1)
        with self.assertRaises(ValueError):facts.validate_rows([self.row(status='deferred',count_as_pass=True)])
        with self.assertRaises(ValueError):facts.validate_rows([self.row(checks=[{'kind':'numeric','passed':False}])])

    def test_before_after_requires_identical_scope(self):
        with self.assertRaisesRegex(ValueError,'scope differs'):facts.compare_rows([self.row()],[self.row(method='different')])
        self.assertEqual(facts.compare_rows([self.row(status='failed')],[self.row()]),{'before':0,'after':1,'total':1})

    def test_review_cannot_mutate_test_runner(self):
        old=lifecycle.inputs(self.config,self.task)
        (self.dir/'runner.py').write_text('modified')
        with self.assertRaisesRegex(ValueError,'capability'):workflow.stage_guard(self.config,self.task,'review',old)

    def test_compile_checkpoint_requires_exact_package_and_config(self):
        repo=self.root/'repo';repo.mkdir()
        for args in [('init','-q'),('config','user.email','a@b.c'),('config','user.name','Fixture')]:git(repo,*args)
        (repo/'input.cc').write_text('one');git(repo,'add','.');git(repo,'commit','-qm','initial')
        task=dict(self.task,commit_sha=git(repo,'rev-parse','HEAD'))
        wheel=self.root/'package.whl';wheel.write_text('package')
        build_checkpoint.save_package(self.config,task,repo,wheel)
        self.assertTrue(build_checkpoint.reusable(self.config,task,repo,wheel))
        wheel.write_text('different')
        self.assertFalse(build_checkpoint.reusable(self.config,task,repo,wheel))

    def test_category_retry_reuses_successful_category(self):
        task=dict(self.task,stage='test',artifact='fake',spec=json.dumps({'mode':'repair','operator':'mint.op','worktree':str(self.root)}))
        save(self.dir/'task.json',{'tests':{'pta':{'required':False},'atk':{'required':False},'native':{'required':True},'api':{'required':True}}})
        plan={'runs':[{'kind':kind,'argv':['test-'+kind], 'summary':'{attempt}/'+kind+'.json'} for kind in ('native','api')]}
        save(self.dir/'test-plan.json',plan)
        config=dict(self.config,workflow_v2=True,skill=str(self.root),build_repo=str(self.root),build_mode='shared')
        calls=[]; current=[None]; fail=[True]
        def run(argv,**kwargs):
            kind=argv[argv.index('--kind')+1];calls.append(kind)
            bad=kind=='api' and fail[0]
            save(current[0]/(kind+'.json'),{'verdict':'failed' if bad else 'passed','failure_kind':'implementation', 'effective_checks':1,'runtime_reports':[]})
            return subprocess.CompletedProcess(argv,1 if bad else 0)
        for name in ('first','second'):
            attempt=self.root/name;attempt.mkdir();current[0]=attempt
            request=attempt/'request.json';result=attempt/'result.json'
            save(request,{'task':task,'spec':json.loads(task['spec']),'config':config,'directory':str(attempt)})
            with patch.dict(os.environ,OPDEV_REQUEST=str(request),OPDEV_RESULT=str(result)),patch('opdev.project_stage.subprocess.run',side_effect=run):
                project_stage.main()
            fail[0]=False
        self.assertEqual(calls,['native','api','api'])
        self.assertEqual(lifecycle.read_json(result)['status'],'passed')


class WorkflowPipeline(unittest.TestCase):
    setUp=fixture.OwnedPipeline.setUp
    cli=fixture.OwnedPipeline.cli
    submit=fixture.OwnedPipeline.submit
    owned=fixture.OwnedPipeline.owned
    scheduler=fixture.OwnedPipeline.scheduler
    until=fixture.OwnedPipeline.until
    approve=fixture.OwnedPipeline.approve

    def start_v2(self):
        self.owned(1,1);self.config['workflow_v2']=True
        save(self.state/'config.json',self.config)
        self.submit(['a']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_design')
        root=self.state/'tasks/a'
        plan={key:'fixture source evidence and rationale' for key in workflow.PLAN_FIELDS}
        plan['root_cause']={'facts':['fixture value differs'],'hypotheses':[],'verification':['compare frozen value'],'conclusion':'change fixture value','unresolved':[]}
        from opdev.util import digest
        source=self.repo/'value.py'
        plan['evidence']=[{'path':str(source),'sha256':digest(source)}]
        save(root/'implementation-plan.json',plan)
        task=dict(s.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        workflow.design_packet(self.config,task,'build')
        report=self.root/'design.md';report.write_text('Verified fixture source path.')
        workflow.approve_design(self.config,s.db,task,report,'fixture')
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        return s

    def test_material_retry_reuses_test_without_source_change(self):
        s=self.start_v2()
        task=dict(s.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        self.assertIsNotNone(lifecycle.latest_valid(s.db,self.config,task,'test'))
        with s.db:s.db.execute("UPDATE tasks SET stage='review',status='blocked',last_error=? WHERE id='a'",(json.dumps({'failure_kind':'agent_timeout','failed_stage':'review'}),))
        self.assertEqual(self.cli('recover','a','--reason','resume remaining review'),0)
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        self.assertEqual(s.db.execute("SELECT count(*) FROM attempts WHERE stage='build'").fetchone()[0],1)
        self.assertEqual(s.db.execute("SELECT count(*) FROM attempts WHERE stage='test'").fetchone()[0],1)
        self.approve(s,'a')
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='done')

    def test_managed_takeover_preserves_session_and_returns_to_owner(self):
        s=self.start_v2()
        binding=s.ownership.binding('a')
        report=self.root/'takeover.md';report.write_text('Primary review assistance; no external execution.')
        self.assertEqual(self.cli('takeover','a','--report',str(report),'--reason','review assistance'),0)
        s.tick();self.assertEqual(s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0],'taken_over')
        self.assertEqual(s.ownership.binding('a')['lease_slot'],binding['lease_slot'])
        self.assertEqual(self.cli('return-takeover','a','--report',str(report),'--reason','returned findings'),0)
        self.assertEqual(s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0],'awaiting_review')
        self.assertEqual(s.ownership.binding('a')['lane'],binding['lane'])

class AdditionalRegressions(unittest.TestCase):
    setUp=Lifecycle.setUp
    def test_new_failed_run_cannot_be_hidden_by_old_pass(self):
        db=connect(self.root)
        self.addCleanup(db.close)
        identity=lifecycle.inputs(self.config,self.task)
        for ident,state,started in [('green','passed',1),('red','failed',2)]:
            db.execute('INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log,result) VALUES(?,?,?,?,?,?,?,?,?)',
                       (ident,'op','test',1,state,started,'[]','log',json.dumps({'input_identity':identity,'output_hashes':{}})))
        self.assertIsNone(lifecycle.latest_valid(db,self.config,self.task,'test'))

    def test_registry_must_be_committed_snapshot_input(self):
        snapshot=self.root/'parity';snapshot.mkdir();registry=snapshot/'mint.op.yaml';registry.write_text('operator: mint.op')
        config=dict(self.config,source_snapshots={'parity':str(snapshot)})
        plan={'runs':[{'kind':'pta','registry':str(registry),'inputs':[str(registry)]}]}
        workflow.validate_test_inputs(config,self.task,plan)
        plan['runs'][0]['inputs']=[]
        with self.assertRaisesRegex(ValueError,'hashed inputs'):workflow.validate_test_inputs(config,self.task,plan)
        outside=self.root/'private.yaml';outside.write_text('operator: mint.op')
        plan['runs'][0].update(registry=str(outside),inputs=[str(outside)])
        with self.assertRaisesRegex(ValueError,'outside committed'):workflow.validate_test_inputs(config,self.task,plan)

    def test_external_input_change_invalidates_execution(self):
        external=self.root/'external.json';external.write_text('one')
        save(self.dir/'test-plan.json',{'runs':[{'kind':'api','argv':['run'],'inputs':[str(external)]}]})
        before=lifecycle.inputs(self.config,self.task)
        external.write_text('two')
        self.assertNotEqual(before['dependencies'],lifecycle.inputs(self.config,self.task)['dependencies'])

class CachePolicy(unittest.TestCase):
    def test_old_cpp_ut_cache_is_normalized_without_clearing_objects(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);cache=repo/'build/mindspore/CMakeCache.txt';cache.parent.mkdir(parents=True)
            cache.write_text('ENABLE_TESTCASES:BOOL=ON\nOTHER:BOOL=ON\n')
            obj=cache.parent/'operator.o';obj.write_bytes(b'keep')
            attempt=repo/'attempt';attempt.mkdir()
            changes=build_checkpoint.normalize_cache({},repo,attempt)
            self.assertEqual(changes,[{'option':'ENABLE_TESTCASES','before':'ON','after':'OFF'}])
            self.assertEqual(cache.read_text(),'ENABLE_TESTCASES:BOOL=OFF\nOTHER:BOOL=ON\n')
            self.assertEqual(obj.read_bytes(),b'keep')
            self.assertEqual(build_checkpoint.normalize_cache({},repo,attempt),[])

class BuildEnvironment(unittest.TestCase):
    def test_test_assets_do_not_invalidate_build_but_toolchain_does(self):
        config={'build_command':['official-build'],'source_snapshots':{'parity':'old'},'input_hashes':{}}
        before=build_checkpoint.build_environment(config)
        changed=dict(config,source_snapshots={'parity':'new'})
        self.assertEqual(before,build_checkpoint.build_environment(changed))
        with patch.dict(os.environ,ASCEND_HOME_PATH='/different/cann'):
            self.assertNotEqual(before,build_checkpoint.build_environment(config))

class HistoricalSchemaMigration(unittest.TestCase):
    setUp=fixture.OwnedPipeline.setUp
    cli=fixture.OwnedPipeline.cli

    def test_migration_accepts_nonnullable_historical_events(self):
        db=connect(self.state)
        with db:
            db.execute('DROP TABLE events')
            db.execute('CREATE TABLE events(seq INTEGER PRIMARY KEY AUTOINCREMENT,task_id TEXT NOT NULL,kind TEXT NOT NULL,payload TEXT NOT NULL,created REAL NOT NULL)')
        db.close()
        self.assertEqual(self.cli('configure-workflow-v2','--reason','historical schema regression'),0)
        db=connect(self.state)
        try:
            self.assertEqual(db.execute("SELECT task_id FROM events WHERE kind='workflow_upgraded'").fetchone()[0],'_scheduler')
        finally:db.close()
