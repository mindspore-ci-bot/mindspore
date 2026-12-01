import json
import os
from pathlib import Path
import time
import unittest

import test_pipeline as fixture
from opdev.scheduler import Scheduler
from opdev.store import rows
from opdev.util import save

class Recovery(fixture.Pipeline):
    # Reuse fixture setup without rerunning inherited test methods via discover.
    def test_worker_loss_blocks_instead_of_silently_repeating(self):
        self.submit(['a']);s=Scheduler(self.config)
        with s.db:
            s.db.execute("UPDATE tasks SET status='running'")
            s.db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('lost','a','analyze',0,'running',?,'[]','lost.log')",(time.time()-60,))
        s.recover();self.assertEqual(s.db.execute('SELECT status FROM tasks').fetchone()[0],'blocked')
        self.assertFalse(s.tick());s.db.close()
    def test_stale_completion_does_not_advance_new_revision(self):
        self.submit(['a']);s=Scheduler(self.config)
        with s.db:
            s.db.execute("UPDATE tasks SET revision=2,stage='test',status='queued'")
            s.db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('old','a','test',1,'running',?,'[]','old.log')",(time.time()-60,))
        save(self.state/'attempts/old/completion.json',{'status':'passed'})
        s.recover()
        self.assertEqual(s.db.execute('SELECT state FROM attempts').fetchone()[0],'superseded')
        self.assertEqual(tuple(s.db.execute('SELECT stage,status,revision FROM tasks').fetchone()),('test','queued',2));s.db.close()
    def test_exit_zero_without_result_does_not_advance(self):
        self.submit(['a']);self.config['stages']['analyze']['argv']=['/bin/true']
        s=self.finish();t=dict(s.db.execute('SELECT * FROM tasks').fetchone())
        self.assertEqual(t['status'],'blocked');self.assertIn('without stage-result',t['last_error']);s.db.close()

# unittest inherits test methods; reuse only fixture helpers, avoid duplicate execution.
for name in list(fixture.Pipeline.__dict__):
    if name.startswith('test_'):
        setattr(Recovery,name,None)

if __name__=='__main__':unittest.main()
