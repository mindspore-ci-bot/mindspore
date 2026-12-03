"""Offline paired report fixtures for the same paths used by the publication gate."""
import json
from pathlib import Path
import tempfile
from contextlib import ExitStack
import unittest

import paired_results as pair


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) + '\n')


def make_pair(root, task, head):
    """Make pair."""
    op = task['operator']
    source, method = 'test_x.py', 'Case.test_x'
    spec = {'file': source, 'upstream_sha256': 'source-id', 'source_repo': 'PTA', 'upstream': source,
                'selected_tests': [method]}
    ds = {k: str(root / k) for k in ('original', 'before', 'after')}
    original = Path(ds['original'])
    put(original/'run_manifest.json', {'jobs': [dict(spec, runtime_methods=[method])]})
    put(original/'baseline_methods.json', [{'file': source, 'method': method, 'pta_status': 'passed', 'evidence': '0'}])
    put(original/'0/methods.jsonl', {'source': source, 'case': method, 'status': 'passed'})
    for stage, status in [('before', 'parity_failure'), ('after', 'passed')]:
        base = Path(ds[stage])
        put(base/'run_manifest.json', {'files': [spec], 'requested_operators': [op],
                                      'adapter_sha256': {'runner':'hash'},
                                          'comparison_mode': 'direct', 'comparison_policy': {}, 'initial_seed': None})
        event = {'status': 'passed' if stage == 'after' else 'mismatch',
                     'execution': {'actual_entry': 'mindspore.' + op, 'public_api': True},
                     'comparisons': [{'passed': stage == 'after', 'numerical_validation': True,
                                   'dtype_check': 'passed', 'shape_check': 'passed'}]}
        put(base/(source+'.jsonl'), {'source': source, 'case': method, 'upstream_sha256': 'source-id',
                                        'status': status, 'events': [event]})
    result = pair.compute(op, **ds)
    put(root/'pta-pair-A2.json', {'operator': op, 'base': task['base_commit'], 'tree': head, 'chip': 'A2',
                                      'directories': ds, 'result': result})
    return ds


class PairChecks(unittest.TestCase):
    """Offline PairChecks contract checks."""
    def setUp(self):
        temp = ExitStack()
        self.addCleanup(temp.close)
        self.root = Path(temp.enter_context(tempfile.TemporaryDirectory()))
        self.task = {'operator': 'mint.fixture', 'base_commit': 'base', 'tests': {'pta': {'required': True}}}
        self.ds = make_pair(self.root, self.task, 'head')
        self.body = '### 3. 验证硬件与结果\n| A2 | 910B | 修复前 0/1，修复后 1/1 |\n| A5 | 未分配 | 未验证 |\n'

    def test_wrong_count_chip_and_commit(self):
        pair.verify(self.root, self.task, self.body, 'head')
        for text, head in [(self.body.replace('前 0', '前 1'), 'head'), (self.body, 'other'),
                           (self.body + '修改前通过 1/1', 'head'), (self.body.replace('A5','A2'), 'head')]:
            with self.subTest(text=text, head=head), self.assertRaises(ValueError):
                pair.verify(self.root, self.task, text, head)

    def test_raw_changes_and_method_identity(self):
        """Test raw changes and method identity."""
        p = Path(self.ds['after'])/'test_x.py.jsonl'
        row = json.loads(p.read_text())
        put(p, dict(row, pid=10))
        with self.assertRaisesRegex(ValueError, 'changed'):
            pair.verify(self.root, self.task, self.body, 'head')
        put(p, dict(row, case='Case.other'))
        with self.assertRaisesRegex(ValueError, 'missing/extra'):
            pair.compute('mint.fixture', **self.ds)
        put(p,row)
        p.write_text(p.read_text()*2)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            pair.compute('mint.fixture', **self.ds)

    def test_two_missing_ms_observations_do_not_shrink_original_denominator(self):
        for stage in ('before', 'after'):
            path = Path(self.ds[stage]) / 'test_x.py.jsonl'
            row = json.loads(path.read_text())
            put(path, dict(row, status='no_target_call', events=[]))
        result = pair.compute('mint.fixture', **self.ds)
        self.assertEqual((result['total'], result['before'], result['after']), (1, 0, 0))
        self.assertNotIn('no_target_call', result['excluded'])

    def test_different_policy_or_false_pass(self):
        """Test different policy or false pass."""
        root = Path(self.ds['after'])
        manifest = root/'run_manifest.json'
        data = json.loads(manifest.read_text())
        put(manifest, dict(data, comparison_policy={'rtol': 1}))
        with self.assertRaisesRegex(ValueError, 'different comparison scope'):
            pair.compute('mint.fixture', **self.ds)
        put(manifest, data)
        raw = root/'test_x.py.jsonl'
        row = json.loads(raw.read_text())
        row['events'][0]['execution']['actual_entry'] = 'mindspore.mint.other'
        put(raw, row)
        with self.assertRaisesRegex(ValueError, 'without target evidence'):
            pair.compute('mint.fixture', **self.ds)
