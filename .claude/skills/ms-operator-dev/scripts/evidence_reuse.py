"""Explicit, conservative reuse of successful evidence across non-executable changes."""
import ast
import json
from pathlib import Path
import subprocess

from evidence_io import digest


def require(value, message):
    if not value:
        raise ValueError(message)



def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], stderr=subprocess.DEVNULL)


def input_hashes(argv, cwd):
    """Freeze existing script and configuration inputs referenced by argv."""
    result = {}
    for arg in argv:
        if not isinstance(arg, str) or '\n' in arg:
            continue
        if Path(arg).suffix not in ('.py', '.sh', '.yaml', '.yml', '.json'):
            continue
        path = (Path(cwd) / arg).resolve()
        if path.suffix in ('.py', '.sh', '.yaml', '.yml', '.json') and path.is_file():
            result[str(path)] = digest(path)
    return result


def verify_inputs(hashes):
    for file, expected in hashes.items():
        require(Path(file).is_file() and digest(file) == expected, 'execution input changed: ' + file)


def ast_without_docstrings(text):
    """Compare executable AST while retaining decorated documentation semantics."""
    tree = ast.parse(text)
    docs = {}

    class Strip(ast.NodeTransformer):
        """Remove ordinary documentation without changing executable AST nodes."""
        def visit_body(self, node):
            """Remove a leading docstring and retain decorated documentation evidence."""
            self.generic_visit(node)
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    identity = (type(node).__name__, getattr(node, 'name', '<module>'),
                                node.lineno if hasattr(node, 'lineno') else 0)
                    docs[identity] = (
                        value.value, bool(getattr(node, 'decorator_list', [])))
                    node.body = node.body[1:]
            return node
        visit_Module = visit_body
        visit_FunctionDef = visit_body
        visit_AsyncFunctionDef = visit_body
        visit_ClassDef = visit_body

    normalized = ast.dump(Strip().visit(tree), include_attributes=False)
    # A decorated object's docstring may affect its decorator. Reuse does not try
    # to prove that such a decorator ignores documentation.
    decorated = [value for value, flag in docs.values() if flag]
    return normalized, decorated


def classify(repo, old_commit, new_commit, kind):
    """Explain whether each source change permits reuse of this evidence kind."""
    raw = git(repo, 'diff', '--no-renames', '--name-only', '-z', old_commit, new_commit)
    changed = [name.decode() for name in raw.split(b'\0') if name]
    result = []
    for name in changed:
        if name.startswith('docs/api/') and Path(name).suffix in ('.rst', '.md'):
            reason = 'API documentation only'
        elif name.startswith('tests/st/') and Path(name).suffix in ('.py', '.yaml', '.yml', '.json'):
            require(kind == 'build', 'test/config change requires fresh ' + kind + ' evidence: ' + name)
            reason = 'Python ST or parity configuration is not a compiled operator input'
        elif name.startswith('mindspore/python/') and name.endswith('.py'):
            try:
                before = git(repo, 'show', old_commit + ':' + name).decode()
                after = git(repo, 'show', new_commit + ':' + name).decode()
            except subprocess.CalledProcessError:
                raise ValueError('Python module addition/removal requires fresh evidence: ' + name) from None
            require(ast_without_docstrings(before) == ast_without_docstrings(after),
                    'Python executable/decorated-docstring change requires fresh evidence: ' + name)
            reason = 'executable Python AST and decorated docstrings unchanged'
        else:
            raise ValueError('change requires fresh ' + kind + ' evidence: ' + name)
        result.append({'path': name, 'classification': reason})
    return result


def verify_record(root, task, record, current, seen=None):
    """Recursively verify original successful evidence and every reuse proof."""
    require(record['operator'] == task['operator'] and record['repo'] == task['repo'] and
            record['base_commit'] == task['base_commit'], 'reuse receipt belongs to another task')
    require(not record['before']['tracked_dirty'] and not record['after']['tracked_dirty'] and
            record['before']['tree'] == record['after']['tree'], 'dirty/changed original execution')
    reuse = record.get('details', {}).get('reuse')
    if reuse:
        path = (root / reuse['receipt']).resolve()
        seen = set() if seen is None else set(seen)
        require(path not in seen and path.is_file() and digest(path) == reuse['sha256'], 'changed/cyclic reuse receipt')
        seen.add(path)
        original = json.loads(path.read_text(encoding="utf-8"))
        require(original['kind'] == record['kind'], 'reuse kind differs')
        verify_record(root, task, original, record['before'], seen)
        changes = classify(task['repo'], original['after']['commit'], record['after']['commit'], record['kind'])
        require(changes == reuse['changes'], 'reuse change proof differs')
        require(reuse.get('reason'), 'reuse needs a concrete reason')
    else:
        require(record.get('commands') and all(c['exit_code'] == 0 for c in record['commands']),
                'cannot reuse failed or empty execution')
        for command in record['commands']:
            path = (root / command['log']).resolve()
            require(path.is_file() and digest(path) == command['log_sha256'], 'original log changed')
            verify_inputs(command.get('input_hashes', {}))
            # Legacy build receipts are still usable: their shell recipe is a
            # tracked file and classify() checks the whole intervening diff.
            if not command.get('input_hashes') and record['kind'] != 'build':
                require(not input_hashes(command['argv'], record.get('cwd') or task['repo']),
                        'legacy execution lacks script fingerprints; rerun once')
        for key in ('source', 'source_after'):
            source = record['details'][key]
            require(not source['tracked_dirty'] and source['tree'] == record['after']['tree'],
                    'original build/test source differs')
        verify_inputs(record['details'].get('evidence_inputs', {}))
    classify(task['repo'], record['after']['commit'], current['commit'], record['kind'])


def command_logs(root, record):
    logs = [(root / item['log']).resolve() for item in record.get('commands', [])]
    reuse = record.get('details', {}).get('reuse')
    if reuse:
        old = json.loads((root / reuse['receipt']).read_text(encoding="utf-8"))
        logs.extend(command_logs(root, old))
    return logs
