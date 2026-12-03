"""Owned result hooks for ordinary Python public-component regressions.

The coordinator invokes this file with the requested pytest/unittest arguments.
Cases come from actual framework callbacks, never from a caller's PASS summary.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import unittest


class Modes:
    """Observe real context changes inside cases and their final active mode."""
    def __init__(self, enabled):
        """Initialize callback state before test execution starts."""
        self.active = None
        self.samples = {}
        self.module = None
        self.info = None
        if enabled:
            sys.path.insert(0, str(Path.cwd()))
            import mindspore
            self.module = mindspore
            context = mindspore.context
            self.info = {'source_file': str(Path(mindspore.__file__).resolve()),
                         'source_sha256': hashlib.sha256(Path(mindspore.__file__).read_bytes()).hexdigest(),
                         'version': str(mindspore.__version__),
                         'pynative_mode': mindspore.PYNATIVE_MODE}
            for module in (mindspore, context):
                original = module.set_context
                def observed(*args, _original=original, **kwargs):
                    """Preserve the real context setter and record its resulting active mode."""
                    result = _original(*args, **kwargs)
                    self.sample()
                    return result
                module.set_context = observed

    def sample(self):
        """Record the current framework mode only while a case is active."""
        if self.module is not None and self.active is not None:
            self.samples.setdefault(self.active, []).append(self.module.get_context('mode'))

    def start(self, case_id):
        """Associate subsequent context observations with the actual case ID."""
        self.active = case_id

    def stop(self):
        """Record the final mode before ending the active case observation."""
        self.sample()
        self.active = None


def identity(test):
    """Resolve actual case identity and source, including class-level failures."""
    file = inspect.getsourcefile(type(test))
    if type(test).__name__ == '_ErrorHolder':
        target = test.id().partition('(')[2].removesuffix(')')
        module, _, name = target.rpartition('.')
        actual = getattr(sys.modules.get(module), name, None)
        if actual is not None:
            file = inspect.getsourcefile(actual)
    return {'id': test.id(), 'source_file': str(Path(file).resolve()) if file else ''}


def run_unittest(arguments, cases, metadata, modes):
    """Execute normal unittest discovery with original outcome callbacks."""
    class Result(unittest.TextTestResult):
        """Capture the original unittest outcome for each executed case."""
        def __init__(self, *args, **kwargs):
            """Initialize the outcome row before unittest emits any callbacks."""
            super().__init__(*args, **kwargs)
            self.current = None

        def row(self, test):
            """Keep class and subtest callbacks attached to a stable original case."""
            test = getattr(test, 'test_case', test)
            if self.current is None or self.current['id'] != test.id():
                self.current = dict(identity(test), status='not_run')
                cases.append(self.current)
            return self.current

        def startTest(self, test):
            """Begin evidence collection for the test that unittest actually starts."""
            super().startTest(test)
            self.row(test)
            modes.start(test.id())

        def stopTest(self, test):
            """Finish mode observation after the actual unittest case completes."""
            modes.stop()
            super().stopTest(test)

        def addSuccess(self, test):
            """Record success without erasing a subtest failure or skip."""
            super().addSuccess(test)
            row = self.row(test)
            if row['status'] not in ('failed', 'skipped'):
                row['status'] = 'passed'

        def addFailure(self, test, err):
            """Preserve an actual assertion failure from unittest."""
            super().addFailure(test, err)
            self.row(test)['status'] = 'failed'

        def addError(self, test, err):
            """Preserve execution and class-level errors from unittest."""
            super().addError(test, err)
            self.row(test)['status'] = 'failed'

        def addSkip(self, test, reason):
            """Keep skipped cases separate from effective passes."""
            super().addSkip(test, reason)
            self.row(test).update(status='skipped', reason=reason)

        def addExpectedFailure(self, test, err):
            """Keep expected failures outside the passing count."""
            super().addExpectedFailure(test, err)
            self.row(test).update(status='skipped', reason='expected failure')

        def addUnexpectedSuccess(self, test):
            """Treat unexpected successes as unresolved test outcomes."""
            super().addUnexpectedSuccess(test)
            self.row(test).update(status='failed', reason='unexpected success')

        def addSubTest(self, test, subtest, err):
            """Keep a failing subtest attached to its parent test outcome."""
            super().addSubTest(test, subtest, err)
            if err is not None:
                self.current['status'] = 'failed'

    class Runner(unittest.TextTestRunner):
        """Remove repeated selections before executing each unique unittest case."""
        def run(self, suite):
            """Execute each discovered unittest identity once and disclose duplicate selections."""
            unique, seen, duplicates = [], set(), []
            def visit(item):
                """Flatten suites and retain only the first occurrence of each actual case ID."""
                if isinstance(item, unittest.TestSuite):
                    for child in item:
                        visit(child)
                elif item.id() in seen:
                    duplicates.append(item.id())
                else:
                    seen.add(item.id())
                    unique.append(item)
            visit(suite)
            metadata['duplicate_selections'] = duplicates
            return super().run(unittest.TestSuite(unique))

    converted = []
    preloads = []
    for arg in arguments:
        filename, separator, selector = arg.partition('::')
        file = Path(filename)
        if file.suffix == '.py' and file.is_file():
            sys.path.insert(0, str(file.resolve().parent))
            preloads.append(file.resolve())
            converted.append(file.stem + ('.' + selector.replace('::', '.') if separator else ''))
        else:
            converted.append(arg)
    # Imports of the production module must resolve in the declared source cwd,
    # including baseline execution using a new test file from the public tree.
    sys.path.insert(0, str(Path.cwd()))
    for file in preloads:
        spec = importlib.util.spec_from_file_location(file.stem, file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[file.stem] = module
        spec.loader.exec_module(module)
    program = unittest.TestProgram(module=None, argv=['unittest', *converted], exit=False,
                                  testRunner=Runner(verbosity=2, resultclass=Result))
    return 0 if program.result.wasSuccessful() else 1


def run_pytest(arguments, cases, metadata, modes):
    """Execute pytest with original discovery and per-phase outcome hooks."""
    import pytest
    class Capture:
        """Collect actual pytest discovery, execution and outcome callbacks."""
        def __init__(self):
            """Initialize callback state before test execution starts."""
            self.rows = {}

        def pytest_collection_modifyitems(self, items):
            """Record actual test sources and remove duplicate selections before execution."""
            unique, duplicates = [], []
            for item in items:
                if item.nodeid in self.rows:
                    duplicates.append(item.nodeid)
                    continue
                row = {'id': item.nodeid, 'source_file': str(Path(item.path).resolve()), 'status': 'not_run'}
                self.rows[item.nodeid] = row
                cases.append(row)
                unique.append(item)
            items[:] = unique
            metadata['duplicate_selections'] = duplicates

        def pytest_collectreport(self, report):
            """Retain collection failures as original failed outcomes."""
            if report.failed:
                cases.append({'id': 'collection:' + report.nodeid, 'source_file': '', 'status': 'failed'})

        def pytest_runtest_logreport(self, report):
            """Combine real setup, call and teardown outcomes without hiding failures."""
            row = self.rows.get(report.nodeid)
            if row is None:
                return
            if report.failed:
                row['status'] = 'failed'
            elif report.passed and getattr(report, 'wasxfail', False):
                row['status'] = 'failed'
            elif report.skipped and row['status'] != 'failed':
                row['status'] = 'skipped'
            elif report.when == 'call' and row['status'] == 'not_run':
                row['status'] = 'passed'

        def pytest_runtest_logstart(self, nodeid):
            """Start context observation for the actual pytest case."""
            modes.start(nodeid)

        # pytest validates callback parameter names; the observer already tracks the active case.
        def pytest_runtest_logfinish(self, nodeid):  # pylint: disable=unused-argument
            """Finish observation after all phases of the actual pytest case."""
            modes.stop()

    sys.path.insert(0, str(Path.cwd()))
    return int(pytest.main([*arguments, '--import-mode=importlib'], plugins=[Capture()]))


def main():
    """Write original framework outcomes and actually loaded artifact identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--framework', choices=('unittest', 'pytest'), required=True)
    parser.add_argument('--result', required=True)
    parser.add_argument('--observe-artifact', action='append', default=[])
    parser.add_argument('--observe-pynative', action='store_true')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    cases = []
    metadata = {}
    modes = None
    try:
        modes = Modes(args.observe_pynative)
        rc = run_unittest(arguments, cases, metadata, modes) if args.framework == 'unittest' else run_pytest(
            arguments, cases, metadata, modes)
    # Framework imports/plugins can raise arbitrary exceptions; preserve a failed raw case and nonzero exit.
    except (Exception, SystemExit) as exc:  # pylint: disable=broad-exception-caught
        print(type(exc).__name__ + ': Python test framework execution failed', file=sys.stderr)
        cases.append({'id': 'framework:execution', 'source_file': '', 'status': 'failed'})
        rc = 2
    loaded = {str(Path(module.__file__).resolve()) for module in list(sys.modules.values())
              if getattr(module, '__file__', None) and Path(module.__file__).is_file()}
    maps = Path('/proc/self/maps')
    if maps.is_file():
        for row in maps.read_text(encoding="utf-8").splitlines():
            parts = row.split(maxsplit=5)
            if len(parts) == 6 and parts[-1].startswith('/') and Path(parts[-1]).is_file():
                loaded.add(str(Path(parts[-1]).resolve()))
    artifacts = {str(Path(name).resolve()): hashlib.sha256(Path(name).read_bytes()).hexdigest()
                 for name in args.observe_artifact if str(Path(name).resolve()) in loaded}
    report = {'schema': 1, 'producer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'framework': args.framework, 'cases': cases, 'loaded_artifacts': artifacts}
    report.update(metadata)
    if modes and modes.info:
        report['execution_modes'] = dict(modes.info, cases=modes.samples)
    Path(args.result).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return rc


if __name__ == '__main__':
    sys.exit(main())
