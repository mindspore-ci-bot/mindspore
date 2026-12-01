"""Host-owned task mechanics; semantic decisions remain with the operator session."""
import json
from pathlib import Path

from opdev.util import digest, save


AUDIT_DIRS = {'audit', 'review-materials', 'review-build-inputs'}
SCRIPT_SUFFIXES = {'.py', '.sh', '.yaml', '.yml'}


def execution_files(root):
    """Legacy queues remain conservative; explicit manifests opt into a bounded input set."""
    root = Path(root)
    manifest = root / 'execution-inputs.json'
    if manifest.exists():
        data = json.loads(manifest.read_text())
        if data.get('schema') != 1 or not isinstance(data.get('files'), list) or not data['files']:
            raise ValueError('execution manifest needs schema=1 and nonempty files')
        files = {}
        for name in data['files']:
            path = (root / name).resolve()
            if (not path.is_relative_to(root.resolve()) or not path.is_file() or
                    set(path.relative_to(root.resolve()).parts) & AUDIT_DIRS):
                raise ValueError('invalid execution manifest dependency: ' + str(name))
            key = str(path.relative_to(root.resolve()))
            if key in files:
                raise ValueError('duplicate execution dependency: ' + key)
            files[key] = digest(path)
        # No unregistered executable may silently appear alongside a frozen manifest.
        discovered = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()
                      and p.suffix in SCRIPT_SUFFIXES and not set(p.relative_to(root).parts) &
                      (AUDIT_DIRS | {'runs', 'results', '__pycache__'})}
        if discovered - set(files):
            raise ValueError('unregistered execution inputs: ' + str(sorted(discovered - set(files))))
        return files
    return {str(p.relative_to(root)): digest(p) for p in root.rglob('*') if p.is_file()
            and p.suffix in SCRIPT_SUFFIXES and not set(p.relative_to(root).parts) &
            (AUDIT_DIRS | {'runs', 'results', '__pycache__'})} if root.exists() else {}


def preflight(plan, spec):
    """Optional v2 admission input, required for new declarative test definitions."""
    errors = []
    baseline = plan.get('ms_baseline', {})
    path = Path(baseline.get('artifact', '')) / 'manifest.json'
    manifest = {}
    try:
        manifest = json.loads(path.read_text())
        if manifest.get('commit') != spec['base']:
            errors.append('MS baseline artifact does not match task base')
        if not (path.parent / 'runtime').is_dir():
            errors.append('MS baseline runtime is absent')
    except (OSError, ValueError):
        errors.append('MS baseline manifest is absent or invalid')
    refs = baseline.get('reports', [])
    if not refs:
        errors.append('MS same-input baseline reports are required before development')
    for ref in refs:
        p = Path(ref.get('path', ''))
        if not p.is_file() or digest(p) != ref.get('sha256'):
            errors.append('missing or changed MS baseline report: ' + str(p))
    runtime_ref = baseline.get('runtime_report', {})
    runtime_path = Path(runtime_ref.get('path', ''))
    try:
        runtime = json.loads(runtime_path.read_text())
        if (digest(runtime_path) != runtime_ref.get('sha256') or runtime.get('origin_error') or
                Path(runtime.get('artifact', '')).resolve() != path.parent.resolve() or
                not runtime.get('loaded_artifacts')):
            raise ValueError('unverified baseline runtime origin')
        for loaded in runtime['loaded_artifacts']:
            library = Path(loaded['path']).resolve()
            relative = str(library.relative_to((path.parent / 'runtime').resolve()))
            expected = manifest.get('files', {}).get(relative, {}).get('sha256')
            if not expected or loaded.get('sha256') != expected or digest(library) != expected:
                raise ValueError('baseline runtime library mismatch')
    except (OSError, ValueError, KeyError):
        errors.append('MS baseline runtime report is missing, changed or from another artifact')
    for name in plan.get('required_assets', []):
        if not Path(name).exists():
            errors.append('required test asset is absent: ' + str(name))
    if errors:
        raise ValueError('\n'.join(errors))
    return {'artifact': str(path.parent), 'manifest_sha256': digest(path), 'reports': refs,
            'runtime_report': runtime_ref}


def handoff_contract(stage):
    if stage == 'develop':
        return ('Change declared operator source, bilingual API docs and native regressions. '
                'Use test-definition.yaml and host templates for standard tests. Keep existing valid plans. '
                'Author only operator-specific cases, dependencies and root-cause/implementation decisions. '
                'Do not recreate source/hash/runtime receipts or test statistics. '
                'A shared runner defect is test_adapter, not an operator implementation repair.')
    if stage == 'triage':
        return ('Inspect the latest failed observation only. Return facts, hypothesis, exact next probe '
                'or failure_kind; do not rewrite plans, receipts or PR materials. '
                'No new evidence or input change means no repeated identical test.')
    if stage == 'review':
        return ('Read host acceptance-facts and paired_results; edit semantic explanations, PR and Issue only. '
                'Return every discovered defect in one findings list. Do not recreate execution plans '
                'or hashes. A checker/runner defect is test_adapter; a missing snapshot is test_assets. '
                'Remove template guidance comments; keep the fixed PR headings and honest checklist.')
    return 'Prepare scope and implementation evidence; use existing host templates and frozen versions.'


def review_precheck(root):
    """Collect mechanical blockers before spending a model review. Never bless semantics."""
    root = Path(root)
    errors = []
    if (root / 'task.json').exists() and (root / 'implementation-plan.json').exists():
        from opdev.delivery import semantic_findings
        errors.extend(semantic_findings(root))
    for name in ('pr.md', 'issue.md'):
        path = root / name
        if not path.exists():
            continue  # First review still needs to write drafts.
        text = path.read_text()
        if '<!--' in text or '-->' in text:
            errors.append({'file': name, 'error': 'template guidance comments remain'})
        if name == 'issue.md' and not text.startswith('# [Feature]: '):
            errors.append({'file': name, 'error': 'Feature title line is missing'})
    report = {'errors': errors, 'semantic_review_required': True}
    save(root / 'review-precheck.json', report)
    return report


def capture_evidence(root):
    """Resolve explicit capture requests once; never silently refresh stale evidence."""
    root = Path(root)
    captured = []
    for name in ('task.json', 'implementation-plan.json'):
        path = root / name
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        def visit(value):
            if isinstance(value, dict):
                if value.get('capture') is True:
                    if value.get('sha256') or not value.get('path'):
                        raise ValueError('capture requires a new path reference without an existing hash')
                    source = (root / value['path']).resolve()
                    if not source.is_file():
                        raise ValueError('missing evidence capture input: ' + str(source))
                    value.pop('capture')
                    value.update(path=str(source), sha256=digest(source))
                    captured.append({'path': str(source), 'sha256': value['sha256']})
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
        visit(data)
        if data != json.loads(path.read_text()):
            save(path, data)
    return captured


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('capture', 'review-precheck'))
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    result = capture_evidence(args.directory) if args.command == 'capture' else review_precheck(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
