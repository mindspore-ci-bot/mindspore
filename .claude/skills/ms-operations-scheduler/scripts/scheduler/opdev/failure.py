"""Classify the failing boundary, not historical/expected strings in whole logs."""
from pathlib import Path

# One vocabulary for model output, host stages and recovery/display.
FAILURE_KINDS = (
    'implementation', 'environment', 'agent_transport', 'shared_mechanism',
    'unclassified', 'review_material', 'test_adapter', 'test_assets',
    'runtime_origin', 'build_config', 'agent_timeout', 'delivery',
    'test_framework', 'acceptance_validator', 'artifact_freeze',
)


def blocking_resolution(task, failure):
    """Describe an explicit recovery, never authorize it or reinterpret evidence."""
    from opdev.lifecycle import recovery_stage
    kind = failure.get('failure_kind', 'unclassified')
    owner, action = {
        'implementation': ('operator_session', 'diagnose the failed repair and review repair budget'),
        'review_material': ('operator_session', 'complete the missing materials; preserve valid execution evidence'),
        'agent_timeout': ('primary', 'inspect the interrupted session and resume the exact failed stage'),
        'agent_transport': ('primary', 'restore provider access and resume the same session/stage'),
        'test_assets': ('test_maintainer', 'repair or configure the required versioned test assets'),
        'test_adapter': ('test_maintainer', 'repair the shared adapter once; recover affected tests'),
        'test_framework': ('test_maintainer', 'repair the shared runner once; recover affected tests'),
        'acceptance_validator': ('test_maintainer', 'repair the validator; rerun its failed gate'),
        'runtime_origin': ('primary', 'verify the actual artifact and test-source origins before retesting'),
        'build_config': ('primary', 'correct the build configuration and resume build'),
        'artifact_freeze': ('primary', 'repair artifact freezing; reuse matching build checkpoint'),
        'environment': ('primary', 'restore the missing environment or device; resume the failed stage'),
        'delivery': ('primary', 'restore publication prerequisites; preserve build and test evidence'),
        'shared_mechanism': ('primary', 'confirm core/scoped impact and the required authorization/evidence'),
    }.get(kind, ('primary', 'diagnose the exact failed boundary with evidence'))
    try:
        stage = recovery_stage(task, failure)
    except ValueError:
        stage = None
    return {'owner': owner, 'recover_to': stage, 'action': action,
            'requires_explicit_recovery': True,
            'retry_exhausted': bool(failure.get('retry_exhausted'))}


def classify(summary, attempt):
    if summary.get('failure_kind'):
        return summary['failure_kind']
    content = '\n'.join(str(summary.get(k, '')) for k in ('error', 'reason', 'summary'))
    # Bound I/O even for large logs; keep the failure tail instead of skipping it.
    for path in Path(attempt).glob('*.log'):
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 16384))
            content += '\n' + stream.read().decode(errors='replace')
    signatures = {
        'test_adapter': ("No module named 'tests.st.pta_parity'", 'No module named tests.st.pta_parity',
                         "No module named 'pta_parity'", 'No module named pta_parity'),
        'environment': ("No module named 'torch_npu._C'", 'No module named torch_npu._C',
                        "Permission denied: './offload'", "requested memory exceeds free memory"),
        'runtime_origin': ('failed runtime origin verification:', 'runtime library does not match frozen artifact',
                           'test used a different parity snapshot', 'test framework source changed or escaped task snapshot'),
    }
    for kind, markers in signatures.items():
        if any(marker in content for marker in markers):
            return kind
    return 'unclassified'


def boundary(stage, message, exit_code=None):
    if 'acceptance validator defect:' in message:
        return 'acceptance_validator'
    if 'shared test runner defect:' in message:
        return 'test_framework'
    if any(marker in message for marker in ('PTA registry','PTA plan needs registry')):
        return 'test_assets'
    if 'no actual test-process read' in message or 'runtime parity registry' in message:
        return 'runtime_origin'
    if 'stage capability violation:' in message:
        return 'implementation' if 'changed source' in message else 'test_assets'
    if exit_code == 124 and stage in ('analyze', 'develop', 'review', 'triage'):
        return 'agent_timeout'
    if any(x in message for x in ('runtime origin', 'runtime library', 'parity snapshot', 'framework source')):
        return 'runtime_origin'
    if any(x in message for x in ('configured runner/environment input changed', 'build source changed')):
        return 'environment'
    return 'unclassified'
