"""Call inside an existing test process after library loading; no framework import."""
import json
import os
from pathlib import Path
import sys

from evidence_io import digest

def capture(output, artifacts):
    """Capture the actual imported runtime and mapped shared-library identities."""
    if not sys.platform.startswith('linux') or not Path('/proc/self/maps').is_file():
        raise ValueError('runtime artifact capture requires Linux with a readable /proc/self/maps')
    mapped = set()
    for line in Path('/proc/self/maps').read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith('/') and not fields[5].endswith(' (deleted)'):
            mapped.add(str(Path(fields[5]).resolve()))
    rows = []
    for value in artifacts:
        path = str(Path(value).resolve())
        if path not in mapped:
            raise ValueError('library not loaded in this test process: ' + path)
        rows.append({'path': path, 'sha256': digest(path)})
    if not rows:
        raise ValueError('select the libraries affected by this change')
    module = sys.modules.get('mindspore')
    report = {'pid': os.getpid(), 'mindspore_path': getattr(module, '__file__', None),
              'loaded_artifacts': rows}
    Path(output).write_text(json.dumps(report, indent=2) + '\n', encoding="utf-8")
    return report
