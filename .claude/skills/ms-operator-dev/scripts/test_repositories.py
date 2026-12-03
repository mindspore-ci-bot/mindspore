#!/usr/bin/env python3
"""Configure or check operator test roots. Does not discover repositories or run tests."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import operator_config

KEYS = {'pta': 'pta_root', 'atk': 'atk_root'}


def config_path(override=None):
    value = override or os.environ.get('MS_OPERATOR_TEST_CONFIG')
    if value:
        return Path(value).expanduser().resolve()
    unified = operator_config.config_path()
    if os.environ.get('MS_OPERATOR_CONFIG') or unified.is_file():
        return unified
    legacy = Path.home() / '.config/mindspore-pta-operator/test-repositories.json'
    return legacy if legacy.is_file() else unified


def selected_config(source=None, override=None):
    """Share explicit/legacy selection with doctor, including an already loaded config."""
    if override or os.environ.get('MS_OPERATOR_TEST_CONFIG'):
        return config_path(override)
    return Path(source) if source is not None else config_path()


def pta_layout(root):
    """Identify a framework inside the configured root, without searching elsewhere."""
    root = Path(root)
    candidates = [('standalone', root / 'pta_parity'),
                  ('legacy', root / 'tests/st/pta_parity')]
    found = [(name, module) for name, module in candidates if module.is_dir()]
    if len(found) != 1:
        raise ValueError('PTA framework must have exactly one supported layout: pta_parity/ '
                         'or tests/st/pta_parity/; verify the configured repository')
    name, module = found[0]
    for relative in ('README.md', 'coverage/operator_registry.json', 'tools/run_suite.py',
                     'tools/run_pta_baseline.py', 'tools/summarize_suite.py'):
        if not (module / relative).is_file():
            raise ValueError('PTA framework file is missing: ' + str(module / relative))
    return {'layout': name, 'module': str(module),
            'python_module': 'pta_parity' if name == 'standalone' else 'tests.st.pta_parity'}


def read_config(path):
    """Read config."""
    if not path.is_file():
        raise ValueError('测试仓配置不存在；首次使用请询问用户 PTA 对拍测试仓和 ATK 测试仓的路径。')
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or not isinstance(data.get('schema_version'), int)
            or isinstance(data.get('schema_version'), bool) or data['schema_version'] != 1):
        raise ValueError('测试仓配置 schema_version 必须为 1。')
    if 'test_repositories' in data:
        if not isinstance(data['test_repositories'], dict):
            raise ValueError('test_repositories 必须为对象。')
        return {'schema_version': data['schema_version'], **data['test_repositories']}
    return data


def resolve_root(value, path):
    """Resolve root."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('未配置路径，请询问用户。')
    value = os.path.expanduser(os.path.expandvars(value))
    if re.search(r'\$[A-Za-z_]|\$\{', value):
        raise ValueError('路径包含未定义的环境变量，请核对配置。')
    root = Path(value)
    if not root.is_absolute():
        root = path.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise ValueError('目录不存在，请询问用户当前机器上的正确路径：' + str(root))
    return str(root)


def check(path, kinds):
    data = read_config(path)
    roots, errors = {}, {}
    for kind in kinds:
        try:
            roots[kind] = resolve_root(data.get(KEYS[kind]), path)
        except ValueError as exc:
            errors[kind] = str(exc)
    return {'config': str(path), 'repositories': roots, 'errors': errors,
            'paths_valid': not errors, 'request_user_input': bool(errors)}


def configure(path, updates):
    """Configure."""
    if path.exists():
        read_config(path)
        data = json.loads(path.read_text())
    elif path == operator_config.config_path():
        data = {'schema_version': 1, 'test_repositories': {'pta_root': '', 'atk_root': ''}}
    else:
        data = {'schema_version': 1, 'pta_root': '', 'atk_root': ''}
    roots = data.get('test_repositories', data)
    for key, value in updates.items():
        resolve_root(value, path)
        roots[key] = value  # Preserve all other unified settings and the user's path syntax.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {'saved': True, 'config': str(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    p = commands.add_parser('check')
    p.add_argument('--config')
    p.add_argument('--kind', action='append', choices=tuple(KEYS))
    p = commands.add_parser('configure')
    p.add_argument('--config')
    p.add_argument('--pta-root')
    p.add_argument('--atk-root')
    args = parser.parse_args(argv)
    path = config_path(args.config)
    try:
        if args.action == 'configure':
            updates = {key: getattr(args, key) for key in KEYS.values() if getattr(args, key) is not None}
            if not updates:
                parser.error('configure 至少需要 --pta-root 或 --atk-root')
            result = configure(path, updates)
        else:
            result = check(path, tuple(dict.fromkeys(args.kind or KEYS)))
    except (ValueError, OSError) as exc:
        result = {'config': str(path), 'paths_valid': False, 'request_user_input': True, 'error': str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get('saved') or result.get('paths_valid') else 2


if __name__ == '__main__':
    sys.exit(main())
