# opdev scheduler runtime

This directory contains the runtime and offline regressions bundled with
`ms-operations-scheduler`. Read [the skill](../../SKILL.md) before operating a
queue and [machine configuration](../../references/machine-config.md) before
moving it to another machine.

Use Linux, Python 3.10 or newer, Git and PyYAML 6 or newer. Run the module from
this directory, install it with `python -m pip install -e .`, or use `bin/opdev`
with `OPDEV_PYTHON` set to the selected interpreter. The wrapper resolves this
package relative to itself, independently of the caller's working directory.

Set `OPDEV_OPERATOR_SKILL` to the complete companion `ms-operator-dev` directory.
The machine templates resolve that explicit input, not a private installation.
Copy and edit a template outside this source tree; device lists start empty.
All configured paths, source revisions, model credentials, target branches,
runtime scripts, toolchains and baseline artifacts belong to the destination
machine. No live queue, local YAML, token or frozen wheel is bundled.

The scheduler manages isolated Git worktrees, persistent build slots, resource
locks, per-operator sessions, frozen artifacts and input-bound recovery. Native
tasks use the companion skill and configured PTA/parity assets. Explicit
third-party tasks use their separate SDK build/test protocol and stop at local
integration readiness; they do not publish an Issue or PR automatically.

Protocol references:

- [Machine configuration and migration](../../references/machine-config.md)
- [Owned sessions and build slots](../../references/owned-sessions.md)
- [Recovery, evidence and primary review](../../references/recovery-v2.md)
- [Third-party tasks](../../references/thirdparty.md)

Run offline regressions from this directory:

```bash
python -m unittest discover -s tests -v
```

Companion-skill integration tests use `OPDEV_OPERATOR_SKILL`, or discover the
repository sibling `ms-operator-dev` when present. They report skips when that
dependency is absent. Other tests use temporary repositories, mock model
responses and local fixture processes; they do not start a production scheduler,
invoke paid models, allocate an NPU or publish to a remote service.
