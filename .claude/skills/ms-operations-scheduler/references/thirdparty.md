# MSAdapter third-party tasks

Build slots can be pinned independently of queue state with
`paths.build_slot_root`; keep existing slots and objects when starting a new
batch. SDK bridge builds use `{build_repo}` as the source checkout and
`OPDEV_BUILD_CACHE` (also `{build_cache}`) as the persistent CMake build directory.
Do not delete that directory, use an attempt directory for CMake, or run a full
MindSpore build for an SDK bridge. The host supplies the machine's configured
ccache launcher, config, `CCACHE_BASEDIR`, and `BUILD_JOBS`. Pass the launcher
to CMake and retain its cache. Copy the resulting extension to the attempt's
fresh `{bridge}` output even when compilation is up to date. The host verifies
the reserved source commit, persistent CMake cache and compiler launcher; its
receipt records the cache directory separately from the frozen extension.

Use `task_kind: thirdparty` and `review_mode: manual_thirdparty` for the explicitly
requested `fla_npu`, `cann_ops_transformer`, or `cann_ops_nn` interface. Omitting
`task_kind` preserves the existing native protocol and stored task specification.
An unknown kind is rejected. Do not represent a third-party chain as PTA.

The task's `upstream: {snapshot, commit}` must match a source pinned in the machine
profile. The standard machine input remains `machine.local.yaml`; select opencode
in its agent configuration. Initialize a fresh queue, or stop workers, back up the
actual queue, validate compatibility, and explicitly use `upgrade-engine` to pin
the reviewed new modules. Never edit input hashes or task rows by hand.

Third-party tasks run analyze → develop → check → build → test → review → deliver.
They do not enter native admission, parity test-assets, or native final review.
The worker checks engine pins before any model invocation, commits declared
changes itself, and preserves partial development changes after a failed attempt.
The original native stage entry points also dispatch explicitly by task kind.

The scaffold at `tasks/<id>/thirdparty-plan.json` is the field reference. Analyze
records fixed upstream sources, API/ABI, provider evidence, scope and capability
boundaries. Source references are relative to the frozen upstream snapshot;
provider and ABI evidence may refer to hashed external installed headers or
host records. Verify actual exports with `nm -D`; do not fabricate an export list.
Future build/test fields may remain pending at analyze. Development prepares the
operator, copied upstream tests and explicit build/test commands. No agent may
commit, publish, rewrite the scheduler/skill, or replace the public test framework.
For device observations prepare an ordinary hashed probe plan for the primary
agent's `queue-probe`; a probe is diagnostic evidence, never an acceptance pass.

The build section declares `kind: sdk_bridge`, an argv list, hashed inputs,
`bridge_output.path`, and `sdk_probe: {argv, report}`. Template variables are
`{python}`, `{worktree}`, `{build_repo}`, `{attempt}`, `{task_id}`, `{revision}`,
`{commit}` and `{bridge}`. The probe report identifies the installed
`mindspore_path` (`__init__.py`), version and Python executable. The host also
hashes the SDK's core libraries. Build the production `msa_thirdparty` target;
temporary SDK CMake scaffolding is allowed outside the product checkout. Freeze
the real ABI-suffixed extension and a minimal loader overlay, independently of
the installed SDK. A safe alias directory exposes only `msadapter` from the
fixed worktree, avoiding stdlib shadowing by the full MindSpore package. This
source reference remains external and is checked separately; it is not a frozen
copy of the adapter. This is not a complete MindSpore wheel build.

Tests declare `definition` (the committed operator test entry) and categories:

- `kind: atk`: argv, hashed inputs, output directory and `expected_groups`.
  Reuse the product's `thirdparty/common` runner. The host validates its real
  four-phase run, fixed case manifest, per-case comparison and runtime provenance.
  The baseline is real torch_npu on the same saved inputs; CPU is diagnostic.
- `kind: pytest`: argv, hashed inputs, JUnit output path, `check_kind`
  (`numerical`, `metadata`, `contract`, `exception`) and `runtime_report`. Preserve the copied
  upstream's original standard; metadata/contract tests need not invent ATK or
  numerical checks. Skips are listed separately and do not count as passes.
  The test process records the actual bound adapter function's source as `api`
  and `api_sha256`; do not report a constructed path or a wrapper's own filename.
  Numerical tests additionally record the actual loaded `mindspore` and
  `extension` filenames, `extension_sha256`, logical `device: 0` and
  `device_type: npu` after checking the real returned tensors before copying to
  the CPU. Reuse `common.artifacts.check_output_devices` where applicable.
  The host rejects an upstream-only pytest run even when its JUnit is green.

Test variables also provide `{adapter}`, `{mindspore_path}`, `{extension}` and
`{artifact}`. Pass `{adapter}` to `--msadapter-path` and `{mindspore_path}` to
`--msadapter-mindspore-path`. Under the allocated physical NPU mask the visible
device is logical `{device}=0`; `{physical_device}` records the assigned card.
The ATK runner creates a random output child directory. Declare its output parent;
the host resolves exactly one fresh child containing `run.json`. Keep outputs
temporary, outside the source tree. Each operator retains its own scope and
denominators across A2/A5; report the other chip as unverified.

Review starts a new opencode session, records its actual ID/log and binds findings
to the tested commit. Open findings return to implementation; the developer
cannot approve its own changes. Nothing is published by the third-party route.

For an existing PR use:

```yaml
delivery:
  mode: append_existing_pr
  pr_url: https://gitcode.com/<owner>/<repository>/merge_requests/<number>
  allow_new_pr: false
```

`local_ready` is also supported with `allow_new_pr: false`. Delivery produces a
`local-ready.json` and `awaiting_release` status, releases the build slot and
agent lane, and waits for primary integration. It does not mean remotely
delivered. The primary keeps one commit per operator, resolves shared registration
conflicts, validates the integrated artifact and updates the authorized existing
PR. The scheduler never creates an Issue/PR or pushes in these modes.

After primary integration and validation, explicitly acknowledge completion:

```bash
opdev --state /absolute/state confirm-release TASK \
  --report /absolute/integration-confirmation.json --reason '集成及验证完成'
```

The JSON report binds the original task and immutable local-ready receipt:

```json
{
  "schema": 1,
  "task": "TASK",
  "revision": 1,
  "commit": "<original operator full commit SHA>",
  "local_ready_sha256": "<SHA256 of TASK/local-ready.json>",
  "integration": {
    "repo": "/absolute/integration-repository",
    "commit": "<verified integration full commit SHA>",
    "pr_url": "<authorized existing PR, required when local-ready records one>"
  },
  "evidence": [
    {"path": "/absolute/integration-test-report.json", "sha256": "<actual SHA256>"}
  ]
}
```

This is a primary acknowledgement, not a publication command or remote PR check.
The primary verifies integration and its build/test evidence; the host checks the
exact task version, source HEAD, local-ready hash, current passed test/review/deliver
receipts, existence of the integration commit and evidence hashes. Operator workers
cannot acknowledge their own release. On success the task becomes `done`, enabling
its `depends_on` consumers. Old or changed reports leave it `awaiting_release`.
