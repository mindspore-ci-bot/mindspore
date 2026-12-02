当前精确恢复模式见 [recovery-v2.md](recovery-v2.md)。以下保留固定会话与槽位的通用约定；启用 workflow-v2 后，验收按输入指纹检查，主 Agent 审核范围由 review.primary_scope 决定；宿主探针和证据恢复不以单一 revision 代表全部变化。

# 固定会话与构建槽调度

每个算子固定到一个执行位，并保存自己的 Codex/OpenCode 会话。执行位不是常驻模型进程，而是 SQLite 中的归属记录和互斥锁。阶段切换、编译失败、测试失败和调度器重启都续接这个算子的 session ID，不使用 `--last`、`--continue` 或自动新建会话兜底。

当前配置上限为 8 个执行位、8 个固定构建槽、8 张设备。模型调用只发生在 analyze、develop、triage、review；提交、编译、测试和发布由宿主执行，不再分开发 Agent 和测试 Agent。一个执行位同一时刻只推进一个算子的非编译阶段。

## 执行顺序

```mermaid
flowchart LR
    A[同一算子会话：分析] --> B[PTA 准入]
    B --> C[同一会话：开发/修复]
    C --> D[单独准备测试资产提交]
    D --> E[检查]
    E --> F[独占槽内编译]
    F --> G[冻结产物与测试]
    G --> H[同一会话：整理证据和 PR]
    H --> I[主 Agent 最终审核]
    I --> J[提交测试分支 / 发布 PR / 远端核验]
    G -->|实现问题| C
    F -->|实现问题| C
    I -->|实现修改| C
```

测试资产若已经存在，必须给出不改动的原因，不生成空提交。若只修改测试或文档，仍由现有产物复用检查决定能否跳过编译。

执行位 0 上的 A 进入编译后，可以接 B。B 使用自己的会话，不把两个算子放进同一上下文。A 编译结束时，调度器记录 `build_finished` 事件；如果 B 正在执行一轮操作，先等这一轮结束，再优先续接 A。不会中断 B 的模型调用或杀掉它正在执行的命令。等待设备、等待构建槽和等待主审核都不是接受新算子的窗口。

已经接收的任务保持原执行位。历史 blocked/done 任务不占活跃名额；恢复后仍回到原归属。最多 8 个算子编译时，另有最多 8 个算子在执行位中推进，因此会话总数可以超过 8，实际并行模型进程不超过 8。

## 构建槽

首次构建时选择空闲槽，优先选择记录的上次构建路径。占用关系持久化到 `task_owners.lease_slot`，从首次构建一直保持到 `done` 或明确 `blocked`。测试、修复、再次编译、整理 PR、主审核和交付期间不借给其他算子。pause 只暂停推进，不释放槽。

槽使用固定 worktree，保留 CMake、对象文件和依赖构建目录。宿主持有文件锁，worker 继承该锁；调度器重启时先核对旧 worker 及进程组，再恢复持有关系。旧进程尚未退出时，其他任务不能认领该槽。调度器退出期间持久记录仍在，后续调度器按记录恢复；不要绕过调度器手工使用被记录占用的构建目录。

新增的槽第一次使用仍需建立自己的完整构建缓存。原来的四个槽不会清理，新增四个槽按需创建。

## 对拍测试提交

开发会话在任务目录准备 `test-assets-plan.json`，测试分支不会暴露给开发进程直接写入：

```json
{
  "changes": [
    {
      "path": "tests/st/pta_parity/config/operators/mint.example.yaml",
      "source": "parity-changes/mint.example.yaml",
      "before_sha256": null,
      "sha256": "新文件真实摘要"
    }
  ]
}
```

`before_sha256` 为原测试分支文件摘要，新文件填 null；`source` 必须指向任务目录内准备的文件。删除文件时 source 和 sha256 填 null。没有改动时使用 `{"changes": [], "reason": "现有登记与方法范围已覆盖本任务"}`。

宿主在独立测试工作树建立该算子的一个提交；开发返工时，只 amend 这个尚未发布的私有提交。测试使用对应的不可变快照。快照中的未改文件通过硬链接复用，改动文件单独复制，避免每次复制整套测试源码。测试运行器使用 `{parity}` 指向任务快照；发生测试资产改动时，还检查实际导入的对拍框架来源，不能只更新 YAML 文件却继续跑旧测试代码。

主审核通过后，宿主串行提交到配置的测试分支。无并发变化时直接快进；其他算子已经推进分支时，只提交本算子的差异。若合入后的测试树与刚刚验收的树不同，必须重跑测试、整理新证据并再次经过主审核，不重编译算子。测试分支存在同文件冲突时保留现场，要求在原任务中明确处理，不能覆盖另一算子的修改。

完成后，算子源码和测试仓各有自己的 commit；对拍 YAML 不进入算子源码 PR。已经提交到共享分支的测试资产不得自动重写历史；后续若必须改动，需要明确处理共享分支上的单提交约束。首次准备的测试范围应在发布前充分检查。

PTA 对拍仓与 MindsporeOpTest 的修改分别基于各自仓库创建或更新本算子专用测试 PR；两个仓都有修改就提交两个 PR。上述共享分支提交及不可变快照不能代替测试 PR 交付。测试 PR 使用实际目标分支和算子专用源分支，不夹带其他算子；沿用原快照机制验收精确测试版本，分支合并造成范围变化时按上文复验。

整理 review 材料时，将各测试 PR 的真实链接及已验测试 SHA 写入 `implementation-plan.json` 的 `delivery.test_prs.pta/atk`（每项含 `url`、`commit`），由配套算子 skill 的共享正文生成器在 MS 算子 PR 全部固定栏目和自检清单之后追加“对拍测试仓 PR”。创建/更新测试 PR 及生成正文按配套 skill 的测试仓交付规则进行，不能只留本地提交、推送分支或 Issue 索引；未修改的仓记录沿用版本，不建空 PR。主审核核对两仓改动、真实链接、已验测试/MS 版本及原始报告，发布后回读正文末尾，不能只检查算子 PR 的 head。

## 最终审核与反馈

review 阶段负责准备材料，不直接等同交付通过。结束后任务停在 `final_review / awaiting_review`，生成 `final-review.json`，绑定源码 commit、revision、产物清单、当前测试和审核 attempt、PR/Issue 草稿及证据摘要。

当前负责调度的主 Agent 阅读材料、写审核报告后执行：

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" final-review TASK \
  --decision approve --report /absolute/path/review.md --reason 'PR/Issue 格式及已有验收报告已核对'
```

这是主 Agent 的工作门禁，不要求用户逐次确认。算子 worker 不允许审批自己。任何源码、测试、草稿或报告变化都会使旧审核失效；`--decision refresh` 更新材料包后需要重新核对。

退回修改使用 `--decision request-changes --return-to develop`，只需调整报告时使用 `--return-to review`。两者均续接原会话。发布仍由宿主完成，且只有远端提交和正文核验通过后才进入 done；不自动合并 PR。

每次 done/blocked 产生 `feedback.json` 和事件。主 Agent 必须把实际失败、原因、规则缺口或执行偏差、建议修改和未解决项告诉开发者。`ack-feedback TASK --report /absolute/path/user-report.md` 记录已经反馈。调度器与算子会话均不自动修改 skill。

## 完成后的临时产物清理

每个算子完成开发和本轮必需验证后，主 Agent 逐算子执行清理，不等整批任务结束。清理是收尾维护步骤，不以修改任务状态或直接编辑 SQLite 代替，也不因本规则升级或重启正在运行的调度器。

1. 核对任务及 attempt 的实际路径，确认相关进程已结束、设备/构建槽无当前使用者，并检查发布、恢复、待审核步骤及其他任务是否仍引用候选文件。只删除归属于本任务且已无依赖的临时产物，不按目录名称、mtime 或通配符删除整棵 state/build 目录，不沿软链接清理共享目标。
2. 优先删除一次性探针/测试临时目录、重复 wheel、冗余解包及安装副本、不再使用的旧 attempt 冻结副本和 core dump。失败仍待诊断、恢复所需的产物不得提前删除；仍被执行中进程、发布门禁、下游任务或后续复验引用的那份完整 wheel/runtime 暂留，依赖解除后及时清理。
3. 保留源码与提交、配置、任务数据库、锁/归属记录、输入指纹、构建及加载回执、原始验收报告/日志、失败依据、审核和远端交付记录。不能只保留摘要而删除验收门禁仍需读取的原文件，也不改写历史报告使清理后看起来通过。
4. 保留固定构建槽中的有效 CMake/对象缓存、依赖源缓存、ccache、共享基线及其他任务资产；不清空整个构建槽。不得误删仍未提交的算子源码或正常工作树。本轮清理针对无依赖的任务临时/冗余产物，不能破坏后续算子的增量构建与复用。
5. 在现有任务收尾报告或日志记录实际清理路径、清理前后磁盘可用空间及释放量；对仍有依赖、无法确认归属或删除失败的候选写清原因。仅 dry-run 或仍未执行的删除不记为已释放空间；暂缓项在依赖解除后继续收尾。

## 运维

启用前停止接单，等待所有 worker 退出。以下命令会备份配置及 SQLite，并保留已有任务状态，不自动恢复历史 blocked 任务：

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" configure-owned-sessions \
  --agents 8 --build-slots 8 \
  --test-repo "$OPDEV_PARITY_REPO" \
  --test-branch test/mint-pta-op-parity --reason '固定会话与任务独占构建槽'
```

迁移从历史日志中采用实际出现过的最近一个会话 ID，并记录来源 attempt。旧任务可以保留其原来的 Agent 类型；新任务使用队列配置的默认类型。历史中找不到会话 ID 的任务标为 `history_unresolved`，不能悄悄重建。CLI 或模型连接失败保留原阶段与会话，沿用 `agent_transport` 分类，不启动代码 triage。

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" status
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" events --after 0
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" inspect TASK
```

status 显示执行位、会话、槽位、等待原因和待反馈标记。events 返回递增 cursor，可用于主 Agent 监控或后续网页；本次不实现 HTML 页面。

`start` 持续接单；`start --until-idle` 在没有可推进任务时退出，包括等待主审核的情况。后者经 final-review 放行后需再次 start。生产恢复继续使用 CLI，不能直接修改 SQLite。
