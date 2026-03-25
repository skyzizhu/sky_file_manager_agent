Folder Agent

This repository now exposes three related command surfaces:

- `folder`: direct folder CRUD commands
- `folder-agent-input`: input normalization only
- `folder-agent-subagents`: prints three reusable sub-agent definitions for this repo

The minimal agent runtime lives in `folder_agent/runner.py`. Its current flow is:

1. collect and normalize the request
2. call the understanding service, which prefers model understanding when configured
3. normalize model or rule understanding into a versioned canonical `StructuredRequest`
4. build a provider-agnostic planner output from `StructuredRequest`
5. pass the plan through a policy layer
6. hand normalized steps to a dedicated executor layer
7. execute only when policy allows it

Examples:

```bash
python3 -m folder_agent.runner "Create folder Demo" --cwd ~/Desktop
python3 -m folder_agent.runner "Create folder Demo" --cwd ~/Desktop --execute
python3 -m folder_agent.runner "Rename folder Demo to Archive" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Copy file notes.txt to notes-copy.txt" --cwd ~/Desktop --execute
python3 -m folder_agent.runner "Move folder Demo to Archive" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Search files named report" --cwd ~/Desktop --execute
python3 -m folder_agent.runner "Filter files by suffix txt" --cwd ~/Desktop --execute
python3 -m folder_agent.runner 'Write "hello" to file notes.txt' --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner 'Append "world" to file notes.txt' --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Delete folder Demo" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Undo last task" --cwd ~/Desktop --execute
python3 -m folder_agent.runner "Batch delete files a.txt, b.txt" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Batch move files by suffix txt to archive" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Batch copy folders by name demo to archive" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Batch rename files a.txt, b.txt with template doc-{n}.txt" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Search files with .txt then move them to archive" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Search files with .txt then copy them to archive" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Search files with .txt then rename them with template doc-{n}.txt" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Find folders with demo in the name and delete them" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.runner "Create folder Demo" --cwd /tmp --debug-understanding
python3 -m folder_agent.sub_agents --project-root .
```

Current limits:

- model-driven understanding is minimal and optional
- planner now supports single-step actions plus two template multi-step flows
- policy now validates both single-step and approved two-step flows
- file CRUD is now supported in the agent runtime
- file/folder copy and move are now supported in the agent runtime
- search/filter is now supported for current-level file/folder name matching
- text file content editing is supported through `edit` planning with `write`, `append`, and `replace` modes
- delete now moves file/folder targets into a local trash journal under `.folder_agent_runtime`
- undo restores the latest trash-backed delete task, rename task, move task, or single-step text edit task through `undo last task`
- batch operations support homogeneous `batch delete`, `batch move`, `batch copy`, explicit-target template-based `batch rename`, and explicit-target `batch append` for files
- batch target selection supports explicit target lists and search/filter materialization into a concrete target list
- batch execution runs serially and returns task-level summary plus per-item results
- batch copy requires an existing destination folder inside the current base directory and never overwrites existing targets
- batch rename currently supports explicit targets only and requires a `rename_template` containing `{n}`
- batch edit v1 currently supports explicit file targets only, with `batch_action=edit`, `edit_mode=append`, shared content, full preflight, and grouped undo
- single rename, batch rename, and `search_then_rename` now journal reversible task metadata for `undo last task`
- single move, batch move, and `search_then_move` now journal reversible task metadata for `undo last task`
- single-step text edits journal prior file state so `write`, `append`, and `replace` can be reverted when the current file still matches the recorded post-edit content
- batch append journals grouped edit metadata so `undo last task` can restore the whole batch when all edited files still match the recorded post-edit state
- multi-step planner supports exactly `search_then_move`, `search_then_delete`, `search_then_copy`, and `search_then_rename`
- multi-step plans bind step 1 search output with `bind_output` and consume it in step 2 with `targets_from`
- `search_then_rename` reuses batch rename preflight and requires a `rename_template` containing `{n}`
- multi-step execution returns `completed_noop` when the search step finds no targets
- executor v1 is extracted into `folder_agent/executor.py` and now owns single-step, batch, and multi-step task execution
- dry-run by default, with explicit approval required for high-risk actions such as `rename`, `delete`, `move`, `edit`, and batch operations
- destructive multi-step flows still require `--approve-risky`, and delete continues to use trash-backed execution
- dual-model runtime v1 supports a dedicated `understanding_model` and `planner_model`
- understanding failures still fall back conservatively to rules; planner failures return a standard error and do not auto-failover
- understanding and planner are now separated by a versioned `StructuredRequest` boundary so model and rule paths land on the same canonical planner input
- workspace governance now adds configurable allowed roots, protected path rules, policy profiles, risk confirmation payloads, and budget limits on top of the existing planner/policy path
- governance metadata is now stamped onto tasks created through the runner/executor path, so recent-task history and task detail can show risk level, policy profile, confirmation reasons, and protected-path hits
- observability and diagnostics now add a request-level trace, structured error payloads, local request logging, health checks, metrics summaries, and task-level diagnostics lookup without changing the underlying mutation primitives

Workspace governance

Optional governance env example:

```bash
export FOLDER_AGENT_POLICY_PROFILE=strict
export FOLDER_AGENT_ALLOWED_ROOTS=/Users/me/workspace-a,/Users/me/workspace-b
export FOLDER_AGENT_PROTECTED_PATHS=secrets,.cache
export FOLDER_AGENT_MAX_BATCH_ITEM_COUNT=10
export FOLDER_AGENT_MAX_TOUCHED_ENTRIES=10
export FOLDER_AGENT_MAX_SUBTREE_DEPTH=4
```

Current governance behavior:

- `strict`, `balanced`, and `dev` profiles change confirmation thresholds and budget defaults without changing the underlying file-operation primitives
- workspace scope, protected paths, and budget limits are enforced in policy before execution
- replay and redo re-enter the current planner/policy path instead of bypassing governance
- task history and task detail now surface the stamped governance summary for tasks executed through the agent runtime

Observability and diagnostics

Read-only diagnostic examples:

```bash
python3 -m folder_agent.runner "Show health" --cwd ~/Desktop --execute
python3 -m folder_agent.runner "Show metrics" --cwd ~/Desktop --execute
python3 -m folder_agent.runner "Show diagnostics for task <task_id>" --cwd ~/Desktop --execute
```

Current observability behavior:

- every runner request now gets a stable `request_id`
- the runner emits a lightweight `trace` timeline covering input, understanding, planner, policy, executor, and final result
- failures now include a structured `error` payload with category, stage, code, retryability, and details
- a sanitized `debug_snapshot` is captured for each request and written to `.folder_agent_runtime/request_log.jsonl`
- `Show health` validates runtime directory readiness, journal readability, workspace-policy config, and model config shape
- `Show metrics` returns local request/task counters derived from the request log
- `Show diagnostics for task <task_id>` explains the request trace, policy decision, planner summary, execution summary, and structured failure context for the most recent request that produced that task

Model-driven understanding

If you configure a model, the understanding service will try model-based
structured parsing first and safely fall back to the rule-based layer on any
config gap, HTTP failure, or invalid model output.

For debugging provider issues, add `--debug-understanding` to the runner
command. The JSON output will include whether the request was understood by the
model or by the rule fallback, plus the fallback reason when available.

Single-model env example:

```bash
export FOLDER_AGENT_MODEL_PROVIDER=openai
export FOLDER_AGENT_MODEL_MODEL=gpt-5-mini
export FOLDER_AGENT_MODEL_API_KEY_ENV=OPENAI_API_KEY
export OPENAI_API_KEY=your-key
```

Qwen / 阿里百炼 example:

```bash
export FOLDER_AGENT_MODEL_PROVIDER=qwen
export FOLDER_AGENT_MODEL_MODEL=qwen-plus
export FOLDER_AGENT_MODEL_API_KEY_ENV=DASHSCOPE_API_KEY
export DASHSCOPE_API_KEY=your-key
```

The default Qwen base URL is the Bailian OpenAI-compatible Responses endpoint:

- `https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1`

For `openai`, `qwen`, and `glm_openai_compatible`, the adapter currently uses
the OpenAI-compatible `responses` path under the configured base URL.

Optional settings:

- `FOLDER_AGENT_MODEL_BASE_URL`
- `FOLDER_AGENT_MODEL_TIMEOUT`
- `FOLDER_AGENT_MODEL_MAX_TOKENS`

Multi-instance env example:

```bash
export FOLDER_AGENT_MODEL_INSTANCES=primary,backup
export FOLDER_AGENT_MODEL_DEFAULT=primary
export FOLDER_AGENT_MODEL_PRIMARY_PROVIDER=openai
export FOLDER_AGENT_MODEL_PRIMARY_MODEL=gpt-5-mini
export FOLDER_AGENT_MODEL_PRIMARY_API_KEY_ENV=OPENAI_API_KEY
export FOLDER_AGENT_MODEL_BACKUP_PROVIDER=claude
export FOLDER_AGENT_MODEL_BACKUP_MODEL=claude-3-5-sonnet
export FOLDER_AGENT_MODEL_BACKUP_API_KEY_ENV=ANTHROPIC_API_KEY
```

Supported providers in the current adapter:

- `openai`
- `claude`
- `qwen`
- `glm_openai_compatible`
- `glm_claude_compatible`

Dual-model runtime

You can now wire understanding and planner to different models.

Named-registry example:

```bash
export FOLDER_AGENT_MODEL_INSTANCES=glm,qwen
export FOLDER_AGENT_MODEL_GLM_PROVIDER=glm_openai_compatible
export FOLDER_AGENT_MODEL_GLM_MODEL=glm-5
export FOLDER_AGENT_MODEL_GLM_API_KEY=your-glm-key
export FOLDER_AGENT_MODEL_QWEN_PROVIDER=qwen
export FOLDER_AGENT_MODEL_QWEN_MODEL=qwen-plus
export FOLDER_AGENT_MODEL_QWEN_API_KEY=your-qwen-key
export FOLDER_AGENT_UNDERSTANDING_MODEL=glm
export FOLDER_AGENT_PLANNER_MODEL=qwen
```

Role-specific direct config example:

```bash
export FOLDER_AGENT_UNDERSTANDING_MODEL_PROVIDER=glm_openai_compatible
export FOLDER_AGENT_UNDERSTANDING_MODEL_MODEL=glm-5
export FOLDER_AGENT_UNDERSTANDING_MODEL_API_KEY=your-glm-key
export FOLDER_AGENT_PLANNER_MODEL_PROVIDER=qwen
export FOLDER_AGENT_PLANNER_MODEL_MODEL=qwen-plus
export FOLDER_AGENT_PLANNER_MODEL_API_KEY=your-qwen-key
export FOLDER_AGENT_PLANNER_MODEL_TEMPERATURE=0.2
export FOLDER_AGENT_PLANNER_MODEL_MAX_TOKENS=800
```

The current runtime target pair is:

- `glm_openai_compatible` for understanding
- `qwen` for planner
