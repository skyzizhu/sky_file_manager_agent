Folder Agent

This repository now exposes three related command surfaces:

- `folder`: direct folder CRUD commands
- `folder-agent-input`: input normalization only
- `folder-agent-subagents`: prints three reusable sub-agent definitions for this repo

The minimal agent runtime lives in `folder_agent/runner.py`. Its current flow is:

1. collect and normalize the request
2. call the understanding service, which prefers model understanding when configured
3. build a provider-agnostic planner output
4. pass the plan through a policy layer
5. execute only when policy allows it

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
python3 -m folder_agent.runner "Search files with .txt then move them to archive" --cwd ~/Desktop --execute --approve-risky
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
- undo restores the latest trash-backed task, including grouped batch deletes, through `undo last task`
- batch operations v1 supports homogeneous `batch delete` and `batch move`
- batch target selection supports explicit target lists and search/filter materialization into a concrete target list
- batch execution runs serially and returns task-level summary plus per-item results
- multi-step planner v1 supports exactly `search_then_move` and `search_then_delete`
- multi-step plans bind step 1 search output with `bind_output` and consume it in step 2 with `targets_from`
- multi-step execution returns `completed_noop` when the search step finds no targets
- dry-run by default, with explicit approval required for high-risk actions such as `rename`, `delete`, `move`, `edit`, and batch operations
- destructive multi-step flows still require `--approve-risky`, and delete continues to use trash-backed execution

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
