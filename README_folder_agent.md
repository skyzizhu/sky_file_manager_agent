Folder Agent

This repository now exposes three related command surfaces:

- `folder`: direct folder CRUD commands
- `folder-agent-input`: input normalization only
- `folder-agent-subagents`: prints three reusable sub-agent definitions for this repo

The minimal agent runtime lives in `folder_agent/runner.py`. Its current flow is:

1. collect and normalize the request
2. infer a single folder intent
3. build a simple plan
4. execute only when `--execute` is provided

Examples:

```bash
python3 -m folder_agent.runner "Create folder Demo" --cwd ~/Desktop
python3 -m folder_agent.runner "Create folder Demo" --cwd ~/Desktop --execute
python3 -m folder_agent.runner "Rename folder Demo to Archive" --cwd ~/Desktop --execute --approve-risky
python3 -m folder_agent.sub_agents --project-root .
```

Current limits:

- rule-based intent parsing only
- one-step plans only
- dry-run by default, with explicit approval required for `rename` and `delete`
- no model-driven planner or policy layer yet
