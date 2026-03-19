Folder Agent Input Layer

This repo now has two layers for the folder agent:

- `folder-agent-input`: collect a request and structure it
- `folder-agent`: infer a small set of folder intents, build a plan, and run in safe dry-run mode by default

Example usage:

```bash
python3 -m folder_agent.input_layer "Delete folders with test in the name"
```

Or after reinstalling the local package:

```bash
folder-agent-input "Delete folders with test in the name"
```

Read from stdin:

```bash
echo "Delete test folders in the current directory" | folder-agent-input --stdin
```

Add request metadata:

```bash
folder-agent-input "Delete test folders" --meta user=skyzizhu --meta mode=dry-run
```

What this layer returns:

- `raw_text`: the original user request
- `normalized_text`: a cleaned-up version for later model use
- `cwd`: current working directory for the request
- `source`: where the request came from
- `session_id`: request/session identifier
- `received_at`: UTC timestamp
- `metadata`: optional extra request data

The input layer by itself intentionally stops at:

- intent understanding
- planning
- action mapping
- command execution

Minimal execution loop

The new `folder-agent` command adds a small runnable loop on top of the input
layer. It currently supports:

- `list`
- `show`
- `create`
- `rename`
- `delete`

Dry-run a request:

```bash
folder-agent "Create folder demo" --cwd ~/Desktop
```

Execute a request for real:

```bash
folder-agent "Create folder demo" --cwd ~/Desktop --execute
```

Delete recursively when needed:

```bash
folder-agent "Delete folder demo" --cwd ~/Desktop --execute --force --approve-risky
```

The command returns JSON with:

- structured input
- inferred intent
- execution plan
- dry-run or execution result

Safety rules:

- `rename` and `delete` require `--approve-risky` in addition to `--execute`
- folder names must stay within the chosen base directory and cannot be paths like `../tmp`

Sub-agent presets

This repo now also includes three reusable sub-agent definitions for the next
stage of development:

- `project_planner`: reads the current repo and produces a technical plan
- `implementation_engineer`: implements the next practical milestone
- `review_architect`: reviews code quality and agent architecture risks

Print them as text:

```bash
folder-agent-subagents
```

Print them as JSON:

```bash
folder-agent-subagents --format json
```

Print a single sub-agent:

```bash
folder-agent-subagents --agent project_planner
```
