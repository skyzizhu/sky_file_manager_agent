# CLI Command Manual

Last updated: 2026-03-28

## Purpose

This document is the final user-facing CLI manual for the project.

The recommended CLI entry is the dedicated shell module:

```bash
python3 -m folder_agent.cli_shell ...
```

This shell is intentionally separate from the core runtime entry:

- user-facing shell:
  - `python3 -m folder_agent.cli_shell`
- internal runtime/debug entry:
  - `python3 -m folder_agent.runner`

Use the shell for normal usage. Use `runner` only for internal debugging or low-level inspection.

## Quick Start

### One-shot request

Run one natural-language request directly:

```bash
python3 -m folder_agent.cli_shell "Show system dashboard" --cwd .
python3 -m folder_agent.cli_shell "Create folder Demo" --cwd .
python3 -m folder_agent.cli_shell "Search files with .md then move them to archive" --cwd .
```

### Detailed output

```bash
python3 -m folder_agent.cli_shell "Show system dashboard" --cwd . --mode detailed
```

### Interactive shell

```bash
python3 -m folder_agent.cli_shell --interactive --cwd .
```

Inside the shell:

- `help`
- `mode concise`
- `mode detailed`
- natural-language request such as `Show system dashboard`
- `quit`

## CLI Arguments

### Core arguments

- `text`
  - natural-language request text
- `--cwd`
  - base working directory
- `--source`
  - request source label
- `--session-id`
  - optional session id
- `--meta key=value`
  - extra metadata, repeatable

### Input mode arguments

- `--stdin`
  - read request text from standard input
- `--interactive`
  - start the interactive shell loop

### Execution control arguments

- `--mode concise|detailed`
  - shell render mode
- `--execute`
  - actually perform mutating actions
- `--force`
  - compatibility flag for delete requests
- `--approve-risky`
  - explicitly approve risky actions

## Basic Usage Patterns

### Read-only commands

These are safe by default and do not need `--execute`:

```bash
python3 -m folder_agent.cli_shell "Show system dashboard" --cwd .
python3 -m folder_agent.cli_shell "List recent tasks" --cwd .
python3 -m folder_agent.cli_shell "Show task <task_id>" --cwd .
python3 -m folder_agent.cli_shell "Search files with .md" --cwd .
python3 -m folder_agent.cli_shell "Show governance dashboard" --cwd .
python3 -m folder_agent.cli_shell "Show recovery center" --cwd .
```

### Mutating commands in preview mode

Without `--execute`, mutating commands still go through preview-style handling:

```bash
python3 -m folder_agent.cli_shell "Create folder Demo" --cwd .
python3 -m folder_agent.cli_shell "Delete folder Demo" --cwd .
python3 -m folder_agent.cli_shell "Move folder Demo to Archive" --cwd .
```

### Real execution

To actually perform changes:

```bash
python3 -m folder_agent.cli_shell "Create folder Demo" --cwd . --execute
python3 -m folder_agent.cli_shell "Create file notes.txt" --cwd . --execute
```

### Risky execution

For risky actions, add explicit approval:

```bash
python3 -m folder_agent.cli_shell "Delete folder Demo" --cwd . --execute --approve-risky
python3 -m folder_agent.cli_shell "Delete file notes.txt" --cwd . --execute --approve-risky
python3 -m folder_agent.cli_shell "Compensate orchestration <run_id>" --cwd . --execute --approve-risky
```

## Supported Natural-Language Request Categories

### File and folder management

Examples:

```bash
python3 -m folder_agent.cli_shell "Create folder Demo" --cwd .
python3 -m folder_agent.cli_shell "Create file notes.txt" --cwd .
python3 -m folder_agent.cli_shell "Show file notes.txt" --cwd .
python3 -m folder_agent.cli_shell "Rename folder Demo to Archive" --cwd .
python3 -m folder_agent.cli_shell "Delete file notes.txt" --cwd . --execute --approve-risky
```

### Search and filter

Examples:

```bash
python3 -m folder_agent.cli_shell "Search files with .md" --cwd .
python3 -m folder_agent.cli_shell "Search files whose name contains report" --cwd .
python3 -m folder_agent.cli_shell "Search folders whose name contains demo" --cwd .
```

### Content editing

Examples:

```bash
python3 -m folder_agent.cli_shell "Write \"hello\" to notes.txt" --cwd . --execute
python3 -m folder_agent.cli_shell "Append \"hello\" to notes.txt" --cwd . --execute
python3 -m folder_agent.cli_shell "Replace \"old\" with \"new\" in notes.txt" --cwd . --execute
```

### Batch operations

Examples:

```bash
python3 -m folder_agent.cli_shell "Batch create files a.txt and b.txt" --cwd . --execute
python3 -m folder_agent.cli_shell "Batch move files a.txt and b.txt to archive" --cwd . --execute
python3 -m folder_agent.cli_shell "Batch copy files a.txt and b.txt to backup" --cwd . --execute
python3 -m folder_agent.cli_shell "Batch rename files a.txt and b.txt with template file_{n}.txt" --cwd . --execute
```

### Multi-step flows

Examples:

```bash
python3 -m folder_agent.cli_shell "Search files with .log then delete them" --cwd .
python3 -m folder_agent.cli_shell "Search files with .txt then copy them to backup" --cwd .
python3 -m folder_agent.cli_shell "Search files with .txt then rename them with template doc_{n}.txt" --cwd .
```

### Task control

Examples:

```bash
python3 -m folder_agent.cli_shell "Undo last task" --cwd . --execute --approve-risky
python3 -m folder_agent.cli_shell "Undo task <task_id>" --cwd . --execute --approve-risky
python3 -m folder_agent.cli_shell "Redo task <task_id>" --cwd . --execute --approve-risky
python3 -m folder_agent.cli_shell "Replay task <task_id>" --cwd .
```

### Task and diagnostics views

Examples:

```bash
python3 -m folder_agent.cli_shell "List recent tasks" --cwd .
python3 -m folder_agent.cli_shell "Show task <task_id>" --cwd .
python3 -m folder_agent.cli_shell "Show system dashboard" --cwd .
python3 -m folder_agent.cli_shell "Show memory health" --cwd .
python3 -m folder_agent.cli_shell "Show governance dashboard" --cwd .
python3 -m folder_agent.cli_shell "Show recovery center" --cwd .
```

### Orchestration and review flows

Examples:

```bash
python3 -m folder_agent.cli_shell "Show orchestration <run_id>" --cwd .
python3 -m folder_agent.cli_shell "Confirm receipt for orchestration <run_id>" --cwd . --execute --approve-risky
python3 -m folder_agent.cli_shell "Retry orchestration <run_id>" --cwd . --execute --approve-risky
python3 -m folder_agent.cli_shell "Compensate orchestration <run_id>" --cwd . --execute --approve-risky
```

## Interactive Shell Commands

When running:

```bash
python3 -m folder_agent.cli_shell --interactive --cwd .
```

Use these commands:

- `help`
  - show shell help
- `mode concise`
  - switch to concise rendering
- `mode detailed`
  - switch to detailed rendering
- `<number>`
  - run the numbered command template from the last result
- `template <number>`
  - same as above
- `template-id <target_id>`
  - run the first command template matching a target id
- `template-type <template_type>`
  - run the first command template matching a template type
- `quit`
- `exit`

## Output Structure

The shell renders stable shell-facing sections.

Typical output includes:

- `Result`
  - primary result summary
- explainability sections:
  - `Why This Request Matters`
  - `What To Watch`
  - `What Happened`
  - `What You Can Check Next`
- `Interaction Affordances`
  - safe, structured next-step options
- `Command Templates`
  - shell-ready follow-up commands
- `Session Continuity`
  - current focus and carry-forward context

## Recommended Usage Rules

- Use `cli_shell` for normal user workflows.
- Use `runner` only for low-level debugging or raw runtime inspection.
- Prefer read-only commands first when exploring state.
- Add `--execute` only when you really want to make changes.
- Add `--approve-risky` for risky actions such as delete, compensate, and other protected operations.
- Use `--mode detailed` when you want more explanation and follow-up context.

## Current Entry Status

The current stable entry is:

```bash
python3 -m folder_agent.cli_shell ...
```

The project intentionally keeps the shell separate from the core runtime.

Current internal runtime entry remains:

```bash
python3 -m folder_agent.runner ...
```

If a future packaging update adds a dedicated installed shell command, this manual can be extended, but the current documented and supported entry remains the Python module form above.
