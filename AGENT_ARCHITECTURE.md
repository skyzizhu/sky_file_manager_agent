# Agent Architecture And Progress

Last updated: 2026-03-28

## Purpose

This file is the single resume point for the project.
Next time development continues, read this document first, then continue from the current stage instead of reconstructing progress from chat history.

## Three-Agent Workflow

The project uses a fixed three-agent workflow:

- `Kepler`: planning only
  - defines the next major stage
  - records scope, boundaries, and roadmap
- `Laplace`: coding only
  - implements the current major stage
  - may work in small internal increments
- `Goodall`: review only
  - reviews the whole major stage after implementation
  - blocks advancement if high-risk findings remain

External workflow rule:

1. `Kepler` plans one major stage.
2. `Laplace` completes that major stage.
3. local verification runs.
4. `Goodall` reviews that major stage.
5. only after `Goodall` clears it do we move to the next major stage.

Internal implementation can still be small-grained, but stage transitions must stay major-stage based.

## Current Architecture

Main execution chain:

`input -> understanding -> structured_request -> planner -> policy -> executor -> core`

Main layers:

- `input`
  - input normalization
  - cwd / source / session context
- `understanding`
  - model-driven or rule fallback intent understanding
- `structured_request`
  - normalized provider-agnostic request schema
- `planner`
  - deterministic and model-aware task planning
- `policy`
  - risk control, workspace governance, confirmation gates
- `executor`
  - step execution, flow execution, task lifecycle
- `core`
  - actual filesystem operations

Important horizontal systems:

- multi-model runtime
- observability and diagnostics
- workbench and recovery surfaces
- external interop runtime
- orchestration runtime
- context layer
- memory layer

## Major Stages Already Completed

The following major stages are completed and review-cleared:

1. `Input Layer 阶段`
2. `Understanding Layer 阶段`
3. `Structured Request 阶段`
4. `Planner 阶段`
5. `Policy 阶段`
6. `Executor 阶段`
7. `Core Filesystem 阶段`
8. `Batch & Multi-Step 阶段`
9. `Recovery & Task Control 阶段`
10. `Workbench & Governance 阶段`
11. `External Interop 阶段`
12. `Cross-System Orchestration 阶段`
13. `Context Layer 阶段`
14. `Memory Layer 阶段`

## Major Capabilities Already Implemented

### File Management

- file CRUD
- folder CRUD
- copy / move
- search / filter
- write / append / replace

### Batch Operations

- batch create
- batch delete
- batch move
- batch copy
- batch rename
- batch append / replace / write

### Multi-Step Flows

- `search_then_move`
- `search_then_delete`
- `search_then_copy`
- `search_then_rename`
- `search_then_edit_append`
- `search_then_edit_replace`
- `search_then_edit_write`

### Control, Recovery, History

- `undo last task`
- `undo task <task_id>`
- `redo`
- `replay`
- task history
- task detail
- grouped recovery

### Governance And Diagnostics

- workspace boundaries
- protected paths
- confirmation gates
- risk tiers
- capacity / retention / asset governance
- health / metrics / diagnostics / traces

### Collaboration And User Surfaces

- workbench views
- inbox / recovery / governance surfaces
- responsibility and handoff semantics
- delivery state visibility

### External Interop

- governed directory-style connectors
- import / export bundle runtime
- external trigger records
- external receipt records
- interop reporting

### Context Layer

- unified runtime context
- context lifecycle continuity
- context read API
- governance and collaboration context unification
- execution contract context
- boundary cleanup and stage closure

### Memory Layer

- dedicated `folder_agent/memory_layer.py`
- unified memory envelope
- file-backed canonical memory store
- public read APIs
- request/task/orchestration memory ingestion
- external/rule/template memory ingestion
- lineage/correlation graph
- operational summary / health / retention
- boundary write adapters and stage closure

## Current Major Stage Status

Current stage:

`项目已完成（已通过最终全量测试与总体审查）`

The previous major stage `用户级 CLI Shell 阶段` is now stage-review-cleared and should be treated as complete.

## CLI Shell Goal

The goal of this stage is to add a dedicated user-facing CLI shell that stays cleanly separated from the core runtime entrypoints while consuming the already completed shell-facing handoff contract.

In this stage:

- the CLI shell should accept natural-language input directly from users
- the shell should call the existing runtime rather than reimplement planning, policy, or execution logic
- the shell should only consume shell-facing contracts such as `shell_handoff_contract`
- shell rendering should remain deterministic, sanitized, and explainability-focused

## CLI Shell Slice Progress

Implemented slices in the current stage so far:

1. `CLI Shell Boundary And Entry Contract V1`
- added a dedicated `folder_agent/cli_shell.py` user-facing entrypoint separate from `folder_agent/runner.py`
- the shell now supports one-shot natural-language requests and renders shell-facing output in `concise` and `detailed` modes
- the shell consumes the completed `shell_handoff_contract` instead of reading low-level runtime stores or rebuilding affordances/templates itself
- the shell-facing boundary now includes a compact `primary_result` inside `shell_handoff_contract` so the shell can render the main result summary without reading internal execution payloads

2. `CLI Shell Interactive Session Loop V1`
- the dedicated shell now supports a minimal interactive loop in addition to one-shot requests
- users can enter repeated natural-language requests within one session and each turn still goes through the formal runtime
- the shell supports the minimal control commands `help`, `exit`, and `quit`

3. `CLI Shell Session Continuity And Focus Prompt V1`
- the shell now consumes `session_continuity` to render the current focus, carry-forward references, and carry-forward command-template context
- the shell prompt now reflects current focus state such as task/run/recovery/governance context
- continuity remains display-only and is not implicitly injected into the next runtime turn

4. `CLI Shell Follow-Up Invocation Bridge V1`
- the shell now supports safe follow-up invocation through the existing `command_templates`
- users can trigger follow-up commands by number, `template <number>`, `template-id <target_id>`, and `template-type <template_type>`
- the shell never calls executor internals directly; it routes the selected template text back through the formal runtime as a fresh request

5. `CLI Shell Help, Modes, And Error UX V1`
- the shell now supports stable `concise` and `detailed` rendering modes
- help text, empty-state output, missing-template errors, and exit messaging are now first-class shell behavior
- shell rendering and UX remain shell-only and do not alter planner, policy, executor, execution, or recovery semantics

6. `CLI Shell Boundary Cleanup And Stage Closure V1`
- the shell now uses a dedicated shell-view builder that only consumes `shell_handoff_contract`
- shell rendering no longer depends on debug payloads, internal runtime stores, or low-level persistence details
- the full CLI shell implementation package is now complete and ready for unified review / closure

## Context / Memory Integration Goal

The goal of this stage is to connect the completed `Context Layer` and `Memory Layer` so the system can safely use recent historical memory during the current request lifecycle, without immediately turning memory into an opaque decision-maker.

In this stage:

- current request context may carry compact related-memory summaries
- diagnostics and detail surfaces may expose memory-aware explainability
- planner and policy may consume memory only through conservative, explainable hint/signal contracts
- core action, target, risk, confirmation, and execution semantics must remain explicit and reviewable

## Context / Memory Integration Slice Progress

Implemented and review-cleared slices so far:

1. `Memory-Aware Request Context Bootstrap V1`
- each new request now carries a compact memory bootstrap in `context.memory`
- bootstrap uses public Memory read APIs only
- bootstrap remains sanitized, compact, and visibility-focused

2. `Memory-Aware Diagnostics And Detail Surfaces V1`
- task diagnostics now expose compact `related_memory`
- orchestration detail/report now expose compact related-memory summaries
- integration is visible on read-only surfaces without changing execution behavior

3. `Memory-Aware Planner Hints V1`
- request bootstrap now derives compact planner hints
- planning boundaries can receive optional hints
- hints only enrich explanation, warnings, preview metadata, and references
- hints do not change action, target, risk, or confirmation semantics

4. `Memory-Aware Policy Signals V1`
- request bootstrap and planner hints now derive compact policy signals
- policy uses these only for explanation, governance attention, confirmation background, and trace/debug visibility
- policy signals do not bypass block/confirmation and do not rewrite core risk semantics

5. `Memory-Aware Confirmation And Preview Surfaces V1`
- context now derives a unified compact `pre_execution_context` contract for execution-prelude surfaces
- preview, confirmation, governance attention, and review/recovery handoff surfaces expose the same sanitized pre-execution summary shape
- memory-aware pre-execution context remains explanation-only and does not alter allow/block, risk, confirmation, action, target, or executor semantics

6. `Memory-Aware Post-Execution Outcome And Handoff V1`
- context now derives a unified compact `post_execution_memory_summary` contract for execution-result and handoff surfaces
- runner, task diagnostics, orchestration detail/report, and workbench result surfaces expose the same sanitized post-execution summary shape
- post-execution memory summaries remain explanation-only and do not alter execution status, recovery behavior, planner action, policy decisions, or executor semantics

7. `Memory-Aware Follow-Up References V1`
- context now derives a unified compact `follow_up_references` contract for non-executing post-result references
- runner, task diagnostics, orchestration detail/report, and workbench result surfaces expose the same sanitized follow-up reference shape
- follow-up references remain reference-only and do not auto-trigger undo/redo/replay/retry/recovery or alter planner, policy, executor, or execution semantics

8. `Memory-Aware User Response Contract V1`
- context now derives a unified explainability-only `user_response_context` contract that aggregates pre-execution context, post-execution summaries, follow-up references, planner hints, policy signals, and related-memory overviews
- runner, task diagnostics, orchestration detail/report, and workbench result/detail surfaces expose the same sanitized user-facing response shape
- the unified user response contract remains presentation-only and does not alter planner, policy, executor, execution, or recovery semantics

9. `Memory-Aware Response Modes And Rendering Semantics V1`
- the unified `user_response_context` now supports stable rendering modes: `concise`, `detailed`, `diagnostics`, and `handoff`
- runner, task diagnostics, orchestration detail/report, and workbench surfaces consume the same source contract and differ only by mode-aware rendering semantics
- rendering modes remain presentation-only and do not alter planner, policy, executor, execution, or recovery semantics

10. `Memory-Aware Interaction Affordances V1`
- context now derives a unified `interaction_affordances` contract for structured, explainable, non-executing follow-up interactions
- runner, task diagnostics, orchestration detail/report, and workbench surfaces expose the same sanitized affordance shape
- interaction affordances remain presentation-only and do not auto-trigger execution, recovery, recommendation, or changes to planner, policy, executor, or execution semantics

11. `Memory-Aware Command Templates V1`
- context now derives a unified `command_templates` contract for deterministic, shell-ready, reference-only follow-up commands
- runner, task diagnostics, orchestration detail/report, and workbench surfaces expose the same sanitized command template shape
- command templates remain presentation-only and do not auto-trigger execution, recovery, recommendation, or changes to planner, policy, executor, or execution semantics

12. `Memory-Aware Session Continuity Contract V1`
- context now derives a unified `session_continuity` contract for compact carry-forward state between turns
- runner, task diagnostics, orchestration detail/report, and workbench surfaces expose the same sanitized continuity shape
- session continuity remains explainability-only and does not auto-trigger execution, recovery, shell actions, or changes to planner, policy, executor, or execution semantics

13. `CLI Shell Handoff Contract And Stage Closure V1`
- context now derives a unified `shell_handoff_contract` contract that freezes the shell-facing boundary for the next major stage
- runner, task diagnostics, orchestration detail/report, and workbench surfaces expose the same sanitized shell handoff shape
- shell handoff remains presentation-only and does not implement the CLI shell itself or alter planner, policy, executor, execution, or recovery semantics

## Current Stage Status

Current active focus:

- `项目已完成（已通过最终全量测试与总体审查）`
- the full `用户级 CLI Shell 阶段` is complete and stage-review-cleared
- the final project-wide test pass and whole-project review are complete
- no active implementation stage remains in the current roadmap

Latest verified full-suite result in the current stage:

- `688` tests passing

## Current Review Blockers

There are no open major-stage blockers recorded at this moment.

## Important Recent Fixes

These are already fixed and should not regress:

1. Read-only commands now auto-execute
- `show`
- `list`
- `search`
- they should not require `--execute`

2. Legacy request-log compatibility is fixed
- old log entries with missing `policy_summary` or `plan_summary` must not break dashboards or metrics

3. `Show system dashboard` now returns real data
- not just a dry-run plan

4. Context execution contracts exist
- planner / policy / executor paths derive stable execution controls from context

5. Memory operational views exclude current in-flight request/task/run
- clean workspaces do not self-report unhealthy due to self-observation skew

6. System dashboard memory views are sanitized
- recent memory records shown through user-facing surfaces do not expose raw payloads

## Planned Roadmap After Current Stage

The current planned implementation roadmap is finished.

## What Is Not Yet Developed

Not yet completed as a major-stage outcome:

- optional `SQLite` memory backend, which is intentionally deferred for now

## Resume Checklist For Next Session

When development resumes, do this in order:

1. Read this file.
2. Run `git status --short`.
3. Confirm the current status is `项目已完成（已通过最终全量测试与总体审查）`.
4. Confirm the previous stage `用户级 CLI Shell 阶段` is stage-review-cleared and complete.
5. Treat the current implementation roadmap as complete.
6. Only resume development if a new product requirement is added.
7. Keep `SQLite` deferred and outside the active completion scope unless the storage decision changes later.
8. If new work starts, create a new roadmap section rather than reopening closed stages without cause.

## Current Project Position In One Sentence

The project has completed the full implementation roadmap, passed the final project-wide test pass and whole-project review, and only keeps `SQLite` as an explicitly deferred future option.
