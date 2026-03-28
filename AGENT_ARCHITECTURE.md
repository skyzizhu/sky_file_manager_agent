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

`Context / Memory Integration 阶段`

The previous major stage `Memory Layer 阶段` is now review-cleared and should be treated as complete.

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

## Current Stage Status

Current active focus:

- `Context / Memory Integration 阶段`
- latest completed and review-cleared slice: `Memory-Aware Interaction Affordances V1`
- next slice should be planned and implemented from this point

Latest verified full-suite result in the current stage:

- `683` tests passing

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

Once `Context / Memory Integration 阶段` is fully cleared, continue in this order:

1. `用户级 CLI Shell 阶段`
- build a dedicated user-facing CLI shell separate from the core runtime scripts
- support natural-language CLI requests through a stable shell boundary
- keep the CLI layer distinct from internal runtime entrypoints and internal module scripts

2. `SQLite` upgrade
- currently deferred by explicit product decision
- do not start this unless the storage decision changes later

## What Is Not Yet Developed

Not yet completed as a major-stage outcome:

- full `Context / Memory Integration` stage
- dedicated user-facing CLI shell stage
- optional `SQLite` memory backend, which is intentionally deferred for now

## Resume Checklist For Next Session

When development resumes, do this in order:

1. Read this file.
2. Run `git status --short`.
3. Confirm the current stage is `Context / Memory Integration 阶段`.
4. Confirm the latest completed slice is `Memory-Aware Interaction Affordances V1`.
5. Ask the planning agent for the next conservative integration slice.
6. Have the coding agent implement that slice.
7. Have the review agent test and review the completed slice.
8. Update this document again before moving to the next slice.

## Current Project Position In One Sentence

The project already has completed Context and Memory layers; the active work now is conservative `Context / Memory Integration`, after which the next planned major stage is a dedicated user-facing CLI shell separate from the core runtime.
