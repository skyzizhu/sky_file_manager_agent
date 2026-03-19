# Agent Architecture

## 1. Project Goal And Current Stage

This project is evolving from a folder CRUD demo into a file manager agent.

Confirmed product boundary:

- File CRUD
- Directory CRUD
- Batch operations
- Copy and move
- Content editing
- Search and filtering
- Trash and undo
- Multi-step tasks
- Model-driven planner
- Two-model compatibility first, then multi-model expansion

Current repository stage:

- The repository already has a thin but real agent loop.
- Model-driven understanding is implemented and has been validated with GLM.
- A provider-agnostic planner v1 is implemented.
- Execution now supports both folder and file actions, including trash-backed delete and undo.
- Batch operations v1 are now implemented for homogeneous `batch delete` and `batch move`.
- Batch planning materializes an explicit target list before execution, and policy validates the set before any item runs.
- Multi-step planner v1 now supports exactly two step-based flows: `search_then_move` and `search_then_delete`.

This means the repository is no longer just a folder demo, but it is still an early-stage scaffold for the full file manager agent.

## 2. Current Effective Architecture

The current codebase already forms this chain:

`input -> understanding -> planner -> policy -> executor -> core`

With two horizontal layers:

- `model adapter`
- `config`

## 3. Current Implemented Layers

### 3.1 Input Layer

File: `folder_agent/input_layer.py`

Responsibilities:

- Read raw user input from argv, stdin, or prompt
- Normalize text
- Attach request metadata
- Resolve `cwd`

Status:

- Implemented
- Cleanly separated
- Should remain thin and deterministic

### 3.2 Understanding Layer

Files:

- `folder_agent/intents.py`
- `folder_agent/understanding.py`

Responsibilities:

- Parse natural-language requests into structured intent
- Support rule-based understanding as fallback
- Prefer model-based understanding when configured
- Emit diagnostics for model fallback and provider issues

Current structured result:

- `action`
- `resource_type`
- `target`
- `new_target`
- `filters`
- `flow_type`
- `batch_action`
- `batch_targets`
- `content`
- `edit_mode`
- `confidence`
- `reason`

Status:

- Implemented
- Rule-based fallback exists
- Model-based understanding exists
- GLM real integration has been verified
- flow understanding exists for the two supported search-driven templates

### 3.3 Model Adapter Layer

Files:

- `folder_agent/model_config.py`
- `folder_agent/model_adapter.py`

Responsibilities:

- Load provider configuration from environment variables
- Normalize provider differences
- Adapt OpenAI-compatible and Claude-compatible APIs
- Parse provider responses into one intent shape

Current supported providers:

- `openai`
- `claude`
- `qwen`
- `glm_openai_compatible`
- `glm_claude_compatible`

Current realities:

- `glm_openai_compatible` has been tested successfully
- `qwen` currently reuses OpenAI-compatible transport
- `openai` and `claude` adapters are implemented and unit-tested
- Provider behavior is isolated from planner and execution
- Batch understanding is also provider-agnostic and returns the same intent shape

### 3.4 Planner Layer

File: `folder_agent/planner.py`

Responsibilities:

- Convert understanding output into a stable plan schema
- Mark risk level
- Mark confirmation requirements
- Produce plan data independent of any model provider

Current planner objects:

- `PlannerOutput`
- `PlanStep`

Current planner fields include:

- `plan_version`
- `planner_source`
- `action`
- `resource_type`
- `flow_type`
- `steps`
- `risk_level`
- `requires_confirmation`
- `dry_run`
- `summary`
- `is_multi_step`

Status:

- Implemented
- Provider-agnostic
- Supports single-step actions plus two-step `search_then_move` / `search_then_delete`
- Batch requests still materialize a concrete `target_list`
- Multi-step plans bind step 1 output and let step 2 consume it via `targets_from`
- Designed to expand into multi-step planning later

### 3.5 Runner / Orchestration Layer

File: `folder_agent/runner.py`

Responsibilities:

- Collect input
- Call understanding service
- Call planner
- Call policy
- Adapt the normalized execution step into current execution path
- Return structured JSON

Status:

- Implemented
- Still contains temporary execution adaptation logic
- Uses provider-agnostic planner and policy outputs

### 3.6 Core Execution Layer

File: `folder_core/operations.py`

Responsibilities:

- Resolve base path
- Validate folder names
- Execute real file and folder operations
- Persist trash journal entries and grouped undo metadata
- Return structured filesystem results

Current real operations:

- `create_folder`
- `list_folders`
- `show_folder`
- `rename_folder`
- `delete_folder`
- `create_file`
- `list_files`
- `show_file`
- `rename_file`
- `delete_file`
- `copy_*` and `move_*`
- `search_*`
- `edit_file_content`
- `undo_last_task`

Status:

- Implemented for both files and folders
- This is the only layer that mutates the filesystem today
- Supports grouped trash-backed delete/undo for batch delete v1

### 3.7 Deterministic CLI Layer

File: `folder_cli/cli.py`

Responsibilities:

- Provide direct deterministic folder commands
- Reuse `folder_core.operations`

Status:

- Implemented
- Useful as deterministic baseline and regression surface
- Still folder-only

## 4. Current Runtime Flow

Current request flow is:

1. Read and normalize input in `folder_agent/input_layer.py`
2. Build `AgentInput`
3. Call `UnderstandingService`
4. Prefer model understanding when configured
5. Fall back safely to rule-based understanding on model failure
6. Produce `AgentIntent`
7. Call planner to produce `PlannerOutput`
8. Adapt the first `PlanStep` to the current execution path
9. Apply dry-run and confirmation behavior
10. Dispatch to `folder_core.operations`
11. Return structured JSON response

Important limitation:

- The runtime is still effectively one request -> one intent -> one step -> one execution path.
- Multi-step execution is not implemented yet even though the planner schema now leaves room for it.

## 5. What Is Actually Working Today

The smallest real supported range today is:

- Natural-language single-step folder CRUD
- Dry-run by default
- Explicit confirmation for risky folder actions
- Model-driven understanding with safe fallback
- Structured planner output
- Structured JSON response

This is already working:

- `input_layer`
- Rule-based understanding
- Model-based understanding
- Unified provider configuration
- Provider-agnostic planner v1
- Folder execution core
- CLI folder CRUD

## 6. What Is Confirmed But Not Implemented Yet

The following are confirmed scope, but not complete yet:

- File CRUD execution
- Batch operations
- Copy and move
- Content editing
- Search and filtering
- Trash
- Undo
- Multi-step task execution
- Model-driven multi-step planner
- Dedicated policy layer
- Dedicated executor layer
- Task-level compensation and rollback
- Stable structured request schema beyond current intent shape
- Dual-model runtime switching behavior in real workflows
- Capability-based routing between different model providers
- Full observability and audit pipeline

## 7. Safety And Failure Boundaries

These are mandatory design constraints, not optional improvements.

### 7.1 Input Risks

- Empty input
- Oversized input
- Encoding issues
- Missing required context
- Contradictory requests
- Blocking prompt behavior in non-interactive environments

Primary owner:

- `input`
- `understanding`

### 7.2 Understanding Risks

- Unknown intent
- Mixed intents in one request
- Wrong resource-type inference
- Wrong target extraction
- Wrong parsing of future copy/move/search/edit arguments
- Low-confidence model output

Primary owner:

- `understanding`
- `planner`

### 7.3 Model And Network Risks

- Model request failure
- Network failure
- Timeout
- Rate limit
- Invalid credentials
- Endpoint misconfiguration
- Invalid parameters
- Non-JSON response
- Schema mismatch
- Provider capability mismatch

Primary owner:

- `model adapter`
- `config`
- `understanding`

### 7.4 Policy Risks

- Dangerous delete, rename, overwrite
- Large-scope batch operations
- Path escape
- Symlink escape
- Unsafe content overwrite
- Continuing later steps after earlier high-risk failure

Primary owner:

- `policy`

### 7.5 Execution And Core Risks

- Missing files or directories
- File/directory type mismatch
- Permission denied
- Read-only filesystem
- File locks
- Partial success
- Non-idempotent retries
- Cross-device move failure
- Large file resource pressure
- Encoding issues during edit
- Search recursion and symlink loops
- Trash restore conflicts

Primary owner:

- `executor`
- `core`

### 7.6 Cross-Cutting Risks

- Missing request or task identifiers
- Missing logs or audit trail
- Sensitive data leakage in logs
- Inconsistent error mapping
- Missing metrics and alerts

Primary owner:

- `executor`
- `model adapter`
- `config`
- shared observability utilities

## 8. Current Minimum Supported Layering

The current minimum supported agent layering is:

1. `input`
2. `understanding`
3. `planner`
4. `runner adapter`
5. `core`

Horizontal support layers already exist:

- `model adapter`
- `config`

Layers not yet independently implemented:

- `policy`
- `executor`

This is the current smallest real agent shape in the repository.

## 9. Recommended Target Layering

The recommended long-term layering remains:

1. `input`
2. `understanding`
3. `planner`
4. `policy`
5. `executor`
6. `core`
7. `model adapter`
8. `config`

Design rules:

- `input` stays deterministic
- `understanding` normalizes user intent
- `planner` creates step-based plans
- `policy` must stay separate so model output cannot bypass safety
- `executor` owns task state, idempotency, and compensation
- `core` is the only filesystem mutation layer
- `model adapter` isolates provider APIs and capability differences
- `config` validates runtime and provider configuration early

## 10. Recommended Evolution Path

Recommended next path:

### Step 1: Add A Dedicated Policy Layer

- Move confirmation rules out of runner glue
- Centralize dangerous action checks
- Prepare for batch limits, overwrite checks, and path safety

### Step 2: Expand Core Beyond Folder-Only Operations

- Add file operations
- Keep result contracts consistent
- Resolve the current mismatch where understanding supports `file` but execution does not

### Step 3: Add A Dedicated Executor Layer

- Move execution adaptation out of `runner.py`
- Let executor consume `PlanStep`
- Prepare task-level result aggregation

### Step 4: Introduce A Richer Structured Request Layer

- Move beyond the current simple intent shape
- Add future support for:
  - batch targets
  - copy/move source and destination
  - search filters
  - content payloads

### Step 5: Expand Capabilities In Controlled Order

Recommended order:

1. File CRUD
2. Copy and move
3. Search and filtering
4. Content editing
5. Batch operations
6. Trash
7. Undo
8. Multi-step execution
9. Richer model-driven planning

### Step 6: Strengthen Multi-Model Runtime Behavior

- Validate at least two real providers in runtime
- Add capability descriptors
- Add parameter validation and model fallback strategy
- Keep provider details out of planner and execution

## 11. Active Decision Record

These decisions are part of active project memory:

- This project is a file manager agent, not a folder-only demo.
- The confirmed scope includes CRUD, batch work, copy/move, content editing, search/filtering, trash/undo, multi-step tasks, and model-driven planning.
- The architecture should stay minimal and layered, not heavyweight.
- Two-model compatibility is the first target, then multi-model expansion.
- Extreme and failure scenarios are mandatory design inputs.
- Safety boundaries must never depend only on model behavior.
- Planner output must remain provider-agnostic.
- GLM is the first real validated provider, but the architecture must not become GLM-specific.

## 12. Maintenance Rule

This file is the stable memory anchor for architecture work.

Whenever the repository changes, update this document while preserving the distinction between:

- current implemented reality
- confirmed product boundary
- recommended target architecture

Do not collapse those three states into one.
