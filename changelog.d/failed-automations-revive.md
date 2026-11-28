### Fixed

- **A run whose workflow cannot be started fails that run, never the automation**
  (`automations/controller.py`, `core/runtime.py`). Three automations died on 2026-11-07 when the workflow
  version they pin was uninstalled: the dispatch effect failed ("Workflow '…@0.0.9:…' not found in registry")
  and took the whole controller down, leaving "Run #38 running" forever. The dispatch now opts into the
  runtime's one failure absorption (`_absorb_failure`), and `START_SUBWORKFLOW` types why a child could not
  start in the failed outcome's `error_details` (`start_failure`: `workflow_not_found`, `inputs_unresolvable`;
  hosts add `workflow_not_allowed`), which the absorbed result now carries as `details`. `record_outcome` decides
  from that code (the three are not retryable, so the reason is clean): the run fails ONCE, no retry, one
  attention item, with a reason a person can act on ("This run could not start: its workflow (…) is no longer
  installed. Edit the automation to choose a workflow that is installed."). When the workflow is not installed or
  not allowed, the same decision PAUSES the automation with the typed cause in its state (`pause_cause`: code,
  workflow, run, index, at), so it never fails every tick; resume clears it, nothing is auto-resumed. Unreadable
  inputs belong to that occurrence only: it stays active. A dispatch failure without a code (no registry, a store
  or identity error) is a host fault and still fails the controller loudly.

### Added

- **A failed automation can be edited and turned back on** (`automations/commands.py`). `automation.revise`
  and `automation.resume` are accepted when the controller ended abnormally (status `failed`, a cancelled
  controller included). Resume re-arms the trigger from the moment of the resume (no past run is made up),
  closes the occurrence the controller died on as `failed` with its real reason, quietly (no attention item:
  nobody is notified or mailed about a weeks-old run), and revives the controller at `read_definition` (the
  unarchive revival, generalized), so a revision made while failed applies. A retried old resume command id
  never revives an automation that failed again later (each resume revives at most once:
  `revived_by_command`). A failed automation with nothing left to run is refused: an exhausted schedule, or a
  one-shot whose only occurrence is the stranded one (running it again would make up a past run). New helpers
  for hosts: `resumable(run)` and `stopped_facts(run, workflow_registry=, run_store=)` (typed facts: when it
  stopped, the run it was starting, a typed cause, the raw error as `detail`; hosts word them). The closed run's
  `error` is plain ("This run did not start because the automation stopped.") and the controller's error is kept
  verbatim as `error_detail`.
- **An occurrence row carries its own `task`** (`automations/service.py`, `list_occurrences` and
  `latest_occurrence`): the task as the person wrote it for that run (the definition's prompt at the revision the
  run was admitted under, so a later edit does not rewrite older runs; `""` when the target takes no prompt).
  `user_turn` is unchanged (the framed input: the trigger line, then the task).
- **A stopped automation never shows the run it died on as running** (`automations/service.py`). When the
  controller is failed/cancelled and its pending occurrence's run was never created, `list_occurrences` and
  `latest_occurrence` serve that occurrence as `status: failed`, `not_started: true`, `error` = a plain sentence, `error_detail` = the
  controller's own error, `finished_at` = when its last record was decided. Derived at read time; nothing is
  written (`stranded_occurrence_index`).
- **`automation.completed` records a failed occurrence's reason as `error`**, and occurrence rows
  (`list_occurrences`, `latest_occurrence`) carry it.
