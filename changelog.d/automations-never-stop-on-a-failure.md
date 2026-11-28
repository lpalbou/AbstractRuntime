### Changed

- **A failure never turns an automation off** (`automations/controller.py`, `automations/commands.py`; operator
  ruling 2026-11-28: "only a user decides when an automation is started, paused, stopped or archived"). Whatever goes
  wrong with one run (its workflow is not installed or not allowed, its inputs cannot be read, it cannot be prepared
  or started, its record is missing) fails THAT run with a plain reason (the technical text is kept beside it as
  `error_detail`), and the automation tries again at its next scheduled time, with no one having to do anything. A
  run whose workflow is missing no longer pauses the automation (`pause_cause` is gone).
- **An automation that stopped on an error comes back by itself** (`revive_dead_controller`,
  `recover_stopped_automations`). When its controller run ends failed (a crash, a fault of the computer), the host
  brings it back. What it was doing is shown: a run that had finished gets its real outcome, a run still going is
  followed to its end, a run that could not start is shown failed (`not_started`), and a run that was due when it
  died is recorded failed with its attention item. Its schedule is re-armed from the moment it died (an
  `automation.recovered` record), like after a downtime: a time missed meanwhile runs once when it is back (missed
  times coalesce; mail that arrived meanwhile is admitted), then its normal times; one that fails at every attempt
  tries once per scheduled time. One a person stopped (`cancel_run`), paused or archived stays so; a finished schedule
  ends. A run that cannot start because of the computer now reads "This run could not start because of a problem on
  this computer.", the technical text beside it.
