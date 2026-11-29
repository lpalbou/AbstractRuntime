### Fixed

- **Two runs of the same workflow no longer read each other's data** (`visualflow_compiler/flow.py`,
  `compiler.py`, `visual/executor.py`, `adapters/`). A compiled workflow is one object for all of its runs,
  and it kept on itself what the run in progress had worked out: each node's output, the run's variables as
  Get Variable, String Template and pin expressions read them, and the list of pure nodes being resolved. A
  host that ticks several runs of one workflow at the same moment on different threads (the gateway does, on
  four) could therefore finish a run with another run's node outputs or variables, or end it with a false
  `Data edge cycle detected at '<node>'`. With enough work in pure nodes, almost every run was affected. An
  Agent node coming back with its answer could also write it into the node outputs of another run.
  Now each run has its own data (`RunData`), held by the run in memory and handed to every node function as
  an argument; it is rebuilt from the run's saved state whenever the run is loaded again, which is what
  already happened after a restart. There is no "run in progress" on the compiled workflow any more.
- **A workflow's fixed values are not shared between runs** (`visual/executor.py`). The value of a Literal
  JSON or Literal Array node, a schema configured on an Edit JSON Schema node, the default of a variable
  declaration, an Ask User node's question policy, and an LLM Call node's configured output request and tool
  specs belong to the compiled workflow, and a run (or the effect it asked for) was handed that very object.
  A run that changed it in place (Set Variable on a path inside it such as `state.who`, a Code node appending
  to it, a host stamping the effect payload it received) changed it for every later run of the workflow, in
  every runtime sharing the compiled workflow; with the in-memory store it even changed the output of a run
  that had already completed, and a changed question policy made the next run's Ask User fail. A run now
  gets its own copy of such a value when it is a list or an object, copied all the way down. Text, numbers
  and booleans are handed as before.
- **A node that fails reports its own failure** (`visual/executor.py`, `compiler.py`). When a node raised
  before it executed (one of its inputs could not be resolved), the run's output and the node's saved record
  were built from the record that node had produced the last time it executed, in this run or in any earlier
  run of the workflow in the same process: a run that failed could end with `success: true` and another run's
  values next to its `error`. Now the record is that failure's own: a Code node that raises saves its record
  of the failure (no result, the error, how it executed), any other failure saves
  `{error, success: false, node}`.
- **A Code node's execution record names the permission mode of its own run** (`visual/executor.py`). When the
  mode comes from a pin and two runs executed the same Code node at the same moment, the record of one could
  show the mode of the other.

### Changed

- **A compiled workflow holds nothing of a run** (`visualflow_compiler/`). After it is compiled, a run
  changes nothing in it, with one exception that does not depend on the run: a Code node's source is compiled
  for a permission mode the first time a run asks for that mode. For code that reaches into the compiler:
  `flow._node_outputs`, `flow._run_vars` and `flow._active_run_id` are gone; a run's node outputs are
  `flow.run_data(run).node_outputs` (also what `_sync_effect_results_to_node_outputs(run, flow)` returns);
  the node functions of a visual flow (`flow.nodes[id].handler`) are called `(input_data, run_data)`; and
  `flow.resolves_data_edges` says whether a flow is a visual one. No AbstractFramework host used the removed
  attributes. A pin default or a configured value that cannot be copied now raises where it is read; before,
  the one object was handed to every run without a word.
