"""AbstractRuntime test bootstrap for a multi-repo workspace checkout.

Why this exists:
- In this workspace, sibling projects live under a shared parent directory
  (e.g. `abstractcore/`, `abstractruntime/`, ...).
- When tests are invoked from the workspace root, Python's default `sys.path`
  includes the CWD (""), which makes directories like `abstractcore/` appear as
  namespace packages (PEP 420) and *shadow* the actual installable package
  located at `abstractcore/abstractcore/`.

This breaks imports for the AbstractRuntime↔AbstractCore integration, e.g.:
`from abstractcore import create_llm`.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _prepend_sys_path(path: Path) -> None:
    p = str(path)
    if p and p not in sys.path:
        sys.path.insert(0, p)


HERE = Path(__file__).resolve()
ABSTRACTRUNTIME_ROOT = HERE.parents[1]  # .../abstractruntime
MONOREPO_ROOT = HERE.parents[2]  # .../abstractframework

# Ensure `abstractcore` resolves to .../abstractcore/abstractcore (has __init__.py)
_prepend_sys_path(MONOREPO_ROOT / "abstractcore")

# Ensure `abstractflow` resolves to .../abstractflow/abstractflow (has __init__.py)
_prepend_sys_path(MONOREPO_ROOT / "abstractflow")

# Ensure `abstractruntime` resolves to .../abstractruntime/src/abstractruntime (src-layout)
_prepend_sys_path(ABSTRACTRUNTIME_ROOT / "src")

# Keep sibling src-layout packages stable as well.
_prepend_sys_path(MONOREPO_ROOT / "abstractagent" / "src")
_prepend_sys_path(MONOREPO_ROOT / "abstractmemory" / "src")
_prepend_sys_path(MONOREPO_ROOT / "abstractsemantics" / "src")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _hermetic_host_residency_sweep(monkeypatch: pytest.MonkeyPatch):
    """Local residency listings merge core's live model-server sweep. This
    host may run real local servers (Ollama/LM Studio), whose resident models
    would leak into hermetic residency assertions. Sweep-merge tests
    monkeypatch their own fakes on top."""
    from abstractruntime.integrations.abstractcore import llm_client

    monkeypatch.setattr(llm_client, "_sweep_host_loaded_models", lambda: [])
    yield


# --- the automation list card invariant (2026-12-12) ------------------------------------------
# After EVERY automation decision of the automation tests, the newest occurrence's card derived
# from the controller's own state (`service._card_from_state`) equals the card derived from its
# ledger (`latest_occurrence`), whenever the state can say it. A decision that changes the newest
# occurrence without keeping `pending_occurrence` / `last_outcome` in step fails the test.

@pytest.fixture(autouse=True)
def _automation_card_invariant(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    if not request.node.module.__name__.split(".")[-1].startswith(("test_automation", "test_attention")):
        yield
        return
    import types

    from abstractruntime.automations import commands as K, controller as C, ledger as L, service as S

    real = L.commit_decision

    def checked(run, *a, **kw):
        out = real(run, *a, **kw)
        card = S._card_from_state(run)
        if card is not S.CARD_NOT_IN_STATE:
            rt = types.SimpleNamespace(run_store=kw["run_store"], ledger_store=kw["ledger_store"], artifact_store=None, workflow_registry=None)
            want = S.occurrence_card(S.latest_occurrence(rt, str(run.run_id), user_turn=False))
            assert card == want, f"after {kw.get('name')}: the state's card {card} differs from the ledger's {want}"
        return out

    for mod in (L, C, K, S):
        if getattr(mod, "commit_decision", None) is real:
            monkeypatch.setattr(mod, "commit_decision", checked)
    yield
