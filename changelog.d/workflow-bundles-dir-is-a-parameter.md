### Changed

- **The bundles folder is a parameter, never an environment variable** (`workflow_bundle/registry.py`).
  `default_workflow_bundles_dir()` no longer reads `ABSTRACTFRAMEWORK_WORKFLOWS_DIR`, `ABSTRACTFLOW_PUBLISH_DIR` or
  `ABSTRACTFLOW_FLOWS_DIR` (breaking for anyone who set them): pass the folder as `WorkflowBundleRegistry(bundles_dir=...)`.
  Without one, a registry still uses `./flows/bundles/` when it exists, else `~/.abstractframework/workflows/`.
