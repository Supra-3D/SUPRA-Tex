# Sprint deployment adapters

`adapters.py` is the deployment integration boundary. Callers pass validated
`InferenceOptions`; resolutions and sampler steps belong to each call rather than
module globals. The service scheduler remains unchanged.

The helper files came from the reviewed Sprint/SUPRA experiment snapshot on
2026-11-15. `provenance.json` records the **original imported bytes**, before local
integration changes. The installation receipt records hashes of the final files.
Keep `SPRINT3D_LICENSE` and `SPRINT3D_NOTICE` with redistributed code.

Local changes include package-relative imports, an explicitly supplied sparse
tensor class, handling inference tensors without version counters, and scoped
adapter contexts. No experiment bootstrap or dynamic source-text replacement is
required. Model conditioning caches end with each case; only content-independent
projection grids may persist, keyed by resolution and device.

The optional CuMesh extension is private to `deployment/native_site`; its source
patches and third-party licenses are in `deployment/sprint_native`. The original
environment's CuMesh installation is preserved. Import failure selects the stock
simplifier and emits a `SPRINT_AUDIT` record. GPU UV and texture filling can change
the exported mesh/atlas; they are not byte-equivalent substitutions.

SS CUDA Graph is used only without CPU offload. The deployment's geometry policy
uses offload, so the validated path uses eager execution with scoped K/V caching.
Do not describe the untested graph branch as a measured speedup.
