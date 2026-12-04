"""Three-GPU resident inference service.

``serve.py`` at the repository root starts three processes, one per GPU:

- ``stage_worker --stage geometry``: Pixal3D geometry (and overlapped mesh export).
- ``stage_worker --stage qwen``: Qwen-Image material prediction.
- ``api``: background removal, MoGe camera, material completion, GLB export, and
  the public ``/generate`` and ``/health`` endpoints.

Every model is loaded once at startup; requests only run inference.
"""
