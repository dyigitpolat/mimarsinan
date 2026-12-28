"""compilagent as an agentic repair layer of the toolchain, with the toolchain's own checks as verifiers.

A repair candidate is a Python module defining ``rewrite(model) -> nn.Module``. The ``mimarsinan_source`` backend
checks it in its own process (``sandbox``, ``worker``) against gates that wrap the toolchain's checks: an edit lint,
equality with the ORIGINAL model at two weight draws, the conversion test unchanged, the converted program against the
original's outputs, the host MAC share under a cap and, for the deployability mode, the chip's mapping verdict.
compilagent's archetype harnesses drive the episode (``modes.HarnessConfig``) through the repair codec (``codec``).
"""
