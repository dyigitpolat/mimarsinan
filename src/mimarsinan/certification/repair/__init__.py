"""The repair checker: a model-rewrite candidate against the toolchain's own checks, in its own process.

``worker`` builds the target and its trusted reference before any candidate code runs, lints and imports the
candidate, and answers every gate in words (equality with the ORIGINAL model at two weight draws, the conversion test
unchanged, the converted program against the original's outputs, the host MAC share, the chip's mapping verdict).
``lint`` confines a candidate's edits; ``targets`` builds a target model by its builder at random weights.
"""
