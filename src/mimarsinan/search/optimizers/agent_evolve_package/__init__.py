"""AgentEvolve 1.0 (the ``agent_evolve`` package) as a search backend, over a space of typed value ladders.

``space`` declares the ladders and builds their cards from the config registry; ``optimizer`` bridges the toolchain's
``SearchProblem`` to the package's entry point ``optimize(stack="v100")``, which ``runner`` calls in the package's own
environment. ``toolchain_space`` builds the ladders of a run's ``SearchSpaceDescription``, ``ladder_codec`` maps a
ladder point to the joint problem's structured candidate, and ``toolchain_optimizer`` is the catalogue's
``agent_evolve`` backend. The older in-house loop stays as the backend ``agent_evolve_legacy`` for the records it produced.
"""

from mimarsinan.search.optimizers.agent_evolve_package.optimizer import (
    AgentEvolvePackageOptimizer,
    BridgeError,
)
from mimarsinan.search.optimizers.agent_evolve_package.space import (
    Ladder,
    ObjectiveCard,
    TypedSpace,
    ladder_from_registry,
    registry_card,
)
from mimarsinan.search.optimizers.agent_evolve_package.ladder_codec import LadderCodec, LadderProblem
from mimarsinan.search.optimizers.agent_evolve_package.toolchain_space import typed_space_from_description

__all__ = ["AgentEvolvePackageOptimizer", "BridgeError", "Ladder", "LadderCodec", "LadderProblem", "ObjectiveCard",
           "TypedSpace", "ladder_from_registry", "registry_card", "typed_space_from_description"]
