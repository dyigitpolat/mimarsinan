"""AgentEvolve 1.0 (the ``agent_evolve`` package) as a search backend, over a space of typed value ladders.

``space`` declares the ladders and builds their cards from the config registry; ``optimizer`` bridges the toolchain's
``SearchProblem`` to the package's entry point ``optimize(stack="v100")``, which ``runner`` calls in the package's own
environment. ``toolchain_space`` builds the ladders of a run's ``SearchSpaceDescription`` and the codec between a
ladder point and the joint problem's structured candidate. The older in-house loop stays as the backend ``agent_evolve_legacy`` for the records it produced.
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
from mimarsinan.search.optimizers.agent_evolve_package.toolchain_space import (
    LadderCodec,
    LadderProblem,
    typed_space_from_description,
)

__all__ = ["AgentEvolvePackageOptimizer", "BridgeError", "Ladder", "LadderCodec", "LadderProblem", "ObjectiveCard",
           "TypedSpace", "ladder_from_registry", "registry_card", "typed_space_from_description"]
