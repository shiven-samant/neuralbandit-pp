"""bandit policies. planned: nb1, nb2, nb3, nb3pp, banditron, linucb, cts, single_modern."""
from nbpp.algorithms.base import Policy
from nbpp.algorithms.uniform import UniformRandom

## every config names its policy by one of these keys
REGISTRY = {"uniform": UniformRandom}

__all__ = ["Policy", "UniformRandom", "REGISTRY"]
