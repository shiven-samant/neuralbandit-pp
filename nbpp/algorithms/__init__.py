"""bandit policies behind one act/update interface."""
from nbpp.algorithms.base import Policy
from nbpp.algorithms.linucb import LinUCB
from nbpp.algorithms.nb3 import NeuralBandit3
from nbpp.algorithms.uniform import UniformRandom

## every config names its policy by one of these keys
REGISTRY = {"uniform": UniformRandom, "linucb": LinUCB, "nb3": NeuralBandit3}

__all__ = ["Policy", "UniformRandom", "LinUCB", "NeuralBandit3", "REGISTRY"]
