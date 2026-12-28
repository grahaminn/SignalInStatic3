"""Fixed-rate Huber DQN with Double DQN targets."""

from DoubleHuberAdaptiveDQN import DoubleHuberAdaptiveNetwork
from FixedHuberDQN import FixedHuberAgent, FixedHuberNetwork


class DoubleFixedHuberNetwork(FixedHuberNetwork):
    next_values = DoubleHuberAdaptiveNetwork.next_values


class DoubleFixedHuberAgent(FixedHuberAgent):
    network_type = DoubleFixedHuberNetwork
