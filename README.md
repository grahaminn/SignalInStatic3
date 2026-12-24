# SignalInStatic3

Why does PPO struggle on FrozenLake even when the ice is deterministic? I’m investigating how often the agent encounters a reward and how much it learns from each successful crossing.

## Setup

This project uses the local SignalInStatic2 package. Keep both directories side by side. This repository contains [PPO.py](PPO.py) and [PPOReplay.py](PPOReplay.py). Both use the shared agent and environment code from Part 2.

From this directory, run the following commands in a Python 3.10+ virtual environment.

```sh
python -m pip install -r requirements.txt
python -c "from PPO import PPOAgent; from PPOReplay import PPOReplayAgent"
```
