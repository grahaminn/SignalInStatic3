# SignalFromNoise3

Why does PPO struggle on FrozenLake even when the ice is deterministic? I’m investigating how often the agent encounters a reward and how much it learns from each successful crossing.

## Setup

This project uses the local SignalInStatic2 package. Keep both directories side by side. The Part 2 checkout needs its packaging file and PPO module. The public Part 2 revision at the time of setup lacks these files.

From this directory, run the following commands in a Python 3.10+ virtual environment.

```sh
python -m pip install -r requirements.txt
python -c "from PPO import PPOAgent; from DQN import DQNAgent"
```
