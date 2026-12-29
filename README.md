# Deep RL under intensive updates

Course project for CMPUT 655 (Reinforcement Learning), University of Alberta.

The project looks at how stable deep reinforcement learning agents stay when they are trained with many gradient updates per environment step, and how far different stabilization strategies help. Experiments run on continuous-control tasks from the DeepMind Control Suite, in JAX, with several seeds trained in parallel on one GPU.

## Setup

Needs Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with CUDA 12.

```bash
uv sync
source .venv/bin/activate
```

Runs are logged to Weights & Biases. Either log in or keep the logs on disk:

```bash
wandb login                  # stores your own key outside the repo
export WANDB_MODE=offline    # or skip the login and log locally
```

The W&B `entity` and `project` are set in `main()` in `src/train_parallel.py`. Change them to your own to log online.

## Run

Run everything from the repository root.

```bash
# one configuration: <method> <environment> <updates per step>
bash scripts/run_experiment.sh spectral quadruped-run 32

# list the full grid (4 environments x 3 update ratios x 3 methods)
python scripts/generate_commands.py > experiment_list.txt
```

| Argument | Values |
|---|---|
| method | `baseline`, `resets`, `spectral` |
| environment | `walker-walk`, `cheetah-run`, `quadruped-run`, `humanoid-run` |
| updates per step | `16`, `32`, `64` |

Extra flags are passed to `src/train_parallel.py`. For a quick check that the install works:

```bash
WANDB_MODE=offline bash scripts/run_experiment.sh baseline walker-walk 2 \
  --num_seeds=1 --start_training=300 --max_steps=1000 --eval_interval=500 \
  --eval_episodes=1 --replay_buffer_size=5000
```

Evaluation returns are written to `SAC/<environment>_<updates per step>/<settings>/<seed>.txt`, one `step return` pair per line.

## Layout

```
configs/                 default agent hyperparameters
scripts/                 run one configuration, or list the full grid
src/train_parallel.py    training entry point (DeepMind Control)
src/train_parallel_mw.py training entry point (Meta-World, needs the metaworld package)
src/jaxrl/agents/        agent, actor, critic and temperature updates
src/jaxrl/networks/      network definitions and regularizers
src/jaxrl/datasets/      replay buffers
src/jaxrl/wrappers/      environment wrappers
```

## Credits

- Yassmin Abdelaziz, Juan Tzintzun and Arghasree Banerjee worked on the shared course codebase.
- The original training code was provided by Martha White and Alex Lewandowski. The project builds on Lewandowski et al., *Learning Continually by Spectral Regularization* ([arXiv:2406.06811](https://arxiv.org/abs/2406.06811)).

No license is included, because the original code belongs to its authors.
