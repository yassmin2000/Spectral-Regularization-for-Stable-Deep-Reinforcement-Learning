import os

from jaxrl.inspection_utils import calculate_dormant_neurons

os.environ["MUJOCO_GL"] = "egl"

import random
import numpy as np
import tqdm
from absl import app, flags
from ml_collections import config_flags

from jaxrl.agents import SACLearner
from jaxrl.datasets import ParallelReplayBuffer
from jaxrl.evaluation import evaluate_validate, prefill_buffer
from jaxrl.utils import make_env
import copy
import pickle
import wandb
import logging
import tensorflow_probability.substrates.numpy as tfp


FLAGS = flags.FLAGS

## DO NOT TOUCH
flags.DEFINE_string("exp", "", "Experiment description (not actually used).")
flags.DEFINE_string("suffix", "", "Experiment name suffix.")
flags.DEFINE_string("save_dir", "./tmp/", "Tensorboard logging dir.")
flags.DEFINE_string("algo_name", "SAC", "Tensorboard logging dir.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_integer("eval_episodes", 5, "Number of episodes used for evaluation.")
flags.DEFINE_integer("log_interval", 2500, "Logging interval.")
flags.DEFINE_integer("eval_interval", 10000, "Eval interval.")
flags.DEFINE_integer("batch_size", 256, "Mini batch size.")
flags.DEFINE_integer("checkpoint_freq", int(3e6), "Frequency at which to save agent and buffer.")
flags.DEFINE_integer("max_steps", int(1e6), "Number of training steps.")
flags.DEFINE_integer("replay_buffer_size", int(1e6), "Number of training steps.")
flags.DEFINE_integer("start_training", int(10000), "Number of training steps to start training.")
flags.DEFINE_integer("action_repeat", int(1), "Number of training steps to start training.")
flags.DEFINE_boolean("tqdm", False, "Use tqdm progress bar.")
flags.DEFINE_boolean("anneal_target_beta", False, "Use tqdm bar.")
flags.DEFINE_boolean("start_from_scratch", True, "Avoid loading checkpoints.")
flags.DEFINE_integer("num_seeds", 3, "Number of parallel seeds to run.")
##

### TYM RUSZAMY
flags.DEFINE_integer("critic_regularization", 0, "0 - None; 1 - CDQL; 2 - TOP; 3 - GPL")
flags.DEFINE_integer("network_regularization", 0, "0 - None; 1 - LayerNorm; 2 - SpectralNorm; 3 - WeightDecay; 4 - SpectralRegularization; 5 - SpectralRegularization + LayerNorm")
flags.DEFINE_integer("plasticity_regularization", 0, "0 - None; 1 - Resets; 2 - ReDo TODO; 3 - CRelu, 4-SAM")

flags.DEFINE_integer("updates_per_step", 16, "Number of updates per step.")
flags.DEFINE_string("env_name", "dog-run", "Environment name.")

flags.DEFINE_float('dormant_thre', 0, "Dormant neuron threshold")
flags.DEFINE_integer('dormant_calc_every', 2500, "How often calculate dormant neurons")

flags.DEFINE_float('reg_strength', 0, "Regularization (spectral or L2) strength")
flags.DEFINE_integer('actor_network', 0, "0 - None; 1 - SpectralRegularization")

flags.DEFINE_list('hidden_dims',[512,512],"hidden dimenstions")

config_flags.DEFINE_config_file(
    "config", "configs/sac_default.py", "File path to the training hyperparameter configuration.", lock_config=False
)

flags.DEFINE_list('reset_list',None,"List of reset timesteps")

def log_multiple_seeds_to_wandb(step, infos, suffix: str = ""):
    dict_to_log = {"timestep": step}
    for info_key in infos:
        for seed, value in enumerate(infos[info_key]):
            dict_to_log[f"seed{seed}/{info_key}{suffix}"] = value
    wandb.log(dict_to_log, step=step)


def evaluate_if_time_to(i, agent, validation_buffer, eval_env, eval_returns, info, seeds, save_dir):
    if i % FLAGS.eval_interval == 0:
        if i < FLAGS.start_training:
            eval_stats = {"return": np.zeros(eval_env.num_envs)}
        else:
            eval_stats, validation_buffer = evaluate_validate(
                agent, validation_buffer, eval_env, FLAGS.eval_episodes, episode_length=1000 // FLAGS.action_repeat
            )
        for j, seed in enumerate(seeds):
            eval_returns[j].append((i, eval_stats["return"][j]))
            np.savetxt(os.path.join(save_dir, f"{seed}.txt"), eval_returns[j], fmt=["%d", "%.1f"])
        log_multiple_seeds_to_wandb(i, eval_stats, suffix="_eval")
    return validation_buffer


def restore_checkpoint_if_existing(path, agent, replay_buffer):
    if FLAGS.start_from_scratch:
        return 1, agent, replay_buffer, [[] for _ in range(FLAGS.num_seeds)], 0
    else:
        try:
            # Just to protect against agent/replay buffer failure.
            checkpoint_agent = copy.deepcopy(agent)
            checkpoint_agent.load_state(path)
            replay_buffer.load(path)
            with open(os.path.join(path, "step"), "r") as f:
                start_step = int(f.read())
            with open(os.path.join(path, "update_count"), "r") as f:
                update_count = int(f.read())
            # Load eval returns with pickle
            with open(os.path.join(path, "eval_returns.pkl"), "rb") as f:
                eval_returns = pickle.load(f)
            print(f"Loaded checkpoint from {path} at step {start_step}.")
            return start_step, checkpoint_agent, replay_buffer, eval_returns, update_count
        except:
            print("No valid checkpoint found. Starting from scratch.")
            return 1, agent, replay_buffer, [[] for _ in range(FLAGS.num_seeds)], 0


def save_checkpoint(path, step, agent, replay_buffer, eval_returns, update_count):
    # agent.save_state(path)
    replay_buffer.save(path)
    with open(os.path.join(path, "step"), "w") as f:
        f.write(str(step))
    with open(os.path.join(path, "eval_returns.pkl"), "wb") as f:
        pickle.dump(eval_returns, f)
    with open(os.path.join(path, "update_count"), "w") as f:
        f.write(str(update_count))
    print("Saved checkpoint to {} at step {}".format(path, step))


def main(_):
    # import jax
    # print(jax.devices()) [CudaDevice(id=0)]
    save_dir = f"./{FLAGS.algo_name}/{FLAGS.env_name}_{FLAGS.updates_per_step}/CR_{FLAGS.critic_regularization}_NR_{FLAGS.network_regularization}_PR_{FLAGS.plasticity_regularization}/"
    wandb.init(
    config=FLAGS,
    entity="cmput-655",
    project="spectral_reg",
    group=f"{FLAGS.env_name}_{FLAGS.updates_per_step}",
    name=f"{FLAGS.algo_name}_CR:{FLAGS.critic_regularization}_NR:{FLAGS.network_regularization}_PR:{FLAGS.plasticity_regularization}{FLAGS.suffix}",
    )
    os.makedirs(save_dir, exist_ok=True)
    env = make_env(FLAGS.env_name, FLAGS.seed, None, num_envs=FLAGS.num_seeds, action_repeat=FLAGS.action_repeat)
    eval_env = make_env(
        FLAGS.env_name,
        FLAGS.seed + 42,
        eval_episodes=FLAGS.eval_episodes,
        num_envs=FLAGS.num_seeds,
        action_repeat=FLAGS.action_repeat,
    )  # why make this? 
    np.random.seed(FLAGS.seed)
    random.seed(FLAGS.seed) # for reproducibility

    tfp.distributions.TransformedDistribution(tfp.distributions.Normal(0.0, 1.0), tfp.bijectors.Identity())
    logger = logging.getLogger("root") # why do we need this?

    class CheckTypesFilter(logging.Filter):
        def filter(self, record):
            return "check_types" not in record.getMessage()

    logger.addFilter(CheckTypesFilter())

    # Kwargs setup
    all_kwargs = FLAGS.flag_values_dict()
    all_kwargs.update(all_kwargs.pop("config"))
    kwargs = dict(FLAGS.config)  # dict of args

    # makes the agent here 
    Agent = SACLearner
    kwargs["critic_regularization"] = FLAGS.critic_regularization
    kwargs["network_regularization"] = FLAGS.network_regularization
    kwargs["plasticity_regularization"] = FLAGS.plasticity_regularization
    kwargs["updates_per_step"] = FLAGS.updates_per_step
    kwargs["reg_strength"] = FLAGS.reg_strength
    kwargs["actor_network"] = FLAGS.actor_network
    kwargs["hidden_dims"] = tuple([int(i) for i in FLAGS.hidden_dims])

    _ = kwargs.pop("algo")

    agent = Agent(
        FLAGS.seed, # seed
        env.observation_space.sample()[0, np.newaxis], # observations
        env.action_space.sample()[0, np.newaxis],
        num_seeds=FLAGS.num_seeds,
        **kwargs,
    ) # seed, observations, actions 
  
    if FLAGS.reset_list is not None:
        agent.reset_list =  tuple([int(i) for i in FLAGS.reset_list])

    replay_buffer = ParallelReplayBuffer(
        env.observation_space, env.action_space.shape[-1], FLAGS.replay_buffer_size, num_seeds=FLAGS.num_seeds
    )

    validation_buffer = ParallelReplayBuffer(
        env.observation_space,
        env.action_space.shape[-1],
        (1000 * FLAGS.replay_buffer_size // FLAGS.eval_interval),
        num_seeds=FLAGS.num_seeds,
    )
    # Gymnasium API: reset returns (obs, info)
    observations, _ = env.reset()
    dones, rewards, infos, returns = np.array([False] * FLAGS.num_seeds), 0.0, {}, 0.0
    start_step, agent, replay_buffer, eval_returns, update_count = restore_checkpoint_if_existing(
        save_dir, agent, replay_buffer
    )

    checkpointing_due = False
    validation_buffer = prefill_buffer(validation_buffer, eval_env, 1, episode_length=1000//FLAGS.action_repeat)

    for i in tqdm.tqdm(range(start_step, FLAGS.max_steps + 1), smoothing=0.1, disable=not FLAGS.tqdm):
        if i < FLAGS.start_training:
            actions = env.action_space.sample()
        else:
            actions = agent.sample_actions(observations, temperature=1.0)

        # Gymnasium API: step returns (obs, reward, terminated, truncated, info)
        next_observations, rewards, terms, truns, infos = env.step(actions)
        dones = np.logical_or(terms, truns)
        returns += rewards

        # check if condition works correctly (end of episode)
        if dones[0] and i > FLAGS.start_training:
            agent.update_controller(returns)
            returns = 0.0

        # Some wrappers return infos as a dict {"infos": list_of_infos}
        mask_infos = infos.get("infos", infos) if isinstance(infos, dict) else infos
        masks = env.generate_masks(dones, mask_infos)
        replay_buffer.insert(observations, actions, rewards, masks, dones, next_observations)
        observations = next_observations

        if i % FLAGS.checkpoint_freq == 0:
            checkpointing_due = True
        checkpointing_due_now = checkpointing_due and dones[0]
        observations, dones = env.reset_where_done(observations, dones)

        if i >= FLAGS.start_training:
            if i % FLAGS.eval_interval == 0:
                validation_batch = validation_buffer.sample_parallel(256)
                mu, std = agent.get_distribution_parameters(validation_batch)

            batches = replay_buffer.sample_parallel_multibatch(FLAGS.batch_size, FLAGS.updates_per_step)
            infos = agent.update(batches, FLAGS.updates_per_step, i)
            update_count += FLAGS.updates_per_step
            calculate_dormant_neurons(agent, i, replay_buffer, flags=FLAGS)
            if (i % FLAGS.eval_interval == 0):
                kl_b, kl_f, mu_d, std_d = agent.calculate_churn_statistics(validation_batch, mu, std)
                infos_churn = {
                    "churn_kl_b": kl_b,
                    "churn_kl_f": kl_f,
                    "churn_mu_diff": mu_d,
                    "churn_std_diff": std_d,
                }
                infos = {**infos, **infos_churn}
            if i % FLAGS.log_interval == 0:
                log_multiple_seeds_to_wandb(i, infos)

        validation_buffer = evaluate_if_time_to(i, agent, validation_buffer, eval_env, eval_returns, infos, list(range(FLAGS.seed, FLAGS.seed+FLAGS.num_seeds)), save_dir)

        if checkpointing_due_now:
            save_checkpoint(save_dir, i, agent, replay_buffer, eval_returns, update_count)
            checkpointing_due = False


if __name__ == "__main__":
    app.run(main)
