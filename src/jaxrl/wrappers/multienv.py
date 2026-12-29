import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SequentialMultiEnvWrapper(gym.Env):
    def __init__(self, env_fns):
        self.envs = [env_fn() for env_fn in env_fns]
        self.num_envs = len(self.envs)
        self.action_space = spaces.Box(low=self.envs[0].action_space.low[None].repeat(len(self.envs), axis=0),
                                       high=self.envs[0].action_space.high[None].repeat(len(self.envs), axis=0),
                                       shape=(len(self.envs), self.envs[0].action_space.shape[0]),
                                       dtype=self.envs[0].action_space.dtype)
        self.observation_space = spaces.Box(low=self.envs[0].observation_space.low[None].repeat(len(self.envs), axis=0),
                                            high=self.envs[0].observation_space.high[None].repeat(len(self.envs), axis=0),
                                            shape=(len(self.envs), self.envs[0].observation_space.shape[0]),
                                            dtype=self.envs[0].observation_space.dtype)

    def _reset_idx(self, idx, *, seed=None, options=None):
        ob, _info = self.envs[idx].reset(seed=seed, options=options)
        return ob

    def reset_where_done(self, observations, dones):
        for j, done in enumerate(dones):
            if done:
                observations[j], dones[j] = self._reset_idx(j), False
        return observations, dones

    def generate_masks(self, dones, infos):
        masks = []
        for done, info in zip(dones, infos):
            if not done or 'TimeLimit.truncated' in info:
                mask = 1.0
            else:
                mask = 0.0
            masks.append(mask)
        masks = np.array(masks)
        return masks

    def reset(self, *, seed=None, options=None):
        obs = []
        infos = []
        
        for idx, env in enumerate(self.envs):
            # Set different seeds for each env if seed is provided
            env_seed = None if seed is None else seed + idx
            ob, info = env.reset(seed=env_seed, options=options)
            obs.append(ob)
            infos.append(info)
            
        # Convert list of observations to numpy array
        obs_array = np.array(obs, dtype=self.observation_space.dtype)
        return obs_array, {"infos": infos}

    def step(self, actions):
        obs, rews, terminateds, truncateds, infos = [], [], [], [], []
        for env, action in zip(self.envs, actions):
            ob, reward, terminated, truncated, info = env.step(action)
            obs.append(ob)
            rews.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            infos.append(info)
        
        # Convert lists to numpy arrays with proper dtype
        obs_array = np.array(obs, dtype=self.observation_space.dtype)
        rews_array = np.array(rews, dtype=np.float32)
        terminateds_array = np.array(terminateds, dtype=bool)
        truncateds_array = np.array(truncateds, dtype=bool)
        
        return obs_array, rews_array, terminateds_array, truncateds_array, {"infos": infos}
