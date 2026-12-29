from typing import Tuple
import functools

import jax
import jax.numpy as jnp
import numpy as np

from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict, Model, Params, PRNGKey, tree_norm, l2_norm, spectral_regularization
from flax import linen as nn

def target_update(critic: Model, target_critic: Model, tau: float) -> Model:
    new_target_params = jax.tree_util.tree_map(
        lambda p, tp: p * tau + tp * (1 - tau), critic.params,
        target_critic.params)

    return target_critic.replace(params=new_target_params)

def update(key: PRNGKey, actor: Model, critic: Model, target_critic: Model,
           temp: Model, pessimism: Model, batch: Batch, discount: float, pessimism_value: jnp.ndarray,
           critic_regularization: int, network_regularization: int, soft_critic: bool, use_sam:bool, reg_strength: float) -> Tuple[Model, InfoDict]:
    dist = actor(batch.next_observations)
    next_actions = dist.sample(seed=key)
    next_log_probs = dist.log_prob(next_actions)
    if network_regularization == 2:
        (next_q1, next_q2), _ = target_critic(batch.next_observations, next_actions)
    else:
        next_q1, next_q2 = target_critic(batch.next_observations, next_actions)
    if critic_regularization == 3:
        val_ = pessimism()
        next_q = (next_q1 + next_q2) / 2 - val_ * jnp.abs(next_q1 - next_q2)
    else:
        val_ = jnp.squeeze(pessimism_value)
        next_q = (next_q1 + next_q2) / 2 - val_ * jnp.abs(next_q1 - next_q2) / 2
    
    target_q = batch.rewards + discount * batch.masks * next_q
    if soft_critic:
        target_q -= discount * temp() * batch.masks * next_log_probs

    def critic_loss_fn(critic_params: Params, batch_stats=None) -> Tuple[jnp.ndarray, InfoDict]:
        if batch_stats is not None:
            critic_fn = lambda actions: critic.apply(
                {"params": critic_params, "batch_stats": batch_stats}, batch.observations, actions, mutable=["batch_stats"]
            )
        else:
            critic_fn = lambda actions: critic.apply({"params": critic_params}, batch.observations, actions)

        def _critic_fn(actions):
            if batch_stats is not None:
                (q1, q2), batch_stats_updates = critic_fn(actions)
                return 0.5 * (q1 + q2).mean(), (q1, q2, batch_stats_updates)
            else:
                q1, q2 = critic_fn(actions)
                return 0.5 * (q1 + q2).mean(), (q1, q2)

        if batch_stats is not None:
            (_, (q1, q2, batch_stats_updates)), action_grad = jax.value_and_grad(_critic_fn, has_aux=True)(batch.actions)
        else:
            (_, (q1, q2)), action_grad = jax.value_and_grad(_critic_fn, has_aux=True)(batch.actions)
        errors = ((q1 + q2) / 2 - target_q).mean()
        if network_regularization == 3:
            critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean() + reg_strength * l2_norm(critic_params)
        elif network_regularization in [4,5]:
            spectral_reg = spectral_regularization(critic_params)
            # reg_strength = 1e-4
            critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean() + reg_strength*spectral_reg
        else:
            critic_loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()
        
        if (network_regularization != 4) or (network_regularization != 5):
            spectral_reg = spectral_regularization(critic_params)
        
        if batch_stats is not None:
            return critic_loss, {
                "batch_stats_updates": batch_stats_updates,
                "critic_loss": critic_loss,
                "q1": q1.mean(),
                "q2": q2.mean(),
                "r": batch.rewards.mean(),
                "errors": errors,
                "critic_pnorm": tree_norm(critic_params),
                "critic_agnorm": jnp.sqrt((action_grad**2).sum(-1)).mean(0),
            }
        else:
            return critic_loss, {
                "critic_loss": critic_loss,
                "q1": q1.mean(),
                "q2": q2.mean(),
                "r": batch.rewards.mean(),
                "errors": errors,
                "critic_pnorm": tree_norm(critic_params),
                "critic_agnorm": jnp.sqrt((action_grad**2).sum(-1)).mean(0),
                "spectral_reg": spectral_reg,
            }

    new_critic, info = critic.apply_gradient(critic_loss_fn, use_sam=use_sam)
    # jax.debug.print("{x}", x=jax.numpy.max(jax.numpy.linalg.eigvals(critic.params['CriticSN_1']['MLP_SN_0']['Dense_1']['kernel'])))
    # jax.debug.print("{x}", x=jax.numpy.max(jax.numpy.linalg.eigvals(critic.params['Critic_1']['MLP_0']['Dense_1']['kernel'])))
    info["critic_gnorm"] = info.pop("grad_norm")
    info["Spectral_reg_loss"] =  info.pop("spectral_reg")
    return new_critic, info

@functools.partial(jax.jit, static_argnames=('discount', 'critic_regularization'))
@functools.partial(jax.vmap, in_axes=(0, 0, 0, 0, 0, 0, 0, None, 0, None))
def _validate_batch(rng: PRNGKey, actor: Model, critic: Model, target_critic: Model, temp: Model, pessimism: Model, 
                    validation_batch: Batch, discount: float, pessimism_value: jnp.ndarray, critic_regularization: int) -> Tuple[PRNGKey, jnp.ndarray]:
    dist = actor(validation_batch.next_observations)
    rng, key = jax.random.split(rng)
    next_actions = dist.sample(seed=key)
    next_log_probs = dist.log_prob(next_actions)
    if critic.batch_stats is not None:
        (next_q1, next_q2), _ = target_critic(validation_batch.next_observations, next_actions)   
    else:
        next_q1, next_q2 = target_critic(validation_batch.next_observations, next_actions)        
    if critic_regularization == 3:
        val_ = pessimism()
        next_q = (next_q1 + next_q2) / 2 - val_ * jnp.abs(next_q1 - next_q2)
    else:
        val_ = jnp.squeeze(pessimism_value)
        next_q = (next_q1 + next_q2) / 2 - val_ * jnp.abs(next_q1 - next_q2) / 2
    target_q = validation_batch.rewards + discount * validation_batch.masks * next_q
    target_q -= discount * temp() * validation_batch.masks * next_log_probs
    if critic.batch_stats is not None:
        (q1, q2), _ = critic(validation_batch.observations, validation_batch.actions,**{"training":False})
    else:
        q1, q2 = critic(validation_batch.observations, validation_batch.actions)
    validation_loss = ((q1 - target_q)**2 + (q2 - target_q)**2).mean()
    return rng, validation_loss

def validate_batch(rng: PRNGKey, actor: Model, critic: Model, target_critic: Model,
           temp: Model, pessimism: Model, validation_batch: Batch, discount: float, pessimism_value: jnp.ndarray, critic_regularization: int) -> Tuple[PRNGKey, jnp.ndarray]:
    return _validate_batch(rng, actor, critic, target_critic, temp, pessimism, validation_batch, discount, pessimism_value, critic_regularization)


@functools.partial(jax.jit, static_argnames=("critic_def"))
@functools.partial(jax.vmap, in_axes=(0, 0, 0, None, 0))
def critic_activations(observations: np.ndarray, actions: np.ndarray, critic_params: Params, critic_def:nn.Module, batch_stats=None):
    filter_rep = lambda l, _: l.name is not None and 'act' in l.name
    if batch_stats is not None:
        _, feat = critic_def.apply(
            {"params": critic_params, "batch_stats": batch_stats},
            observations,
            actions,
            mutable=['intermediates'],
            capture_intermediates=filter_rep,
            training=False
        )
    else:
        _, feat = critic_def.apply(
            {"params": critic_params},
            observations,
            actions,
            mutable=['intermediates'],
            capture_intermediates=filter_rep,
        )

    return feat['intermediates']
