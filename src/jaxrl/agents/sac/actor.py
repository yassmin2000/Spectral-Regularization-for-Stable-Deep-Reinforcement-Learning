from typing import Tuple

import jax.numpy as jnp

from jaxrl.datasets import Batch
from jaxrl.networks.common import InfoDict, Model, Params, PRNGKey, tree_norm, spectral_regularization


def update(key: PRNGKey, actor: Model, critic: Model, temp: Model, pessimism: Model,
           batch: Batch, pessimism_value: jnp.ndarray, critic_regularization: int, 
           use_sam:bool, actor_network: int, reg_strength: float) -> Tuple[Model, InfoDict]:
    def actor_loss_fn(actor_params: Params) -> Tuple[jnp.ndarray, InfoDict]:
        dist, mu, std = actor.apply({'params': actor_params}, batch.observations, return_params=True)
        actions = dist.sample(seed=key)
        log_probs = dist.log_prob(actions)
        if critic.batch_stats is not None:
            (q1, q2), _ = critic(batch.observations, actions, **{"training":False})
        else:
            q1, q2 = critic(batch.observations, actions)
        if critic_regularization == 3:
            val_ = pessimism()
            q = (q1 + q2)/2 - val_ * jnp.abs(q1 - q2)
        else:
            val_ = jnp.squeeze(pessimism_value)
            q = (q1 + q2)/2 - val_ * jnp.abs(q1 - q2) / 2
        if actor_network == 1:
            spectral_reg = spectral_regularization(actor_params)
            actor_loss = (log_probs * temp() - q).mean() + reg_strength*spectral_reg
        else:
            actor_loss = (log_probs * temp() - q).mean()
            
        if (actor_network != 1):
            spectral_reg = spectral_regularization(actor_params)
        return actor_loss, {
            'actor_loss': actor_loss,
            'entropy': -log_probs.mean(),
            'entropy_dispersion': -log_probs.var(),
            'actor_pnorm': tree_norm(actor_params),
            'std': std.mean(),
            'std_var': std.mean(axis=-1).var(),
            'actor_action': jnp.mean(jnp.abs(actions)),
            'pessimism': val_,
            "actor_spectral_reg": spectral_reg,
        }

    new_actor, info = actor.apply_gradient(actor_loss_fn, use_sam=use_sam)
    info['actor_gnorm'] = info.pop('grad_norm')
    info["actor_spectral_reg"] =  info.pop("actor_spectral_reg")
    return new_actor, info