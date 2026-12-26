import functools

import jax
import jax.numpy as jnp


def init_moment_estimates[T](params: T) -> T:
    return jax.tree.map(jnp.zeros_like, params)


def update_first_moment_estimate(
    moment_estimate: jax.Array, grad: jax.Array, beta_1: float = 0.9
) -> jax.Array:
    return beta_1 * moment_estimate + (1 - beta_1) * grad


def update_second_moment_estimate(
    moment_estimate: jax.Array, grad: jax.Array, beta_2: float = 0.98
) -> jax.Array:
    return beta_2 * moment_estimate + (1 - beta_2) * grad**2


def bias_correction(
    moment_estimate: jax.Array, beta: float, step_number: int
) -> jax.Array:
    return moment_estimate / (1 - beta**step_number)


# AdamW update step
def update_param(
    param: jax.Array,
    first_bias_correction: jax.Array,
    second_bias_correction: jax.Array,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    eps: float = 1e-9,
) -> jax.Array:
    return param - lr * (
        first_bias_correction / (jnp.sqrt(second_bias_correction) + eps)
        + weight_decay * param
    )


# returns updated_params, updated_first_moment_estimates, updated_second_moment_estimates in order
@jax.jit
def update_params[T](
    params: T,
    first_moment_estimates: T,
    second_moment_estimates: T,
    grads: T,
    step_number: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    eps: float = 1e-9,
    beta_1: float = 0.9,
    beta_2: float = 0.98,
) -> tuple[T, T, T]:
    # analagous to momentum, helping model accelerate down loss curves and escape shallow local minima
    updated_first_moment_estimates = jax.tree.map(
        functools.partial(update_first_moment_estimate, beta_1=beta_1),
        first_moment_estimates,
        grads,
    )
    # analagous to per weight scaled learning rate like in RMSprop
    updated_second_moment_estimates = jax.tree.map(
        functools.partial(update_second_moment_estimate, beta_2=beta_2),
        second_moment_estimates,
        grads,
    )
    first_bias_corrections = jax.tree.map(
        functools.partial(bias_correction, beta=beta_1, step_number=step_number),
        updated_first_moment_estimates,
    )
    second_bias_corrections = jax.tree.map(
        functools.partial(bias_correction, beta=beta_2, step_number=step_number),
        updated_second_moment_estimates,
    )
    updated_params = jax.tree.map(
        functools.partial(update_param, lr=lr, weight_decay=weight_decay, eps=eps),
        params,
        first_bias_corrections,
        second_bias_corrections,
    )

    return (
        updated_params,
        updated_first_moment_estimates,
        updated_second_moment_estimates,
    )


# linear lr scheduler
def get_lr(embedding_dim: int, step_number: int, warmup_steps: int = 4_000) -> float:
    return embedding_dim**-0.5 * min(
        step_number**-0.5, step_number * warmup_steps**-1.5
    )
