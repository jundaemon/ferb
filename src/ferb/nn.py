from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import random


def init_linear(
    in_features: int, out_features: int, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    # bound for He uniform distribution in fan in mode
    W_bound = jnp.sqrt(6 / in_features)
    # bound for LeCun uniform distribution
    b_bound = 1 / jnp.sqrt(in_features)

    W_key, b_key = random.split(key, 2)
    W = random.uniform(
        W_key,
        shape=(out_features, in_features),
        minval=-W_bound,
        maxval=W_bound,
    )
    b = random.uniform(
        b_key,
        shape=(out_features,),
        minval=-b_bound,
        maxval=b_bound,
    )

    return W, b


def linear_forward(X: jax.Array, W: jax.Array, b: jax.Array) -> jax.Array:
    return X @ W.T + b


def placeholder_forward(X: jax.Array) -> jax.Array:
    return X


@jax.jit(static_argnames=("p",))
def dropout_forward(
    X: jax.Array, p: float = 0.5, key: jax.Array | None = None
) -> jax.Array:
    if p == 0 or key is None:
        return X

    to_keep = 1 - p
    mask = random.bernoulli(key, p=to_keep, shape=X.shape)  # return is a bool array
    return jnp.where(mask, X / to_keep, 0)


def gelu_forward(X: jax.Array) -> jax.Array:
    # tanh approximation
    return 0.5 * X * (1 + jnp.tanh(jnp.sqrt(2 / jnp.pi) * (X + 0.044715 * X**3)))


def init_ffnn(
    dims: list[int], key: jax.Array
) -> tuple[tuple[jax.Array, jax.Array], ...]:
    in_features = dims[:-1]
    out_features = dims[1:]
    linear_keys = random.split(key, len(in_features))

    return tuple(
        init_linear(ins, outs, linear_key)
        for ins, outs, linear_key in zip(in_features, out_features, linear_keys)
    )


@jax.jit(static_argnames=("activations", "dropout_ps"))
def ffnn_forward(
    X: jax.Array,
    layer_params: tuple[tuple[jax.Array, jax.Array], ...],
    activations: tuple[Callable[[jax.Array], jax.Array], ...] | None = None,
    dropout_ps: tuple[float, ...] | None = None,
    dropout_key: jax.Array | None = None,
) -> jax.Array:
    num_layers = len(layer_params)

    if not activations:
        activations = (placeholder_forward,) * num_layers
    if not dropout_ps:
        dropout_ps = (0.0,) * num_layers
    if dropout_key is None:
        dropout_keys = (None,) * num_layers
    else:
        dropout_keys = random.split(dropout_key, num_layers)

    for params, activation_forward, p, key in zip(
        layer_params, activations, dropout_ps, dropout_keys
    ):
        X = linear_forward(X, params[0], params[1])
        X = activation_forward(X)
        X = dropout_forward(X, p, key)

    return X
