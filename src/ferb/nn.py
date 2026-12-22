import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import random

from ferb import INPUT_POSITIONS, MAX_ANS_LEN_TRIL, OUTPUT_POSITIONS


def init_linear(
    in_features: int, out_features: int, key: jax.Array
) -> dict[str, jax.Array]:
    # bound for He uniform distribution in fan in mode
    weights_bound = math.sqrt(6 / in_features)
    # bound for LeCun uniform distribution
    bias_bound = 1 / math.sqrt(in_features)
    weights_key, bias_key = random.split(key, 2)

    weights = random.uniform(
        weights_key,
        shape=(out_features, in_features),
        minval=-weights_bound,
        maxval=weights_bound,
    )
    bias = random.uniform(
        bias_key,
        shape=(out_features,),
        minval=-bias_bound,
        maxval=bias_bound,
    )
    params = {"weights": weights, "bias": bias}

    return params


def forward_linear(params: dict[str, jax.Array], X: jax.Array) -> jax.Array:
    weights = params["weights"]
    bias = params["bias"]
    out = X @ weights.T + bias

    return out


def forward_placeholder(X: jax.Array) -> jax.Array:
    return X


@jax.jit(static_argnames=("p",))
def forward_dropout(
    X: jax.Array, p: float = 0.5, key: jax.Array | None = None
) -> jax.Array:
    if p == 0 or key is None:
        return X

    to_keep = 1 - p
    mask = random.bernoulli(key, p=to_keep, shape=X.shape)  # return is a bool array
    dropped_out = jnp.where(mask, X / to_keep, 0)

    return dropped_out


def forward_gelu(X: jax.Array) -> jax.Array:
    # tanh approximation
    activation = (
        0.5 * X * (1 + jnp.tanh(math.sqrt(2 / math.pi) * (X + 0.044715 * X**3)))
    )

    return activation


def init_ffnn(dims: list[int], key: jax.Array) -> dict[str, dict[str, jax.Array]]:
    in_features = dims[:-1]
    out_features = dims[1:]
    linear_keys = random.split(key, len(in_features))
    params = {
        f"linear_layer_{i}": init_linear(ins, outs, linear_key)
        for i, (ins, outs, linear_key) in enumerate(
            zip(in_features, out_features, linear_keys)
        )
    }

    return params


@jax.jit(static_argnames=("activations", "dropout_ps"))
def forward_ffnn(  # do assertions for various inputs before calling this function
    params: dict[str, dict[str, jax.Array]],
    X: jax.Array,
    activations: tuple[Callable[[jax.Array], jax.Array], ...] | None = None,
    dropout_ps: tuple[float, ...] | None = None,
    dropout_key: jax.Array | None = None,
) -> jax.Array:
    num_layers = len(params)
    if not activations:
        activations = (forward_placeholder,) * num_layers
    if not dropout_ps:
        dropout_ps = (0.0,) * num_layers
    if dropout_key is None:
        dropout_keys = (None,) * num_layers
    else:
        dropout_keys = random.split(dropout_key, num_layers)

    for i, (forward_activation, p, key) in enumerate(
        zip(activations, dropout_ps, dropout_keys)
    ):
        X = forward_linear(params[f"linear_layer_{i}"], X)
        X = forward_activation(X)
        X = forward_dropout(X, p, key)

    return X


# have the signatures of embedding tables differ slightly from normal layers
# so that i don't have to do a layer of unnecessary nesting
def init_embedding(
    num_embeddings: int, embedding_dim: int, key: jax.Array
) -> jax.Array:
    embedding_table = random.normal(key, shape=(num_embeddings, embedding_dim))

    return embedding_table


def forward_embedding(embedding_table: jax.Array, X: jax.Array) -> jax.Array:
    embeddings = embedding_table[X]

    return embeddings


def init_layer_norm_1d(normalized_shape: int) -> dict[str, jax.Array]:
    gamma = jnp.ones(normalized_shape)
    beta = jnp.zeros(normalized_shape)
    params = {"gamma": gamma, "beta": beta}

    return params


def forward_layer_norm_1d(
    params: dict[str, jax.Array], X: jax.Array, eps: float = 1e-5
) -> jax.Array:
    gamma = params["gamma"]
    beta = params["beta"]

    mean = jnp.mean(X, axis=-1, keepdims=True)
    var = jnp.var(X, axis=-1, keepdims=True)
    normalized = (X - mean) / jnp.sqrt(var + eps) * gamma + beta

    return normalized


def init_scaled_dot_product_attention(
    embedding_dim: int, head_size: int, key: jax.Array
) -> dict[str, jax.Array]:
    bound = math.sqrt(6 / embedding_dim)
    key_weights_key, query_weights_key, value_weights_key = random.split(key, 3)

    key_weights = random.uniform(
        key_weights_key, shape=(head_size, embedding_dim), minval=-bound, maxval=bound
    )
    query_weights = random.uniform(
        query_weights_key, shape=(head_size, embedding_dim), minval=-bound, maxval=bound
    )
    value_weights = random.uniform(
        value_weights_key, shape=(head_size, embedding_dim), minval=-bound, maxval=bound
    )
    params = {
        "key_weights": key_weights,
        "query_weights": query_weights,
        "value_weights": value_weights,
    }

    return params


# fmt: off
@jax.jit(static_argnames=("mask",))
def forward_scaled_dot_product_attention(
    params: dict[str, jax.Array],
    X: jax.Array,
    mask: bool = False  # will only be true in decoder blocks
) -> jax.Array:
    key_weights = params["key_weights"]
    query_weights = params["query_weights"]
    value_weights = params["value_weights"]

    keys = X @ key_weights.T  # feature vector representing what each token contains
    queries = X @ query_weights.T  # feature vector representing what each token is looking for in other tokens
    values = X @ value_weights.T  # feature vector representing what each token conveys when other tokens pay attention to it

    _, block_size, head_size = keys.shape
    attention = queries @ keys.mT
    attention /= math.sqrt(head_size)
    if mask:  # since this would only be true in decoder blocks, i would only need truncated max_ans_len trils
        attention = jnp.where(MAX_ANS_LEN_TRIL[:block_size, :block_size] == 0, -jnp.inf, attention)
    attention = jax.nn.softmax(attention, axis=-1)
    attention @= values

    # if there was a mask, attention before the final matmul is a representation of how much weight each token puts on itself and past tokens
    # if there wasn't a mask, attention before the final matmul is a representation of how much weight each token puts on itself and every other token in the sequence

    return attention
# fmt: on


# written for this architecture, so not portable
def forward(params: dict[str, Any], qns: jax.Array, ans: jax.Array) -> None:
    input_token_embedding_table = params["input_token_embedding_table"]
    input_positional_embedding_table = params["input_positional_embedding_table"]

    input_token_embeddings = forward_embedding(
        input_token_embedding_table, qns
    )  # (batch_size, max_qn_len, embedding_dim)
    input_positional_embeddings = forward_embedding(
        input_positional_embedding_table, INPUT_POSITIONS
    )  # (max_qn_len, embedding_dim)
    input_residual_stream = input_token_embeddings + input_positional_embeddings
    print(input_residual_stream.shape)

    output_token_embedding_table = params["output_token_embedding_table"]
    output_positional_embedding_table = params["output_positional_embedding_table"]

    output_token_embeddings = forward_embedding(
        output_token_embedding_table, ans
    )  # (batch_size, max_ans_len, embedding_dim)
    output_positional_embeddings = forward_embedding(
        output_positional_embedding_table, OUTPUT_POSITIONS
    )  # (max_ans_len, embedding_dim)
    output_residual_stream = output_token_embeddings + output_positional_embeddings
    print(output_residual_stream.shape)
