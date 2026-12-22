from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import random

from ferb import INPUT_POSITIONS, MAX_ANS_LEN_TRIL, OUTPUT_POSITIONS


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
def ffnn_forward(  # do assertions for various states before calling this function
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


def init_embedding(
    num_embeddings: int, embedding_dim: int, key: jax.Array
) -> jax.Array:
    return random.normal(key, shape=(num_embeddings, embedding_dim))


def forward_embedding(X: jax.Array, embedding_table: jax.Array) -> jax.Array:
    return embedding_table[X]


def init_layer_norm_1d(normalized_shape: int) -> tuple[jax.Array, jax.Array]:
    gamma = jnp.ones(normalized_shape)
    beta = jnp.zeros(normalized_shape)
    return gamma, beta


def forward_layer_norm_1d(
    X: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = 1e-5
) -> jax.Array:
    mean = jnp.mean(X, axis=-1, keepdims=True)
    var = jnp.var(X, axis=-1, keepdims=True)
    return (X - mean) / jnp.sqrt(var + eps) * gamma + beta


def init_scaled_dot_product_attention(
    embedding_dim: int, head_size: int, key: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    bound = jnp.sqrt(6 / embedding_dim)
    KW_key, QW_key, VW_key = random.split(key, 3)

    KW = random.uniform(
        KW_key, shape=(head_size, embedding_dim), minval=-bound, maxval=bound
    )
    QW = random.uniform(
        QW_key, shape=(head_size, embedding_dim), minval=-bound, maxval=bound
    )
    VW = random.uniform(
        VW_key, shape=(head_size, embedding_dim), minval=-bound, maxval=bound
    )

    return KW, QW, VW


# fmt: off
@jax.jit(static_argnames=("mask",))
def forward_scaled_dot_product_attention(
    X: jax.Array,
    KW: jax.Array,
    QW: jax.Array,
    VW: jax.Array,
    mask: bool = False,  # will only be true in decoder blocks
) -> jax.Array:
    K = X @ KW.T  # feature vector representing what each token contains
    Q = X @ QW.T  # feature vector representing what each token is looking for in other tokens
    V = X @ VW.T  # feature vector representing what each token conveys when other tokens pay attention to it

    _, block_size, head_size = K.shape
    A = Q @ K.T
    A = A / jnp.sqrt(head_size)
    if mask:  # since this would only be true in decoder blocks, i would only need truncated max_ans_len trils
        A = jnp.where(MAX_ANS_LEN_TRIL[:block_size, :block_size] == 0, -jnp.inf, A)
    A = jax.nn.softmax(A, axis=-1)
    return A @ V
# fmt: on


def forward(qns: jax.Array, ans: jax.Array, params: dict[str, Any]) -> jax.Array:
    input_token_embeddings = forward_embedding(
        qns,
        params["input_token_embedding"],
    )  # shape (batch_size, max_qn_len, embedding_dim)
    input_positional_embeddings = forward_embedding(
        INPUT_POSITIONS,
        params["input_positional_embedding"],
    )  # shape (max_qn_len, embedding_dim)
    input_residual_stream = input_token_embeddings + input_positional_embeddings

    output_token_embeddings = forward_embedding(
        ans,
        params["output_token_embedding"],
    )  # shape (batch_size, max_ans_len, embedding_dim)
    output_positional_embeddings = forward_embedding(
        OUTPUT_POSITIONS,
        params["output_positional_embedding"],
    )  # shape (max_ans_len, embedding_dim)
    output_residual_stream = output_token_embeddings + output_positional_embeddings
