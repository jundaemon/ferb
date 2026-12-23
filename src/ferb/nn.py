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
    if in_features <= 0:
        raise ValueError(f"in_features should be more than 0, found {in_features}")
    if out_features <= 0:
        raise ValueError(f"out_features should be more than 0, found {out_features}")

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
    if not (0 <= p < 1):
        raise ValueError(
            f"p should be between 0 (inclusive) and 1 (exclusive), found {p}"
        )
    # key will be the sole indication of whether dropout is needed
    # i won't raise an error if p is given and but key is not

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
    if len(dims) <= 1:
        raise ValueError(
            f"dims should be of length 2 or more, found length {len(dims)}"
        )

    in_features = dims[:-1]
    out_features = dims[1:]
    linear_keys = random.split(key, len(in_features))
    params = {
        f"linear_{i}": init_linear(ins, outs, linear_key)
        for i, (ins, outs, linear_key) in enumerate(
            zip(in_features, out_features, linear_keys)
        )
    }

    return params


@jax.jit(static_argnames=("activations", "dropout_ps"))
def forward_ffnn(
    params: dict[str, dict[str, jax.Array]],
    X: jax.Array,
    activations: tuple[Callable[[jax.Array], jax.Array], ...] | None = None,
    dropout_ps: tuple[float, ...] | None = None,
    key: jax.Array | None = None,
) -> jax.Array:
    num_layers = len(params)
    if activations and len(activations) != num_layers:
        raise ValueError(
            f"number of activations do not match number of layers, found len(params) = {num_layers}, len(activations) = {len(activations)}"
        )
    if dropout_ps and len(dropout_ps) != num_layers:
        raise ValueError(
            f"number of dropout proportions do not match the number of layers, found len(params) = {num_layers}, len(dropout_ps) = {len(dropout_ps)}"
        )

    if not activations:
        activations = (forward_placeholder,) * num_layers
    if not dropout_ps:
        dropout_ps = (0.0,) * num_layers
    if key is None:
        dropout_keys = (None,) * num_layers
    else:
        dropout_keys = random.split(key, num_layers)

    for i, (forward_activation, p, dropout_key) in enumerate(
        zip(activations, dropout_ps, dropout_keys)
    ):
        X = forward_linear(params[f"linear_{i}"], X)
        X = forward_activation(X)
        X = forward_dropout(X, p, dropout_key)

    return X


# have the signatures of embedding tables differ slightly from normal layers
# so that i don't have to do a layer of unnecessary nesting
def init_embedding(
    num_embeddings: int, embedding_dim: int, key: jax.Array
) -> jax.Array:
    if num_embeddings <= 0:
        raise ValueError(
            f"num_embeddings should be more than 0, found {num_embeddings}"
        )
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim should be more than 0, found {embedding_dim}")

    embedding_table = random.normal(key, shape=(num_embeddings, embedding_dim))

    return embedding_table


def forward_embedding(embedding_table: jax.Array, X: jax.Array) -> jax.Array:
    embeddings = embedding_table[X]

    return embeddings


def init_layer_norm_1d(normalized_shape: int) -> dict[str, jax.Array]:
    if normalized_shape <= 0:
        raise ValueError(
            f"normalized_shape should be more than 0, found {normalized_shape}"
        )

    gamma = jnp.ones(normalized_shape)
    beta = jnp.zeros(normalized_shape)
    params = {"gamma": gamma, "beta": beta}

    return params


def forward_layer_norm_1d(
    params: dict[str, jax.Array], X: jax.Array, eps: float = 1e-5
) -> jax.Array:
    if eps <= 0:
        raise ValueError(f"eps should be more than 0, found {eps}")

    gamma = params["gamma"]
    beta = params["beta"]

    mean = jnp.mean(X, axis=-1, keepdims=True)
    var = jnp.var(X, axis=-1, keepdims=True)
    normalized = (X - mean) / jnp.sqrt(var + eps) * gamma + beta

    return normalized


def init_scaled_dot_product_attention(
    embedding_dim: int, head_size: int, key: jax.Array
) -> dict[str, jax.Array]:
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim should be more than 0, found {embedding_dim}")
    if head_size <= 0:
        raise ValueError(f"head_size should be more than 0, found {head_size}")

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


@jax.jit(static_argnames=("mask",))
def forward_scaled_dot_product_attention(
    params: dict[str, jax.Array],
    X: jax.Array,  # (batch_size, block_size, embedding_dim)
    mask: bool = False,  # will only be true in decoder blocks
    key: jax.Array | None = None,
) -> jax.Array:
    key_weights = params["key_weights"]
    query_weights = params["query_weights"]
    value_weights = params["value_weights"]

    # feature vector representing what each token contains
    keys = X @ key_weights.T
    # feature vector representing what each token is looking for in other tokens
    queries = X @ query_weights.T
    # feature vector representing what each token conveys when other tokens pay attention to it
    values = X @ value_weights.T

    _, block_size, head_size = keys.shape
    attention = queries @ keys.mT  # (batch_size, block_size, block_size)
    attention /= math.sqrt(head_size)
    # since this would only be true in decoder blocks, i would only need truncated max_ans_len trils
    if mask:
        attention = jnp.where(
            MAX_ANS_LEN_TRIL[:block_size, :block_size] == 0, -jnp.inf, attention
        )
    attention = jax.nn.softmax(attention, axis=-1)
    attention = forward_dropout(attention, 0.2, key)
    attention @= values  # (batch_size, block_size, head_size)

    # if there was a mask, attention before the final matmul is a representation of how much weight each token puts on itself and past tokens
    # if there wasn't a mask, attention before the final matmul is a representation of how much weight each token puts on itself and every other token in the sequence

    return attention


def init_multiheaded_attention(
    embedding_dim: int, num_heads: int, key: jax.Array
) -> dict[str, dict[str, jax.Array]]:
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim should be more than 0, found {embedding_dim}")
    if num_heads <= 0:
        raise ValueError(f"num_heads should be more than 0, found {num_heads}")
    if embedding_dim % num_heads != 0:
        raise ValueError(
            f"embedding_dim should be divisible by num_heads, found embedding_dim % num_heads = {embedding_dim % num_heads}"
        )

    head_key, projection_key = random.split(key, 2)
    head_keys = random.split(head_key, num_heads)
    head_size = embedding_dim // num_heads

    # the result here is a dictionary with 3 keys, each holding an array with batch size equal to number of heads
    attention_params = jax.vmap(
        init_scaled_dot_product_attention, in_axes=(None, None, 0)
    )(embedding_dim, head_size, head_keys)
    projection_params = init_linear(embedding_dim, embedding_dim, projection_key)
    params = {
        "multiheaded_attention": attention_params,
        "linear": projection_params,
    }

    return params


@jax.jit(static_argnames=("mask",))
def forward_multiheaded_attention(
    params: dict[str, dict[str, jax.Array]],
    X: jax.Array,
    mask: bool = False,
    key: jax.Array | None = None,
) -> jax.Array:
    if key is not None:
        num_heads, _, _ = params["multiheaded_attention"]["key_weights"].shape
        attention_dropout_key, projection_dropout_key = random.split(key, 2)
        attention_dropout_keys = random.split(attention_dropout_key, num_heads)
    else:
        attention_dropout_keys, projection_dropout_key = None, None

    # the return here is of shape (batch_size, block_size, num_heads, head_size)
    # but multiheaded attention concatenates along the feature dimension, so i need to reshape after
    attention_out = jax.vmap(
        forward_scaled_dot_product_attention, in_axes=(0, None, None, 0), out_axes=2
    )(params["multiheaded_attention"], X, mask, attention_dropout_keys)
    batch_size, block_size, _ = X.shape
    attention_out = attention_out.reshape((batch_size, block_size, -1))

    projection_out = forward_linear(params["linear"], attention_out)
    projection_out = forward_dropout(projection_out, 0.2, projection_dropout_key)

    return projection_out


def init_encoder_block(
    embedding_dim: int, num_heads: int, key: jax.Array
) -> dict[str, Any]:
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim should be more than 0, found {embedding_dim}")
    if num_heads <= 0:
        raise ValueError(f"num_heads should be more than 0, found {num_heads}")
    if embedding_dim % num_heads != 0:
        raise ValueError(
            f"embedding_dim should be divisible by num_heads, found embedding_dim % num_heads = {embedding_dim % num_heads}"
        )

    pre_norm_1_params = init_layer_norm_1d(embedding_dim)
    pre_norm_2_params = init_layer_norm_1d(embedding_dim)
    multiheaded_attention_key, ffnn_key = random.split(key, 2)
    multiheaded_attention_params = init_multiheaded_attention(
        embedding_dim, num_heads, multiheaded_attention_key
    )
    ffnn_params = init_ffnn([embedding_dim, 4 * embedding_dim, embedding_dim], ffnn_key)
    params = {
        "layer_norm_1": pre_norm_1_params,
        "multiheaded_attention": multiheaded_attention_params,
        "layer_norm_2": pre_norm_2_params,
        "ffnn": ffnn_params,
    }

    return params


def forward_encoder_block(
    params: dict[str, Any], X: jax.Array, key: jax.Array | None = None
) -> jax.Array:
    if key is not None:
        multiheaded_attention_dropout_key, ffnn_dropout_key = random.split(key, 2)
    else:
        multiheaded_attention_dropout_key, ffnn_dropout_key = None, None
    residual_stream = X

    pre_norm_1_out = forward_layer_norm_1d(params["layer_norm_1"], X)
    multiheaded_attention_out = forward_multiheaded_attention(
        params["multiheaded_attention"],
        pre_norm_1_out,
        key=multiheaded_attention_dropout_key,
    )
    residual_stream += multiheaded_attention_out

    pre_norm_2_out = forward_layer_norm_1d(params["layer_norm_2"], residual_stream)
    ffnn_out = forward_ffnn(
        params["ffnn"],
        pre_norm_2_out,
        (forward_gelu, forward_placeholder),
        (0.0, 0.2),
        ffnn_dropout_key,
    )
    residual_stream += ffnn_out

    return residual_stream


# written for this architecture, so not portable
def forward(
    params: dict[str, Any], qns: jax.Array, ans: jax.Array, key: jax.Array | None = None
) -> None:
    input_token_embedding_table = params["input_token_embedding_table"]
    input_positional_embedding_table = params["input_positional_embedding_table"]
    encoder_blocks = params["encoder"]
    output_token_embedding_table = params["output_token_embedding_table"]
    output_positional_embedding_table = params["output_positional_embedding_table"]
    decoder_blocks = params["decoder"]

    if key is not None:
        encoder_key, decoder_key = random.split(key, 2)
        encoder_block_keys = random.split(encoder_key, len(encoder_blocks))
        decoder_block_keys = random.split(decoder_key, len(decoder_blocks))
    else:
        encoder_block_keys = (None,) * len(encoder_blocks)
        decoder_block_keys = (None,) * len(decoder_blocks)

    input_token_embeddings = forward_embedding(
        input_token_embedding_table, qns
    )  # (batch_size, max_qn_len, embedding_dim)
    input_positional_embeddings = forward_embedding(
        input_positional_embedding_table, INPUT_POSITIONS
    )  # (max_qn_len, embedding_dim)
    input_residual_stream = input_token_embeddings + input_positional_embeddings

    for i, encoder_block_key in enumerate(encoder_block_keys):
        input_residual_stream = forward_encoder_block(
            encoder_blocks[f"encoder_block_{i}"],
            input_residual_stream,
            encoder_block_key,
        )

    print(input_residual_stream.shape)

    output_token_embeddings = forward_embedding(
        output_token_embedding_table, ans
    )  # (batch_size, max_ans_len, embedding_dim)
    output_positional_embeddings = forward_embedding(
        output_positional_embedding_table, OUTPUT_POSITIONS
    )  # (max_ans_len, embedding_dim)
    output_residual_stream = output_token_embeddings + output_positional_embeddings
    print(output_residual_stream.shape)
