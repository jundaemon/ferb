import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import random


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
    return {"weights": weights, "bias": bias}


def forward_linear(params: dict[str, jax.Array], X: jax.Array) -> jax.Array:
    weights = params["weights"]
    bias = params["bias"]
    return X @ weights.T + bias


def forward_placeholder(X: jax.Array) -> jax.Array:
    return X


@jax.jit(static_argnames=("p",))
def forward_dropout(
    X: jax.Array, p: float = 0.1, key: jax.Array | None = None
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
    mask = random.bernoulli(key, p=to_keep, shape=X.shape)
    return jnp.where(mask, X / to_keep, 0)


def forward_gelu(X: jax.Array) -> jax.Array:
    # tanh approximation
    return 0.5 * X * (1 + jnp.tanh(math.sqrt(2 / math.pi) * (X + 0.044715 * X**3)))


def init_ffnn(dims: list[int], key: jax.Array) -> dict[str, dict[str, jax.Array]]:
    if len(dims) <= 1:
        raise ValueError(
            f"dims should be of length 2 or more, found length {len(dims)}"
        )

    in_features = dims[:-1]
    out_features = dims[1:]
    linear_keys = random.split(key, len(in_features))
    params = {
        f"linear_{i}": init_linear(in_features=ins, out_features=outs, key=linear_key)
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
        linear_params = params[f"linear_{i}"]
        X = forward_linear(params=linear_params, X=X)
        X = forward_activation(X)
        X = forward_dropout(X=X, p=p, key=dropout_key)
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


def init_layernorm(normalized_shape: int) -> dict[str, jax.Array]:
    if normalized_shape <= 0:
        raise ValueError(
            f"normalized_shape should be more than 0, found {normalized_shape}"
        )

    gamma = jnp.ones(normalized_shape)
    beta = jnp.zeros(normalized_shape)
    return {"gamma": gamma, "beta": beta}


def forward_layernorm(
    params: dict[str, jax.Array], X: jax.Array, eps: float = 1e-5
) -> jax.Array:
    if eps <= 0:
        raise ValueError(f"eps should be more than 0, found {eps}")

    gamma = params["gamma"]
    beta = params["beta"]
    mean = jnp.mean(X, axis=-1, keepdims=True)
    var = jnp.var(X, axis=-1, keepdims=True)
    return (X - mean) / jnp.sqrt(var + eps) * gamma + beta


def init_attention_head(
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
    return {
        "key_weights": key_weights,
        "query_weights": query_weights,
        "value_weights": value_weights,
    }


def forward_attention_head(
    params: dict[str, jax.Array],
    # (batch_size, block_size, embedding_dim)
    X: jax.Array,
    pad_mask: jax.Array,
    tril_mask: jax.Array | None = None,
    encoder_out: jax.Array | None = None,
    key: jax.Array | None = None,
) -> jax.Array:
    # encoder_out should only be provided to the unmasked, second multiheaded attention block in decoder blocks
    if encoder_out is not None and tril_mask is not None:
        raise ValueError(
            "encoder_out should only be provided to an unmasked attention block"
        )

    key_weights = params["key_weights"]
    query_weights = params["query_weights"]
    value_weights = params["value_weights"]

    # feature vector representing what each token is looking for in other tokens
    queries = X @ query_weights.T
    if encoder_out is not None:
        keys = encoder_out @ key_weights.T
        values = encoder_out @ value_weights.T
    else:
        # feature vector representing what each token contains
        keys = X @ key_weights.T
        # feature vector representing what each token conveys when other tokens pay attention to it
        values = X @ value_weights.T

    _, block_size, head_size = keys.shape
    attention = queries @ keys.mT  # (batch_size, block_size, block_size)
    attention /= math.sqrt(head_size)

    # this would only run in the first multiheaded attention block in decoder blocks
    if tril_mask is not None:
        attention = jnp.where(
            tril_mask[:block_size, :block_size] == 0, -jnp.inf, attention
        )

    # masking out positions where there's padding
    attention = jnp.where(jnp.logical_not(pad_mask[:, None, :]), -jnp.inf, attention)

    attention = jax.nn.softmax(attention, axis=-1)
    attention = forward_dropout(X=attention, p=0.1, key=key)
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
    attention_params = jax.vmap(init_attention_head, in_axes=(None, None, 0))(
        embedding_dim, head_size, head_keys
    )
    projection_params = init_linear(
        in_features=embedding_dim, out_features=embedding_dim, key=projection_key
    )
    return {
        "attention_heads": attention_params,
        "linear": projection_params,
    }


def forward_multiheaded_attention(
    params: dict[str, dict[str, jax.Array]],
    X: jax.Array,
    pad_mask: jax.Array,
    tril_mask: jax.Array | None = None,
    encoder_out: jax.Array | None = None,
    key: jax.Array | None = None,
) -> jax.Array:
    if encoder_out is not None and tril_mask is not None:
        raise ValueError(
            "encoder_out should only be provided to an unmasked attention block"
        )

    attention_params = params["attention_heads"]
    projection_params = params["linear"]
    if key is not None:
        num_heads, _, _ = attention_params["key_weights"].shape
        attention_dropout_key, projection_dropout_key = random.split(key, 2)
        attention_dropout_keys = random.split(attention_dropout_key, num_heads)
    else:
        attention_dropout_keys, projection_dropout_key = None, None

    # the return here is of shape (batch_size, block_size, num_heads, head_size)
    # but multiheaded attention concatenates along the feature dimension, so i need to reshape after
    attention_out = jax.vmap(
        forward_attention_head,
        in_axes=(0, None, None, None, None, 0),
        out_axes=2,
    )(attention_params, X, pad_mask, tril_mask, encoder_out, attention_dropout_keys)
    batch_size, block_size, _ = X.shape
    attention_out = attention_out.reshape((batch_size, block_size, -1))

    projection_out = forward_linear(params=projection_params, X=attention_out)
    projection_out = forward_dropout(
        X=projection_out, p=0.1, key=projection_dropout_key
    )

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

    prenorm_1_params = init_layernorm(normalized_shape=embedding_dim)
    prenorm_2_params = init_layernorm(normalized_shape=embedding_dim)
    multiheaded_attention_key, ffnn_key = random.split(key, 2)
    multiheaded_attention_params = init_multiheaded_attention(
        embedding_dim=embedding_dim, num_heads=num_heads, key=multiheaded_attention_key
    )
    ffnn_params = init_ffnn(
        dims=[embedding_dim, 4 * embedding_dim, embedding_dim], key=ffnn_key
    )
    return {
        "layernorm_1": prenorm_1_params,
        "multiheaded_attention": multiheaded_attention_params,
        "layernorm_2": prenorm_2_params,
        "ffnn": ffnn_params,
    }


def forward_encoder_block(
    params: dict[str, Any],
    X: jax.Array,
    qns_pad_mask: jax.Array,
    key: jax.Array | None = None,
) -> jax.Array:
    if key is not None:
        multiheaded_attention_dropout_key, ffnn_dropout_key = random.split(key, 2)
    else:
        multiheaded_attention_dropout_key, ffnn_dropout_key = None, None

    prenorm_1_params = params["layernorm_1"]
    multiheaded_attention_params = params["multiheaded_attention"]
    prenorm_2_params = params["layernorm_2"]
    ffnn_params = params["ffnn"]

    residual_stream = X
    pre_norm_1_out = forward_layernorm(params=prenorm_1_params, X=residual_stream)
    multiheaded_attention_out = forward_multiheaded_attention(
        params=multiheaded_attention_params,
        X=pre_norm_1_out,
        pad_mask=qns_pad_mask,
        key=multiheaded_attention_dropout_key,
    )
    residual_stream += multiheaded_attention_out

    pre_norm_2_out = forward_layernorm(params=prenorm_2_params, X=residual_stream)
    ffnn_out = forward_ffnn(
        params=ffnn_params,
        X=pre_norm_2_out,
        activations=(forward_gelu, forward_placeholder),
        dropout_ps=(0.0, 0.1),
        key=ffnn_dropout_key,
    )
    residual_stream += ffnn_out

    return residual_stream


def init_decoder_block(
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

    prenorm_1_params = init_layernorm(normalized_shape=embedding_dim)
    prenorm_2_params = init_layernorm(normalized_shape=embedding_dim)
    prenorm_3_params = init_layernorm(normalized_shape=embedding_dim)
    (
        masked_multiheaded_attention_key,
        cross_attention_key,
        ffnn_key,
    ) = random.split(key, 3)
    masked_multiheaded_attention_params = init_multiheaded_attention(
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        key=masked_multiheaded_attention_key,
    )
    cross_attention_params = init_multiheaded_attention(
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        key=cross_attention_key,
    )
    ffnn_params = init_ffnn(
        dims=[embedding_dim, 4 * embedding_dim, embedding_dim], key=ffnn_key
    )
    return {
        "layernorm_1": prenorm_1_params,
        "multiheaded_attention_1": masked_multiheaded_attention_params,
        "layernorm_2": prenorm_2_params,
        "multiheaded_attention_2": cross_attention_params,
        "layernorm_3": prenorm_3_params,
        "ffnn": ffnn_params,
    }


def forward_decoder_block(
    params: dict[str, Any],
    X: jax.Array,
    qns_pad_mask: jax.Array,
    ans_X_pad_mask: jax.Array,
    tril_mask: jax.Array,
    # should be normalized after the final encoder block
    encoder_out: jax.Array,
    key: jax.Array | None = None,
) -> jax.Array:
    if key is not None:
        (
            masked_multiheaded_attention_dropout_key,
            cross_attention_dropout_key,
            ffnn_dropout_key,
        ) = random.split(key, 3)
    else:
        (
            masked_multiheaded_attention_dropout_key,
            cross_attention_dropout_key,
            ffnn_dropout_key,
        ) = None, None, None

    prenorm_1_params = params["layernorm_1"]
    masked_multiheaded_attention_params = params["multiheaded_attention_1"]
    prenorm_2_params = params["layernorm_2"]
    cross_attention_params = params["multiheaded_attention_2"]
    prenorm_3_params = params["layernorm_3"]
    ffnn_params = params["ffnn"]

    residual_stream = X
    prenorm_1_out = forward_layernorm(params=prenorm_1_params, X=residual_stream)
    masked_multiheaded_attention_out = forward_multiheaded_attention(
        params=masked_multiheaded_attention_params,
        X=prenorm_1_out,
        pad_mask=ans_X_pad_mask,
        tril_mask=tril_mask,
        key=masked_multiheaded_attention_dropout_key,
    )
    residual_stream += masked_multiheaded_attention_out

    prenorm_2_out = forward_layernorm(params=prenorm_2_params, X=residual_stream)
    cross_attention_out = forward_multiheaded_attention(
        params=cross_attention_params,
        X=prenorm_2_out,
        pad_mask=qns_pad_mask,
        # is used to obtain the keys and values in attention heads
        encoder_out=encoder_out,
        key=cross_attention_dropout_key,
    )
    residual_stream += cross_attention_out

    prenorm_3_out = forward_layernorm(params=prenorm_3_params, X=residual_stream)
    ffnn_out = forward_ffnn(
        params=ffnn_params,
        X=prenorm_3_out,
        activations=(forward_gelu, forward_placeholder),
        dropout_ps=(0.0, 0.1),
        key=ffnn_dropout_key,
    )
    residual_stream += ffnn_out

    return residual_stream


@jax.jit
def forward_encode(
    params: dict[str, Any], qns: jax.Array, key: jax.Array | None = None
) -> jax.Array:
    input_token_embedding_table = params["input_token_embedding_table"]
    input_positional_embedding_table = params["input_positional_embedding_table"]
    encoder_blocks_params = params["encoder"]
    layernorm_1_params = params["layernorm_1"]

    if key is not None:
        encoder_block_keys = random.split(key, len(encoder_blocks_params))
    else:
        encoder_block_keys = (None,) * len(encoder_blocks_params)

    # (batch_size, max_qn_len, embedding_dim)
    input_token_embeddings = forward_embedding(
        embedding_table=input_token_embedding_table, X=qns
    )
    # (max_qn_len, embedding_dim)
    input_positional_embeddings = forward_embedding(
        embedding_table=input_positional_embedding_table,
        X=jnp.arange(qns.shape[1], dtype=jnp.uint8),
    )
    # (batch_size, max_qn_len, embedding_dim)
    input_residual_stream = input_token_embeddings + input_positional_embeddings

    for i, encoder_block_key in enumerate(encoder_block_keys):
        input_residual_stream = forward_encoder_block(
            params=encoder_blocks_params[f"encoder_block_{i}"],
            X=input_residual_stream,
            qns_pad_mask=qns,
            key=encoder_block_key,
        )

    encoder_out = forward_layernorm(params=layernorm_1_params, X=input_residual_stream)

    return encoder_out


@jax.jit
def forward_decode(
    params: dict[str, Any],
    qns: jax.Array,
    ans_X: jax.Array,
    tril_mask: jax.Array,
    encoder_out: jax.Array,
    key: jax.Array | None = None,
) -> jax.Array:
    output_token_embedding_table = params["output_token_embedding_table"]
    output_positional_embedding_table = params["output_positional_embedding_table"]
    decoder_blocks_params = params["decoder"]
    layernorm_2_params = params["layernorm_2"]
    linear_params = params["linear"]

    if key is not None:
        decoder_block_keys = random.split(key, len(decoder_blocks_params))
    else:
        decoder_block_keys = (None,) * len(decoder_blocks_params)

    # (batch_size, block_size, embedding_dim)
    output_token_embeddings = forward_embedding(
        embedding_table=output_token_embedding_table, X=ans_X
    )
    # (block_size, embedding_dim)
    # there are certain cases where ans will not be of length max_ans_len - 1, like in token generation
    # so i would need to truncate here
    output_positional_embeddings = forward_embedding(
        embedding_table=output_positional_embedding_table,
        X=jnp.arange(ans_X.shape[1], dtype=jnp.uint8),
    )
    # (batch_size, block_size, embedding_dim)
    output_residual_stream = output_token_embeddings + output_positional_embeddings

    for i, decoder_block_key in enumerate(decoder_block_keys):
        output_residual_stream = forward_decoder_block(
            params=decoder_blocks_params[f"decoder_block_{i}"],
            X=output_residual_stream,
            qns_pad_mask=qns,
            ans_X_pad_mask=ans_X,
            tril_mask=tril_mask,
            encoder_out=encoder_out,
            key=decoder_block_key,
        )

    decoder_out = forward_layernorm(params=layernorm_2_params, X=output_residual_stream)
    # (batch_size, block_size, vocab_size)
    logits = forward_linear(params=linear_params, X=decoder_out)

    return logits


# written for this architecture only, so not portable
@jax.jit
def forward(
    params: dict[str, Any],
    qns: jax.Array,
    ans_X: jax.Array,
    tril_mask: jax.Array,
    key: jax.Array | None = None,
) -> jax.Array:
    if key is not None:
        encoder_key, decoder_key = random.split(key, 2)
    else:
        encoder_key, decoder_key = None, None

    encoder_out = forward_encode(
        params=params,
        qns=qns,
        key=encoder_key,
    )
    logits = forward_decode(
        params=params,
        qns=qns,
        ans_X=ans_X,
        tril_mask=tril_mask,
        encoder_out=encoder_out,
        key=decoder_key,
    )

    return logits


def generate(
    params: dict[str, Any],
    qns: jax.Array,
    tril_mask: jax.Array,
    max_tokens: int,
    ids: tuple[int, int, int] = (0, 1, 2),
) -> jax.Array:
    pad_id, bos_id, eos_id = ids
    batch_size = qns.shape[0]

    ans_X = jnp.full((batch_size, max_tokens), pad_id, dtype=jnp.uint8)
    ans_X = ans_X.at[:, 0].set(bos_id)
    done = jnp.zeros((batch_size,), dtype=jnp.bool)

    encoder_out = forward_encode(params=params, qns=qns)
    for i in range(max_tokens - 1):
        logits = forward_decode(
            params=params,
            qns=qns,
            ans_X=ans_X[:, :-1],
            tril_mask=tril_mask,
            encoder_out=encoder_out,
        )
        # (batch_size,)
        next_tokens = jnp.argmax(logits[:, i, :], axis=-1)
        # qns which have predicted end of sequences will output pads after
        next_tokens = jnp.where(done, pad_id, next_tokens)
        ans_X = ans_X.at[:, i + 1].set(next_tokens)

        # | has higher precedence than ==, so brackets are required
        done = done | (next_tokens == eos_id)
        if jnp.all(done):
            break

    return ans_X


# per sample and numerically stable
def _cross_entropy_loss(logits: jax.Array, ans_y: jax.Array) -> jax.Array:
    m = jnp.max(logits)
    return -logits[ans_y] + m + jnp.log(jnp.sum(jnp.exp(logits - m)))


# wrapper function to reshape before passing it to actual loss calculations
def cross_entropy_loss(logits: jax.Array, ans_y: jax.Array) -> jax.Array:
    batch_size, block_size, n_embeddings = logits.shape
    reshaped_logits = logits.reshape((batch_size * block_size, n_embeddings))
    reshaped_y = ans_y.reshape((batch_size * block_size,))

    loss = jax.vmap(_cross_entropy_loss)(reshaped_logits, reshaped_y)
    # ignoring padding
    pad_mask = jnp.where(reshaped_y, 1, 0)
    return jnp.sum(loss * pad_mask) / jnp.sum(pad_mask)


# the key maybe optional like in the case of getting validation loss, where i don't need dropout
@jax.jit
def forward_loss(
    params: dict[str, Any],
    qns: jax.Array,
    ans_X: jax.Array,
    ans_y: jax.Array,
    tril_mask: jax.Array,
    key: jax.Array | None = None,
) -> jax.Array:
    logits = forward(params=params, qns=qns, ans_X=ans_X, tril_mask=tril_mask, key=key)
    loss = cross_entropy_loss(logits=logits, ans_y=ans_y)
    return loss


# the key here is not optional since i'll only be calling this during training loops, where dropout is necessary
@jax.jit
def forward_loss_backward[T](
    params: T,
    qns: jax.Array,
    ans_X: jax.Array,
    ans_y: jax.Array,
    tril_mask: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, T]:
    loss, grad = jax.value_and_grad(forward_loss)(
        params, qns=qns, ans_X=ans_X, ans_y=ans_y, tril_mask=tril_mask, key=key
    )
    return loss, grad
