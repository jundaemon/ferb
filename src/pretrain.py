import jax
import jax.numpy as jnp
import numpy as np

from ferb import (
    BATCH_SIZE,
    DATASET_DIR,
    EMBEDDING_DIM,
    EPOCHS,
    MAX_ANS_LEN,
    MAX_QN_LEN,
    N_BLOCKS,
    N_HEADS,
    PER_FILE_BATCH_SIZE,
    SEED,
    TOPIC,
    TRAIN_EASY,
    TRAIN_HARD,
    TRAIN_MEDIUM,
    VOCAB_SIZE,
)
from ferb.nn import (
    forward,
    init_decoder_block,
    init_embedding,
    init_encoder_block,
    init_layer_norm_1d,
    init_linear,
)
from ferb.util import concat_and_shuffle_batch, load_batch_from_file

if __name__ == "__main__":
    params = {
        "input_token_embedding_table": init_embedding(
            num_embeddings=VOCAB_SIZE,
            embedding_dim=EMBEDDING_DIM,
            key=jax.random.key(SEED),
        ),
        "input_positional_embedding_table": init_embedding(
            num_embeddings=MAX_QN_LEN,
            embedding_dim=EMBEDDING_DIM,
            key=jax.random.key(SEED),
        ),
        "encoder": {
            f"encoder_block_{i}": init_encoder_block(
                embedding_dim=EMBEDDING_DIM,
                num_heads=N_HEADS,
                key=encoder_block_key,
            )
            for i, encoder_block_key in enumerate(
                jax.random.split(jax.random.key(SEED), N_BLOCKS)
            )
        },
        "layer_norm_1": init_layer_norm_1d(normalized_shape=EMBEDDING_DIM),
        "output_token_embedding_table": init_embedding(
            num_embeddings=VOCAB_SIZE,
            embedding_dim=EMBEDDING_DIM,
            key=jax.random.key(SEED),
        ),
        "output_positional_embedding_table": init_embedding(
            num_embeddings=MAX_ANS_LEN,
            embedding_dim=EMBEDDING_DIM,
            key=jax.random.key(SEED),
        ),
        "decoder": {
            f"decoder_block_{i}": init_decoder_block(
                embedding_dim=EMBEDDING_DIM,
                num_heads=N_HEADS,
                key=decoder_block_key,
            )
            for i, decoder_block_key in enumerate(
                jax.random.split(jax.random.key(SEED), N_BLOCKS)
            )
        },
        "layer_norm_2": init_layer_norm_1d(normalized_shape=EMBEDDING_DIM),
        "linear": init_linear(
            in_features=EMBEDDING_DIM, out_features=VOCAB_SIZE, key=jax.random.key(SEED)
        ),
    }

    shuffle_rng = np.random.default_rng(SEED)
    for epoch in range(EPOCHS):
        for i, (easy_batch, medium_batch, hard_batch) in enumerate(
            zip(
                load_batch_from_file(
                    path=f"{DATASET_DIR}/{TRAIN_EASY}/{TOPIC}",
                    batch_size=PER_FILE_BATCH_SIZE,
                ),
                load_batch_from_file(
                    path=f"{DATASET_DIR}/{TRAIN_MEDIUM}/{TOPIC}",
                    batch_size=PER_FILE_BATCH_SIZE,
                ),
                load_batch_from_file(
                    path=f"{DATASET_DIR}/{TRAIN_HARD}/{TOPIC}",
                    batch_size=PER_FILE_BATCH_SIZE,
                ),
            )
        ):
            qns, ans = concat_and_shuffle_batch(
                easy_batch, medium_batch, hard_batch, rng=shuffle_rng
            )

            assert qns.shape == (BATCH_SIZE, MAX_QN_LEN), (
                f"qns.shape: {qns.shape} != {(BATCH_SIZE, MAX_QN_LEN)}, in epoch {epoch}, batch {i}",
            )
            assert qns.dtype == np.uint8, (
                f"qns.dtype: {qns.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )
            assert ans.shape == (BATCH_SIZE, MAX_ANS_LEN), (
                f"ans.shape: {ans.shape} != {(BATCH_SIZE, MAX_ANS_LEN)}, in epoch {epoch}, batch {i}"
            )
            assert ans.dtype == np.uint8, (
                f"ans.dtype: {ans.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )

            qns = jnp.array(qns)  # uncommited data on default device
            ans = jnp.array(ans)

            forward(params, qns, ans, jax.random.key(SEED))
            break
        break
