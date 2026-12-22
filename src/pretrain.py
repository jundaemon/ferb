import jax
import jax.numpy as jnp
import numpy as np

from ferb import _CPU
from ferb.nn import forward, init_embedding
from ferb.util import (
    MAX_ANS_LEN,
    MAX_QN_LEN,
    VOCAB_SIZE,
    concat_and_shuffle_batch,
    load_batch_from_file,
)

_DATASET_DIR = "mathematics_dataset-v1.0"
_TRAIN_EASY_DIR = "train-easy"
_TRAIN_MEDIUM_DIR = "train-medium"
_TRAIN_HARD_DIR = "train-hard"
_TOPIC_CHOICE = "calculus__differentiate.txt"

_PER_FILE_BATCH_SIZE = 18  # each file has 666666 pairs, so this should divide nicely
_BATCH_SIZE = _PER_FILE_BATCH_SIZE * 3
_SHUFFLE_SEED = 0

_PRNG_SEED = 0
_EMBEDDING_DIM = 64
_EPOCHS = 5_000

if __name__ == "__main__":
    (
        input_token_embedding_key,
        input_positional_embedding_key,
        output_token_embedding_key,
        output_positional_embedding_key,
    ) = jax.random.split(jax.random.PRNGKey(_PRNG_SEED), 4)

    params = {
        "input_token_embedding": init_embedding(
            VOCAB_SIZE, _EMBEDDING_DIM, input_token_embedding_key
        ),
        "input_positional_embedding": init_embedding(
            MAX_QN_LEN, _EMBEDDING_DIM, input_positional_embedding_key
        ),
        "output_token_embedding": init_embedding(
            VOCAB_SIZE, _EMBEDDING_DIM, output_token_embedding_key
        ),
        "output_positional_embedding": init_embedding(
            MAX_ANS_LEN, _EMBEDDING_DIM, output_positional_embedding_key
        ),
    }

    shuffle_rng = np.random.default_rng(_SHUFFLE_SEED)
    for epoch in range(_EPOCHS):
        for i, (easy_batch, medium_batch, hard_batch) in enumerate(
            zip(
                load_batch_from_file(
                    f"{_DATASET_DIR}/{_TRAIN_EASY_DIR}/{_TOPIC_CHOICE}",
                    _PER_FILE_BATCH_SIZE,
                ),
                load_batch_from_file(
                    f"{_DATASET_DIR}/{_TRAIN_MEDIUM_DIR}/{_TOPIC_CHOICE}",
                    _PER_FILE_BATCH_SIZE,
                ),
                load_batch_from_file(
                    f"{_DATASET_DIR}/{_TRAIN_HARD_DIR}/{_TOPIC_CHOICE}",
                    _PER_FILE_BATCH_SIZE,
                ),
            )
        ):
            qns, ans = concat_and_shuffle_batch(
                easy_batch, medium_batch, hard_batch, rng=shuffle_rng
            )

            assert qns.shape == (_BATCH_SIZE, MAX_QN_LEN), (
                f"qns.shape: {qns.shape} != {(_BATCH_SIZE, MAX_QN_LEN)}, in epoch {epoch}, batch {i}",
            )
            assert qns.dtype == np.uint8, (
                f"qns.dtype: {qns.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )
            assert ans.shape == (_BATCH_SIZE, MAX_ANS_LEN), (
                f"ans.shape: {ans.shape} != {(_BATCH_SIZE, MAX_ANS_LEN)}, in epoch {epoch}, batch {i}"
            )
            assert ans.dtype == np.uint8, (
                f"ans.dtype: {ans.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )

            if _CPU:
                qns = jnp.asarray(qns)  # share the underlying buffer
                ans = jnp.asarray(ans)
            else:
                qns = jnp.array(qns)  # transfer and commit data to accelerator
                ans = jnp.array(ans)

            forward(qns, ans, params)
