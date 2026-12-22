import jax
import jax.numpy as jnp
import numpy as np

from ferb import (
    BATCH_SIZE,
    EMBEDDING_DIM,
    MAX_ANS_LEN,
    MAX_QN_LEN,
    PER_FILE_BATCH_SIZE,
    SEED,
    VOCAB_SIZE,
)
from ferb.nn import forward, init_embedding
from ferb.util import concat_and_shuffle_batch, load_batch_from_file

if __name__ == "__main__":
    (
        input_token_embedding_key,
        input_positional_embedding_key,
        output_token_embedding_key,
        output_positional_embedding_key,
    ) = jax.random.split(jax.random.PRNGKey(SEED), 4)

    params = {
        "input_token_embedding_table": init_embedding(
            VOCAB_SIZE, EMBEDDING_DIM, input_token_embedding_key
        ),
        "input_positional_embedding_table": init_embedding(
            MAX_QN_LEN, EMBEDDING_DIM, input_positional_embedding_key
        ),
        "output_token_embedding_table": init_embedding(
            VOCAB_SIZE, EMBEDDING_DIM, output_token_embedding_key
        ),
        "output_positional_embedding_table": init_embedding(
            MAX_ANS_LEN, EMBEDDING_DIM, output_positional_embedding_key
        ),
    }

    shuffle_rng = np.random.default_rng(SEED)
    for epoch in range(5_000):
        for i, (easy_batch, medium_batch, hard_batch) in enumerate(
            zip(
                load_batch_from_file(
                    "mathematics_dataset-v1.0/train-easy/calculus__differentiate.txt",
                    PER_FILE_BATCH_SIZE,
                ),
                load_batch_from_file(
                    "mathematics_dataset-v1.0/train-medium/calculus__differentiate.txt",
                    PER_FILE_BATCH_SIZE,
                ),
                load_batch_from_file(
                    "mathematics_dataset-v1.0/train-hard/calculus__differentiate.txt",
                    PER_FILE_BATCH_SIZE,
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

            forward(params, qns, ans)
            break
        break
