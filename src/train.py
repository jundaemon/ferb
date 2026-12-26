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
    forward_loss_backward,
    init_decoder_block,
    init_embedding,
    init_encoder_block,
    init_layernorm,
    init_linear,
)
from ferb.optim import get_lr, init_moment_estimates, update_params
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
        "layernorm_1": init_layernorm(normalized_shape=EMBEDDING_DIM),
        "output_token_embedding_table": init_embedding(
            num_embeddings=VOCAB_SIZE,
            embedding_dim=EMBEDDING_DIM,
            key=jax.random.key(SEED),
        ),
        "output_positional_embedding_table": init_embedding(
            # account for slicing ans to obtain X y pairs
            num_embeddings=MAX_ANS_LEN - 1,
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
        "layernorm_2": init_layernorm(normalized_shape=EMBEDDING_DIM),
        "linear": init_linear(
            in_features=EMBEDDING_DIM, out_features=VOCAB_SIZE, key=jax.random.key(SEED)
        ),
    }

    first_moment_estimates = init_moment_estimates(params)
    second_moment_estimates = init_moment_estimates(params)
    step_number = 1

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

            desired_qn_shape = (BATCH_SIZE, MAX_QN_LEN)
            desired_ans_shape = (BATCH_SIZE, MAX_ANS_LEN)
            assert qns.shape == desired_qn_shape, (
                f"qns.shape: {qns.shape} != {desired_qn_shape}, in epoch {epoch}, batch {i}",
            )
            assert qns.dtype == np.uint8, (
                f"qns.dtype: {qns.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )
            assert ans.shape == desired_ans_shape, (
                f"ans.shape: {ans.shape} != {desired_ans_shape}, in epoch {epoch}, batch {i}"
            )
            assert ans.dtype == np.uint8, (
                f"ans.dtype: {ans.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )

            ans_X = ans[:, :-1]
            ans_y = ans[:, 1:]

            desired_ans_Xy_shape = (BATCH_SIZE, MAX_ANS_LEN - 1)
            assert ans_X.shape == desired_ans_Xy_shape, (
                f"ans_X.shape: {ans_X.shape} != {desired_ans_Xy_shape}, in epoch {epoch}, batch {i}"
            )
            assert ans_y.shape == desired_ans_Xy_shape, (
                f"ans_y.shape: {ans_y.shape} != {desired_ans_Xy_shape}, in epoch {epoch}, batch {i}"
            )

            # uncommited data on default device
            qns = jnp.array(qns)
            ans_X = jnp.array(ans_X)
            ans_y = jnp.array(ans_y)

            train_loss, grads = forward_loss_backward(
                params=params,
                qns=qns,
                ans_X=ans_X,
                ans_y=ans_y,
                key=jax.random.key(SEED),
            )

            lr = get_lr(embedding_dim=EMBEDDING_DIM, step_number=step_number)
            params, first_moment_estimates, second_moment_estimates = update_params(
                params=params,
                first_moment_estimates=first_moment_estimates,
                second_moment_estimates=second_moment_estimates,
                grads=grads,
                step_number=step_number,
                lr=lr,
            )
            step_number += 1
