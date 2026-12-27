import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint.experimental.v1 as ocp
from etils import epath

from ferb import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    DATASET_DIR,
    EMBEDDING_DIM,
    EPOCHS,
    EVAL_BATCH_SIZE,
    EVAL_SAMPLE_SIZE,
    EVAL_STEPS,
    MAX_ANS_LEN,
    MAX_QN_LEN,
    N_BLOCKS,
    N_HEADS,
    PER_FILE_BATCH_SIZE,
    PER_FILE_SAMPLE_SIZE,
    PLOTS_DIR,
    TOPIC,
    VOCAB_SIZE,
)
from ferb.nn import (
    forward_loss,
    forward_loss_backward,
    generate,
    init_decoder_block,
    init_embedding,
    init_encoder_block,
    init_layernorm,
    init_linear,
)
from ferb.optim import get_lr, init_moment_estimates, update_params
from ferb.util import concat_and_shuffle_batch, load_batch_from_file, plot_array

if __name__ == "__main__":
    # initialize keys
    (
        input_token_embedding_table_key,
        input_positional_embedding_table_key,
        encoder_key,
        output_token_embedding_table_key,
        output_positional_embedding_table_key,
        decoder_key,
        linear_key,
    ) = jax.random.split(jax.random.key(0), 7)

    # initialize training parameters
    params = {
        "input_token_embedding_table": init_embedding(
            num_embeddings=VOCAB_SIZE,
            embedding_dim=EMBEDDING_DIM,
            key=input_token_embedding_table_key,
        ),
        "input_positional_embedding_table": init_embedding(
            num_embeddings=MAX_QN_LEN,
            embedding_dim=EMBEDDING_DIM,
            key=input_positional_embedding_table_key,
        ),
        "encoder": {
            f"encoder_block_{i}": init_encoder_block(
                embedding_dim=EMBEDDING_DIM,
                num_heads=N_HEADS,
                key=encoder_block_key,
            )
            for i, encoder_block_key in enumerate(
                jax.random.split(encoder_key, N_BLOCKS)
            )
        },
        "layernorm_1": init_layernorm(normalized_shape=EMBEDDING_DIM),
        "output_token_embedding_table": init_embedding(
            num_embeddings=VOCAB_SIZE,
            embedding_dim=EMBEDDING_DIM,
            key=output_token_embedding_table_key,
        ),
        "output_positional_embedding_table": init_embedding(
            # account for slicing ans to obtain X y pairs
            num_embeddings=MAX_ANS_LEN - 1,
            embedding_dim=EMBEDDING_DIM,
            key=output_positional_embedding_table_key,
        ),
        "decoder": {
            f"decoder_block_{i}": init_decoder_block(
                embedding_dim=EMBEDDING_DIM,
                num_heads=N_HEADS,
                key=decoder_block_key,
            )
            for i, decoder_block_key in enumerate(
                jax.random.split(decoder_key, N_BLOCKS)
            )
        },
        "layernorm_2": init_layernorm(normalized_shape=EMBEDDING_DIM),
        "linear": init_linear(
            in_features=EMBEDDING_DIM, out_features=VOCAB_SIZE, key=linear_key
        ),
    }

    # initialize training needs
    tril_mask = jnp.tril(jnp.ones((MAX_ANS_LEN - 1, MAX_ANS_LEN - 1), dtype=jnp.uint8))
    first_moment_estimates = init_moment_estimates(params)
    second_moment_estimates = init_moment_estimates(params)
    step_number = 0

    # initialize arrays for plotting
    train_loss_through_steps = np.zeros(
        PER_FILE_SAMPLE_SIZE // PER_FILE_BATCH_SIZE * EPOCHS, dtype=np.float32
    )
    valid_loss_through_epochs = np.zeros(EPOCHS, dtype=np.float32)
    valid_accuracy_through_epochs = np.zeros(EPOCHS, dtype=np.float32)

    # initialize checkpoint directory
    checkpoints_dir = epath.Path(CHECKPOINTS_DIR).resolve()
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(EPOCHS):
        print(f"started training loop, epoch {epoch}")
        shuffle_rng = np.random.default_rng(epoch)
        for easy_batch, medium_batch, hard_batch in zip(
            load_batch_from_file(
                path=f"{DATASET_DIR}/train-easy/{TOPIC}",
                batch_size=PER_FILE_BATCH_SIZE,
            ),
            load_batch_from_file(
                path=f"{DATASET_DIR}/train-medium/{TOPIC}",
                batch_size=PER_FILE_BATCH_SIZE,
            ),
            load_batch_from_file(
                path=f"{DATASET_DIR}/train-hard/{TOPIC}",
                batch_size=PER_FILE_BATCH_SIZE,
            ),
        ):
            step_number += 1

            # shuffle within batch
            qns, ans = concat_and_shuffle_batch(
                easy_batch, medium_batch, hard_batch, rng=shuffle_rng
            )
            desired_qn_shape = (BATCH_SIZE, MAX_QN_LEN)
            desired_ans_shape = (BATCH_SIZE, MAX_ANS_LEN)
            assert qns.shape == desired_qn_shape, (
                f"qns.shape: {qns.shape} != {desired_qn_shape}"
            )
            assert qns.dtype == np.uint8, f"qns.dtype: {qns.dtype} != np.uint8"
            assert ans.shape == desired_ans_shape, (
                f"ans.shape: {ans.shape} != {desired_ans_shape}"
            )
            assert ans.dtype == np.uint8, f"ans.dtype: {ans.dtype} != np.uint8"

            # obtain features and labels
            ans_X = ans[:, :-1]
            ans_y = ans[:, 1:]
            desired_ans_Xy_shape = (BATCH_SIZE, MAX_ANS_LEN - 1)
            assert ans_X.shape == desired_ans_Xy_shape, (
                f"ans_X.shape: {ans_X.shape} != {desired_ans_Xy_shape}"
            )
            assert ans_y.shape == desired_ans_Xy_shape, (
                f"ans_y.shape: {ans_y.shape} != {desired_ans_Xy_shape}"
            )

            # uncommited data on default device
            qns = jnp.array(qns)
            ans_X = jnp.array(ans_X)
            ans_y = jnp.array(ans_y)
            # do the forward pass, loss calculation and backpropagation
            train_loss, grads = forward_loss_backward(
                params=params,
                qns=qns,
                ans_X=ans_X,
                ans_y=ans_y,
                tril_mask=tril_mask,
                key=jax.random.key(step_number),
            )
            train_loss_through_steps[step_number - 1] = train_loss.item()

            # getting learning rate from scheduler and updating the parameters
            lr = get_lr(embedding_dim=EMBEDDING_DIM, step_number=step_number)
            params, first_moment_estimates, second_moment_estimates = update_params(
                params=params,
                first_moment_estimates=first_moment_estimates,
                second_moment_estimates=second_moment_estimates,
                grads=grads,
                step_number=step_number,
                lr=lr,
            )
        # fmt: off
        print(f"finished training loop, epoch {epoch}")
        print(f"final training loss for epoch {epoch} is {train_loss_through_steps[step_number - 1]}")

        print(f"saving checkpointables, epoch {epoch}")
        model_checkpoint_path = checkpoints_dir / f"model_checkpoint_{epoch}"
        first_moment_estimates_checkpoint_path = checkpoints_dir / f"first_moment_estimates_checkpoint_{epoch}"
        second_moment_estimates_checkpoint_path = checkpoints_dir / f"second_moment_estimates_checkpoint_{epoch}"

        resp_1 = ocp.save_async(model_checkpoint_path, params)
        resp_2 = ocp.save_async(first_moment_estimates_checkpoint_path, first_moment_estimates)
        resp_3 = ocp.save_async(second_moment_estimates_checkpoint_path, second_moment_estimates)

        resp_1.result()
        resp_2.result()
        resp_3.result()
        print(f"finished saving checkpointables, epoch {epoch}")

        print(f"starting eval loop, epoch {epoch}")
        # fmt: on

        for qns, ans in load_batch_from_file(
            path=f"{DATASET_DIR}/x_valid/{TOPIC}", batch_size=EVAL_BATCH_SIZE
        ):
            desired_qns_shape = (EVAL_BATCH_SIZE, MAX_QN_LEN)
            desired_ans_shape = (EVAL_BATCH_SIZE, MAX_ANS_LEN)
            assert qns.shape == desired_qns_shape, (
                f"qns.shape: {qns.shape} != {desired_qns_shape}"
            )
            assert qns.dtype == np.uint8, f"qns.dtype: {qns.dtype} != np.uint8"
            assert ans.shape == desired_ans_shape, (
                f"ans.shape: {ans.shape} != {desired_ans_shape}"
            )
            assert ans.dtype == np.uint8, f"ans.dtype: {ans.dtype} != np.uint8"

            ans_X = ans[:, :-1]
            ans_y = ans[:, 1:]
            desired_ans_Xy_shape = (EVAL_BATCH_SIZE, MAX_ANS_LEN - 1)
            assert ans_X.shape == desired_ans_Xy_shape, (
                f"ans_X.shape: {ans_X.shape} != {desired_ans_Xy_shape}"
            )
            assert ans_y.shape == desired_ans_Xy_shape, (
                f"ans_y.shape: {ans_y.shape} != {desired_ans_Xy_shape}"
            )

            qns = jnp.array(qns)
            ans_X = jnp.array(ans_X)
            ans_y = jnp.array(ans_y)
            # do the forward pass and loss calculation
            valid_loss_through_epochs[epoch] += (
                forward_loss(
                    params=params,
                    qns=qns,
                    ans_X=ans_X,
                    ans_y=ans_y,
                    tril_mask=tril_mask,
                ).item()
                / EVAL_STEPS
            )

            # generate answers from a single beginning of sequence token
            generated = generate(
                params=params, qns=qns, tril_mask=tril_mask, max_tokens=MAX_ANS_LEN
            )
            # compare generated answers to the target answers on the token level
            valid_accuracy_through_epochs[epoch] += (
                jnp.sum(jnp.all(generated == ans, axis=-1)).item() / EVAL_SAMPLE_SIZE
            )

        # fmt: off
        print(f"finished eval loop, epoch {epoch}")
        print(f"final valid loss for epoch {epoch} is {valid_loss_through_epochs[epoch]}")
        print(f"final valid accuracy for epoch {epoch} is {valid_accuracy_through_epochs[epoch]}")
        # fmt: on

    plots_dir = epath.Path(PLOTS_DIR).resolve()
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_array(
        plots_dir / "train_loss.png",
        np.arange(1, len(train_loss_through_steps) + 1, dtype=np.int64),
        train_loss_through_steps,
        "time steps",
        "train loss",
    )
    plot_array(
        plots_dir / "valid_loss.png",
        np.arange(1, len(valid_loss_through_epochs) + 1, dtype=np.int64),
        valid_loss_through_epochs,
        "epochs",
        "valid loss",
    )
    plot_array(
        plots_dir / "valid_accuracy.png",
        np.arange(1, len(valid_accuracy_through_epochs) + 1, dtype=np.int64),
        valid_accuracy_through_epochs,
        "epochs",
        "valid accuracy",
    )

    """
    started training loop, epoch 0
    finished training loop, epoch 0
    final training loss for epoch 0 is 0.007084174081683159
    saving checkpointables, epoch 0
    finished saving checkpointables, epoch 0
    starting eval loop, epoch 0
    finished eval loop, epoch 0
    final valid loss for epoch 0 is 0.0020329623948782682
    final valid accuracy for epoch 0 is 0.9901999831199646
    started training loop, epoch 1
    finished training loop, epoch 1
    final training loss for epoch 1 is 0.005544009618461132
    saving checkpointables, epoch 1
    finished saving checkpointables, epoch 1
    starting eval loop, epoch 1
    finished eval loop, epoch 1
    final valid loss for epoch 1 is 0.00015191108104772866
    final valid accuracy for epoch 1 is 0.9994001388549805
    started training loop, epoch 2
    finished training loop, epoch 2
    final training loss for epoch 2 is 0.0008442297112196684
    saving checkpointables, epoch 2
    finished saving checkpointables, epoch 2
    starting eval loop, epoch 2
    finished eval loop, epoch 2
    final valid loss for epoch 2 is 9.497501014266163e-05
    final valid accuracy for epoch 2 is 0.9996001720428467
    """
