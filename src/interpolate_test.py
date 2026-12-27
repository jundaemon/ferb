import jax.numpy as jnp
import numpy as np
from etils import epath
from orbax.checkpoint import v1 as ocp

from ferb import (
    CHECKPOINTS_DIR,
    DATASET_DIR,
    EVAL_SAMPLE_SIZE,
    MAX_ANS_LEN,
    MAX_QN_LEN,
    TOPIC,
)
from ferb.nn import generate
from ferb.util import decode, load_batch_from_file, write_to_file

if __name__ == "__main__":
    checkpoints_dir = epath.Path(CHECKPOINTS_DIR)
    latest_checkpoint_name = epath.Path("model_checkpoint_2")
    params = ocp.load(checkpoints_dir / latest_checkpoint_name)

    tril_mask = jnp.tril(jnp.ones((MAX_ANS_LEN - 1, MAX_ANS_LEN - 1), dtype=jnp.uint8))
    correct = 0
    wrong_qns = []
    wrong_ans = []
    wrong_generated = []
    for qns, ans in load_batch_from_file(
        path=f"{DATASET_DIR}/x_test/{TOPIC}", batch_size=1
    ):
        desired_qn_shape = (1, MAX_QN_LEN)
        desired_ans_shape = (1, MAX_ANS_LEN)
        assert qns.shape == desired_qn_shape, (
            f"qns.shape: {qns.shape} != {desired_qn_shape}"
        )
        assert qns.dtype == np.uint8, f"qns.dtype: {qns.dtype} != np.uint8"
        assert ans.shape == desired_ans_shape, (
            f"ans.shape: {ans.shape} != {desired_ans_shape}"
        )
        assert ans.dtype == np.uint8, f"ans.dtype: {ans.dtype} != np.uint8"

        jnp_qns = jnp.array(qns)
        jnp_ans = jnp.array(ans)
        # generate answer
        generated = generate(
            params=params, qns=jnp_qns, tril_mask=tril_mask, max_tokens=MAX_ANS_LEN
        )
        # compare the generated output to the actual answer and save questions that were answered wrongly
        if jnp.all(generated == jnp_ans):
            correct += 1
        else:
            str_qns = decode(qns.ravel().tolist())
            str_ans = decode(ans.ravel().tolist())
            str_generated = decode(generated.ravel().tolist())
            wrong_qns.append(str_qns)
            wrong_ans.append(str_ans)
            wrong_generated.append(str_generated)

    text = f"accuracy: {correct}/{EVAL_SAMPLE_SIZE}\n\nquestions that the model got wrong\n"
    for qn, ans, generated in zip(wrong_qns, wrong_ans, wrong_generated):
        text += f"question: {qn}\nanswer: {ans}\ngenerated output: {generated}\n\n"
    write_to_file("interpolate_test.txt", text)
