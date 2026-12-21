import numpy as np
from numpy import random

from ferb.util import (
    MAX_ANS_LEN,
    MAX_QN_LEN,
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

_EPOCHS = 5_000

if __name__ == "__main__":
    shuffle_rng = random.default_rng(_SHUFFLE_SEED)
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
            X, y = concat_and_shuffle_batch(
                easy_batch, medium_batch, hard_batch, rng=shuffle_rng
            )

            assert X.shape == (_BATCH_SIZE, MAX_QN_LEN), (
                f"X.shape: {X.shape} != {(_BATCH_SIZE, MAX_QN_LEN)}, in epoch {epoch}, batch {i}",
            )
            assert X.dtype == np.uint8, (
                f"X.dtype: {X.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )
            assert X.shape == (_BATCH_SIZE, MAX_ANS_LEN), (
                f"y.shape: {y.shape} != {(_BATCH_SIZE, MAX_ANS_LEN)}, in epoch {epoch}, batch {i}"
            )
            assert y.dtype == np.uint8, (
                f"y.dtype: {y.dtype} != np.uint8, in epoch {epoch}, batch {i}"
            )
