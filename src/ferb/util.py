from collections.abc import Iterator
from itertools import batched

import numpy as np
from etils import epath
from matplotlib import pyplot as plt
from numpy import random
from numpy.typing import NDArray

from ferb import BOS_ID, EOS_ID, ITOS, MAX_ANS_LEN, MAX_QN_LEN, PAD_ID, STOI


def encode(text: str, add_special: bool = False) -> list[int]:
    encoded = [STOI[char] for char in text]
    return [BOS_ID] + encoded + [EOS_ID] if add_special else encoded


def decode(encoded: list[int]) -> str:
    return "".join(
        [
            ITOS[encoding]
            for encoding in encoded
            if encoding not in (PAD_ID, BOS_ID, EOS_ID)
        ]
    )


def pad(encoded: list[int], pad_to: int) -> list[int]:
    to_pad = pad_to - len(encoded)
    padded = encoded + [PAD_ID for _ in range(to_pad)]
    return padded


def load_batch_from_file(
    path: str, batch_size: int
) -> Iterator[tuple[NDArray[np.uint8], NDArray[np.uint8]]]:
    lines = batch_size * 2
    with open(path, mode="r", encoding="utf-8") as f:
        for batch in batched(f, lines):
            if len(batch) != lines:
                continue

            cleaned_batch = tuple(text.strip() for text in batch)

            qns = tuple(cleaned_batch[0::2])  # questions on even lines
            ans = tuple(cleaned_batch[1::2])  # answers on odd lines

            encoded_qns = tuple(encode(text) for text in qns)
            encoded_ans = tuple(encode(text, add_special=True) for text in ans)

            padded_qns = tuple(
                pad(encoded, pad_to=MAX_QN_LEN) for encoded in encoded_qns
            )
            padded_ans = tuple(
                pad(encoded, pad_to=MAX_ANS_LEN) for encoded in encoded_ans
            )

            np_qns = np.array(padded_qns, dtype=np.uint8)
            np_ans = np.array(padded_ans, dtype=np.uint8)

            yield (np_qns, np_ans)


def concat_and_shuffle_batch(
    *args: tuple[NDArray[np.uint8], NDArray[np.uint8]], rng: random.Generator
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    qns = tuple(pair[0] for pair in args)
    ans = tuple(pair[1] for pair in args)

    qns_concatenated = np.concat(qns)
    ans_concatenated = np.concat(ans)

    shuffled_indices = rng.permutation(len(qns_concatenated))
    qns_shuffled = qns_concatenated[shuffled_indices]
    ans_shuffled = ans_concatenated[shuffled_indices]

    return qns_shuffled, ans_shuffled


def split_valid_test(init_path: str, valid_path: str, test_path: str) -> None:
    with open(init_path, mode="r", encoding="utf-8") as f:
        lines = f.readlines()
    middle = len(lines) // 2

    with open(valid_path, mode="w", encoding="utf-8") as f:
        f.writelines(lines[:middle])
    with open(test_path, mode="w", encoding="utf-8") as f:
        f.writelines(lines[middle:])


def plot_array(
    path: epath.Path,
    x: NDArray[np.int64],
    y: NDArray[np.float32],
    xlabel: str,
    ylabel: str,
) -> None:
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(path)
    plt.close("all")


def write_to_file(path: str, text: str) -> None:
    with open(path, mode="w", encoding="utf-8") as f:
        f.write(text)
