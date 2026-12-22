import string
from collections.abc import Iterator
from itertools import batched

import numpy as np
from numpy import random
from numpy.typing import NDArray

_SPECIAL = ["<PAD>", "<BOS>", "<EOS>"]
_CHARS = _SPECIAL + list(string.printable)
VOCAB_SIZE = len(_CHARS)

_STOI = {char: i for i, char in enumerate(_CHARS)}
_ITOS = {i: char for i, char in enumerate(_CHARS)}

MAX_QN_LEN = 160
MAX_ANS_LEN = 32  # accounting for beginning and end of sequence
_PAD_I = _STOI["<PAD>"]
_BOS_I = _STOI["<BOS>"]
_EOS_I = _STOI["<EOS>"]


def encode(text: str, add_special: bool = False) -> list[int]:
    encoded = [_STOI[char] for char in text]
    return [_BOS_I] + encoded + [_EOS_I] if add_special else encoded


def decode(encoded: list[int]) -> str:
    return "".join([_ITOS[encoding] for encoding in encoded])


def pad(encoded: list[int], pad_to: int) -> list[int]:
    to_pad = pad_to - len(encoded)
    padded = encoded + [_PAD_I for _ in range(to_pad)]
    return padded


def load_batch_from_file(
    path: str, batch_size: int
) -> Iterator[tuple[NDArray[np.uint8], NDArray[np.uint8]]]:
    lines = batch_size * 2
    with open(path, mode="r", encoding="utf-8") as f:
        for batch in batched(f, lines):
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
