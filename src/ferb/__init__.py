import string

import jax.numpy as jnp

SPECIAL = ["<PAD>", "<BOS>", "<EOS>"]
CHARS = SPECIAL + list(string.printable)
STOI = {char: i for i, char in enumerate(CHARS)}
ITOS = {i: char for i, char in enumerate(CHARS)}
PAD_I = STOI["<PAD>"]
BOS_I = STOI["<BOS>"]
EOS_I = STOI["<EOS>"]

DATASET_DIR = "mathematics_dataset-v1.0"
TRAIN_EASY = "train-easy"
TRAIN_MEDIUM = "train-medium"
TRAIN_HARD = "train-hard"
TOPIC = "calculus__differentiate.txt"
PER_FILE_BATCH_SIZE = 66  # each file has 666666 pairs, so this should divide nicely
BATCH_SIZE = PER_FILE_BATCH_SIZE * 3
SEED = 0

VOCAB_SIZE = len(CHARS)
MAX_QN_LEN = 160
MAX_ANS_LEN = 32  # accounting for beginning and end of sequence
EPOCHS = 10
EMBEDDING_DIM = 384
N_HEADS = 6
N_BLOCKS = 4

INPUT_POSITIONS = jnp.arange(MAX_QN_LEN, dtype=jnp.uint8)
# account for slicing ans to obtain X y pairs
OUTPUT_POSITIONS = jnp.arange(MAX_ANS_LEN - 1, dtype=jnp.uint8)
MAX_ANS_LEN_TRIL = jnp.tril(
    jnp.ones((MAX_ANS_LEN - 1, MAX_ANS_LEN - 1), dtype=jnp.uint8)
)
