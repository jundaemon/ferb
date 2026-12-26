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
TOPIC = "calculus__differentiate.txt"
PLOTS = "plots"
CHECKPOINTS = "checkpoints"
PER_FILE_SAMPLE_SIZE = 666_666
PER_FILE_BATCH_SIZE = 66  # each file has 666666 pairs, so this should divide nicely
BATCH_SIZE = PER_FILE_BATCH_SIZE * 3
EVAL_SAMPLE_SIZE = 5_000
EVAL_BATCH_SIZE = 200
EVAL_STEPS = EVAL_SAMPLE_SIZE // EVAL_BATCH_SIZE

VOCAB_SIZE = len(CHARS)
MAX_QN_LEN = 160
MAX_ANS_LEN = 32  # accounting for beginning and end of sequence
EPOCHS = 10
EMBEDDING_DIM = 64
N_HEADS = 2
N_BLOCKS = 2

INPUT_POSITIONS = jnp.arange(MAX_QN_LEN, dtype=jnp.uint8)
# account for slicing ans to obtain X y pairs
OUTPUT_POSITIONS = jnp.arange(MAX_ANS_LEN - 1, dtype=jnp.uint8)
MAX_ANS_LEN_TRIL = jnp.tril(
    jnp.ones((MAX_ANS_LEN - 1, MAX_ANS_LEN - 1), dtype=jnp.uint8)
)
