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
PER_FILE_BATCH_SIZE = 18  # each file has 666666 pairs, so this should divide nicely
BATCH_SIZE = PER_FILE_BATCH_SIZE * 3
SEED = 0

VOCAB_SIZE = len(CHARS)
MAX_QN_LEN = 160
MAX_ANS_LEN = 32  # accounting for beginning and end of sequence
EPOCHS = 5_000
EMBEDDING_DIM = 64
N_HEADS = 2
N_BLOCKS = 2
DROPOUT = 0.2

INPUT_POSITIONS = jnp.arange(MAX_QN_LEN, dtype=jnp.uint8)
OUTPUT_POSITIONS = jnp.arange(MAX_ANS_LEN, dtype=jnp.uint8)
MAX_ANS_LEN_TRIL = jnp.tril(jnp.ones((MAX_ANS_LEN, MAX_ANS_LEN), dtype=jnp.uint8))
