import string

SPECIAL = ["<PAD>", "<BOS>", "<EOS>"]
CHARS = SPECIAL + list(string.printable)
STOI = {char: i for i, char in enumerate(CHARS)}
ITOS = {i: char for i, char in enumerate(CHARS)}
PAD_ID = STOI["<PAD>"]
BOS_ID = STOI["<BOS>"]
EOS_ID = STOI["<EOS>"]

DATASET_DIR = "mathematics_dataset-v1.0"
TOPIC = "calculus__differentiate.txt"
PLOTS_DIR = "plots"
CHECKPOINTS_DIR = "checkpoints"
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
EMBEDDING_DIM = 384
N_HEADS = 6
N_BLOCKS = 4
