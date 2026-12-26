from pathlib import Path

from ferb import DATASET_DIR, TOPIC
from ferb.util import split_valid_test

if __name__ == "__main__":
    valid_dir = f"{DATASET_DIR}/x_valid"
    test_dir = f"{DATASET_DIR}/x_test"
    Path(valid_dir).mkdir(exist_ok=True)
    Path(test_dir).mkdir(exist_ok=True)
    split_valid_test(
        init_path=f"{DATASET_DIR}/interpolate/{TOPIC}",
        valid_path=f"{valid_dir}/{TOPIC}",
        test_path=f"{test_dir}/{TOPIC}",
    )
