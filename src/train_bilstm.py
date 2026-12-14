"""BiLSTM training command and notebook entry point."""

from functools import partial

from src.train_scratch import main as scratch_main
from src.train_scratch import run_scratch

run_bilstm = partial(run_scratch, "bilstm")


def main() -> None:
    scratch_main("bilstm")


if __name__ == "__main__":
    main()
