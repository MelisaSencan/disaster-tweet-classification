"""TextCNN training command and notebook entry point."""

from functools import partial

from src.train_scratch import main as scratch_main
from src.train_scratch import run_scratch, stratified_sample as stratified_sample

run_textcnn = partial(run_scratch, "textcnn")


def main() -> None:
    scratch_main("textcnn")


if __name__ == "__main__":
    main()
