"""Downloads the PolQA files used for evaluation into eval/data/."""

from pathlib import Path
from huggingface_hub import hf_hub_download



REPO_ID = "ipipan/polqa"
FILES = ["data/test.csv", "data/passages.jsonl"]
TARGET = Path(__file__).parent


def main() -> None:
    for name in FILES:
        path = hf_hub_download(repo_id=REPO_ID, filename=name, repo_type="dataset", local_dir=TARGET)
        print(f"Downloaded {name} to {path}")


if __name__ == "__main__":
    main()