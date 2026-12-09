"""Chapter 3, section 3.6: the one-line dataset filter.

databricks-dolly-15k restricted to the closed_qa category lands in the
150,000-token range, which is enough to prove the mechanics of a LoRA run.
"""
from datasets import load_dataset

DATASET = "databricks/databricks-dolly-15k"


def load_closed_qa(revision: str | None = None):
    return load_dataset(DATASET, split="train", revision=revision).filter(lambda r: r["category"] == "closed_qa")


def format_example(r: dict) -> str:
    """Instruction / context / response, Alpaca-style, with an EOS the trainer adds."""
    ctx = f"\n\n### Context:\n{r['context']}" if r.get("context") else ""
    return f"### Instruction:\n{r['instruction']}{ctx}\n\n### Response:\n{r['response']}"


if __name__ == "__main__":
    ds = load_closed_qa()
    print(f"{len(ds)} closed_qa rows")
    print(format_example(ds[0]))
