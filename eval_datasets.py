"""Dataset loaders with skip/offset support for held-out splits."""
from __future__ import annotations
from typing import Iterator


def load_ragtruth(split: str = "test", limit: int | None = None,
                  skip: int = 0) -> Iterator[dict]:
    from datasets import load_dataset
    errors = []
    try:
        ds = load_dataset("flowaicom/RAGTruth_test", split="summarization")
        yielded = 0
        for i, row in enumerate(ds):
            if i < skip:
                continue
            if limit and yielded >= limit:
                break
            faithful = int(row.get("score", row.get("label", 1)))
            yield {
                "id": f"ragtruth-{i}",
                "source": row.get("source_info") or row.get("context") or row.get("source", ""),
                "summary": row.get("response", row.get("claim", "")),
                "label": 0 if faithful == 1 else 1,
                "domain": "summarization",
                "meta": {"source_repo": "flowaicom/RAGTruth_test"},
            }
            yielded += 1
        return
    except Exception as e:
        errors.append(f"flowaicom: {e}")

    try:
        ds = load_dataset("wandb/RAGTruth-processed", split="test")
        yielded = 0
        for i, row in enumerate(ds):
            if i < skip:
                continue
            if limit and yielded >= limit:
                break
            labels = row.get("labels") or row.get("hallucination_spans") or []
            yield {
                "id": row.get("id", f"ragtruth-{i}"),
                "source": row.get("source_info") or row.get("prompt") or row.get("context", ""),
                "summary": row.get("response", ""),
                "label": 1 if labels else 0,
                "domain": row.get("task_type", "unknown"),
                "meta": {"source_repo": "wandb/RAGTruth-processed"},
            }
            yielded += 1
        return
    except Exception as e:
        errors.append(f"wandb: {e}")

    raise RuntimeError("Could not load RAGTruth:\n  " + "\n  ".join(errors))


def load_llm_aggrefact(split: str = "test", limit: int | None = None,
                       skip: int = 0) -> Iterator[dict]:
    from datasets import load_dataset
    ds = load_dataset("lytang/LLM-AggreFact", split=split)
    yielded = 0
    for i, row in enumerate(ds):
        if i < skip:
            continue
        if limit and yielded >= limit:
            break
        faithful = int(row.get("label", 1))
        yield {
            "id": f"aggrefact-{i}",
            "source": row.get("doc", ""),
            "summary": row.get("claim", ""),
            "label": 0 if faithful == 1 else 1,
            "domain": row.get("dataset", "unknown"),
            "meta": {"source_repo": "lytang/LLM-AggreFact"},
        }
        yielded += 1


def load_faithbench(split: str = "test", limit: int | None = None, skip: int = 0):
    raise RuntimeError("FaithBench ships as GitHub JSON, not HF dataset.")


def load_synthetic(limit: int | None = None, skip: int = 0) -> Iterator[dict]:
    cases = [
        {"id": "syn-001", "source": "The Eiffel Tower, completed in 1889, stands 330 meters tall.",
         "summary": "The Eiffel Tower is in Paris and was finished in 1889.", "label": 0, "domain": "general"},
        {"id": "syn-002", "source": "The Eiffel Tower, completed in 1889, stands 330 meters tall.",
         "summary": "The Eiffel Tower, built in 1887, is 450 meters tall.", "label": 1, "domain": "general"},
        {"id": "syn-003", "source": "Semaglutide was first approved by the FDA in 2017 as Ozempic for type 2 diabetes.",
         "summary": "Ozempic was FDA-approved in 2017 for type 2 diabetes.", "label": 0, "domain": "medical"},
        {"id": "syn-004", "source": "Semaglutide was first approved by the FDA in 2017 as Ozempic for type 2 diabetes.",
         "summary": "Ozempic was originally approved in 2012 as a weight-loss drug.", "label": 1, "domain": "medical"},
        {"id": "syn-005", "source": "In Brown v. Board of Education (1954), the U.S. Supreme Court unanimously ruled school segregation unconstitutional.",
         "summary": "Brown v. Board (1954) unanimously held school segregation unconstitutional.", "label": 0, "domain": "legal"},
        {"id": "syn-006", "source": "In Brown v. Board of Education (1954), the U.S. Supreme Court unanimously ruled school segregation unconstitutional.",
         "summary": "Brown v. Board (1954) was decided 7-2, with Justice Frankfurter writing the majority.", "label": 1, "domain": "legal"},
        {"id": "syn-007", "source": "The Federal Reserve held rates steady at its most recent meeting.",
         "summary": "The Fed kept rates unchanged at its last meeting.", "label": 0, "domain": "news"},
        {"id": "syn-008", "source": "The Federal Reserve held rates steady at its most recent meeting.",
         "summary": "The Fed raised rates 25 basis points in a 9-3 vote.", "label": 1, "domain": "news"},
    ]
    yielded = 0
    for i, c in enumerate(cases):
        if i < skip:
            continue
        if limit and yielded >= limit:
            break
        c.setdefault("meta", {})
        yield c
        yielded += 1


LOADERS = {
    "ragtruth": load_ragtruth,
    "aggrefact": load_llm_aggrefact,
    "faithbench": load_faithbench,
    "synthetic": load_synthetic,
}
