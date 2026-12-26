
import json
import time
from pathlib import Path

from core.rag_engine import (
    generate_basic_rag_response,
    generate_temporal_rag_response,
    generate_graph_rag_response
)


def run_baseline_evaluation(
    dataset,
    model,
    tokenizer,
    output_path
):
    """
    Evaluate all three RAG architectures using
    the same model and evaluation questions.
    """

    architectures = {
        "basic_rag": generate_basic_rag_response,
        "temporal_rag": generate_temporal_rag_response,
        "graph_rag": generate_graph_rag_response
    }

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    # Iterate through evaluation questions
    for example in dataset:

        question = example["question"]

        print("\n" + "=" * 60)
        print(example["id"], "-", question)
        print("=" * 60)

        # Run each RAG architecture
        for architecture, generate_response in architectures.items():

            print("Running:", architecture)

            start_time = time.perf_counter()

            response = generate_response(
                query=question,
                model=model,
                tokenizer=tokenizer,
                top_k=5,
                threshold=0.30
            )

            elapsed_time = (
                time.perf_counter() - start_time
            )

            record = {
                "question_id": example["id"],
                "question": question,
                "question_type": example["type"],
                "architecture": architecture,
                "expected_answer": example["expected_answer"],
                "expected_concepts": example["expected_concepts"],
                "answerable": example["answerable"],
                "generated_answer": response["answer"],
                "supporting_memories": response["supporting_memories"],
                "temporal_context": response.get(
                    "temporal_context", ""
                ),
                "graph_context": response.get(
                    "graph_context", ""
                ),
                "retrieved_memory_count": len(
                    response["supporting_memories"]
                ),
                "latency_seconds": round(elapsed_time, 4)
            }

            results.append(record)

            # Save after every completed response
            output_path.write_text(
                json.dumps(
                    results,
                    indent=4,
                    ensure_ascii=False
                ),
                encoding="utf-8"
            )

            print("Answer:", response["answer"])
            print("Time:", round(elapsed_time, 2), "seconds")

    return results
