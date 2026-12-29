from core.graph_context import build_graph_context
import torch

from core.retrieval_engine import retrieve_memories
from core.temporal_context import build_temporal_context


def generate_temporal_rag_response(
    query,
    model,
    tokenizer,
    top_k=5,
    threshold=0.30
):
    """
    Generate a memory-grounded response using
    chronologically organized evidence.
    """

    # 1. Retrieve relevant memories
    memories = retrieve_memories(
    query=query,
    top_k=10,
    threshold=0.20
)

    if not memories:
        return {
            "answer": "Insufficient relevant memories.",
            "supporting_memories": [],
            "temporal_context": ""
        }

    # 2. Build chronological context
    temporal_context = build_temporal_context(memories)

    # 3. Define instructions
    system_prompt = """
You are ECHO, a personal memory reflection assistant.

Answer using only supplied memories.

1. Consider chronological order and mention relevant dates.
2. For changes, compare the earliest and latest
   directly relevant memories.
3. Do not infer changes from unrelated decisions.
4. Treat possible changes as uncertain.
5. Never invent information or reasons.
6. Cite supporting memories using [M1], [M2], etc.
7. For favourite questions, require explicit evidence
   of a favourite or stated preference.
8. A decision to learn or use something does not
   establish that it is a favourite.
9. If evidence is insufficient, say so.
10. Keep answers to 2-4 sentences.
"""

    # 4. Construct the augmented prompt
    user_prompt = f"""
Question:
{query}

Memory timeline:
{temporal_context}

Answer the question using the timeline.
Explain any relevant differences between earlier
and recent memories.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    # 5. Apply Qwen's chat template
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # 6. Tokenize the prompt
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    # 7. Generate response
    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False
        )

    # 8. Decode the generated answer
    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    # 9. Return answer and evidence
    return {
        "answer": answer.strip(),
        "supporting_memories": memories,
        "temporal_context": temporal_context
    }


def generate_basic_rag_response(
    query,
    model,
    tokenizer,
    top_k=5,
    threshold=0.30
):
    # 1. Retrieve relevant memories
    memories = retrieve_memories(
        query=query,
        top_k=top_k,
        threshold=threshold
    )

    if not memories:
        return {
            "answer": "Insufficient relevant memories.",
            "supporting_memories": []
        }

    # 2. Build context in similarity-ranked order
    context = ""

    for i, memory in enumerate(memories, 1):
        context += f"""
[M{i}]
Content: {memory['content']}
Category: {memory['category']}
Timestamp: {memory['timestamp']}
Similarity: {memory['similarity']:.4f}
Source: {memory['source']}
"""

    # 3. Construct instructions
    system_prompt = """
You are ECHO, a personal memory reflection assistant.

Answer the question using only the supplied evidence.
Do not invent personal information.
Cite supporting memories using [M1], [M2], etc.
Address the user in the second person.
Acknowledge insufficient or conflicting evidence.
Keep your response concise and clear.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": f"""
Question:
{query}

Retrieved memories:
{context}

Answer using the supplied evidence.
"""
        }
    ]

    # 4. Format and tokenize the prompt
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    # 5. Generate the answer
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False
        )

    # 6. Decode the answer
    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return {
        "answer": answer.strip(),
        "supporting_memories": memories
    }



def generate_graph_rag_response(
    query,
    model,
    tokenizer,
    top_k=5,
    threshold=0.30
):
    # STEP 1: Retrieve relevant memories
    memories = retrieve_memories(
        query=query,
        top_k=top_k,
        threshold=threshold
    )

    if not memories:
        return {
            "answer": "Insufficient relevant memories.",
            "supporting_memories": [],
            "graph_context": ""
        }

    # STEP 2: Construct chronological context
    temporal_context = build_temporal_context(memories)

    # STEP 3: Retrieve graph-based evidence
    graph_context = build_graph_context(memories)

    # STEP 4: Define model instructions
    system_prompt = """
You are ECHO, a personal memory reflection assistant.

Answer using only the supplied memories.

Distinguish earlier memories from later memories.
Mention relevant dates.

Use graph relationships as supporting clues,
not as confirmed facts.

POSSIBLE_CHANGE indicates a potential change,
not a proven change.

REINFORCEMENT indicates that memories may
support a consistent preference.

Do not invent reasons for changes.
Consider whether preferences can coexist.

Address the user as "you", not "I".
Cite supporting memories using [M1], [M2], etc.

Keep the response concise and acknowledge uncertainty.
"""

    # STEP 5: Combine all available evidence
    user_prompt = f"""
Question:
{query}

Chronological memories:
{temporal_context}

Graph relationship evidence:
{graph_context}

Answer the question using the memories,
dates and relationship candidates.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    # STEP 6: Prepare model input
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    # STEP 7: Generate the response
    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False
        )

    # STEP 8: Decode generated text
    answer = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    return {
        "answer": answer.strip(),
        "supporting_memories": memories,
        "temporal_context": temporal_context,
        "graph_context": graph_context
    }
