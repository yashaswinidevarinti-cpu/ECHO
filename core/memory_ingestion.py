
import json
import re
import torch

from datetime import datetime, timezone
from core.memory_engine import add_memory


ALLOWED_CATEGORIES = {
    "experience",
    "decision",
    "assumption",
    "lesson",
    "preference",
    "reflection"
}


def classify_memory(content, model, tokenizer):
    """
    Classify raw user input using Qwen.
    Also extract relevant tags and confidence.
    """

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Memory content cannot be empty.")

    system_prompt = """
You are ECHO's memory classification component.

Classify the user's statement into exactly ONE category.

Available categories:

1. experience: Something the user experienced.
2. decision: A choice or commitment the user made.
3. assumption: A belief or expectation the user holds.
4. lesson: Something the user learned from experience.
5. preference: Something the user likes, dislikes or prefers.
6. reflection: A personal observation that doesn't clearly
   fit another category.

Rules:
- Classify based on the actual meaning.
- Do not invent information.
- Extract 2-5 short relevant tags.
- Assign confidence between 0 and 1.
- If uncertain, use reflection and lower confidence.
- Return ONLY valid JSON.

Required format:
{
    "category": "experience",
    "tags": ["project", "architecture"],
    "confidence": 0.95
}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": f"Classify this statement:\n{content}"
        }
    ]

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

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False
        )

    generated_text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    # Extract JSON from the model response
    match = re.search(
        r"\{.*\}",
        generated_text,
        re.DOTALL
    )

    if not match:
        raise ValueError("Classifier did not return valid JSON.")

    classification = json.loads(match.group())

    category = classification.get("category")

    if category not in ALLOWED_CATEGORIES:
        raise ValueError("Classifier returned an invalid category.")

    tags = classification.get("tags", [])

    if not isinstance(tags, list):
        raise ValueError("Classifier returned invalid tags.")

    tags = [
        tag.strip()
        for tag in tags
        if isinstance(tag, str) and tag.strip()
    ][:5]

    confidence = classification.get("confidence")

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        raise ValueError("Invalid classification confidence.")

    return {
        "category": category,
        "tags": tags,
        "confidence": float(confidence)
    }


def ingest_memory(content, model, tokenizer, source="user_input"):
    """
    Complete memory ingestion pipeline:
    classify -> generate metadata -> store in SQLite.
    """

    classification = classify_memory(
        content,
        model,
        tokenizer
    )

    timestamp = datetime.now(timezone.utc).isoformat()

    memory_id = add_memory(
        content=content,
        category=classification["category"],
        tags=classification["tags"],
        source=source,
        confidence=classification["confidence"],
        timestamp=timestamp
    )

    return {
        "memory_id": memory_id,
        "content": content.strip(),
        "category": classification["category"],
        "tags": classification["tags"],
        "confidence": classification["confidence"],
        "timestamp": timestamp,
        "source": source
    }
