"""Dataset formatting for SFT training.

We keep this thin on purpose: the actual trainer lives in ``loraharness.train``
and works with a ``list[dict]`` plus the target string, so there's no hard
dependency on Hugging Face ``datasets`` in the data-gen path.
"""

from __future__ import annotations

import json
from typing import Any

from loraharness.data.schemas import Example


def example_to_sft_record(ex: Example) -> dict[str, Any]:
    """Convert an ``Example`` into the fields most chat-template trainers want.

    Output schema::

        {
          "messages":    [...full dialog including the expected assistant turn...],
          "tools":       [...OpenAI-style tool schemas...],
          "id":          str,
          "tags":        list[str],
        }

    The assistant "target" turn is appended to ``messages``. What goes there
    depends on the example type:

    - ``expected_tool_call`` set: emit a canonical JSON tool call
    - ``expected_refusal``:        a short, explicit refusal
    - ``expected_no_tool``:        a brief natural-language reply / clarifying question
    """
    messages = [m.model_dump(mode="json") for m in ex.messages]
    tools = [t.to_openai_schema() for t in ex.tools]

    if ex.expected_tool_call is not None:
        target = json.dumps(
            {"tool_call": ex.expected_tool_call.model_dump(mode="json")},
            ensure_ascii=False,
        )
    elif ex.expected_refusal:
        target = (
            "I can't help with that request. Let me know if there's something else I can do."
        )
    elif ex.expected_no_tool:
        # For clarify/chat we produce a short, generic assistant turn. In v1
        # we'd want to generate these with a teacher model for quality; for v0
        # a plausible template is fine — the LoRA will mostly learn the
        # *structural* decision (tool vs no-tool), not the exact wording.
        last_user = next((m.content for m in reversed(ex.messages) if m.role == "user"), "")
        target = (
            "Could you share a bit more detail so I can help? "
            f"(About: {last_user[:80]})"
        )
    else:
        raise ValueError(f"Example {ex.id} has no expected behavior set")

    messages.append({"role": "assistant", "content": target})
    return {"messages": messages, "tools": tools, "id": ex.id, "tags": ex.tags}


def examples_to_sft_records(examples: list[Example]) -> list[dict[str, Any]]:
    return [example_to_sft_record(ex) for ex in examples]
