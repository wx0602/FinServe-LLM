"""Pin the native Llama chat format for all training and inference calls."""

CHAT_DATE = "26 Jul 2024"
ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"
END_OF_TURN = "<|eot_id|>"


def render_chat(tokenizer, messages, generation=False):
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=generation, date_string=CHAT_DATE)


def response_spans(text, messages):
    expected = [m["content"].strip() for m in messages if m["role"] == "assistant"]
    parts = text.split(ASSISTANT_HEADER)
    if len(parts) != len(expected) + 1:
        raise ValueError("Native template did not produce the expected number of assistant turns")
    offset = len(parts[0])
    spans = []
    for part, answer in zip(parts[1:], expected):
        start = offset + len(ASSISTANT_HEADER)
        body, delimiter, _ = part.partition(END_OF_TURN)
        if not delimiter or body != answer:
            raise ValueError("Cannot align an assistant response with its native end-of-turn token")
        spans.append((start, start + len(body) + len(delimiter)))
        offset = start + len(part)
    return spans
