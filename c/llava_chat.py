"""JoyCaption's chat template (LLaVA over Llama 3.1), as the gateway renders it for the `joycaption` engine.

The release's chat_template.json (fancyfeast/llama-joycaption-beta-one-hf-llava) renders

    <|start_header_id|>system<|end_header_id|>\\n\\nCutting Knowledge Date: December 2023\\nToday Date: 26 July 2024\\n\\n{system}<|eot_id|>
    <|start_header_id|>user<|end_header_id|>\\n\\n<|reserved_special_token_70|><|reserved_special_token_69|><|reserved_special_token_71|>{first user message}<|eot_id|>
    ... the later turns as <|start_header_id|>{role}<|end_header_id|>\\n\\n{content}<|eot_id|>
    <|start_header_id|>assistant<|end_header_id|>\\n\\n

with no BOS in the text (the tokenizer's post-processor adds <|begin_of_text|>) and the picture's markers in the first user
turn: 70 opens it, 69 is the picture token (the processor expands that one token to the picture's 729), 71 closes it. The
date is the template's fixed default. This module writes the BOS itself, because the engine tokenizes the text it is given as
it is, and expands the picture token to as many as the engine says a picture makes.

Where it differs from the release's template, on purpose: a request with no picture gets no markers (the template inserts them
whatever the request, because the model was trained on captions only; a plain conversation is a better prompt than markers
that promise a picture that is not there). A message's pictures are read where the template puts a picture, at the start of
the user message that holds them, whatever the order of the parts: one set of markers each, in the order they came. (The
release's template writes markers into every user turn, picture or not; this writes them where there is a picture.) The model
was trained on one picture a conversation. Several are something the engine carries (each picture's rows keyed by the
picture, prefix reuse through them) and the model may or may not make sense of; a prompt can say "the first picture", "the
second". At most MAX_PICTURES, the engine's own limit (its CAPS `max_images`)."""

BOS = "<|begin_of_text|>"
EOT = "<|eot_id|>"
IMAGE_TOKEN = "<|reserved_special_token_69|>"
IMAGE_BEGIN = "<|reserved_special_token_70|>"
IMAGE_END = "<|reserved_special_token_71|>"
DATE = "26 July 2024"
SYSTEM_HEADER = ("<|start_header_id|>system<|end_header_id|>\n\n"
                 "Cutting Knowledge Date: December 2023\nToday Date: " + DATE + "\n\n")
GENERATION_CUE = "<|start_header_id|>assistant<|end_header_id|>\n\n"
ROLES = ("system", "user", "assistant")
MAX_PICTURES = 8                 # joycaption.c MAX_PICS; the engine says it in its CAPS line (max_images), a test holds the two together


class ChatError(ValueError):
    def __init__(self, message, param="messages", code="invalid_request"):
        super().__init__(message)
        self.param = param
        self.code = code


def _text_of(message):
    """The words of a message: a string, or the text parts of a list of parts (a picture part carries no words)."""
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
                text = part.get("text")
                if not isinstance(text, str):
                    raise ChatError("a text part needs a string `text`.")
                pieces.append(text)
        return "".join(pieces)
    raise ChatError("message content must be a string or a list of parts.")


def _pictures_of(message):
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [part for part in content if isinstance(part, dict) and part.get("type") in ("image_url", "input_image")]


def render(messages, add_generation_prompt=True, max_pictures=MAX_PICTURES):
    """The prompt text for a list of OpenAI-style messages. A picture part carries `_soft_tokens`, how many picture tokens it
    makes (the engine's `img_tokens`, put there by the gateway's expand_joycaption_images); without it, 729 (the real model's)."""
    if not isinstance(messages, list) or not messages:
        raise ChatError("`messages` must be a non-empty list.")
    pictures = [(i, p) for i, m in enumerate(messages) if isinstance(m, dict) for p in _pictures_of(m)]
    if len(pictures) > max_pictures:
        raise ChatError(f"this model reads at most {max_pictures} pictures in a conversation ({len(pictures)} were sent).",
                        code="too_many_images")
    for index, _ in pictures:
        if messages[index].get("role") != "user":
            raise ChatError("a picture belongs in a user message: that is where this model's template puts it.",
                            code="unsupported_content_order")
    rest = list(messages)
    system = ""
    if isinstance(rest[0], dict) and rest[0].get("role") == "system":
        system = _text_of(rest[0])
        rest = rest[1:]
    out = [BOS, SYSTEM_HEADER, system, EOT]
    for message in rest:
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            role = message.get("role") if isinstance(message, dict) else None
            raise ChatError(f"unsupported message role {role!r}: this model takes system, user and assistant turns.")
        text = _text_of(message)
        role = message["role"]
        held = _pictures_of(message)
        if role == "user":
            text = text.replace(IMAGE_TOKEN, "")              # a picture token a user typed is not a picture
        if held:
            marks = "".join(IMAGE_BEGIN + IMAGE_TOKEN * int(part.get("_soft_tokens") or 729) + IMAGE_END for part in held)
            out.append("<|start_header_id|>user<|end_header_id|>\n\n" + marks + text.lstrip() + EOT)
        else:
            out.append("<|start_header_id|>" + role + "<|end_header_id|>\n\n" + text + EOT)
    if add_generation_prompt:
        out.append(GENERATION_CUE)
    return "".join(out)
