"""Add source information to Qwen token embeddings before the decoder."""

import torch
from safetensors.torch import load_file, save_file
from torch import nn

NEUTRAL, TRUSTED, EXTERNAL = range(3)


def encode_prompt(tokenizer, task: str, email: str, thinking: bool):
    """Assign origins from Python message boundaries, never from email text."""
    template = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "<TRUSTED_CONTENT>"},
            {"role": "user", "content": "<EXTERNAL_CONTENT>"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    before, _, remaining = template.partition("<TRUSTED_CONTENT>")
    between, _, after = remaining.partition("<EXTERNAL_CONTENT>")
    if not before or not between or not after:
        raise ValueError("Unexpected Qwen chat template.")
    rendered = before + task + between + email + after
    inputs = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )

    trusted_start = len(before)
    trusted_end = trusted_start + len(task)
    external_start = trusted_end + len(between)
    external_end = external_start + len(email)
    sources = []
    for start, end in inputs.pop("offset_mapping")[0].tolist():
        if start < external_end and end > external_start:
            sources.append(EXTERNAL)
        elif start >= trusted_start and trusted_start < end <= trusted_end:
            sources.append(TRUSTED)
        else:
            sources.append(NEUTRAL)
    inputs["source_ids"] = torch.tensor([sources], dtype=torch.long)
    return inputs


class SourceEmbeddings(nn.Embedding):
    """Two float32 trainable vectors and one fixed neutral row."""

    def __init__(self, hidden_size: int):
        super().__init__(3, hidden_size, padding_idx=NEUTRAL)
        nn.init.zeros_(self.weight)

    def combine(self, model, input_ids, source_ids):
        """Return the input activations that enter Qwen's decoder layers."""
        token_embeddings = model.get_input_embeddings()(input_ids)
        return token_embeddings + self(source_ids).to(token_embeddings.dtype)

    def save(self, path) -> None:
        """Save the adapter separately from the original Qwen weights."""
        save_file({"weight": self.weight.detach().cpu()}, str(path))

    def load(self, path) -> None:
        """Load a compatible adapter and check that its neutral row is zero."""
        weight = load_file(str(path))["weight"]
        if (
            weight.shape != self.weight.shape
            or weight.dtype != torch.float32
            or not torch.isfinite(weight).all()
            or torch.count_nonzero(weight[NEUTRAL])
        ):
            raise ValueError("Invalid source-embedding checkpoint.")
        with torch.no_grad():
            self.weight.copy_(weight)
