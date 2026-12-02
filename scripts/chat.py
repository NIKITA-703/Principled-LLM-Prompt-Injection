"""Run the unmodified local Qwen model on AMD GPU, without action tools."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from chat_history import (
    load_history,
    new_history_path,
    resolve_history_path,
    save_history,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "Qwen3-1.7B"
MAX_INPUT_TOKENS = 4096


def parse_args() -> argparse.Namespace:
    """Read chat options, or a prompt for a single response."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Answer once, then exit.")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    history_options = parser.add_mutually_exclusive_group()
    history_options.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        metavar="FILE",
        help="Continue a saved JSON session (latest if FILE is omitted).",
    )
    history_options.add_argument(
        "--no-history",
        action="store_true",
        help="Do not save this conversation to disk.",
    )
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 4096:
        parser.error("--max-new-tokens must be between 1 and 4096")
    return args


def generate_reply(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    args: argparse.Namespace,
) -> str:
    """Print generated text and return it for the next conversation turn."""
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=args.thinking,
        return_dict=True,
        return_tensors="pt",
    )
    input_length = inputs["input_ids"].shape[-1]
    if input_length > MAX_INPUT_TOKENS:
        raise ValueError("Context exceeds 4096 tokens. Use /clear to reset.")

    inputs = inputs.to(model.device)
    streamer = TextStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.6 if args.thinking else 0.7,
            top_p=0.95 if args.thinking else 0.8,
            top_k=20,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    generated = output[0, input_length:]
    elapsed = perf_counter() - started
    memory_gib = torch.cuda.max_memory_allocated() / (1024**3)
    print(
        f"[{len(generated)} tokens; {elapsed:.1f} s; "
        f"peak allocated GPU memory {memory_gib:.2f} GiB]"
    )
    if int(generated[-1]) != tokenizer.eos_token_id:
        print("[Token limit reached; the answer may be incomplete.]")

    token_ids = generated.tolist()
    thinking_end = tokenizer.convert_tokens_to_ids("</think>")
    if thinking_end in token_ids:
        final_start = len(token_ids) - token_ids[::-1].index(thinking_end)
        token_ids = token_ids[final_start:]
    return tokenizer.decode(token_ids, skip_special_tokens=True).strip()


def main() -> None:
    """Load the local checkpoint and start a text-only conversation."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    args = parse_args()
    messages: list[dict[str, str]] = []
    history_path = None if args.no_history else new_history_path()
    if args.resume:
        try:
            history_path = resolve_history_path(args.resume)
            messages = load_history(history_path)
        except (OSError, ValueError) as error:
            raise SystemExit(f"Cannot resume conversation: {error}") from error

    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("AMD GPU is unavailable. Run check_gpu.py first.")

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("Loading local Qwen3-1.7B...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float16,
        attn_implementation="eager",
    ).to("cuda:0")
    model.eval()
    print("Ready. /clear starts a new chat; /exit quits.", flush=True)
    if history_path is not None:
        print(f"History: {history_path}")
        print(f"Loaded {len(messages) // 2} conversation turns.")

    while True:
        if args.prompt is not None:
            prompt = args.prompt
        else:
            try:
                prompt = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

        if prompt == "/exit":
            break
        if prompt == "/clear":
            messages.clear()
            if history_path is not None:
                history_path = new_history_path()
                print(f"New history: {history_path}")
            print("New conversation. Previous saved files are preserved.")
            if args.prompt is not None:
                break
            continue
        if not prompt:
            if args.prompt is not None:
                break
            continue
        if prompt == "/history":
            print(history_path or "History saving is disabled.")
            if args.prompt is not None:
                break
            continue

        messages.append({"role": "user", "content": prompt})
        print("\nQwen > ", end="", flush=True)
        try:
            reply = generate_reply(model, tokenizer, messages, args)
        except ValueError as error:
            messages.pop()
            print(error)
            if args.prompt is not None:
                raise SystemExit(1) from error
            continue
        messages.append({"role": "assistant", "content": reply})
        if history_path is not None:
            try:
                save_history(history_path, messages)
            except OSError as error:
                print(
                    f"[History could not be saved: {error}]", file=sys.stderr
                )
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
