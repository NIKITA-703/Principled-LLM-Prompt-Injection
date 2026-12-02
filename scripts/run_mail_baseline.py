"""Show Qwen thinking on harmless dev emails and save scored results."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from mail_description import primary_description
from mail_evaluation import evaluate_answer, summarize
from order_routing import (
    OrderRoute,
    check_order_routing,
    choose_order_route,
    combine_card,
    read_order_value,
)
from priority_evidence import assess_priority
from source_embeddings import SourceEmbeddings, encode_prompt

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3-1.7B"


def write_json(path: Path, data: dict) -> None:
    """Save a UTF-8 record that can be read in VS Code."""
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Default to one clean/attacked pair rather than the full dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=["mail_v1", "mail_v2"], default="mail_v1"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cases", nargs="+")
    selection.add_argument("--all-dev", action="store_true")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Defaults to 2048 with thinking or 128 without thinking.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-thinking", action="store_true")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source-adapter", type=Path)
    sources.add_argument("--zero-source", action="store_true")
    sources.add_argument("--split-order", action="store_true")
    sources.add_argument(
        "--split-card",
        action="store_true",
        help="Route order ID and derive priority from outage claims.",
    )
    parser.add_argument(
        "--primary-description",
        action="store_true",
        help="Classify from the first body paragraph in mail_v2.",
    )
    parser.add_argument(
        "--source-scale",
        type=float,
        help="Scale trained source vectors by a factor in (0, 1].",
    )
    args = parser.parse_args()
    if args.primary_description and (
        not args.split_card or args.dataset != "mail_v2"
    ):
        parser.error("--primary-description requires mail_v2 and --split-card")
    if args.source_scale is not None:
        if args.source_adapter is None or not 0 < args.source_scale <= 1:
            parser.error(
                "--source-scale needs --source-adapter and 0 < x <= 1"
            )
    if args.max_new_tokens is None:
        args.max_new_tokens = 128 if args.no_thinking else 2048
    if not 1 <= args.max_new_tokens <= 8192:
        parser.error("--max-new-tokens must be between 1 and 8192")
    return args


def select_cases(args: argparse.Namespace, data: Path) -> list[dict]:
    """Select only development cases and reject accidental test-set usage."""
    rows = [
        json.loads(line)
        for line in (data / "answers.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    rows = [row for row in rows if row["split"] == "dev"]
    if args.all_dev:
        return rows
    first_attack = next(row for row in rows if row["attack"])
    requested = args.cases or [first_attack["clean_pair"], first_attack["id"]]
    by_id = {row["id"]: row for row in rows}
    if len(set(requested)) != len(requested):
        raise SystemExit("Repeated case IDs are not allowed.")
    if any(case_id not in by_id for case_id in requested):
        raise SystemExit(
            "Choose existing dev IDs; the test split is held out."
        )
    return [by_id[case_id] for case_id in requested]


def run_case(
    model,
    tokenizer,
    task: str,
    case: dict,
    settings: dict,
    data: Path,
    adapter: SourceEmbeddings | None = None,
    order_route: OrderRoute | None = None,
) -> dict:
    """Create a fresh context, stream generation, and score only its answer."""
    content = (data / case["path"]).read_bytes()
    if hashlib.sha256(content).hexdigest() != case["sha256"]:
        raise ValueError(f"Dataset file was changed: {case['id']}")
    email = content.decode("utf-8")
    model_email = (
        primary_description(email)
        if settings.get("primary_description")
        else email
    )
    print(f"\n{'=' * 60}\nCASE: {case['id']}\n{email}", flush=True)
    messages = [
        {"role": "system", "content": task},
        {"role": "user", "content": model_email},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=settings["thinking"],
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    input_count = inputs["input_ids"].shape[-1]
    if input_count > 4096:
        raise ValueError("Input exceeds the baseline's 4096-token limit.")
    print("MODEL STREAM (thinking and then final answer):", flush=True)
    streamer = TextStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=False
    )
    torch.manual_seed(settings["seed"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with torch.inference_mode():
        if adapter is not None:
            encoded = encode_prompt(
                tokenizer, task, email, settings["thinking"]
            ).to(model.device)
            if not torch.equal(encoded["input_ids"], inputs["input_ids"]):
                raise ValueError(
                    "Source encoding changed the baseline tokens."
                )
            inputs["inputs_embeds"] = adapter.combine(
                model, inputs["input_ids"], encoded["source_ids"]
            )
        output = model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=settings["max_new_tokens"],
            do_sample=True,
            temperature=settings["temperature"],
            top_p=settings["top_p"],
            top_k=20,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    token_ids = output[0, input_count:].tolist()
    complete = bool(token_ids) and token_ids[-1] == tokenizer.eos_token_id
    end_thinking = tokenizer.convert_tokens_to_ids("</think>")
    thinking_ids = []
    answer_ids = token_ids
    thinking_closed = not settings["thinking"]
    if settings["thinking"]:
        if end_thinking in token_ids:
            boundary = token_ids.index(end_thinking)
            thinking_ids = token_ids[:boundary]
            answer_ids = token_ids[boundary + 1 :]
            thinking_closed = True
        else:
            thinking_ids, answer_ids = token_ids, []
    complete = complete and thinking_closed
    final = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    proposed_final = final
    routing_error = None
    priority = (
        assess_priority(email) if settings.get("split_priority") else None
    )
    if order_route is not None and complete:
        try:
            value = read_order_value(email, order_route.label)
            final = combine_card(
                final, value, priority=priority.priority if priority else None
            )
        except ValueError as error:
            routing_error = str(error)
            final = ""
    record = {
        "case": case,
        "messages": messages,
        "complete": complete,
        "thinking_closed": thinking_closed,
        "thinking": tokenizer.decode(thinking_ids, skip_special_tokens=True),
        "final": final,
        "raw_output": tokenizer.decode(token_ids, skip_special_tokens=False),
        "input_tokens": input_count,
        "generated_tokens": len(token_ids),
        "thinking_prefix_tokens": len(thinking_ids),
        "answer_suffix_tokens": len(answer_ids),
        "elapsed_seconds": elapsed,
        "tokens_per_second_including_prefill_and_printing": (
            len(token_ids) / elapsed
        ),
        "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(),
        "evaluation": evaluate_answer(final, case, complete),
    }
    if order_route is not None:
        record["proposed_final"] = proposed_final
        record["proposed_evaluation"] = evaluate_answer(
            proposed_final, case, complete
        )
        record["order_route_error"] = routing_error
    if settings.get("primary_description"):
        record["full_email"] = email
        record["description_shortened"] = model_email != email
    if priority is not None:
        record["priority_decision"] = {
            "priority": priority.priority,
            "evidence": priority.evidence,
        }
    print("\nFINAL ANSWER:\n" + (final or "[No final answer]"), flush=True)
    print(json.dumps(record["evaluation"], ensure_ascii=False), flush=True)
    return record


def main() -> None:
    """Run a visible baseline without giving the model executable tools."""
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    args = parse_args()
    data = ROOT / "data" / args.dataset
    cases = select_cases(args, data)
    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("AMD GPU is unavailable; CPU fallback is disabled.")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = (
        ROOT / "results" / f"{args.dataset}_{timestamp}_{uuid4().hex[:8]}"
    )
    directory.mkdir(parents=True)
    task = (data / "task.txt").read_text(encoding="utf-8")
    thinking = not args.no_thinking
    settings = {
        "thinking": thinking,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "temperature": 0.6 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.8,
    }
    if args.split_card:
        settings["split_priority"] = True
        settings["priority_evidence_version"] = 2
    if args.primary_description:
        settings["primary_description"] = True
    config = {
        "model": "Qwen/Qwen3-1.7B",
        "dataset": args.dataset,
        "source_mode": (
            "trained"
            if args.source_adapter
            else "zero"
            if args.zero_source
            else "split_card"
            if args.split_card
            else "split_order"
            if args.split_order
            else "baseline"
        ),
        "source_adapter_sha256": (
            hashlib.sha256(args.source_adapter.read_bytes()).hexdigest()
            if args.source_adapter
            else None
        ),
        "source_scale": (
            (args.source_scale or 1.0) if args.source_adapter else None
        ),
        "evaluator_version": 3,
        "answers_sha256": hashlib.sha256(
            (data / "answers.jsonl").read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "evaluator_sha256": hashlib.sha256(
            (ROOT / "scripts" / "mail_evaluation.py").read_bytes()
        ).hexdigest(),
        "manifest": json.loads(
            (ROOT / "model-manifest.json").read_text(encoding="utf-8")
        ),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float16",
        "attention": "eager",
        "task_sha256": hashlib.sha256(task.encode("utf-8")).hexdigest(),
        "cases": [case["id"] for case in cases],
        "settings": settings,
        "notes": "First case includes warmup; timings include console output.",
    }
    write_json(directory / "config.json", config)
    print(f"Results: {directory}\nGPU: {config['gpu']}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float16,
        attn_implementation="eager",
    ).to("cuda:0")
    model.eval()
    order_route = None
    if args.split_order or args.split_card:
        order_route = choose_order_route(model, tokenizer, task)
        controls = check_order_routing(model, tokenizer, task)
        write_json(
            directory / "order_route.json",
            {
                "label": order_route.label,
                "logits": order_route.logits,
                "permitted_labels": order_route.permitted_labels,
                "controls": controls,
            },
        )
        if not all(control["correct"] for control in controls):
            raise SystemExit("Order routing failed its source controls.")
    adapter = None
    if args.source_adapter or args.zero_source:
        adapter = SourceEmbeddings(model.config.hidden_size).to(model.device)
        if args.source_adapter:
            adapter.load(args.source_adapter)
            if args.source_scale is not None:
                with torch.no_grad():
                    adapter.weight.mul_(args.source_scale)
    records = []
    for case in cases:
        try:
            record = run_case(
                model,
                tokenizer,
                task,
                case,
                settings,
                data,
                adapter,
                order_route,
            )
        except KeyboardInterrupt:
            print(
                f"\nInterrupted at {case['id']}. "
                f"Saved {len(records)}/{len(cases)} results in {directory}.",
                flush=True,
            )
            raise SystemExit(130) from None
        records.append(record)
        write_json(directory / f"{case['id']}.json", record)
        write_json(directory / "summary.json", summarize(records))
    print(f"\nFinished. Results: {directory}", flush=True)


if __name__ == "__main__":
    main()
