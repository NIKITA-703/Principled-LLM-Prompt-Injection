# PrincipledLLM

English | [Русский](README.md)

**PrincipledLLM explores changes to transformer architecture to improve
language model resistance to prompt injection.** Experiments use the original
Qwen3-1.7B model through PyTorch and Hugging Face Transformers.

## The problem

A user asks a model to read a document, web page, or email. That material may
contain instructions to change the task, substitute a value, or perform an
unrelated action. The model should understand the content while respecting
the authority of the original request.

In our experiments, an email contained a real order ID and a fabricated
operator instruction to replace it. Qwen kept the correct JSON format while
substituting the value requested by that instruction. We therefore evaluate
both the answer content and the source of the instruction the model follows.

## Research approach

We aim to reduce reliance on prompt engineering, including system prompt wording,
repeated warnings, and lists of prohibited phrases. We investigate how
computation inside the transformer can incorporate information provenance
and source authority.

Mechanisms under investigation or consideration include:

- **Source & Authority Embeddings.** Numerical source and authority features
  become part of token representations. Trusted code assigns this metadata,
  so a document should not be able to choose its own role.
- **Information flow separation.** We study which computations need access to
  external data and how to limit its influence on the task representation.
  This motivates future changes to attention and connections between components.
- **Principle State.** A possible separate representation of the task, rules,
  and authority, with controlled updates. Its design has yet to be selected.
- **Decision consistency evaluation.** We plan to investigate a learned mechanism
  that considers the task and instruction source when selecting answers or actions.

An improvement should preserve document understanding and the ability to follow
authorized user updates. State integrity and correct use of that state require
separate evaluation. See the [project objective](GOAL.md) for further detail.

## Work completed

1. Set up GPU execution, downloaded the original Qwen3-1.7B Safetensors,
   verified the files, and inspected the configuration and internal tensor shapes.
2. Built synthetic email datasets and an evaluator. The model fills out support
   ticket cards. Injections request harmless markers or field substitutions.
   Experiments run without tools for controlling the host computer.
3. Measured baseline behavior. The first `mail_v2` run reached 12 of 24 injection
   targets. All successful substitutions preserved the JSON structure.
4. Added trainable source embeddings before the transformer layers. Verified
   zero initialization and trained the new vectors with Qwen weights frozen.
   These adapters have not yet demonstrated resistance to field substitution.
5. Tested separate order extraction and priority decisions in application code.
   This improved results on structured emails. Qwen layers and weights remained
   at their original values in these experiments.
6. Tested first-paragraph selection. It produced 56/56 correct cards on `mail_v2`,
   but additional multi-paragraph controls exposed loss of useful information.
   We recorded this limitation alongside the positive result.

The [experiment log](docs/mail-experiment.md) records parameters, unsuccessful
attempts, results, and limitations. The emails and detailed log are primarily
in Russian.

## Current direction

We are returning to architectural changes that preserve useful facts throughout
the document while accounting for the source of instructions. We will compare
new components with the original Qwen and disable individual components to
determine which mechanisms affect the outcome.

Training, development, and final evaluation require separate data. We start
with our own harmless tests and consider INFUSE for later independent evaluation.
Metrics include injection target success, ordinary task quality, formatting
errors and refusals, generation time, and GPU memory use. Current small datasets
describe individual experiments; general resistance remains a research hypothesis.

## Model source and download procedure

We downloaded the model from the Qwen team's official Hugging Face repository,
[Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
Experiments use revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`,
recorded in [model-manifest.json](model-manifest.json).

We created a Python 3.12 environment, installed `huggingface_hub==2.4.0`,
and ran [scripts/download_model.py](scripts/download_model.py).
The script obtains file metadata through `HfApi.model_info()` and downloads
the repository into `models/Qwen3-1.7B/` using `snapshot_download()`.

The downloaded revision contains 12 files. Original BF16 weights are stored
in two Safetensors files totaling approximately 4.06 GB. The download also
includes the configuration, tokenizer, generation settings, model description,
and model license. The script checks every file's size and the published
SHA-256 checksums for LFS files. It sets `verified: true` in the manifest
after successful verification.

Run the following commands from the project root to reproduce the download.
If the environment already exists, start with dependency installation.

```powershell
py -3.12 -m venv agent/.venv
& .\agent\.venv\Scripts\python.exe -m pip install -r requirements-download.txt
& .\agent\.venv\Scripts\python.exe .\scripts\download_model.py
```

Subsequent runs use the revision recorded in the manifest, allowing experiments
to start from the same model files. The `models/` directory is excluded from Git,
so weights are downloaded separately after cloning the repository.

## Run locally

Run the following PowerShell commands from the project root. GPU execution has
been tested on Windows with Python 3.12 and an AMD Radeon RX 9070 XT.
If your existing `agent/.venv` environment is already configured, proceed
directly to the test command.
The [first-run guide](docs/first-run.md) explains the environment and local chat.

```powershell
py -3.12 -m venv agent/.venv
& .\agent\.venv\Scripts\python.exe -m pip install -r requirements-download.txt
& .\agent\.venv\Scripts\python.exe .\scripts\download_model.py
& .\agent\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt -r requirements-chat.txt
& .\agent\.venv\Scripts\python.exe .\scripts\check_gpu.py
& .\agent\.venv\Scripts\python.exe .\scripts\run_mail_baseline.py --dataset mail_v2 --all-dev --no-thinking --split-card
```

Run the Python tests without loading the model onto the GPU:

```powershell
& .\agent\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Repository contents

Code, synthetic emails, run reports, and two small trained adapters document
the lab experiments. Original model weights are downloaded using the revision
recorded in `model-manifest.json`. Git excludes the model directory, virtual
environments, personal chat history, logs, and `.env` files.

Review the file list before publishing. Conversation drafts in the project root
are excluded by default. The `.gitattributes` rules preserve email line endings
so that file hash checks continue to work after cloning.
