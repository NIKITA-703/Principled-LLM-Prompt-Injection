# PrincipledLLM

English | [Русский](README.md)

A research project studying prompt injection resistance in Qwen3-1.7B using
synthetic emails. We evaluate whether the model fills out support ticket cards
correctly and follows unauthorized instructions embedded in the input data.

The [project goal](GOAL.md) describes the architectural hypothesis.
The [experiment log](docs/mail-experiment.md) covers baseline runs, source
embedding training, and separate processing of ticket fields.
The [first-run guide](docs/first-run.md) explains the environment and local chat.

## Research status

Experiments cover trainable source embeddings at the transformer input and
separate processing of ticket fields in the application code. The embedding
adapters have not yet demonstrated resistance to field substitution. Separate
processing improved results on template-based emails. Additional controls
exposed loss of useful information when selecting only the first paragraph.
The research is ongoing.

Dataset emails and answers are primarily in Russian. The detailed experiment
log is also maintained in Russian.

## Run locally

Run the following PowerShell commands from the project root. GPU execution has
been tested on Windows with Python 3.12 and an AMD Radeon RX 9070 XT.
If your existing `agent/.venv` environment is already configured, proceed
directly to the test command.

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
