# Embedding API

A small HTTP service that turns text into embedding vectors with
[`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large)
(1024 dimensions, 100 languages including Danish). It runs on CPU and is built with
FastAPI. The focus is on running it safely as a service: validation, clear errors,
structured logs without user text, and tests that never need the real model.

---

## Quickstart

You need **[uv](https://docs.astral.sh/uv/)**. You do not need Python installed first:
uv installs Python 3.11 for this project by itself.

**1. Install uv** (skip if you have it)

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Get the code and install dependencies**

```bash
git clone https://github.com/martinlaursen93/embedding-api.git
cd embedding-api
uv sync
```

**3. Start the API**

```bash
uv run uvicorn app.main:app
```

The server starts at once, then loads the model in the background.

- **The first start downloads the model (~2.2 GB)** from Hugging Face into
  `~/.cache/huggingface`. This takes a few minutes, once. Later starts load it from
  disk in about 10 seconds.
- Until the model is loaded, `/ready` and `/embed` return **503**. The log line
  `"message": "model loaded"` tells you it is ready.

**4. Try it**

Open **http://localhost:8000/docs** in a browser. This is the interactive API
documentation (Swagger UI): pick `POST /embed`, click **Try it out**, then
**Execute**. A Danish example is already filled in.

Or from a terminal:

```bash
# macOS / Linux
curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Hvor meget protein skal en voksen spise om dagen?"], "input_type": "query"}'
```

```powershell
# Windows (PowerShell)
Invoke-RestMethod -Method Post http://localhost:8000/embed -ContentType "application/json" `
  -Body '{"texts": ["Hvor meget protein skal en voksen spise om dagen?"], "input_type": "query"}'
```

The response (vector shortened):

```json
{
  "model": "intfloat/multilingual-e5-large",
  "dimension": 1024,
  "embeddings": [[0.0213, -0.0148, ...]],
  "truncated": [false]
}
```

Stop the server with `Ctrl+C`.

> Intel Macs are not supported: recent PyTorch versions publish no wheels for them.

---

## The API

Full, always up-to-date documentation is at **`/docs`** (Swagger UI) and **`/redoc`**
while the server runs. In short:

| Endpoint | Purpose |
|---|---|
| `POST /embed` | Embed 1–64 texts. Returns one vector per text, in input order. |
| `GET /health` | Is the process alive? `200`, or `503` only if the model failed to load. |
| `GET /ready` | Can `/embed` serve requests? `503` while the model is loading. |

**Choosing `input_type`** (required). The model was trained with a prefix on every
input, and the API adds it for you:

- `"query"`: search queries, and also symmetric tasks (similarity, paraphrase
  matching) and features for classification or clustering.
- `"passage"`: documents that queries should find.

For search, embed your documents as `passage` and the search text as `query`.

**Using the vectors.** They are normalised to length 1, so the dot product equals
the cosine similarity. Scores for this model typically fall between 0.7 and 1.0;
only their relative order is meaningful.

**Long texts.** The model reads at most 512 tokens. Longer texts are cut, and
`truncated` tells you which ones, so you can split them yourself.

**Errors.** Every error body has a `request_id`, which is also returned in the
`X-Request-ID` header (you may send your own). What to do:

| Status | Meaning | What to do |
|---|---|---|
| `422` | The request is invalid. `loc` says which field or text, e.g. `["body", "texts", 3]`. Your text is not echoed back. | Fix the request. |
| `503` | The model is still loading, or the server is busy (waited longer than `QUEUE_TIMEOUT_SECONDS`). | Retry shortly. |
| `500` | Unexpected error on our side. No details are exposed. | Report it with the `request_id`. |

---

## Configuration

All settings are environment variables. Defaults work out of the box.

| Variable | Default | Meaning |
|---|---|---|
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` (any case). |
| `MODEL_NAME` | `intfloat/multilingual-e5-large` | Hugging Face model to load. |
| `MODEL_REVISION` | `3d7cfbda…` (a commit) | Pinned, so every install gets the same weights. |
| `DEVICE` | `cpu` | `cpu`. `cuda` needs a CUDA build of PyTorch: point the PyTorch index in `pyproject.toml` to a CUDA one and run `uv sync`. |
| `ENCODE_BATCH_SIZE` | `32` | Texts per forward pass. Caps memory use. |
| `MAX_TEXTS_PER_REQUEST` | `64` | Most texts in one `/embed` request. |
| `MAX_TEXT_CHARS` | `8000` | Most characters per text. |
| `MAX_CONCURRENT_INFERENCES` | `1` | Model calls allowed to run at the same time. |
| `QUEUE_TIMEOUT_SECONDS` | `30` | How long a request may wait for its turn before getting `503`. |

Set them when starting the server:

```bash
# macOS / Linux
LOG_LEVEL=debug MAX_TEXTS_PER_REQUEST=32 uv run uvicorn app.main:app
```

```powershell
# Windows (PowerShell): stays set for this terminal session
$env:LOG_LEVEL = "debug"
uv run uvicorn app.main:app
```

Settings are read once, at startup. An invalid value stops the server with a clear
message instead of being silently ignored.

### Tuning

The defaults are sensible starting points, not measured optima for every machine.

- **`MAX_CONCURRENT_INFERENCES`** matters most. `1` is the conservative choice: one
  forward pass already runs on many CPU threads, and every extra parallel call needs
  its own memory. Whether a higher value gives more throughput depends on the machine
  (number of physical cores, hyper-threading, typical batch size), so measure it:

  ```bash
  uv run python -m scripts.tune_concurrency
  ```

  It loads the model, sends the same workload at concurrency 1, 2 and 4, and prints
  throughput, p50 and p95 latency for each. Pick the lowest level with the best
  throughput and an acceptable p95.
- **`MAX_TEXTS_PER_REQUEST`** and **`MAX_TEXT_CHARS`** bound the slowest possible
  request. It should finish well within `QUEUE_TIMEOUT_SECONDS`, or requests behind
  it will time out.
- **Under real traffic**, the access log shows where time goes: `queue_wait_ms`
  (waiting for the model) and `inference_ms` (running it). High queue wait means too
  little capacity; long inference means requests are too large.

---

## Design decisions

The choices behind the code, and what they cost.

**Input validation.** Requests are validated by Pydantic at the edge, with
`extra="forbid"` so typos in field names fail loudly. Limits on count and length
come from the settings and show up in Swagger. Whitespace-only texts are rejected;
texts are otherwise never changed (the tokenizer already normalises Unicode the way
the model was trained). `input_type` has no default, because a wrong default would
silently give worse results. *Trade-off:* the limits are read once at startup and
cannot change while running.

**Error handling.** Every error has the same shape, `{detail, request_id}`. `422`
responses keep only `type`, `loc` and `msg` (an allow-list), so user text is never
echoed back and new fields in future FastAPI versions cannot leak data. Crashes
become a generic `500`; the traceback goes to the log only. *Trade-off:* the catch-all
for crashes is a small middleware instead of a standard exception handler, because
Starlette runs its catch-all outside all middleware, where the request ID is gone.

**Logging and privacy.** Logs are JSON, one object per line on stdout, so any log
platform can parse them. Each request produces exactly one access line with
`request_id`, method, path, status and latency, plus for `/embed`: number of texts,
`input_type`, number truncated, queue wait and inference time. **Input texts and
embeddings are never logged**, and a test sends a marker text through the success
and error paths and checks that it appears in no log line. *Trade-off:* if a
third-party library raised an error whose message contained the input, the logged
traceback would include it; logging tracebacks without messages would lose too much
diagnostic value.

**Code practice.** Six small modules, each with one job (`app/`). `Embedder` is
plain Python and knows nothing about HTTP; the app factory takes it as a parameter,
so tests inject a fake and never load the real model. Dependencies are locked
(`uv.lock`), PyTorch comes from its CPU-only index (no CUDA download), and the model
revision is pinned. CI runs the fast tests on every push.

**Performance and concurrency.** The model loads once, in a background thread, so the
server answers `/health` immediately and `/ready` tells a load balancer when to send
traffic. Inference runs in a thread pool, limited by a semaphore
(`MAX_CONCURRENT_INFERENCES`); validation, logging and building the response stay
outside it. A request that waits longer than `QUEUE_TIMEOUT_SECONDS` gets a fast
`503` instead of hanging, so a burst of traffic cannot build an unbounded queue.
*Trade-off:* texts are tokenized twice, once to report `truncated` and once inside
the model call. That costs about 1% of a request, and it keeps the model call as the
library's own tested one-liner.

**Left out on purpose.** No `/similarity` or `/search` endpoint: clients compute dot
products themselves, and search belongs in a vector database. No batching across
requests: little gain on CPU for a lot of complexity.

---

## Tests

```bash
uv run pytest            # fast tests, about 1 second, no model needed
uv run pytest -m slow    # also checks the real model (downloads it on first run)
```

The fast tests use a fake embedder and cover validation, error bodies, logging,
the privacy rule, the queue timeout and the health endpoints. The slow tests load the
real model and check vector size and length, truncation flags, and that a Danish
query ranks a relevant passage above an irrelevant one.

---

## Running in production

- **Install with `uv sync --locked --no-dev`, never with pip.** pip ignores the
  CPU-only PyTorch setting and would download the CUDA build (several GB) on Linux.
- **Set `HF_HUB_OFFLINE=1`** once the model is cached. Otherwise the Hugging Face
  library contacts the internet on every start, even with the model on disk.
- **Use `/health` for liveness and `/ready` for readiness** checks, so a container is
  restarted only if loading failed, and gets traffic only when the model is loaded.
- **Put a gateway or reverse proxy in front** for authentication, rate limiting and a
  limit on raw request size. The API itself has none of these: the body is read fully
  before validation rejects it.
- Run without `--reload`, and send stdout to your log platform.

---

## Next steps

Things I would do next, roughly in order of value.

**Faster inference.**
- Export the model to ONNX Runtime and quantize it to int8: often 2–3x faster on
  CPU, at a small, measurable cost in accuracy.
- On a GPU: `DEVICE=cuda` with fp16 weights.
- At higher scale: serve the model with Hugging Face Text Embeddings Inference (TEI),
  which batches concurrent requests dynamically, and keep this API as the thin layer
  for validation, logging and errors.

**Alerts that catch problems before users do.** The access log already holds the
data; turn it into metrics and alert on:
- p95 latency of successful `/embed` requests;
- the rate of `5xx` responses, and of `503` (busy or not ready);
- queue wait growing relative to inference time (capacity running out);
- `/ready` failing after a deploy;
- a synthetic probe that embeds a known text every minute and checks the result.

**More embedding models.**
- The response already names its `model`. Add an optional `model` field to the
  request, backed by a small registry: name, revision, and its own input rules
  (prefixes differ between model families).
- Load models lazily and cap how many stay in memory, or, simpler to operate, run one
  deployment per model behind the same gateway.
- Treat a model change as a new version: vectors from different models cannot be
  compared, so clients must re-embed their documents.

**Packaging.** A Dockerfile: slim Python base, `uv sync --locked --no-dev`, a
non-root user, and the model weights either baked into the image (no internet needed
at startup) or kept in a mounted cache volume (smaller image).

---

## Project layout

```
app/
  main.py           app factory, startup, routes
  config.py         settings (environment variables)
  schemas.py        request and response bodies
  embedder.py       model loading, prefixes, truncation check, encoding
  logging_setup.py  JSON logs, request IDs, access log
  errors.py         error responses
tests/              fast tests (fake model) + test_real_model.py (slow)
scripts/            tune_concurrency.py
```

---

Developed with Claude Code as coding assistant; design decisions and review by me.
