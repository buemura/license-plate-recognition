# License Plate Recognition

Full-stack license plate recognition app. Upload an image in the web UI, the API queues a Celery task, and the worker finds the plate and reads it with models trained on license plates. When a reading is uncertain, EasyOCR gives a second opinion and the result goes to review. Plates that EasyOCR can't read can optionally go to a Claude model.

## Project Structure

```
├── app/                 # FastAPI API and Celery worker
├── migrations/          # Alembic migrations
├── web/                 # React + Vite frontend
├── testdata/            # Sample plate images
├── Dockerfile           # Image for the API, worker and migrations
├── docker-compose.yml   # PostgreSQL and Redis, plus the full stack
├── Makefile             # Development commands
└── pyproject.toml       # Python dependencies, locked in uv.lock
```

## Requirements

- Docker, for PostgreSQL and Redis or for the full stack
- For local development: [uv](https://docs.astral.sh/uv/), Python 3.12 or 3.13, Node.js 22 and pnpm

## Run Everything in Docker

```bash
make docker-up-full
```

This builds the images, applies the migrations and starts all services:

- Web: `http://localhost`
- API: `http://localhost:8000` (docs at `/docs`)

The first uncertain plate takes longer, because the worker downloads the EasyOCR models.

## Local Development

Start PostgreSQL and Redis, then set up the backend:

```bash
cp .env.example .env
make docker-up
make install
make migrate
```

Then run each of these in its own terminal:

```bash
make api       # http://localhost:8000
make worker
```

```bash
cd web
pnpm install
pnpm dev       # http://localhost:5173
```

On macOS, `make worker` runs with `--pool=solo` and processes one image at a time, because macOS aborts forked processes that load the OCR libraries.

With the API running, send a sample image:

```bash
make test-upload
```

## API

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| `POST` | `/api/v1/recognition` | Upload an image, returns `request_id` |
| `GET` | `/api/v1/recognition/{id}` | Get the status and result |
| `GET` | `/api/v1/recognition?page=1&page_size=10` | List requests |
| `POST` | `/api/v1/recognition/{id}/reprocess` | Retry a `FAILED` or `NEEDS_REVIEW` request |
| `GET` | `/health` | Health check |

A request moves from `NOT_STARTED` to `PENDING`, and ends as `COMPLETED`, `NEEDS_REVIEW` or `FAILED`.

## Environment

The defaults in `.env.example` work with `make docker-up`. The main settings are:

- `DATABASE_URL` and `REDIS_URL`: local PostgreSQL on port 5432 and Redis on port 6379
- `CORS_ORIGINS`: must include the web dev URL
- `OCR_ACCEPT_CONFIDENCE`: a plate is `COMPLETED` only if every character reaches this confidence and the plate is Brazilian; other readable plates are marked `NEEDS_REVIEW`

## Claude Fallback

Off by default. When it is on, a plate that neither the plate OCR nor EasyOCR can read goes to a Claude model through the Anthropic API. Its reading is always marked `NEEDS_REVIEW`. If the API fails or can't read the plate, the app continues without it.

To turn it on, set these in `.env` and restart the worker:

```bash
CLAUDE_FALLBACK_ENABLED=true
ANTHROPIC_API_KEY=your-key
```

For local development you can sign in instead of setting a key:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

`CLAUDE_MODEL` changes the model (default `claude-sonnet-5-6`), and `CLAUDE_TIMEOUT` the seconds allowed per attempt.

Each call costs money and sends the cropped plate to Anthropic, never the whole photo. Plates can be personal data, so check your privacy obligations before using real customer images.

## Tests

```bash
make test        # Unit tests
make benchmark   # Real models on testdata/
make benchmark-claude   # Same, with the paid Claude fallback
```

To add a photo to the benchmark, put it in `testdata/` and add its plate to `testdata/expected.json`, or `null` if it can't be read.

If `cv2` errors appear after updating an older checkout, run `uv sync --reinstall-package opencv-python-headless`.

## Python Dependencies

```bash
uv add <package>       # Add a dependency
uv add --dev <package> # Add a development-only dependency
```

Commit both `pyproject.toml` and `uv.lock`.

Run `make help` to see every command.
