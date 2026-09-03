# BiblioAI cloud backend

The same FastAPI application supports two explicit profiles:

- `APP_MODE=local`: SQLite, FAISS, Ollama, local filesystem, and the existing
  desktop launcher workflow.
- `APP_MODE=cloud`: Supabase PostgreSQL/Auth/Storage, pgvector, OpenRouter
  embeddings, and OpenCode Zen free-only LLM routing on Vercel Functions.

## Cloud data flow

1. FastAPI validates a Supabase bearer token.
2. Retrieval combines PostgreSQL full-text search with the active pgvector
   embedding profile.
3. Nemotron documents use `input_type=passage`; queries use
   `input_type=query`. Every returned vector must be exactly 2048 dimensions.
4. Zen refreshes its model catalog and admits only IDs ending in `-free` or
   the documented `big-pickle` free model. DeepSeek V4 Flash Free is preferred.
5. Responses and retrieval metrics are persisted without exposing provider
   credentials to the browser.

The 2048-dimensional vectors are stored as `vector(2048)`. The HNSW index and
distance query cast them to `halfvec(2048)`, because pgvector's HNSW `vector`
operator class supports up to 2000 dimensions while `halfvec` supports 4000.

## Required environment variables

Use `.env.example` as the inventory. Secrets must be stored as Vercel Secrets:

- `DATABASE_URL`
- `SUPABASE_SECRET_KEY`
- `OPENCODE_ZEN_API_KEY`
- `OPENROUTER_API_KEY`

`SUPABASE_PUBLISHABLE_KEY` and its `VITE_` counterpart are intentionally
publishable client configuration. Never expose the Supabase secret key.

## Database and users

Apply migrations:

```powershell
npx supabase db push
```

Create or rotate a user:

```powershell
python scripts/create_user.py kaike --role admin
python scripts/create_user.py family-member --role member
```

Public signup is disabled. Usernames map internally to
`username@biblioai.local`. Conversation history is private per user; the book
library is shared; document deletion and detailed health are admin-only.

## Resumable ingestion

`POST /upload` stores the file in the private `library` bucket and returns a
job ID. The client calls `POST /ingest/{job_id}/continue` until the job is no
longer `queued` or `running`.

The first invocation parses and persists pages/chunks. Later invocations write
one embedding batch and advance `embedding_offset`. PostgreSQL leases prevent
concurrent workers from claiming the same job. A failed phase stays resumable;
`POST /ingest/{job_id}/retry` clears the last error before continuing.

## Migration and reindex

Dry-run and execute the idempotent SQLite migration:

```powershell
python scripts/migrate_sqlite_to_supabase.py --user-id <supabase-user-uuid>
python scripts/migrate_sqlite_to_supabase.py --execute --user-id <supabase-user-uuid>
```

The script first writes a timestamped backup under `backups/`, uploads source
documents, and copies relational data. It intentionally never copies SQLite
vectors. Rebuild the cloud index with checkpoints:

```powershell
python scripts/reindex_cloud.py
```

Changing provider, model, dimensions, or document/query instruction changes
the embedding profile hash and requires a full reindex. Vectors are never
truncated or padded, and a paid embedding model is never mixed into an active
Nemotron profile.

## Verification and deployment

```powershell
pytest -q
npm --prefix frontend run build
npx vercel deploy
npx vercel deploy --prod
```

Public checks:

- `GET /api/health`
- `GET /api/auth/config`

Authenticated/admin checks:

- `GET /docs`
- `GET /api/health/admin`
- `GET /docs/{doc_id}/pdf` (short-lived signed URL)

The production deployment is available at
<https://biblioai-rag-local-offline.vercel.app>.
