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

Use `.env.example` as the inventory. Store credentials in the Vercel project's
environment variables, selecting Preview and Production separately:

- `DATABASE_URL`
- `SUPABASE_SECRET_KEY`
- `OPENCODE_ZEN_API_KEY`
- `OPENROUTER_API_KEY`

`SUPABASE_PUBLISHABLE_KEY` is intentionally public. The browser receives its
Auth configuration from `/api/auth/config`; it does not need a duplicated
Supabase key in `VITE_` variables. Never put the Supabase secret key or provider
credentials in frontend environment variables.

Use the Supabase **transaction pooler** connection string for `DATABASE_URL`
in Vercel (usually port 6543, with SSL enabled). The psycopg adapter disables
prepared statements for compatibility with transaction pooling. See
[Supabase connection modes](https://supabase.com/docs/guides/database/connecting-to-postgres).

Leave `VITE_API_BASE_URL` unset for the combined FastAPI/frontend deployment:
the browser uses the current origin. Local Vite development on port 5173 uses
the API on port 8000. Set the variable only when hosting the API separately,
and add that frontend origin to the backend's `CORS_ORIGINS`.

## Database and users

After linking the Supabase CLI to the intended project, inspect and apply
migrations before releasing code that uses them:

```powershell
npx supabase migration list
npx supabase db push --dry-run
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

The `202609030001_chat_generation_cancellation.sql` migration is required for
cross-instance cancellation on Vercel. Database migrations are not run by the
Vercel build or by GitHub Actions. A successful frontend build therefore does
not confirm that the remote schema is ready.

## Resumable ingestion

In cloud mode, the browser requests `POST /upload/prepare`, uploads the file
directly to the private Supabase `library` bucket using a signed upload URL,
then calls `POST /upload/complete` to validate and start ingestion. Only small
JSON requests pass through the Vercel Function. This avoids Vercel's
[4.5 MB request-body limit](https://vercel.com/docs/functions/limitations#request-body-size).
The browser receives the upload mode and maximum file size from
`GET /api/auth/config`.

`POST /upload` remains the multipart route for local deployments. The cloud
bucket defaults to 50 MiB; keep its limit and `UPLOAD_MAX_MB` aligned.
The client calls `POST /ingest/{job_id}/continue` until the job is no longer
`queued` or `running`. Keep the page open while ingestion advances; these
request-driven steps are not a durable background worker.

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

The script first writes a timestamped SQLite snapshot under `backups/`,
including committed WAL data, then migrates from that snapshot. Source
documents are uploaded and relational data is copied. Existing SQLite vectors
are intentionally skipped. Message timestamps keep SQLite insertion order
within each conversation: ties or clock regressions receive the minimum
microsecond adjustment, including when rerunning an earlier import.
Rebuild the cloud index with checkpoints:

```powershell
python scripts/reindex_cloud.py
```

Changing provider, model, dimensions, or document/query instruction changes
the embedding profile hash and requires a full reindex. Vectors are never
truncated or padded, and a paid embedding model is never mixed into an active
Nemotron profile.

Checkpoints are tied to the database, embedding profile and document revision;
old checkpoints cannot silently skip documents after these change. Writes are
atomic, and `--limit N` can bound each invocation. To replace a different
active profile, explicitly allow clearing its old vectors:

```powershell
python scripts/reindex_cloud.py --replace-profile
```

Run profile replacement during a maintenance window: retrieval remains
partially indexed until the reindex finishes. This flag does not change the
database's fixed 2048-dimensional column; changing dimensions also requires
a compatible schema migration.

## Verification and deployment

```powershell
pytest -q
node --test frontend/scripts/*.test.mjs
npm --prefix frontend run build
npx vercel deploy
```

The CI workflow runs backend tests and frontend regression tests/build in
parallel without deployment credentials. With Vercel Git integration, a push
to the configured production branch can still trigger a production deployment;
apply required migrations before that push. For a manual release that needs
verification before domain assignment, stage the production build and promote
that same build after testing:

```powershell
npx vercel deploy --prod --skip-domain
npx vercel promote <staged-production-url>
```

FastAPI serves the API and the built frontend. Vercel can promote the mounted
static files to its CDN; `vercel.json` caches hashed `/assets/` files immutably
while HTML must revalidate, so a release picks up its new scripts. See
[FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi).

Public checks:

- `GET /api/health`
- `GET /api/auth/config`

Authenticated/admin checks:

- `GET /docs`
- `GET /api/health/admin`
- `GET /docs/{doc_id}/pdf` (short-lived signed URL)

The production deployment is available at
<https://biblioai-rag-local-offline.vercel.app>.
