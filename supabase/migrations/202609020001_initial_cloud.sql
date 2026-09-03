create extension if not exists vector with schema extensions;
create extension if not exists pgcrypto with schema extensions;

create table if not exists public.profiles (
    id uuid primary key references auth.users(id) on delete cascade,
    username text not null unique,
    role text not null default 'member' check (role in ('admin', 'member')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists public.embedding_profiles (
    id text primary key,
    provider text not null,
    model text not null,
    dimensions integer not null check (dimensions > 0),
    document_instruction text not null default '',
    query_instruction text not null default '',
    config_hash text not null unique,
    active boolean not null default false,
    created_at timestamptz not null default now()
);
create unique index if not exists embedding_profiles_one_active
    on public.embedding_profiles ((active)) where active;

create table if not exists public.docs (
    id text primary key,
    file_path text not null unique,
    file_name text not null,
    sha256 text not null,
    page_count integer not null default 0,
    is_enabled boolean not null default true,
    storage_bucket text not null default 'library',
    uploaded_by uuid references auth.users(id) on delete set null,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists public.pages (
    id text primary key,
    doc_id text not null references public.docs(id) on delete cascade,
    page_number integer not null,
    text text not null,
    created_at timestamptz not null default now(),
    unique(doc_id, page_number)
);

create table if not exists public.chunks (
    id text primary key,
    doc_id text not null references public.docs(id) on delete cascade,
    chunk_id text not null unique,
    page_start integer not null,
    page_end integer not null,
    text text not null,
    token_count integer not null,
    offsets_json text,
    search_vector tsvector generated always as (
        to_tsvector('simple', coalesce(text, ''))
    ) stored,
    created_at timestamptz not null default now()
);
create index if not exists idx_pages_doc_page on public.pages(doc_id, page_number);
create index if not exists idx_chunks_doc_page on public.chunks(doc_id, page_start, page_end);
create index if not exists idx_chunks_chunk_id on public.chunks(chunk_id);
create index if not exists idx_chunks_search_vector on public.chunks using gin(search_vector);

create table if not exists public.embeddings (
    chunk_id text primary key references public.chunks(chunk_id) on delete cascade,
    profile_id text not null references public.embedding_profiles(id),
    dim integer not null check (dim = 2048),
    vector extensions.vector(2048) not null,
    created_at timestamptz not null default now()
);
-- pgvector indexes float32 vectors up to 2,000 dimensions. The 2,048-dimensional
-- profile is stored as vector(2048) and indexed through a halfvec expression.
create index if not exists idx_embeddings_hnsw_cosine
    on public.embeddings using hnsw
    ((vector::extensions.halfvec(2048)) extensions.halfvec_cosine_ops)
    with (m = 16, ef_construction = 64);
create index if not exists idx_embeddings_profile on public.embeddings(profile_id);

create table if not exists public.ingest_jobs (
    id text primary key,
    status text not null check (
        status in ('queued', 'running', 'completed', 'completed_with_errors', 'failed')
    ),
    docs_path text not null,
    progress_json text not null default '{}',
    errors_json text not null default '[]',
    requested_by uuid references auth.users(id) on delete set null,
    lease_expires_at timestamptz,
    created_at timestamptz not null default now(),
    started_at timestamptz,
    finished_at timestamptz
);
create index if not exists idx_ingest_jobs_status_created
    on public.ingest_jobs(status, created_at desc);

create table if not exists public.conversations (
    id text primary key,
    user_id uuid not null references auth.users(id) on delete cascade,
    title text not null default 'Novo chat',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists idx_conversations_user_updated
    on public.conversations(user_id, updated_at desc);

create table if not exists public.messages (
    id text primary key,
    conversation_id text not null references public.conversations(id) on delete cascade,
    role text not null check (role in ('user', 'assistant', 'system')),
    content_json text not null,
    created_at timestamptz not null default now()
);
create index if not exists idx_messages_conversation_created
    on public.messages(conversation_id, created_at, id);

create table if not exists public.retrieval_logs (
    id text primary key,
    conversation_id text references public.conversations(id) on delete set null,
    question text not null,
    searched_terms_json text not null,
    selected_evidence_json text not null,
    lexical_candidates integer not null default 0,
    vector_candidates integer not null default 0,
    final_chunks integer not null default 0,
    created_at timestamptz not null default now()
);

create table if not exists public.app_settings (
    key text primary key,
    value_json jsonb not null default '{}'::jsonb,
    updated_by uuid references auth.users(id) on delete set null,
    updated_at timestamptz not null default now()
);

create table if not exists public.usage_metrics (
    id text primary key,
    user_id uuid references auth.users(id) on delete set null,
    provider text not null,
    model text not null,
    operation text not null,
    input_units bigint not null default 0,
    output_units bigint not null default 0,
    estimated_cost_usd numeric(12, 8) not null default 0,
    metadata_json text not null default '{}',
    created_at timestamptz not null default now()
);
create index if not exists idx_usage_metrics_created on public.usage_metrics(created_at desc);

create table if not exists public.rate_limit_events (
    id text primary key,
    user_id uuid not null references auth.users(id) on delete cascade,
    action text not null,
    created_at timestamptz not null default now()
);
create index if not exists idx_rate_limit_events_user_action_created
    on public.rate_limit_events(user_id, action, created_at desc);

create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer set search_path = public
as $$
begin
    insert into public.profiles(id, username, role)
    values (
        new.id,
        coalesce(new.raw_user_meta_data ->> 'username', split_part(new.email, '@', 1)),
        case when new.raw_app_meta_data ->> 'role' = 'admin' then 'admin' else 'member' end
    )
    on conflict (id) do update set
        username = excluded.username,
        role = excluded.role,
        updated_at = now();
    return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
    after insert or update of raw_user_meta_data, raw_app_meta_data on auth.users
    for each row execute procedure public.handle_new_user();

create or replace function public.is_admin(candidate uuid default auth.uid())
returns boolean
language sql
stable
security definer set search_path = public
as $$
    select exists (
        select 1 from public.profiles
        where id = candidate and role = 'admin'
    );
$$;

alter table public.profiles enable row level security;
alter table public.embedding_profiles enable row level security;
alter table public.docs enable row level security;
alter table public.pages enable row level security;
alter table public.chunks enable row level security;
alter table public.embeddings enable row level security;
alter table public.ingest_jobs enable row level security;
alter table public.conversations enable row level security;
alter table public.messages enable row level security;
alter table public.retrieval_logs enable row level security;
alter table public.app_settings enable row level security;
alter table public.usage_metrics enable row level security;
alter table public.rate_limit_events enable row level security;

drop policy if exists profiles_read_self_or_admin on public.profiles;
create policy profiles_read_self_or_admin on public.profiles for select to authenticated
using (id = auth.uid() or public.is_admin());

drop policy if exists shared_embedding_profiles_read on public.embedding_profiles;
create policy shared_embedding_profiles_read on public.embedding_profiles for select to authenticated using (true);

drop policy if exists shared_docs_read on public.docs;
create policy shared_docs_read on public.docs for select to authenticated using (true);
drop policy if exists shared_docs_insert on public.docs;
create policy shared_docs_insert on public.docs for insert to authenticated with check (uploaded_by = auth.uid());
drop policy if exists admin_docs_update on public.docs;
create policy admin_docs_update on public.docs for update to authenticated using (public.is_admin());
drop policy if exists admin_docs_delete on public.docs;
create policy admin_docs_delete on public.docs for delete to authenticated using (public.is_admin());

drop policy if exists shared_pages_read on public.pages;
create policy shared_pages_read on public.pages for select to authenticated using (true);
drop policy if exists shared_chunks_read on public.chunks;
create policy shared_chunks_read on public.chunks for select to authenticated using (true);
drop policy if exists shared_embeddings_read on public.embeddings;
create policy shared_embeddings_read on public.embeddings for select to authenticated using (true);

drop policy if exists ingest_jobs_read on public.ingest_jobs;
create policy ingest_jobs_read on public.ingest_jobs for select to authenticated using (true);
drop policy if exists ingest_jobs_insert on public.ingest_jobs;
create policy ingest_jobs_insert on public.ingest_jobs for insert to authenticated with check (requested_by = auth.uid());
drop policy if exists ingest_jobs_update on public.ingest_jobs;
create policy ingest_jobs_update on public.ingest_jobs for update to authenticated
using (requested_by = auth.uid() or public.is_admin());

drop policy if exists conversations_own_all on public.conversations;
create policy conversations_own_all on public.conversations for all to authenticated
using (user_id = auth.uid()) with check (user_id = auth.uid());

drop policy if exists messages_own_all on public.messages;
create policy messages_own_all on public.messages for all to authenticated
using (exists (
    select 1 from public.conversations c
    where c.id = conversation_id and c.user_id = auth.uid()
)) with check (exists (
    select 1 from public.conversations c
    where c.id = conversation_id and c.user_id = auth.uid()
));

drop policy if exists retrieval_logs_own_read on public.retrieval_logs;
create policy retrieval_logs_own_read on public.retrieval_logs for select to authenticated
using (exists (
    select 1 from public.conversations c
    where c.id = conversation_id and c.user_id = auth.uid()
));

drop policy if exists admin_app_settings on public.app_settings;
create policy admin_app_settings on public.app_settings for all to authenticated
using (public.is_admin()) with check (public.is_admin());
drop policy if exists admin_usage_metrics on public.usage_metrics;
create policy admin_usage_metrics on public.usage_metrics for select to authenticated
using (public.is_admin());

insert into storage.buckets(id, name, public, file_size_limit, allowed_mime_types)
values (
    'library',
    'library',
    false,
    52428800,
    array['application/pdf', 'text/plain', 'text/markdown', 'text/x-markdown']
)
on conflict (id) do update set
    public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

drop policy if exists library_authenticated_read on storage.objects;
create policy library_authenticated_read on storage.objects for select to authenticated
using (bucket_id = 'library');
drop policy if exists library_authenticated_upload on storage.objects;
create policy library_authenticated_upload on storage.objects for insert to authenticated
with check (bucket_id = 'library');
drop policy if exists library_admin_delete on storage.objects;
create policy library_admin_delete on storage.objects for delete to authenticated
using (bucket_id = 'library' and public.is_admin());

grant usage on schema public to authenticated;
grant select on public.embedding_profiles, public.docs, public.pages, public.chunks,
    public.embeddings, public.ingest_jobs to authenticated;
grant select, insert, update, delete on public.conversations, public.messages to authenticated;
grant select on public.profiles, public.retrieval_logs to authenticated;
grant execute on function public.is_admin(uuid) to authenticated;
