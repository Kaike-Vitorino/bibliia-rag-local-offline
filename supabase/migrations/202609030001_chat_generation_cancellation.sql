create table if not exists public.chat_generations (
    id text primary key,
    conversation_id text not null references public.conversations(id) on delete cascade,
    user_id text not null,
    status text not null default 'running'
        check (status in ('running', 'cancelled', 'completed')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_chat_generations_conversation_status
    on public.chat_generations(conversation_id, status, updated_at desc);

alter table public.chat_generations enable row level security;

drop policy if exists chat_generations_own_all on public.chat_generations;
create policy chat_generations_own_all on public.chat_generations
for all to authenticated
using (chat_generations.user_id = auth.uid()::text and exists (
    select 1 from public.conversations c
    where c.id = chat_generations.conversation_id and c.user_id = auth.uid()
))
with check (chat_generations.user_id = auth.uid()::text and exists (
    select 1 from public.conversations c
    where c.id = chat_generations.conversation_id and c.user_id = auth.uid()
));

grant select, insert, update, delete on public.chat_generations to authenticated;
