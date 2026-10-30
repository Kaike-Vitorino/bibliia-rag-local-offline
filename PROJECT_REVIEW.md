# Revisão do BiblioAI — 30/10/2026

A revisão cobriu o frontend React/PDF.js, API FastAPI, recuperação de evidências,
provedores locais/cloud, persistência SQLite/Postgres, upload/ingestão,
autenticação Supabase, migração/reindexação, configuração Vercel e CI.
As alterações locais que já existiam foram preservadas, revisadas e organizadas
com as correções desta rodada. Não foram publicados dados do acervo, credenciais,
artefatos de agentes nem o grafo de conhecimento local.

## Melhorias entregues

| Área | Resultado |
| --- | --- |
| Leitura | Citações abrem em área expandida; PDF com resolução da tela, ajuste em resize, zoom real, seleção alinhada e suporte a páginas rotacionadas. |
| Navegação | Número de página, setas do teclado, animação de virada e respeito a movimento reduzido. Respostas tardias de destaque não mudam a página escolhida. |
| Texto | Modo Texto legível com tamanho de 16–30px, largura confortável, contraste e estado de erro com nova tentativa. |
| Interface | Tipografia local com licenças, temas claro/escuro, painéis responsivos, foco contido/restaurado e controles fora da tela inativos. |
| Conversas | Markdown, pesquisa e chat, cancelamento/edição, rolagem sem interromper leitura, falhas visíveis e exclusão correta da última conversa. |
| Streaming | UTF-8 entre pacotes e evento final sem quebra de linha preservados; erros de protocolo aparecem; o corpo é cancelado ao interromper consumo. |
| Upload cloud | Arquivo vai diretamente ao Supabase; Vercel recebe apenas metadados. Ticket assinado vincula usuário, tamanho, objeto e expiração. Finalização verifica o objeto e é idempotente. |
| Ingestão cloud | Interface avança os lotes pelo endpoint continue e oferece retomada explícita após falha, sem repetir automaticamente chamadas em estado retry. |
| Backend local | Publicação atômica de uploads, fila de ingestão, histórico ordenado por inserção e índice textual consistente após exclusões. |
| Recuperação | Offsets de destaque preservados entre espaços/quebras de linha; cache reconhece mudança do corpus, inclusive documentos desativados. |
| Sessão e dados | Refresh compartilhado, sessão preservada em falhas transitórias, proteção contra refresh atrasado; quotas e troca de embeddings transacionais. |
| Migração | Snapshot SQLite inclui WAL; ordem das mensagens preservada em empates; checkpoint considera banco, perfil e revisão do documento. |
| Entrega | CI backend/frontend paralelos, ações fixadas, permissões mínimas e cache de assets Vite com hash. |

## Evidências

- `python -m pytest -q`: 51 testes de backend e contratos de migração, incluindo
  Storage HTTP simulado, assinatura/expiração/usuário, cache, uploads e ordenação.
- `npm --prefix frontend test`: 13 testes Node de sessão, streaming e upload.
- `npm ci` seguido de `npm run build`, em `frontend/`: instalação limpa,
  TypeScript e build de produção aprovados em Node 22.19.0 / Vite 6.4.5.
- `npm audit`, em `frontend/`: nenhuma vulnerabilidade reportada após atualizar
  Vite, plugin React e dependências transitivas compatíveis (antes: oito na cadeia
  de desenvolvimento; nenhuma nas dependências de produção).
- Playwright em Edge headless, com PDF real de três páginas e API simulada:
  desktop 1440px, celular 390px, DPR 2, PDF rotacionado, texto ajustável, reabertura
  da citação, Escape/foco, gaveta, movimento reduzido, upload direto de 5 MiB,
  processamento interrompido/retomado e exclusão da última conversa. Sem erros JS.
  Capturas e roteiro local em `output/playwright/` (não versionado).

Esses testes não executaram chamadas pagas a modelos nem alteraram o banco remoto.

## Produção e limites conhecidos

- A instalação pública no Vercel respondeu `500 FUNCTION_INVOCATION_FAILED`
  em `/`, `/api/health` e `/api/auth/config` durante a inspeção, antes do push.
  A causa exige os logs autenticados. O conector disponível pediu reautenticação;
  não foi possível comprovar configuração, migrations ou funcionamento remoto.
- O release cloud precisa da migration
  `supabase/migrations/202609030001_chat_generation_cancellation.sql`.
  Seu arquivo foi incluído; aplicá-la e confirmar o schema no Supabase continua
  sendo uma etapa operacional. O push de código não aplica migrations.
- Upload abandonado antes da finalização pode deixar um objeto sem job no
  Storage. Uma política de limpeza periódica ainda é necessária em produção.
- A ingestão local usa threads do processo: reiniciar o servidor interrompe jobs.
- A reindexação ainda remove a versão indexada anterior antes de concluir a nova.
  A fonte original permanece, mas uma falha pode exigir nova ingestão.
- A métrica `last_result` dos provedores ainda é compartilhada e pode misturar
  estatísticas sob concorrência; a correção pede isolamento por requisição.
- Texto legível depende da extração/OCR, e a animação é uma transição visual
  discreta de página, sem simulação física de folhas sobrepostas.
