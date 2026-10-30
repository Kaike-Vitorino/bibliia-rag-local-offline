# BiblioAI RAG Local (Offline, One-Click)

Sistema local de RAG (Retrieval-Augmented Generation) para consulta de documentos com citacoes rastreaveis.
Foi pensado para rodar em casa/escritorio sem depender de servicos cloud na execucao diaria.

## O que este projeto faz

- Chat estilo ChatGPT em navegador.
- Busca hibrida (lexical + vetorial) em PDFs/TXT/MD locais.
- Respostas com citacoes clicaveis e viewer da fonte.
- Upload de arquivos pela UI.
- Ingestao automatica para novos documentos.
- Launcher Windows "one-click" (`launcher.py`) para usuarios leigos.

## Conceitos rapidos

- `RAG`: tecnica onde o LLM responde usando evidencias recuperadas dos seus arquivos.
- `Chunk`: bloco de texto (pedaco do documento) usado para indexacao e recuperacao.
- `Busca hibrida`: combina FTS5 (palavras-chave) + FAISS (similaridade semantica).
- `Citacao rastreavel`: cada afirmacao pode apontar para arquivo/pagina/trecho.

## Stack

- Backend: FastAPI + SQLite (FTS5) + FAISS + PyMuPDF.
- Frontend: React + Vite + TypeScript + PDF.js.
- Tipografia: Fraunces + Newsreader + Archivo, servidas localmente.
- LLM runtime local: Ollama.
- Modelo de chat padrao: `qwen3:8b`.
- Modelo de embeddings padrao: `nomic-embed-text`.

## Requisitos

- Windows 10/11.
- Python 3.11+.
- Node.js LTS (o launcher tenta instalar se faltar).
- Ollama (o launcher tenta instalar se faltar).
- Internet apenas para instalacao inicial e `ollama pull`.

## Como rodar (modo leigo: 1 clique)

1. Coloque seus arquivos em `docs/` (opcional; tambem pode enviar pela UI).
2. Execute `launcher.py` (duplo clique) ou `launcher.exe` se empacotado.
3. Aguarde: o launcher instala/verifica dependencias, sobe backend e abre o navegador.

URL principal:

- `http://127.0.0.1:8000`

Em rede local (LAN), o launcher tambem mostra o link `http://<IP_LOCAL>:8000`.

## Como enviar arquivos pela UI

1. Abra a sidebar.
2. Clique em `Adicionar arquivos`.
3. Selecione `.pdf`, `.txt` ou `.md`.
4. Aguarde o status: envio -> ingestao -> pronto.

Regras de upload (MVP):

- Extensoes aceitas: `.pdf`, `.txt`, `.md`.
- Limite por arquivo: `UPLOAD_MAX_MB` (padrao 50 MB).
- Nome sanitizado no servidor (sem path traversal).
- Se ja existir, cria sufixo: `arquivo (1).pdf`, etc.

## Fluxo interno resumido

1. Ingestao:
   - extrai texto por pagina (PDF)
   - cria chunks com overlap
   - grava metadados em SQLite
   - indexa em FTS5 e FAISS
2. Consulta:
   - expande termos de busca
   - recupera candidatos (lexical + vetorial)
   - reranqueia e seleciona evidencias
3. Geracao:
   - chama Ollama
   - valida citacoes
4. UI:
   - renderiza resposta e chips de fonte
   - abre viewer com pagina e highlight

## Variaveis de ambiente principais

Arquivo: `.env` (gerado automaticamente se nao existir)

- `MODEL=qwen3:8b`
- `EMBED_MODEL=nomic-embed-text`
- `DOCS_DIR=docs`
- `BACKEND_HOST=0.0.0.0`
- `BACKEND_PORT=8000`
- `TOPK=12`
- `FINAL_CHUNKS=10`
- `CHUNK_SIZE=900`
- `OVERLAP=120`
- `TEMPERATURE=0.1`
- `NUM_CTX=8192`

## API principal

- `GET /health`
- `POST /ingest`
- `GET /ingest/status`
- `GET /ingest/{job_id}`
- `POST /chat`
- `GET /chats`
- `POST /chats`
- `PATCH /chats/{id}`
- `DELETE /chats/{id}`
- `GET /chats/{id}/messages`
- `POST /chats/{id}/messages`
- `POST /chats/{id}/generations/{generation_id}/cancel`
- `POST /chats/{id}/messages/{message_id}/regenerate`
- `GET /docs`
- `GET /docs/{doc_id}/pdf`
- `GET /docs/{doc_id}/page/{page_number}/text`
- `GET /highlights/{source_id}`
- `POST /upload`

## Desenvolvimento rapido

Backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

## Interface

- Tema escuro por padrao; alternar no botao ao lado do titulo na sidebar
  (a escolha fica salva em `localStorage`).
- `Pesquisa` cria consultas independentes e exibe o relatorio completo; `Chat`
  mantem o contexto da conversa e responde em prosa, com fontes recolhidas.
- No `Chat`, as respostas interpretam o conjunto das passagens no contexto das
  obras espiritas e distinguem afirmacao textual de interpretacao. Indices
  remissivos servem apenas para localizar as paginas completas.
- Respostas do `Chat` aceitam Markdown (titulos, listas, tabelas, citacoes e
  codigo) e aparecem formatadas enquanto sao geradas por streaming.
- Respostas com texto UTF-8 interpretado incorretamente (como `famÃ­lia`) sao
  reparadas antes da exibicao e do armazenamento.
- Durante uma geracao, o botao circular com quadrado interrompe a requisicao e
  o processamento no backend. Mensagens do usuario podem ser copiadas ou
  editadas pelo lapis; `Enter` salva a edicao, remove as respostas posteriores
  e gera uma nova resposta.
- Perguntas pontuais exigem pelo menos duas passagens relevantes quando elas
  existem. Pedidos amplos, comparacoes e questionarios aumentam automaticamente
  a cobertura para ate seis passagens, priorizando documentos diferentes.
- `Novo chat` abre um rascunho instantaneamente e so o persiste no primeiro envio.
- A conversa usa o espaço disponível; clicar em uma citação abre leitura
  expandida. `Ver ao lado` permite comparar a fonte com a resposta no desktop.
  Até 900px a biblioteca fica em uma gaveta acessível por teclado.
- O leitor ajusta a página à largura, usa a resolução da tela e permite ir
  diretamente ao número da página. As setas viram páginas com uma animação
  discreta, respeitando a preferência de movimento reduzido do sistema.
- `Texto legível` reorganiza o texto extraído e permite ajustar a fonte entre
  16 e 30px. Páginas digitalizadas dependem do texto extraído/OCR disponível.
- `Esc` fecha o painel e devolve o foco ao botão que o abriu.
- A rolagem acompanha novas respostas enquanto você está no fim da conversa;
  ao subir para ler, sua posição é preservada.

No modo cloud, arquivos são enviados diretamente ao Storage privado do Supabase.
O navegador solicita os lotes de processamento e oferece `Retomar processamento`
em caso de interrupção. Consulte [CLOUD_BACKEND.md](CLOUD_BACKEND.md) para as
migrações e a configuração de produção.

Validação local:

```powershell
python -m pytest -q
npm --prefix frontend test
npm --prefix frontend run build
```

Veja [PROJECT_REVIEW.md](PROJECT_REVIEW.md) para o escopo da revisão, evidências
de validação e limitações conhecidas.

### Fontes tipograficas (offline)

As fontes sao servidas de `frontend/public/fonts` — nao ha `<link>` para o
Google Fonts, senao a tipografia quebraria justamente no uso offline.
Os arquivos ja estao versionados. Para regerar (precisa de internet):

```powershell
cd frontend
node scripts/fetch-fonts.mjs
```

O script baixa os `woff2`, grava em `public/fonts/` e regenera
`src/styles/fonts.css`. Nao edite `fonts.css` a mao.

## Empacotar launcher (opcional)

```powershell
py -3 -m pip install pyinstaller
py -3 -m PyInstaller --onefile launcher.py
```

Saida esperada: `dist/launcher.exe`.

