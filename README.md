# wikiBOT

A Python-based Retrieval-Augmented Generation (RAG) application that lets users ask questions about Wikipedia articles and receive context-aware answers from a selected language model. wikiBOT combines semantic search, keyword retrieval, persistent knowledge storage, and a Streamlit interface.

## Overview

wikiBOT retrieves relevant information from a selected Wikipedia article and supplies that context to a language model to generate answers. Instead of relying solely on the model's internal knowledge, it grounds responses in retrieved article content and displays the source passages used.

### Key Features

- **Wikipedia integration:** Search for articles with autocomplete and load article summaries, sections, and links.
- **Text processing:** Clean article content and split it into sentence-aware chunks.
- **Hybrid retrieval:** Combine FAISS semantic search and BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Similarity filtering:** Apply a configurable similarity threshold to FAISS results before rank fusion.
- **Persistent knowledge storage:** Cache article metadata, chunks, links, and structured sections in SQLite.
- **Knowledge management:** Reuse cached article data and expand the knowledge base through related Wikipedia links.
- **Multiple language models:** Select from the supported Hugging Face causal and sequence-to-sequence model configurations.
- **GPU support:** Use CUDA-enabled model execution when a compatible PyTorch/CUDA installation and hardware are available.
- **Shared backend:** Reuse model resources and coordinate article loading, retrieval, storage, and RAG orchestration.
- **Source-backed answers:** Inspect the article sections and text snippets retrieved for each answer.
- **Chat tools:** Use suggested starter questions, clear a conversation, and export a transcript as Markdown.
- **Article reader:** Browse sections, filter content, expand sections, and send a section-specific question to the chat.
- **Optional authentication:** Search, read articles, and chat without signing in. Authenticated users can access persistent conversation history.
- **Conversation history:** Store authenticated users' chats and messages in Supabase, including retrieved source data.
- **Saved Q&A:** Save question-and-answer pairs and retrieve or delete saved records using the storage manager selected for the current authentication state.

## Architecture

```text
                         Wikipedia
                             |
                             v
                    Article Retrieval
                             |
                             v
                   Text Cleaning and Parsing
                             |
                             v
                    Sentence-aware Chunking
                             |
                             v
                       SQLite Storage
                  Articles / Chunks / Links
                             |
                   +---------+---------+
                   |                   |
                   v                   v
              Embeddings           BM25 Index
                   |                   |
                   v                   |
                 FAISS                 |
                   \                   /
                    \                 /
                     v               v
                      Hybrid Retrieval
                             |
                             v
                      Candidate Ranking
                             |
                             v
                        RAG Pipeline
                             |
                   Retrieved Context + Query
                             |
                             v
                       Language Model
                             |
                             v
                        Final Answer

       Authenticated conversation and Q&A persistence
                       Supabase
```

The shared `WikiBotBackend` coordinates article loading, storage, retrieval, and question answering. For each question, FAISS and BM25 retrieve candidate chunks. FAISS results are filtered using the configured similarity threshold, then both result rankings are combined using Reciprocal Rank Fusion (RRF). The highest-ranked unique chunks are passed to the selected language model as context.

## Data Storage and Authentication

wikiBOT uses SQLite and Supabase for different responsibilities.

| Storage | Responsibility |
|---|---|
| SQLite | Cached Wikipedia articles, chunks, links, and structured article sections; local Q&A storage |
| Supabase PostgreSQL | Authenticated users' conversations, messages, and Q&A records |
| Supabase Auth | User authentication and session management |

### Anonymous usage

Authentication is optional. Users can search for Wikipedia articles, read article sections, and chat without signing in. Anonymous conversations are kept in Streamlit session state and are not written to the persistent conversation-history tables in Supabase.

### Authenticated usage

Authenticated users can save conversations and messages to Supabase, restore conversations from the History page, and store Q&A records in their user-specific Supabase records. The application uses the authenticated user's ID when accessing these records.

Signing in or out clears the in-memory conversation state so that one authentication state does not inherit another session's active conversation.

> **Current implementation note:** The Q&A helper routes anonymous saves to SQLite and authenticated saves to Supabase. The Q&A page currently requires login to display saved records. This means an anonymous user may be able to save a local Q&A record from the chat but cannot browse it through the Q&A page until the UI behavior is made consistent. See Planned Improvements.

## Project Structure

```text
wikiBOT/
├── src/
│   ├── cli.py
│   ├── pipeline.py
│   ├── backend/
│   │   ├── wiki_backend.py
│   │   ├── article_context.py
│   │   ├── qna_manager.py
│   │   ├── supabase_qna_manager.py
│   │   └── chat_manager.py
│   ├── app_web/
│   │   ├── wikibot.py
│   │   ├── helpers.py
│   │   ├── styles.py
│   │   ├── search_history.py
│   │   └── components/
│   │       ├── sidebar.py
│   │       ├── search_panel.py
│   │       ├── article_reader.py
│   │       ├── chat_interface.py
│   │       ├── history_panel.py
│   │       └── qna_panel.py
│   ├── data/
│   │   ├── wikipedia.py
│   │   └── processor.py
│   ├── embeddings/
│   │   └── embedder.py
│   ├── vector/
│   │   ├── faiss_store.py
│   │   └── bm25_store.py
│   ├── models/
│   │   ├── data.py
│   │   ├── model.py
│   │   └── shared_resources.py
│   ├── database/
│   │   ├── sqlite_store.py
│   │   └── postgres_client.py
│   ├── services/
│   │   └── auth_service.py
│   └── knowledge/
│       └── manager.py
├── tests/
├── data/
│   └── wikibot.db                 # Created at runtime
├── .env                           # Local Supabase credentials; do not commit
├── .gitignore
├── requirements.txt
└── README.md
```

### Main Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/pipeline.py` | RAG pipeline orchestration; combines FAISS and BM25 rankings using RRF and provides `ask()` and `ask_with_sources()` |
| `src/backend/wiki_backend.py` | Shared backend for article loading, autocomplete, model resources, and question answering |
| `src/backend/article_context.py` | Article-specific retrieval stores and question-answering context |
| `src/backend/qna_manager.py` | Local SQLite Q&A persistence |
| `src/backend/supabase_qna_manager.py` | User-specific Q&A persistence in Supabase |
| `src/backend/chat_manager.py` | Authenticated conversation and message persistence in Supabase |
| `src/app_web/wikibot.py` | Streamlit entry point, model selection, navigation, and article loading |
| `src/app_web/components/` | Streamlit UI components for search, article reading, chat, Q&A, history, and authentication |
| `src/app_web/helpers.py` | Shared UI helpers and authentication-aware Q&A manager selection |
| `src/app_web/styles.py` | Shared CSS and page-header rendering |
| `src/data/wikipedia.py` | Wikipedia article retrieval and search |
| `src/data/processor.py` | Article text cleaning and chunking |
| `src/embeddings/embedder.py` | Text embedding generation |
| `src/vector/faiss_store.py` | Semantic retrieval using FAISS |
| `src/vector/bm25_store.py` | Keyword retrieval using BM25 |
| `src/models/` | Model configuration, loading, inference, and shared cached resources |
| `src/database/sqlite_store.py` | Persistent local storage for Wikipedia knowledge |
| `src/database/postgres_client.py` | Supabase client creation |
| `src/services/auth_service.py` | Supabase sign-in and sign-out operations |
| `src/knowledge/manager.py` | Article ingestion, caching, and knowledge preparation |

## Technology Stack

- **Language:** Python
- **Web interface:** Streamlit
- **Wikipedia data:** Wikipedia API integration
- **Embeddings:** Sentence Transformers
- **Vector search:** FAISS
- **Keyword search:** BM25
- **Knowledge database:** SQLite
- **User data database:** Supabase PostgreSQL
- **Authentication:** Supabase Auth
- **Database security:** PostgreSQL Row Level Security (RLS)
- **Language models:** Hugging Face Transformers
- **Hardware acceleration:** PyTorch and CUDA

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/a-deep97/wikiBOT.git
cd wikiBOT
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Linux or macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

Run this from the repository root with the virtual environment activated:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Install the appropriate PyTorch build

PyTorch must be installed with a build compatible with the machine's hardware and CUDA environment. For a CUDA 12.6 PyTorch build on a compatible Windows/Linux system:

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only execution, install the CPU build instead:

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Check whether PyTorch can detect CUDA:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

The CUDA command is optional. Use a PyTorch build appropriate for the installed driver and supported CUDA runtime. Model memory requirements also depend on the selected model and available GPU memory.

### 5. Configure Supabase (optional)

Supabase is required for login, persistent conversation history, and authenticated Q&A. Core article search, reading, and chat can be used without signing in.

Create a `.env` file in the project root:

```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_PUBLISHABLE_KEY=your_supabase_publishable_key
```

Use the project URL and publishable key from your Supabase project settings. Do not commit `.env` or secret credentials to Git.

The application uses an invite-based access flow. Create/invite users through Supabase Auth according to the project's access configuration.

The Supabase database must contain the application tables and ownership policies described in the Supabase section below. Database setup SQL/migrations are not currently documented as repository scripts, so configure the schema in your Supabase project before testing authenticated persistence.

## Running wikiBOT

### Streamlit application

Run from the repository root with the virtual environment activated:

```bash
python -m streamlit run src/app_web/wikibot.py
```

The application provides:

- **Article Reader:** Browse the selected Wikipedia article.
- **Chat:** Ask questions about the loaded article and inspect retrieved sources.
- **QnA:** Review saved question-and-answer records.
- **History:** Restore or delete authenticated conversations.

### CLI

The command-line entry point is:

```bash
python -m src.cli
```

Use the options supported by the current CLI implementation to select a model and interact with wikiBOT.

## Application Workflow

### 1. Search and load a Wikipedia article

Use the sidebar autocomplete search to find an article. Selecting a suggestion loads the article into the backend. Recent searches are maintained by the Streamlit application.

### 2. Load or reuse article knowledge

The knowledge manager checks SQLite for cached article data. If the article is already available, its chunks can be reused instead of downloading and processing it again. Article sections are stored separately from retrieval chunks so that the reader can display the article structure.

### 3. Retrieve relevant context

For each question:

1. FAISS performs semantic retrieval using text embeddings.
2. BM25 retrieves passages using keyword relevance.
3. The configured similarity threshold filters FAISS results.
4. Reciprocal Rank Fusion combines the result rankings.
5. The highest-ranked unique chunks are selected as context.

The raw FAISS and BM25 scores are not directly compared.

### 4. Generate an answer

The RAG pipeline sends the question and selected context to the configured language model. The chat uses `ask_with_sources()` so the answer is accompanied by the retrieved chunks used to construct its context.

### Chat features

- **Sources:** Each answer can display the retrieved article sections and text snippets in a collapsible panel.
- **Starter questions:** Suggested questions include an article summary and questions based on substantial article sections.
- **Status bar:** Displays the loaded article, selected model, and detected execution device.
- **Clear:** Starts a fresh in-memory conversation.
- **Export:** Downloads the current conversation as a Markdown transcript.
- **Add to Q&A:** Saves a question-and-answer pair using the storage manager selected by the current authentication state.

### 5. Read the source article

The Article Reader displays structured article sections in collapsible panels.

- **Overview:** Displays section count, approximate word count, and retrieval chunk count.
- **Open on Wikipedia:** Opens the original article.
- **Filter:** Filters sections by title or text.
- **Expand all:** Expands or collapses article sections.
- **Ask about this section:** Sends a question about the selected section to the Chat page.

### 6. Review saved Q&A

The Q&A page displays saved question-and-answer records for the selected article and provides deletion with confirmation. Authenticated users' records are retrieved from Supabase; the local Q&A manager stores records in SQLite.

As noted above, the current UI requires authentication to open the Q&A page even though the helper can route anonymous saves to SQLite. This behavior should be made consistent before relying on anonymous Q&A persistence.

### 7. Restore conversation history

The History page is available to authenticated users. It lists their saved conversations and allows them to restore or delete a conversation. Restoring a conversation also reloads its associated Wikipedia article and saved messages, including stored source data.

Anonymous chat messages are not persisted to Supabase and are not available in the History page.

## Retrieval Configuration

The shared backend currently uses these defaults:

| Parameter | Default | Purpose |
|---|---:|---|
| `top_k` | `3` | Number of final chunks selected for the RAG context |
| `candidate_k` | `10` | Number of candidate results requested from each retriever |
| `similarity_threshold` | `0.35` | Minimum configured FAISS semantic similarity score |

These values can be configured when constructing `WikiBotBackend`.

The similarity threshold applies only to FAISS semantic-search results. BM25 uses keyword-based relevance scoring. RRF combines the retrievers using their rankings; the current rank constant is `60`.

## SQLite Storage

The local database is created at:

```text
data/wikibot.db
```

SQLite stores:

- **Articles:** Cached Wikipedia article metadata.
- **Chunks:** Processed passages used by the RAG pipeline.
- **Links:** Wikipedia links used for knowledge expansion.
- **Article sections:** Ordered sections used by the Article Reader.
- **Q&A:** Local question-and-answer records managed by `QnAManager`.

The database and its tables are created by the application when needed. Cached article data can be reused across application sessions.

## Supabase Database and Authentication

Supabase PostgreSQL stores authenticated user data, while Supabase Auth manages sign-in and sessions.

### Application tables

The current application uses three Supabase tables.

**1. `chats`**

Stores conversation metadata.

| Column | Description |
|---|---|
| `id` | Unique conversation UUID |
| `user_id` | Supabase authenticated user's UUID |
| `title` | Conversation title |
| `article_title` | Wikipedia article associated with the conversation |
| `model_key` | Language model used for the conversation |
| `created_at` | Conversation creation timestamp |
| `updated_at` | Last conversation activity timestamp |

**2. `messages`**

Stores messages belonging to a conversation.

| Column | Description |
|---|---|
| `id` | Unique message UUID |
| `chat_id` | Reference to the parent conversation |
| `role` | Message role: `user` or `assistant` |
| `content` | Message content |
| `sources` | JSON data containing retrieved source sections and text |
| `created_at` | Message creation timestamp |

**3. `qna`**

Stores saved question-and-answer pairs for authenticated users.

| Column | Description |
|---|---|
| `id` | Unique Q&A record ID |
| `user_id` | Supabase authenticated user's UUID |
| `article_title` | Wikipedia article associated with the record |
| `question` | Saved question |
| `answer` | Generated answer |
| `created_at` | Record creation timestamp |

### Conversation persistence

- A conversation is created when an authenticated user sends the first message.
- User and assistant messages are saved to the `messages` table.
- Assistant messages include the retrieved sources.
- Conversation history is loaded for the authenticated user and ordered by recent activity.
- Deleting a conversation also deletes its related messages through the configured database relationship/cascade.

Anonymous conversations remain in session state and are not persisted as Supabase chat history.

### Authentication

The application uses Supabase Auth with an invite-based access model.

1. An administrator invites a user through Supabase.
2. The user completes the invitation and account setup.
3. The user signs in through the wikiBOT interface.
4. The authenticated Supabase client is retained in the Streamlit session.
5. Authenticated database operations use the user's identity.
6. Signing out clears authentication state and the active in-memory conversation.

### Row Level Security

Enable PostgreSQL Row Level Security (RLS) on `chats`, `messages`, and `qna`. Configure policies so authenticated users can access only their own records. In particular, policies for `messages` must ensure that a message belongs to a conversation owned by the authenticated user.

The application also applies user filters and ownership checks in its persistence managers. These application checks should complement, not replace, database-level RLS policies.

## Testing

Run the test suite from the repository root with the project's virtual environment activated:

```bash
python -m pytest tests -v
```

Run a specific test module when debugging:

```bash
python -m pytest tests/path/to/test_module.py -v
```

Tests that exercise Supabase behavior should use mocks or a dedicated test configuration rather than depending on a live Supabase project.

## Current Development Status

The core RAG workflow is implemented, including Wikipedia ingestion, sentence-aware chunking, embeddings, FAISS semantic retrieval, BM25 keyword retrieval, RRF ranking, SQLite knowledge caching, and language model integration.

The Streamlit application includes article autocomplete and loading, the Article Reader, source-backed chat, suggested questions, Markdown export, saved Q&A controls, and authenticated conversation history.

Supabase authentication and persistence are integrated for authenticated conversations, messages, and Q&A. Anonymous article search, reading, and chat remain available without an account.

## Development History

1. **Initial RAG Prototype:** Built the initial Wikipedia-based RAG workflow with a command-line interface.
2. **Wikipedia Data Processing:** Added Wikipedia article retrieval, cleaning, and preparation for retrieval and generation.
3. **Text Cleaning and Chunking:** Introduced chunking to divide article content into passages suitable for embedding and model context.
4. **Embedding Layer:** Integrated Sentence Transformers using `all-MiniLM-L6-v2`.
5. **FAISS Vector Search:** Added normalized embedding storage and semantic retrieval using FAISS.
6. **RAG Pipeline:** Combined retrieved article context, user questions, and language model generation.
7. **SQLite Knowledge Store:** Added persistent storage for articles, chunks, and Wikipedia links.
8. **Knowledge Manager:** Added a layer to coordinate article ingestion, caching, and retrieval preparation.
9. **Wikipedia Link Expansion:** Added controlled knowledge expansion through related Wikipedia articles.
10. **Multiple LLM Support:** Added selectable causal and sequence-to-sequence model configurations.
11. **CUDA and GPU Support:** Added GPU-accelerated model execution when compatible hardware and dependencies are available.
12. **Streamlit Interface:** Introduced the web interface for article selection and interactive RAG question answering.
13. **Sentence-aware Chunking:** Improved chunk boundaries to preserve sentence-level context.
14. **FAISS Similarity Threshold:** Added configurable semantic similarity filtering.
15. **Hybrid Retrieval and RRF Ranking:** Added BM25 alongside FAISS and combined ranked results using Reciprocal Rank Fusion.
16. **Shared Backend Architecture:** Introduced `WikiBotBackend` to manage shared model resources, storage, article knowledge, retrieval stores, and RAG orchestration.
17. **Wikipedia Autocomplete and Auto-Loading:** Added article suggestions and automatic knowledge loading after selection.
18. **Wikipedia Article Reader:** Added structured article sections, local caching, and section-based reading.
19. **Chatbot and Q&A Navigation:** Added separate chat and Q&A sections and the ability to save generated question-and-answer pairs.
20. **Chat Interface Improvements:** Added source panels, starter questions, model/device status, conversation clearing, and Markdown export.
21. **Article Reader Improvements:** Added article statistics, section filtering, expand controls, and section-specific questions.
22. **Persistent SQLite Q&A:** Added local Q&A storage with duplicate prevention, retrieval, and deletion.
23. **Supabase Authentication Foundation:** Added the Supabase client and invite-based authentication service.
24. **Authenticated Conversation Persistence:** Added Supabase-backed chats and messages, conversation restoration and deletion, source persistence, and user ownership checks.
25. **Dual Q&A Storage:** Added separate SQLite and Supabase Q&A managers, selecting the storage backend according to authentication state.
26. **Authentication-aware Application Flow:** Added optional login, authenticated conversation history, and session-state isolation between anonymous and authenticated use.

## Planned Improvements

- Make anonymous Q&A behavior consistent: either require login before saving, or allow anonymous users to access their locally saved Q&A from the Q&A page.
- Finish and maintain the Streamlit UI test suite alongside backend tests.
- Keep the README's project structure, setup instructions, and database schema aligned with future code changes.
- Consider adding checked-in Supabase schema/migration scripts so a new installation can configure the required tables and RLS policies reproducibly.

## License

No license has been specified yet.
