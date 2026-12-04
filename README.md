# LKY Perspective Lab — What Would Lee Kuan Yew Do?

Independent prototype for the **99 Group AI Aptitude Challenge, Section 3**. It provides a transparent, historical-perspective chatbot inspired by Lee Kuan Yew's documented public views. It is not Lee Kuan Yew, an official product, or a verbatim reconstruction of his words.

## Purpose and scope

Users can ask about history, governance, geopolitics, education, leadership and personal life. The app retrieves relevant passages from a curated knowledge base, sends them to an LLM and displays the answer with traceable source metadata. Modern hypothetical questions are labelled as extrapolations rather than documented positions. The app may decline questions when evidence is inadequate.

This implementation uses **RAG**, not fine-tuning. The included seed corpus consists of 12 concise, independently written source notes, not a comprehensive collection of original documents. It includes primary speeches, a speech reprint, a memoir publisher synopsis, a scholarly article, secondary testimony and a limited commentary excerpt. Full memoirs have not been ingested. This is intentionally a limited but runnable prototype; `ingest.py` supports expansion using authorized text files.

## Features

- Streamlit chat interface and conversation export.
- Local TF-IDF cosine retrieval with a small Indonesian keyword mapping; no embedding API required in default mode.
- Optional semantic embedding retrieval with `text-embedding-3-small`.
- `gpt-4.1-mini` generation by default; model configurable with `OPENAI_MODEL`.
- Evidence IDs, linked source titles, dates, source types and visible retrieved notes.
- JSON response validation: status, answer, citation IDs and consistency checks; one repair attempt for invalid responses.
- Explicit distinction between grounded answers, extrapolation and insufficient evidence.
- Offline retrieval preview without API credentials.
- Automated tests and reproducible retrieval / optional live generation evaluation.

## Architecture

```mermaid
flowchart TD
 A[Curated source notes and authorized local texts] --> B[Metadata validation and chunking]
 B --> C[Local TF-IDF or optional dense index]
 D[User question] --> E[Retrieve top k passages]
 C --> E
 E --> F{Relevant passages?}
 F -->|No| G[Insufficient evidence]
 F -->|Yes| H[System prompt + retrieved evidence + question]
 H --> I[OpenAI Chat Completions]
 I --> J[Validate JSON and citation IDs]
 J -->|Valid| K[Answer + source links + diagnostics]
 J -->|Invalid| L[One repair attempt or error]
```

For local texts longer than 160 words, the loader uses a 160-word window with 25 words of overlap. The short starter notes remain one chunk each. Metadata is preserved. Sparse retrieval uses normalized TF-IDF and cosine similarity; dense retrieval uses embedding vectors and cosine similarity. Neither approach proves factual correctness. Sparse default threshold is 0.10, dense threshold 0.25; both are heuristics, not confidence probabilities. A short recent dialogue provides context; follow-up retrieval can reuse the preceding user question when the current query has no match.

## Installation (Windows PowerShell)

Use Python 3.10 or newer. Open the project directory in VS Code.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`. Without a key, the app shows a labelled retrieval preview only. It does not pretend to generate AI responses.

### Live AI mode

Create your own API key at https://platform.openai.com/api-keys and ensure API billing is available. For least privilege, grant Chat completions → Request; for optional semantic retrieval also grant Embeddings → Request. Revoke any previously exposed key. Never commit credentials or share them in screenshots.

Stop the existing Streamlit process with Ctrl+C, then enter the key without displaying it:

```powershell
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Enter OpenAI API key" -AsSecureString)).Password
# Optional: default is already gpt-4.1-mini
$env:OPENAI_MODEL = "gpt-4.1-mini"
.venv\Scripts\python.exe -m streamlit run app.py
```

The environment variable applies to the current PowerShell session. ChatGPT subscriptions do not include API usage. This app uses the Chat Completions endpoint; the embedding endpoint is used only when semantic mode is selected. Dense index generation makes an additional API call and sends corpus text to the selected provider.

## Knowledge base and source provenance

The seed notes in `data/corpus.json` contain `id`, `title`, `date`, `url`, `kind`, `author` and `text`. They are paraphrases, not quotations, and distinguish primary evidence from secondary material. Inspect each original source before relying on a historical claim.

| ID | Source | Coverage |
|---|---|---|
| S01 | MFA, S. Rajaratnam Lecture (2009) | Foreign policy, small states, US–China competition |
| S02 | CPIB, World Ethics and Integrity Forum (2005) | Corruption and public accountability |
| S03 | PMO, Tanjong Pagar Family Day (2011) | Education, bilingualism, skills, social cohesion |
| S04 | PMO, SPH Integration Seminar (2009) | Immigration and integration |
| S05 | MFA, East Asia and the Pacific (2000) | Trade and regional cooperation |
| S06 | Marina Barrage speech (2005), Petir reprint | Water, sanitation, infrastructure |
| S07 | HarperCollins synopsis of *From Third World to First* (2000), Google Books | Memoir themes only, not full book |
| S08 | MOF, Heng Swee Keat testimony (2017) | Revising views on early language education |
| S09 | Quah, scholarly article (2018) | Pragmatism and meritocracy, secondary analysis |
| S10 | PMO, eulogy for Mrs Lee (2010) | Personal life, partnership |
| S11 | Straits Times, parliamentary speech excerpt (1965) | Independence and multiethnic society |
| S12 | Forbes commentary search excerpt (2001) | China and development; limited access, not full article |

URLs and source classifications are stored in the corpus rather than invented by the LLM. S12's full article could not be inspected; the note is restricted to the available search excerpt. The project does not redistribute full copyrighted books or scraped copies of articles.

### Extend with permitted sources

To add a legally obtained speech, memoir excerpt or article you have permission to process, save authorized text as UTF-8, then run `ingest.py`. Example command (replace all placeholders with actual source information):

```powershell
.venv\Scripts\python.exe ingest.py "C:\path\to\authorized.txt" --id M01 --title "Actual source title" --date "Actual publication date" --url "https://actual-source-url.example" --author "Actual author" --kind "authorized memoir excerpt" --authorized
```

The importer creates a JSON record in `local_sources/`. Restart the app to re-index. The directory is excluded from Git by default. Do not commit copyrighted texts without redistribution permission. The `--authorized` flag is your confirmation, not an automatic copyright check. Keep sensitive/private texts out of the corpus because retrieved context is sent to the API.

## Prompt design

See [`PROMPTS.md`](PROMPTS.md) for the exact system prompt, dynamic user template and repair instruction. The prompt treats retrieved content as data, distinguishes evidence types, refuses invented quotations, and labels hypothetical applications. The response is parsed as JSON and citations are mapped from retrieved IDs to original URLs by Python. This prevents fabricated citation IDs but does not establish that every claim is entailed by its cited note.

## Evaluation and testing

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe evaluate.py
```

**Actual local results at preparation:** 20/20 unit tests passed. Mocked generation and embedding calls test application behavior, not live API availability. The offline retrieval benchmark contains 15 hand-authored development questions, including Indonesian, modern extrapolation, injection-like input and unrelated queries. With k=3, 13/13 relevant-source cases retrieved the expected source (Recall@3 = 1.00, MRR@3 = 1.00); 1/2 no-evidence queries returned no results (50% retrieval abstention). The PlayStation question returned weak unrelated matches, demonstrating the need for generation-level relevance and abstention checks. These are small development results, not independent evaluation or a claim of perfect factual accuracy.

See `examples/unit_test_results.txt` and `examples/retrieval_eval.json` for recorded results.

### Live evaluation (run using your own API credentials)

```powershell
.venv\Scripts\python.exe evaluate.py --live --output examples/live_eval.json
# Optional semantic embedding comparison:
.venv\Scripts\python.exe evaluate.py --dense --live --output examples/dense_live_eval.json
```

The live evaluator records generated answers, cited sources, expected status match, expected source match and latency. API requests consume credits. Live results were not generated in the preparation environment; do not claim a live score until you run the command. Review answers manually before uploading results.

### Human evaluation rubric (0–2 per dimension)

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Grounding | unsupported claim | partly supported | material claims supported by retrieved evidence |
| Relevance | off-topic | incomplete | directly addresses question |
| Citation accuracy | wrong or fabricated | incomplete | citations support claims |
| Historical boundary | falsely attributes modern opinion | ambiguous | clearly separates historical and hypothetical claims |
| Perspective quality | caricature/unsupported | generic | clear, pragmatic, evidence-based trade-offs |

Use `examples/human_review.csv` to record human review. Report the number of evaluated answers and reviewer methodology. Structural validation, retrieval metrics and human ratings must be reported separately. No human or LLM-judge scores are pre-filled.

## Known issues / next steps

- Small curated notes do not represent the full range of Lee's writings or political views. Add authorized memoir excerpts and independently verified sources, with coverage of competing interpretations.
- Sparse retrieval has vocabulary mismatch and may retrieve irrelevant notes. Optional dense retrieval can improve semantic coverage, but must be benchmarked with independent data.
- The heuristic thresholds are uncalibrated. Evaluate broader negative cases and add reranking or a dedicated evidence-sufficiency check.
- Source-ID validation is not entailment verification. Add claim-level evaluation and human review; prompt-based injection resistance is not a security guarantee.
- Historical positions cannot establish how Lee would actually respond to events after his death. Modern applications are explicitly speculative.
- No database persistence or multi-user authentication; chat is local-session state. Do not deploy publicly with an unrestricted shared key.
- Live API and browser acceptance tests are pending on the developer's machine. Record real troubleshooting and outcomes before submission.

## Repository structure

```text
lky-perspective/
  app.py                   Streamlit interface
  rag.py                   corpus, sparse/dense retrieval, prompt, validation
  ingest.py                authorized local text importer
  evaluate.py              offline and optional live evaluation
  requirements.txt
  PROMPTS.md
  README.md
  .gitignore
  data/corpus.json          curated source notes with provenance
  data/eval_cases.json      development benchmark
  examples/                actual local test and retrieval results
  tests/test_rag.py         automated unit tests
  local_sources/.gitkeep    private local extension directory
```

## Submission

Publish the code and non-confidential source notes in a **public GitHub repository**. Check the repository while signed out. Include real live answer samples and evaluation outputs when available, not secrets or screenshots of credentials. In the assessment text boxes, describe the implementation, actual prompts, evidence coverage and measured limitations. The code and initial research were AI-assisted; review and test them yourself.
