# Autonomous Lead Enrichment Agent

A modular, resilient Python 3.11+ agent that accepts company domains, respectfully crawls their public websites with async Playwright (Chromium), cleans HTML into token-budgeted markdown, extracts deterministic contact & LinkedIn candidates via regex, and produces validated, confidence-scored B2B lead intelligence in JSON and CSV formats using an LLM behind a provider-agnostic interface.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Input Domains (--domains / --input)"] --> B["Stage 1: Domain Validation + Async Playwright Crawler"]
    B --> C["Stage 2: BS4 + Trafilatura Cleaning, Dedupe, Regex Candidates"]
    C --> D["Disk Cache (data/cache/<domain>.json)"]
    D --> E{"--no-llm?"}
    E -- Yes --> H["Stage 4: Code Confidence + Export"]
    E -- No --> F["Stage 3: Provider-Agnostic LLM (Groq) + Pydantic Retry"]
    F --> G["Anti-Hallucination Validator + Optional Tavily Search"]
    G --> H
    H --> I["Stage 6: data/output.json + data/output.csv + Terminal Summary"]
```

### Key Design Decisions
- **Groq behind `BaseLLMProvider`:** `app/llm_service.py` defines an abstract `BaseLLMProvider` interface and implements `GroqProvider` using Groq's OpenAI-compatible Chat Completions endpoint (`https://api.groq.com/openai/v1/chat/completions`) over `httpx`. Adding OpenAI, Anthropic, or Gemini requires implementing one `complete_json()` method.
- **Verified Groq Model Defaults:** Groq deprecated `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` on free/developer tiers on August 16, 2026 (`console.groq.com/docs/deprecations`), recommending `openai/gpt-oss-120b` (flagship) and `openai/gpt-oss-20b` (fast/debug). Both are configurable via `GROQ_MODEL` and `GROQ_DEBUG_MODEL` in `.env` (enterprise users with committed spend can still set Llama IDs if desired).
- **Free-Tier Quota Discipline:**
  - Normal runs make **exactly 1 LLM call per domain** (plus at most 1 retry if Pydantic/JSON validation fails).
  - Heuristic link scoring (`utils/helpers.py`) is used by default so navigation uses **0 LLM calls**; pass `--agentic-nav` to opt into a cheap link-selection call on `GROQ_DEBUG_MODEL`.
  - Stage 2 cleaned text and regex candidates are cached to `data/cache/<domain>.json`, so re-running the LLM step never re-scrapes unless `--refresh` is passed.
  - `--no-llm` executes Stage 1 + Stage 2 + regex extraction + confidence scoring with **0 LLM requests**, and avoids overwriting production `data/output.json` / `data/output.csv` unless `--output-json` / `--output-csv` is explicitly provided.
- **Anti-Hallucination & Prompt-Injection Defense:** Website content is wrapped in `<website_data>` and explicitly marked as untrusted data. Emails and LinkedIn URLs may only be selected verbatim from regex-extracted (or Tavily company-verified) candidates; `app/validator.py` deterministically strips any unverified email or LinkedIn URL.
- **No Anti-Bot Bypass:** Respects `robots.txt`, applies polite crawl delays, and never attempts to solve or bypass CAPTCHAs, logins, or WAF/Cloudflare challenges—recording the block cleanly and moving on.

---

## Tech Stack
- **Python 3.11+** (tested on Python 3.12)
- **Playwright (Chromium, async headless)** — JS-rendered page loading & lazy-scroll
- **BeautifulSoup4 + lxml + Trafilatura** — noise removal & article/markdown extraction
- **httpx** — async API client for Groq, Tavily, and `robots.txt`
- **Pydantic v2** — strict schema validation, email & LinkedIn URL format checks
- **tiktoken** — `cl100k_base` token counting and explicit budget truncation
- **python-dotenv** — environment configuration
- **pytest + pytest-asyncio** — offline unit & integration test suite

---

## Folder Structure

```
Autonomous Lead Enrichment Agent/
├── main.py                  # CLI entrypoint & async domain pipeline orchestrator
├── config.py                # Typed Settings loaded from .env
├── requirements.txt         # Python dependencies
├── pytest.ini               # Pytest asyncio configuration
├── .env.example             # Environment variable template
├── .gitignore               # Excludes .env, .venv, caches, logs, browser binaries
├── README.md
├── app/
│   ├── browser.py           # Async Playwright wrapper + HTTP/DNS/timeout/bot classification
│   ├── crawler.py           # robots.txt checker, link discovery, heuristic/agentic selection
│   ├── extractor.py         # Raw-HTML regex extraction for emails & LinkedIn URLs
│   ├── preprocessor.py      # BS4+Trafilatura cleaning, dedupe, token budget, disk cache
│   ├── llm_service.py       # BaseLLMProvider, GroqProvider, structured JSON + retry
│   ├── validator.py         # Post-LLM verification against extracted candidate pools
│   ├── confidence.py        # Deterministic code-computed confidence rubric
│   ├── cost_tracker.py      # Per-domain and run-level token & cost estimation
│   ├── search_service.py    # Optional Tavily fallback for missing leadership/LinkedIn
│   └── exporter.py          # JSON and CSV exporters
├── models/
│   └── schemas.py           # Pydantic v2 models for all pipeline stages
├── utils/
│   ├── logger.py            # Console + rotating file logger (logs/agent.log)
│   └── helpers.py           # Domain normalization, URL canonicalization, priority scoring
├── tests/
│   ├── fixtures/            # Local HTML fixtures (healthy pages + Cloudflare challenge)
│   ├── test_urls_and_crawler.py
│   ├── test_preprocessor_and_extractor.py
│   ├── test_llm_validator_confidence.py
│   └── test_pipeline_e2e.py
├── data/
│   ├── input.json           # Default domain list (postman.com, supabase.com, vapi.ai)
│   ├── output.json          # Written by real runs
│   ├── output.csv           # Written by real runs
│   └── cache/               # Per-domain cleaned text cache
└── logs/                    # Rotating execution logs
```

---

## Setup Instructions

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY (and optionally TAVILY_API_KEY)
```

### Linux / macOS (bash/zsh)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
cp .env.example .env
# Edit .env and set GROQ_API_KEY (and optionally TAVILY_API_KEY)
```

---

## Environment Variables (`.env.example`)

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Active LLM provider (`groq`) |
| `GROQ_API_KEY` | *(empty)* | Groq API key from console.groq.com |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Primary extraction model |
| `GROQ_DEBUG_MODEL` | `openai/gpt-oss-20b` | Smaller/faster model for `--debug-model` or `--agentic-nav` |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible Groq base URL |
| `TAVILY_API_KEY` | *(empty)* | Optional Tavily API key (skipped silently if unset) |
| `MAX_PAGES_PER_DOMAIN` | `10` | Maximum pages visited per domain (homepage + subpages) |
| `BROWSER_TIMEOUT` | `30000` | Playwright page load timeout in milliseconds |
| `MAX_CONCURRENT_DOMAINS` | `2` | Async domain concurrency limit |
| `CRAWL_DELAY_SECONDS` | `0.75` | Polite delay between subpage requests |
| `RESPECT_ROBOTS_TXT` | `true` | Honor `robots.txt` directives |
| `MAX_CONTENT_TOKENS` | `12000` | Max cleaned tokens sent to the LLM per domain |
| `SAFE_LLM_REQUEST_TOKENS` | `6500` | Safe complete serialized request budget, including system instructions and JSON schema |
| `GROQ_INPUT_COST_PER_1M` | `0.33` | Configurable input price ($/1M tokens) for cost estimation |
| `GROQ_OUTPUT_COST_PER_1M` | `0.71` | Configurable output price ($/1M tokens) for cost estimation |
| `GROQ_FREE_TIER` | `true` | Reports `$0.00` billed while noting estimated would-be cost |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Run Commands

```powershell
# 1. Stage 1 & 2 inspection without spending LLM quota (--no-llm)
python main.py --domains postman.com supabase.com vapi.ai --no-llm --show-stage-details

# 2. Full LLM enrichment run using --domains (uses data/cache/ if already scraped)
python main.py --domains postman.com supabase.com vapi.ai

# 3. Full LLM run reading from data/input.json and forcing fresh scrape
python main.py --input data/input.json --refresh

# 4. Resilience demo including an invalid/non-existent domain
python main.py --domains postman.com supabase.com vapi.ai thisdoesnotexist-xyz123.com

# 5. Fast debug model + optional agentic link selection
python main.py --input data/input.json --debug-model --agentic-nav
```

---

## Sample Output Structure (`data/output.json`)

```json
{
  "generated_at": "2026-12-18T13:35:00+00:00",
  "run_summary": {
    "total_domains": 1,
    "success": 1,
    "partial": 0,
    "failed": 0,
    "total_llm_requests": 1,
    "total_tokens": 3420,
    "estimated_cost_usd": 0.0,
    "would_be_cost_usd": 0.00125,
    "free_tier": true
  },
  "results": [
    {
      "company_name": "AcmeCloud",
      "domain": "acmecloud.io",
      "company_overview": "AcmeCloud provides an AI-assisted cloud orchestration platform for DevOps teams. Companies use it to automate Kubernetes provisioning and reduce cloud waste.",
      "products_services": ["AcmeCluster Autopilot", "AcmeGuard Policy Engine"],
      "target_audience": {
        "primary_icp": "Mid-market DevOps and platform engineering teams",
        "customer_segments": ["Mid-market SaaS"],
        "personas": ["VP of Engineering", "SRE Leaders"]
      },
      "contact_points": {
        "emails": ["sales@acmecloud.io", "support@acmecloud.io"],
        "sales_email": "sales@acmecloud.io",
        "support_email": "support@acmecloud.io",
        "contact_page": "https://acmecloud.io/contact"
      },
      "leadership": [
        {
          "name": "Elena Vance",
          "title": "CEO & Co-Founder",
          "linkedin_url": "https://www.linkedin.com/in/elenavance",
          "source_url": "https://acmecloud.io/about"
        }
      ],
      "confidence_score": 1.0,
      "sources": ["https://acmecloud.io/", "https://acmecloud.io/about"],
      "scraping_status": "success",
      "errors": []
    }
  ]
}
```

---

## Confidence Scoring Methodology (`app/confidence.py`)

Confidence is computed deterministically in code (`0.0` to `0.95`)—the LLM never sets its own confidence, and an automated web-scraped record never automatically receives `1.00`:

| Component | Max Weight | Criteria |
|---|---|---|
| `company_overview` | `0.18` | Substantive overview (>= 40 chars: 0.18; short: 0.10) |
| `products_services` | `0.14` | >= 3 items (0.14); 1–2 items (0.09) |
| `target_audience` | `0.14` | `primary_icp` (+0.08), `customer_segments` (+0.03), `personas` (+0.03) |
| `contact_points` | `0.14` | Direct `sales`/`support`/`general` email (+0.12) + `contact_page` (+0.02); ambiguous `legal`/`privacy`/`security`/`other` only (0.05–0.07) |
| `leadership` | `0.14` | Attributed leaders with verified company `source_url`/`evidence` (0.09–0.11) + verified LinkedIn (+0.03) |
| `sources` | `0.21` | Page count (up to 0.14) + official company/team page (+0.04) + contact/sales page (+0.03) |
| `access_penalty` | `-0.10` | Deducted proportionally when non-404 pages are blocked/timed out (`0.0` total if `failed`) |
| `attribution_penalty` | `-0.12` | Deducted for excluded/unsupported leadership candidates or ambiguous non-commercial contacts |

---

## Error Handling & Resilience
- **Per-domain isolation:** Each domain runs inside an async `try/except`; a DNS error, timeout, or unhandled exception never aborts the batch.
- **Explicit status labels:** Distinguishes `ok`, `403_forbidden`, `404_not_found`, `5xx_server_error`, `timeout`, `dns_error`, `bot_blocked`, `empty_content`, and `robots_disallowed`.
- **Missing vs. Unreachable distinction:** `errors` explicitly separates `"could not access <url>: ..."` from `"not found on site: <field>"`.
- **LLM & Rate-Limit Resilience:** Groq HTTP 429 honors `Retry-After` with exponential backoff, logs `x-ratelimit-remaining-*` headers, falls back from `json_schema` to `json_object` if unsupported by a model, and retries once with the exact Pydantic `ValidationError` if JSON validation fails.
- **Explicit Truncation:** Any page trimmed or dropped to stay within `MAX_CONTENT_TOKENS` is recorded in `truncation` (`original_tokens`, `retained_tokens`, `dropped_pages`, `trimmed_pages`, `reason`).

---

## Cost Tracking
`app/cost_tracker.py` uses provider-reported `prompt_tokens` and `completion_tokens` to record per-domain and run-total usage. On Groq free tier (`GROQ_FREE_TIER=true`), `estimated_cost_usd` is `$0.00` and `would_be_cost_usd` shows the equivalent paid cost using configurable `GROQ_INPUT_COST_PER_1M` and `GROQ_OUTPUT_COST_PER_1M`.

## Advanced Evidence, Navigation, and Cost Features

- **Evidence-backed facts:** `evidence_records` contains a traceable record for overview, products/services, ICP, segments, personas, emails, leadership, and LinkedIn profiles. Each record has the exact source URL, supporting snippet, evidence type, verification status, confidence score, and confidence breakdown. Unsupported facts are removed.
- **Complete request budgeting:** Before every extraction call, the agent counts the complete serialized messages plus JSON schema. It dynamically drops lower-priority pages and truncates retained evidence to stay under `SAFE_LLM_REQUEST_TOKENS`, then records before/after token counts and reduction reasons. HTTP 413 token-limit responses trigger one smaller-content retry.
- **First-party versus third-party email separation:** `contact_points.emails` and `classified_emails` contain only target-domain emails. Third-party addresses discovered on company pages remain in `contact_points.third_party_emails` with their source URL and evidence, and are never selected as company sales/support contacts.
- **Exact verification:** Evidence snippets are checked against collected page text or raw HTML. A fact is rejected if the source URL is unknown, the snippet is absent, or the snippet does not support the fact.
- **External leadership:** Tavily discoveries are stored in `external_leadership`, separate from website `leadership`. External records use `evidence_type=external_search`, `discovery_method=tavily_external_search`, and identity verification. Missing keys and search failures produce explicit graceful outcomes.
- **Dynamic navigation:** The crawler iteratively discovers links from fetched pages, prioritizes missing information categories using previously collected content, logs every navigation decision with a reason, and enforces page, depth, and time limits. Duplicate, irrelevant, robots-disallowed, and redirected URLs are avoided.
- **Detailed usage:** Per-domain metrics include LLM request count, input/output/total tokens, request retries, failed requests, missing usage metadata, search API requests/failures, estimated input/output/paid costs, actual billed cost (when known), and processing time. Run summaries consolidate these fields.
- **Explainable confidence:** Main confidence includes evidence quality, source reliability, verification, completeness, cross-source agreement, leadership identity, evidence type, and ambiguity penalties. The calculation explanation is exported with the result.
- **Practical exports:** JSON contains complete nested evidence and metrics. Main CSV contains flattened summary fields. `evidence.csv` contains one row per evidence record for auditing.

### New Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MAX_CRAWL_DEPTH` | `2` | Maximum link depth from the homepage |
| `MAX_CRAWL_TIME_SECONDS` | `180` | Maximum crawl time per domain |
| `TAVILY_COST_PER_REQUEST` | `0.0` | Configured Tavily request price |
| `TAVILY_COST_KNOWN` | `false` | Set `true` only when the configured Tavily price is reliable |

### Evidence and Verification Methodology

1. Extract a candidate fact from the LLM or deterministic candidate pool.
2. Find a source URL in collected website pages or the exact Tavily result.
3. Check that the supporting snippet exists verbatim in collected content.
4. Require strong exact or token-overlap support for the fact.
5. Reject unsupported facts, fabricated evidence, and leadership candidates from testimonials or unrelated organizations.
6. Score evidence deterministically and export the component breakdown.

### Output Files

- `data/output.json`: complete results and run summary.
- `data/output.csv`: flattened domain summary.
- `data/evidence.csv`: evidence fact rows with source URL, snippet, verification, and confidence breakdown.

---

## Running Tests

Tests run completely offline using local HTML fixtures and mocked LLM/Tavily responses:

```powershell
pytest -v
```

---

## Known Limitations & Future Improvements
- **Anti-bot & Login Walls:** Sites protected by aggressive Cloudflare Turnstile / DataDome challenges or login-gated portals cannot be scraped without violating site protections; these are labeled `bot_blocked` / `403_forbidden`.
- **Obfuscated / Image-only Emails:** Emails rendered only inside images or behind interactive JS forms will not appear in regex candidates.
- **LinkedIn Coverage Without Tavily:** Many SaaS marketing sites list company LinkedIn pages in footers rather than individual executive `/in/` links; setting `TAVILY_API_KEY` improves leadership LinkedIn coverage.
- **Future Improvements:** Add `OpenAIProvider` / `GeminiProvider` / `AnthropicProvider` subclasses of `BaseLLMProvider`, sitemap.xml parsing for richer page discovery, and optional SQLite storage for incremental lead tracking.
