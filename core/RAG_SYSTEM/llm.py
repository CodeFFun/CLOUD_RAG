"""One chat interface over the LLM providers, with separate roles.

Roles:
  answer  query expansion and answer generation (what customers see)
  judge   LLM-as-judge, RAGAS and DeepEval scoring

Configuration (.env), with defaults:
  ANSWER_PROVIDER=openrouter   ANSWER_MODEL=openai/gpt-6-luna
  JUDGE_PROVIDER=cohere        JUDGE_MODEL=command-r-08-2024

Providers:
  cohere      Cohere SDK, COHERE_API_KEY
  openrouter  OpenAI SDK at https://openrouter.ai/api/v1, key from
              OPENROUTER_API_KEY or else OPENAI_API_KEY
  openai      OpenAI SDK at api.openai.com, OPENAI_API_KEY

Spend protection for paid providers (openrouter, openai):
  - the real cost of every call is taken from the provider's response
    (OpenRouter usage accounting) and added to a ledger file that persists
    across runs: core/RAG_SYSTEM/data/runs/llm_spend_ledger.json
  - once the ledger total reaches RAG_SPEND_LIMIT_USD (default 1.50), further
    paid calls raise BudgetExceeded instead of spending
  - callers cap output length with max_tokens

Every call returns an LLMResponse with text, provider-reported token counts
and cost. Rate-limited and timed-out calls are retried with backoff.
"""
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

ROLES = ("answer", "judge")
DEFAULT_PROVIDER = {"answer": "openrouter", "judge": "cohere"}
DEFAULT_MODELS = {"cohere": "command-r-08-2024", "openrouter": "openai/gpt-6-luna", "openai": "gpt-4o-mini"}
PAID_PROVIDERS = {"openrouter", "openai"}
BASE_URLS = {"openrouter": "https://openrouter.ai/api/v1", "openai": None}
COHERE_COMPAT_BASE_URL = "https://api.cohere.ai/compatibility/v1"

# USD per 1K tokens (input, output), used only when a provider reports no cost.
# Command R on Cohere; set RAG_<ROLE>_INPUT_USD_PER_K / _OUTPUT_ to override.
FALLBACK_PRICES = {"cohere": (0.00015, 0.0006)}

MAX_RETRIES = 5
BACKOFF_SECONDS = 8      # doubles each retry: 8, 16, 32, 64
REQUEST_TIMEOUT = 60     # seconds per call; a timed-out call is retried

SPEND_LIMIT_USD = float(os.getenv("RAG_SPEND_LIMIT_USD", "1.50"))
LEDGER_PATH = Path(os.getenv("RAG_SPEND_LEDGER", Path(__file__).resolve().parent / "data" / "runs" / "llm_spend_ledger.json"))


class BudgetExceeded(RuntimeError):
    """Raised before a paid call once the spend ledger reaches the limit."""


def _check_role(role):
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")


def provider(role="answer"):
    _check_role(role)
    value = (os.getenv(f"{role.upper()}_PROVIDER") or DEFAULT_PROVIDER[role]).strip().lower()
    if value not in DEFAULT_MODELS:
        raise ValueError(f"{role.upper()}_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, got {value!r}")
    return value


def default_model(role="answer"):
    return os.getenv(f"{role.upper()}_MODEL") or DEFAULT_MODELS[provider(role)]


def describe(role="answer"):
    return f"{provider(role)}/{default_model(role)}"


def estimate_cost_usd(input_tokens, output_tokens, role="judge"):
    """Cost from token counts, for providers that do not report cost."""
    inp, out = FALLBACK_PRICES.get(provider(role), (0.0, 0.0))
    inp = float(os.getenv(f"RAG_{role.upper()}_INPUT_USD_PER_K", inp))
    out = float(os.getenv(f"RAG_{role.upper()}_OUTPUT_USD_PER_K", out))
    return round((input_tokens or 0) / 1000 * inp + (output_tokens or 0) / 1000 * out, 6)


def count_tokens(text):
    """Approximate token count (about 4 characters per token). Used only for the
    context budget; costs use the provider's reported numbers."""
    return math.ceil(len(text or "") / 4)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str
    cost_usd: float


# ---------------------------------------------------------------------------
# Spend ledger (paid providers only)
# ---------------------------------------------------------------------------

def spent_usd():
    if not LEDGER_PATH.exists():
        return 0.0
    return float(json.loads(LEDGER_PATH.read_text(encoding="utf-8")).get("total_usd", 0.0))


def _record_spend(cost, prov, model):
    data = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {"total_usd": 0.0, "calls": 0}
    data["total_usd"] = round(data.get("total_usd", 0.0) + cost, 6)
    data["calls"] = data.get("calls", 0) + 1
    data["last_call"] = {"provider": prov, "model": model, "cost_usd": cost, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _guard_budget(prov):
    if prov in PAID_PROVIDERS and spent_usd() >= SPEND_LIMIT_USD:
        raise BudgetExceeded(f"Spend ledger at ${spent_usd():.4f} has reached RAG_SPEND_LIMIT_USD="
                             f"${SPEND_LIMIT_USD:.2f}; no further paid calls ({LEDGER_PATH}).")


# ---------------------------------------------------------------------------
# Retries and clients
# ---------------------------------------------------------------------------

def _is_retryable(exc):
    """Rate limits (429) and timeouts are worth retrying; anything else is a real error."""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    return status == 429 or type(exc).__name__ in {
        "TooManyRequestsError", "RateLimitError",              # rate limits
        "ReadTimeout", "ConnectTimeout", "APITimeoutError",    # timeouts
    }


def with_retry(fn, *args, **kwargs):
    """Call fn, retrying rate limits and timeouts with exponential backoff."""
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # provider SDKs raise their own types
            if not _is_retryable(exc) or attempt == MAX_RETRIES - 1:
                raise
            wait = BACKOFF_SECONDS * 2 ** attempt
            print(f"  {type(exc).__name__}, retrying in {wait}s ({attempt + 1}/{MAX_RETRIES - 1})")
            time.sleep(wait)


_clients = {}


def cohere_client():
    if "cohere" not in _clients:
        import cohere
        key = os.getenv("COHERE_API_KEY")
        if not key:
            raise RuntimeError("COHERE_API_KEY is not set in .env")
        _clients["cohere"] = cohere.ClientV2(api_key=key)
    return _clients["cohere"]


def _api_key(prov):
    if prov == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        name = "OPENROUTER_API_KEY or OPENAI_API_KEY"
    else:
        key, name = os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY"
    if not key:
        raise RuntimeError(f"{prov} needs {name} in .env")
    return key


def openai_compatible_client(role="judge", async_client=False):
    """An OpenAI SDK client for a role's provider.

    Libraries that only speak the OpenAI API (RAGAS, DeepEval) use this. For
    Cohere it points at Cohere's OpenAI-compatible endpoint, which supports
    chat, JSON-schema structured output and embeddings with the same key."""
    from openai import AsyncOpenAI, OpenAI
    cls = AsyncOpenAI if async_client else OpenAI
    prov = provider(role)
    if prov == "cohere":
        key = os.getenv("COHERE_API_KEY")
        if not key:
            raise RuntimeError("COHERE_API_KEY is not set in .env")
        return cls(base_url=COHERE_COMPAT_BASE_URL, api_key=key, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES)
    return cls(base_url=BASE_URLS[prov], api_key=_api_key(prov), timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES)


def _openai_sdk(prov):
    if prov not in _clients:
        from openai import OpenAI
        _clients[prov] = OpenAI(base_url=BASE_URLS[prov], api_key=_api_key(prov), timeout=REQUEST_TIMEOUT)
    return _clients[prov]


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def chat(system, user, *, role="answer", json_mode=False, temperature=None, model=None, max_tokens=None):
    """One system + user turn for a role. json_mode asks for a JSON object;
    max_tokens caps the output (and so the cost) of the call."""
    prov = provider(role)
    model = model or default_model(role)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    extra = {}
    if temperature is not None:
        extra["temperature"] = temperature
    if json_mode:
        extra["response_format"] = {"type": "json_object"}
    if max_tokens:
        extra["max_tokens"] = max_tokens

    if prov == "cohere":
        resp = with_retry(cohere_client().chat, model=model, messages=messages,
                          request_options={"timeout_in_seconds": REQUEST_TIMEOUT}, **extra)
        text = "".join(part.text for part in (resp.message.content or []) if getattr(part, "text", None))
        tokens = resp.usage.tokens if resp.usage and resp.usage.tokens else None
        inp = int(tokens.input_tokens) if tokens else count_tokens(system + user)
        out = int(tokens.output_tokens) if tokens else count_tokens(text)
        return LLMResponse(text, inp, out, model, prov, estimate_cost_usd(inp, out, role))

    _guard_budget(prov)
    if prov == "openrouter":
        # Ask OpenRouter to report the real cost of the call in `usage.cost`.
        extra["extra_body"] = {"usage": {"include": True}}
    resp = with_retry(_openai_sdk(prov).chat.completions.create, model=model, messages=messages,
                      timeout=REQUEST_TIMEOUT, **extra)
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    inp = usage.prompt_tokens if usage else count_tokens(system + user)
    out = usage.completion_tokens if usage else count_tokens(text)
    cost = getattr(usage, "cost", None) if usage else None
    if cost is None and usage is not None:
        cost = (getattr(usage, "model_extra", None) or {}).get("cost")
    if cost is None:
        print(f"  WARNING: {prov} reported no cost for this call; the ledger records 0")
    cost = float(cost or 0.0)
    _record_spend(cost, prov, model)
    return LLMResponse(text, inp, out, model, prov, cost)
