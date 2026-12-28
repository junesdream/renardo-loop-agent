"""App settings in one place: model choices with prices, token limits, budget, developer mode.

MODEL_CHOICES are OpenRouter model IDs. Prices are USD per 1M input / output tokens (list prices
at the time of writing; check them on openrouter.ai/models). They only feed the cost estimate and
the session budget, never billing.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelChoice:
    label: str
    input_usd_per_m: float  # USD per 1M input tokens
    output_usd_per_m: float  # USD per 1M output tokens
    # Claude Sonnet 5.5 rejects non-default sampling values: temperature is then not sent
    supports_temperature: bool = True
    # Only priced (e.g. the evaluation's judge), never offered as the agent's model in the app
    judge_only: bool = False


DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
MODEL_CHOICES: dict[str, ModelChoice] = {
    # Like Sonnet 5.5, assumed to reject non-default sampling values: no temperature is sent
    "anthropic/claude-haiku-5.5": ModelChoice("Claude Haiku 5.5 (default)", 1.00, 5.00, supports_temperature=False),
    "openai/gpt-4.1-mini": ModelChoice("GPT-4.1 mini", 0.40, 1.60),
    "openai/gpt-4.1": ModelChoice("GPT-4.1", 2.00, 8.00),
    "anthropic/claude-sonnet-5.5": ModelChoice("Claude Sonnet 5.5", 2.00, 10.00, supports_temperature=False),
    # Priced for the first evaluation judge (blocked for the course key, see Step 33); not in the
    # app's model dropdown
    "google/gemini-2.5-pro": ModelChoice("Gemini 2.5 Pro (judge)", 1.25, 10.00, judge_only=True),
}
# Default judge of the evaluation (JUDGE_MODEL overrides it): the Claude Sonnet of the table, from
# another model family than the default agent model (less self-preference bias). OpenRouter can
# block whole provider families for a key (google/* was blocked); the evaluation checks first.
DEFAULT_JUDGE_MODEL = "anthropic/claude-sonnet-5.5"
if DEFAULT_JUDGE_MODEL not in MODEL_CHOICES:  # The judge's cost must come from the price table
    raise RuntimeError(f"DEFAULT_JUDGE_MODEL {DEFAULT_JUDGE_MODEL!r} is not in MODEL_CHOICES")

# A model that is not in the table (e.g. CHAT_MODEL set to something else) is priced with the
# highest known input and output prices, so the budget never under-counts. Pricing only: an
# unknown model gets the temperature like any other (supports_temperature True).
FALLBACK_PRICE = ModelChoice(
    "unknown model",
    max(m.input_usd_per_m for m in MODEL_CHOICES.values()),
    max(m.output_usd_per_m for m in MODEL_CHOICES.values()),
)

DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4096
MAX_TOKENS_RANGE = (256, 16384)
MAX_TOKENS_STEP = 256
HELP_MAX_TOKENS = 400  # Help answers are short

DEFAULT_MAX_SESSION_COST_USD = 0.50
BUDGET_ENV_VAR = "MAX_SESSION_COST_USD"
DEFAULT_CONTEXT_MESSAGES = 12  # Step 72: messages of the chat history per LLM call (plus the first request)
CONTEXT_ENV_VAR = "LOOP_CONTEXT_MESSAGES"
DEV_MODE_ENV_VAR = "DEV_MODE"
TRUE_VALUES = {"1", "true", "yes", "on"}

# The tool switches of the developer settings. stop_playback follows play_code.
TOOL_SWITCHES = ("search_sounds", "search_docs", "validate_code", "play_code", "save_track", "lookup_style_info")


def app_model_choices() -> dict[str, ModelChoice]:
    """The models the app offers for the agent (MODEL_CHOICES without judge-only ones)."""
    return {model: choice for model, choice in MODEL_CHOICES.items() if not choice.judge_only}


def model_choice(model: str) -> ModelChoice:
    """Price and flags of a model; unknown models get FALLBACK_PRICE (sends the temperature)."""
    return MODEL_CHOICES.get(model, FALLBACK_PRICE)


def is_known_model(model: str) -> bool:
    return model in MODEL_CHOICES


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimated USD cost of one call."""
    price = model_choice(model)
    return (input_tokens * price.input_usd_per_m + output_tokens * price.output_usd_per_m) / 1_000_000


def temperature_for(model: str, temperature: float | None) -> float | None:
    """The temperature to send: None (not sent) only for a known model that rejects it."""
    choice = MODEL_CHOICES.get(model)
    return None if choice is not None and not choice.supports_temperature else temperature


def dev_mode() -> bool:
    """DEV_MODE=true shows the developer settings (model, temperature, max tokens, prompt, tools)."""
    load_dotenv()
    return os.getenv(DEV_MODE_ENV_VAR, "").strip().lower() in TRUE_VALUES


def max_session_cost_usd() -> float:
    """MAX_SESSION_COST_USD from the environment (default 0.50); invalid or negative -> default."""
    load_dotenv()
    raw = os.getenv(BUDGET_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_MAX_SESSION_COST_USD
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number, using %.2f", BUDGET_ENV_VAR, raw, DEFAULT_MAX_SESSION_COST_USD)
        return DEFAULT_MAX_SESSION_COST_USD
    if value < 0:
        logger.warning("%s must not be negative, using %.2f", BUDGET_ENV_VAR, DEFAULT_MAX_SESSION_COST_USD)
        return DEFAULT_MAX_SESSION_COST_USD
    return value


def context_messages() -> int:
    """LOOP_CONTEXT_MESSAGES from the environment (default 12): how many of the latest messages go
    along with an LLM call (agent/context_window.py); 0 sends the whole history. Invalid or
    negative -> default."""
    load_dotenv()
    raw = os.getenv(CONTEXT_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_CONTEXT_MESSAGES
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a whole number, using %d", CONTEXT_ENV_VAR, raw, DEFAULT_CONTEXT_MESSAGES)
        return DEFAULT_CONTEXT_MESSAGES
    if value < 0:
        logger.warning("%s must not be negative, using %d", CONTEXT_ENV_VAR, DEFAULT_CONTEXT_MESSAGES)
        return DEFAULT_CONTEXT_MESSAGES
    return value
