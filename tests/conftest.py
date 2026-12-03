import logging
import os
from pathlib import Path
from typing import Generator, Any



# DeepEval loads .env then .env.local when it is first imported, from the current directory by default.
# Its pytest plugin imports deepeval BEFORE this conftest runs, so pytest started from another folder
# would miss the project's files. Point DeepEval at the project root and reload them.
os.environ.setdefault("ENV_DIR_PATH", str(Path(__file__).resolve().parent.parent))
from deepeval.config.settings import reset_settings
reset_settings(reload_dotenv=True)   # never overrides variables that are already set

import pytest
from deepeval.models import OllamaModel, AnthropicModel, OpenAIModel, GeminiModel, DeepEvalBaseLLM, \
    DeepEvalBaseEmbeddingModel, OllamaEmbeddingModel, OpenAIEmbeddingModel
from deepeval.voice.connectors.providers.livekit.connector import AgentState
from langchain.agents.middleware import InputAgentState, OutputAgentState
from langgraph.graph.state import CompiledStateGraph

from agents.simple_agent import get_order_agent

logger = logging.getLogger("conftest")


# @pytest.fixture(autouse=True)
# def get_chat_model() -> Generator[DeepEvalBaseLLM]:
#     model = 'deepseek-r1:14b'
#     provider = "ollama"
#     if provider == "ollama":
#         chat_model = OllamaModel(model=model)
#     elif model == 'anthropic':
#         chat_model = AnthropicModel(model=model)
#     else:
#         chat_model = OpenAIModel(model=model)
#     yield chat_model

def _build_eval_model(prefix: str, fallback_prefix: str | None = None) -> DeepEvalBaseLLM:
    """Build a DeepEval model from <PREFIX>_MODEL_PROVIDER / _NAME / _BASE_URL / _TEMPERATURE.

    Any variable missing for `prefix` falls back to `fallback_prefix` (critic -> judge).
    """
    def env(key: str, default: str | None = None) -> str | None:
        value = os.getenv(f"{prefix}_{key}")
        if value is None and fallback_prefix:
            value = os.getenv(f"{fallback_prefix}_{key}")
        return value if value is not None else default

    provider = env("JUDGE_MODEL_PROVIDER", "ollama").lower()
    model = env("JUDGE_MODEL_NAME", "qwen2.5:14b-instruct")
    temperature = float(env("JUDGE_MODEL_TEMPERATURE", "0"))

    match provider:
        case "ollama":
            base_url = env("JUDGE_MODEL_BASE_URL") or os.getenv("LOCAL_MODEL_BASE_URL", "http://localhost:11434")
            return OllamaModel(model=model, base_url=base_url, temperature=temperature)
        case "anthropic":
            return AnthropicModel(model=model, temperature=temperature)   # ANTHROPIC_API_KEY from .env.local
        case "openai":
            return OpenAIModel(model=model, temperature=temperature)      # OPENAI_API_KEY from .env.local
        case "gemini" | "google_genai":
            return GeminiModel(model=model, temperature=temperature)      # GOOGLE_API_KEY from .env.local
        case _:
            raise ValueError(f"Unsupported {prefix}_MODEL_PROVIDER: {provider!r}")


@pytest.fixture()
def get_judge_model() -> Generator[DeepEvalBaseLLM]:
    """LLM-as-judge for metrics. Configured by JUDGE_MODEL_* env vars."""
    yield _build_eval_model("JUDGE")


@pytest.fixture()
def get_critic_model() -> Generator[DeepEvalBaseLLM]:
    """Critic for the Synthesizer's context filtering. CRITIC_MODEL_* env vars, falling back to JUDGE_MODEL_*."""
    yield _build_eval_model("CRITIC", fallback_prefix="JUDGE")

@pytest.fixture()  # not autouse: only tests that ask for the order agent get it built
def get_chat_agent() -> Generator[CompiledStateGraph[AgentState, Any, InputAgentState, OutputAgentState]]:
    yield get_order_agent()

@pytest.fixture()
def get_embedder(get_judge_model) -> DeepEvalBaseEmbeddingModel:
    model_provider = get_judge_model.__class__.__name__

    match model_provider:
        case 'OllamaModel':
            yield OllamaEmbeddingModel("nomic-embed-text")
        case 'OpenAIModel':
            yield OpenAIEmbeddingModel("text-embedding-3-small")
        case _:
            yield OllamaEmbeddingModel("nomic-embed-text")
