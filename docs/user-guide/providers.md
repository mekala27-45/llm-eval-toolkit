# Providers

Providers are the interface between LLM Eval Toolkit and the language models being evaluated. Each provider implements the `BaseLLMProvider` abstract class and can generate responses for evaluation prompts.

---

## Provider Overview

| Provider | Cost | API Key | Models | Best For |
|----------|------|---------|--------|----------|
| **Mock** | Free | None | gemini-flash, mistral-7b, phi-3-mini | Demos, testing, CI |
| **HuggingFace** | Free tier | `HUGGINGFACE_TOKEN` | Mistral-7B, Phi-3, etc. | Open-source models |
| **Gemini** | Free tier | `GEMINI_API_KEY` | gemini-2.0-flash-lite | Low-cost evaluations |
| **OpenAI** | Paid | `OPENAI_API_KEY` | GPT-4o, GPT-4o-mini | Frontier model benchmarks |
| **Anthropic** | Paid | `ANTHROPIC_API_KEY` | Claude Sonnet, Haiku | Frontier model benchmarks |

Check which providers are configured on your system:

```bash
llm-eval list-providers
```

---

## MockProvider (Demo Mode)

The MockProvider returns **pre-generated responses** from JSON files bundled with the toolkit. It requires no API keys and no network access.

```python
from llm_eval_toolkit.providers.mock import MockProvider

provider = MockProvider(model_name="gemini-flash")
response = provider.generate(
    "What is 15% of 200?",
    prompt_id="math_001"
)
print(response.response_text)
print(response.model_name)    # "gemini-flash"
print(response.latency_ms)    # simulated latency
```

!!! tip "Available Mock Models"
    The MockProvider ships with pre-generated responses for three models:

    - `gemini-flash` -- Simulates Google's Gemini Flash model
    - `mistral-7b` -- Simulates Mistral 7B Instruct
    - `phi-3-mini` -- Simulates Microsoft's Phi-3 Mini

    These responses were generated from real model outputs and cover all 4 built-in benchmark datasets (90 prompts total).

### How It Works

1. On initialization, MockProvider loads JSON files from `data/pregenerated/`
2. Each JSON file maps `(prompt_id, model_name)` pairs to response text
3. When `generate()` is called, it looks up the cached response
4. If no pre-generated response exists, it returns a placeholder

---

## HuggingFace Provider

Connects to the [HuggingFace Inference API](https://huggingface.co/inference-api) for open-source models.

### Setup

```bash
export HUGGINGFACE_TOKEN="hf_your_token_here"
pip install llm-eval-toolkit[huggingface]
```

### Configuration

```yaml
provider:
  default_provider: huggingface
  huggingface_model: mistralai/Mistral-7B-Instruct-v0.3
  rate_limit_rpm: 15
  cache_enabled: true
```

### Supported Models

Any model available on the HuggingFace Inference API, including:

- `mistralai/Mistral-7B-Instruct-v0.3`
- `microsoft/Phi-3-mini-4k-instruct`
- `meta-llama/Meta-Llama-3-8B-Instruct`
- `google/gemma-2-9b-it`

---

## Gemini Provider

Connects to [Google's Gemini API](https://ai.google.dev/), which offers a generous free tier of 1,500 requests per day.

### Setup

```bash
export GEMINI_API_KEY="your_api_key_here"
pip install llm-eval-toolkit[gemini]
```

### Configuration

```yaml
provider:
  default_provider: gemini
  gemini_model: gemini-2.0-flash-lite
  rate_limit_rpm: 15
```

!!! info "Free Tier"
    Gemini's free tier allows **1,500 requests per day** with `gemini-2.0-flash-lite`. This is enough to evaluate hundreds of prompts at zero cost.

---

## OpenAI Provider

Connects to the [OpenAI API](https://platform.openai.com/) for GPT models.

### Setup

```bash
export OPENAI_API_KEY="sk-your-key-here"
pip install llm-eval-toolkit[openai]
```

### Configuration

```yaml
provider:
  default_provider: openai
```

---

## Anthropic Provider

Connects to the [Anthropic API](https://www.anthropic.com/api) for Claude models.

### Setup

```bash
export ANTHROPIC_API_KEY="your-key-here"
pip install llm-eval-toolkit[anthropic]
```

### Configuration

```yaml
provider:
  default_provider: anthropic
```

---

## Adding a Custom Provider

You can create your own provider by extending `BaseLLMProvider` and registering it with the plugin registry.

### Step 1: Create the Provider Class

```python
# src/llm_eval_toolkit/providers/my_provider.py
from llm_eval_toolkit.providers.base import BaseLLMProvider
from llm_eval_toolkit.core.models import ModelResponse
from llm_eval_toolkit.core.registry import register_provider

@register_provider("my_provider")
class MyProvider(BaseLLMProvider):
    """Custom provider for my LLM service."""

    def __init__(self, model_name: str = "my-model", api_key: str = ""):
        self.model_name = model_name
        self.api_key = api_key

    @property
    def name(self) -> str:
        return "my_provider"

    def is_available(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, **kwargs) -> ModelResponse:
        # Call your LLM API here
        response_text = self._call_api(prompt)

        return ModelResponse(
            prompt_id=kwargs.get("prompt_id", ""),
            model_name=self.model_name,
            provider=self.name,
            response_text=response_text,
            latency_ms=100.0,
        )

    def _call_api(self, prompt: str) -> str:
        # Your API call logic
        ...
```

### Step 2: Register the Provider

The `@register_provider("my_provider")` decorator automatically registers your provider. Import it in `providers/__init__.py`:

```python
from llm_eval_toolkit.providers.my_provider import MyProvider  # noqa: F401
```

### Step 3: Use It

```python
from llm_eval_toolkit.core.registry import get_provider

provider = get_provider("my_provider", api_key="...")
response = provider.generate("Hello, world!")
```

---

## Provider Configuration Reference

All provider settings live under the `provider` key in your YAML config:

```yaml
provider:
  default_provider: mock        # Provider to use by default
  huggingface_model: mistralai/Mistral-7B-Instruct-v0.3
  gemini_model: gemini-2.0-flash-lite
  rate_limit_rpm: 15            # Max requests per minute
  cache_enabled: true           # Cache responses to avoid redundant calls
  cache_ttl_hours: 24           # Cache time-to-live in hours
```

!!! tip "Rate Limiting"
    The built-in rate limiter respects the `rate_limit_rpm` setting to avoid hitting API quotas. Cached responses bypass the rate limiter entirely.
