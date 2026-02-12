"""LLM caller utilities for prompt optimization.

Provides a simple interface for making LLM calls during optimization.
Supports OpenAI-compatible APIs and can be extended to other providers.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def create_openai_caller(
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
):
    """Create an LLM caller function using the OpenAI API.

    Returns a callable that takes a prompt string and returns the LLM's
    response text. This is the expected interface for optimizer llm_caller
    parameters.

    Args:
        model: OpenAI model name to use.
        api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.
        temperature: Sampling temperature (0.0–2.0).
        max_tokens: Maximum tokens in the response.

    Returns:
        A callable: (prompt: str) -> str

    Raises:
        ImportError: If openai package is not installed.
        ValueError: If no API key is available.

    Example:
        >>> caller = create_openai_caller(model="gpt-4o-mini")
        >>> response = caller("What is 2+2?")
        >>> print(response)
        '4'
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "OpenAI caller requires the 'openai' package. "
            "Install it with: pip install openai"
        )

    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError(
            "No OpenAI API key provided. Either pass api_key or set "
            "the OPENAI_API_KEY environment variable."
        )

    client = OpenAI(api_key=resolved_key)

    def call_llm(prompt: str) -> str:
        """Call the OpenAI API with a prompt and return the response text."""
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error("OpenAI API call failed: %s", e)
            raise

    return call_llm


def create_ragas_caller(ragas_llm):
    """Create an LLM caller from a Ragas BaseRagasLLM instance.

    Wraps the async Ragas LLM interface into a synchronous callable
    suitable for use with the optimizers.

    Args:
        ragas_llm: A Ragas BaseRagasLLM instance.

    Returns:
        A callable: (prompt: str) -> str
    """
    import asyncio

    def call_llm(prompt: str) -> str:
        """Call the Ragas LLM synchronously."""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import nest_asyncio
                nest_asyncio.apply()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        async def _generate():
            from ragas.llms.prompt import PromptValue
            pv = PromptValue(prompt_str=prompt)
            result = await ragas_llm.generate(pv)
            return result.generations[0][0].text

        return loop.run_until_complete(_generate())

    return call_llm
