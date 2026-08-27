import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from src.util import truncate_text
from src.var import ServerConfig
from tenacity import retry, stop_after_attempt, wait_random_exponential

retry_api = retry(
    wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6)
)
load_dotenv()


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> tags and their content."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


MODEL_LIMITS = {
    "openai/gpt-oss-20b": {"context_limit": 128000, "reserved_output": 8192},
    "Qwen/Qwen3-14B-AWQ": {"context_limit": 40960, "reserved_output": 2000},
}

GOOGLE_MODEL_PREFIXES = ("gemini", "gemma")


def provider_for_model(model: str) -> str:
    """Route by model name: Gemini/Gemma to Google, every other model to OpenAI."""
    return "google" if model.startswith(GOOGLE_MODEL_PREFIXES) else "openai"


class LLMClient:
    def __init__(self, config: "ServerConfig", use_host: bool = False) -> None:
        """
        Initialize LLM client.

        Args:
            config: Server configuration containing model settings and API URLs.
            use_host: If True, call the hosted provider implied by `priced_chat_model`
                      (see `provider_for_model`). If False, use the local server.
        """
        self.encoding = tiktoken.get_encoding("o200k_harmony")
        self.use_host = use_host

        self.token_usage_log = Path(os.getenv("TOKEN_USAGE_LOG", "token_usage.jsonl"))

        self.provider = (
            provider_for_model(config.model.priced_chat_model) if use_host else "local"
        )
        self.chat_model = (
            config.model.priced_chat_model
            if use_host
            else config.model.local_chat_model
        )

        self.local_client = OpenAI(
            base_url=f"{config.chat_api_base_url}/v1",
            api_key="<your-api-key>",
        )
        self.genai_client = None
        self.openai_client = None

        if self.provider == "google":
            if not (api_key := os.getenv("GOOGLE_API_KEY", "")):
                raise RuntimeError(
                    f"GOOGLE_API_KEY is required to use {self.chat_model}"
                )
            self.genai_client = genai.Client(api_key=api_key)
        elif self.provider == "openai":
            if not (api_key := os.getenv("OPENAI_API_KEY", "")):
                raise RuntimeError(
                    f"OPENAI_API_KEY is required to use {self.chat_model}"
                )
            self.openai_client = OpenAI(api_key=api_key)

        print(f"Using {self.provider} model: {self.chat_model}")

    def _log_token_usage(
        self, model: str, prompt_tokens: int, completion_tokens: int, total_tokens: int
    ) -> None:
        """Append a token usage record to the JSONL log file."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        with open(self.token_usage_log, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _count_message_tokens(self, messages: list[dict[str, str]]) -> int:
        """Count tokens in messages."""
        num_tokens = sum(
            3
            + sum(
                len(self.encoding.encode(v)) + (1 if k == "name" else 0)
                for k, v in msg.items()
            )
            for msg in messages
        )
        return num_tokens + 3

    def _truncate_messages(
        self, messages: list[dict[str, str]], model_name: str, max_tokens: int = None
    ) -> list[dict[str, str]]:
        """Truncate messages to fit within model's context limit."""
        model_info = MODEL_LIMITS.get(
            model_name, {"context_limit": 128000, "reserved_output": 4096}
        )
        max_input = model_info["context_limit"] - (
            max_tokens or model_info["reserved_output"]
        )

        if self._count_message_tokens(messages) <= max_input:
            return messages

        print(f"⚠️  Truncating messages to fit {max_input} tokens...")
        if len(messages) != 2:
            raise NotImplementedError("Truncation only supports [system, user] format")
        # print(f"Original content: {messages[-1]['content']}")
        available = max_input - self._count_message_tokens([messages[0]]) - 100
        encoded = self.encoding.encode(messages[-1]["content"])
        if len(encoded) > available:
            return [
                messages[0],
                {**messages[-1], "content": self.encoding.decode(encoded[:available])},
            ]
        # print(f"Truncated Content: {messages[-1]['content']}")
        return messages

    @retry_api
    def _local_chat(self, messages: list[dict[str, str]], temperature: float) -> str:
        validated_messages = self._truncate_messages(messages, self.chat_model)
        result = self.local_client.chat.completions.create(
            model=self.chat_model,
            messages=validated_messages,
            temperature=temperature,
        )
        return strip_think_tags(result.choices[0].message.content)

    @retry_api
    def _hosted_chat(self, messages: list[dict[str, str]], temperature: float) -> str:
        validated_messages = self._truncate_messages(messages, self.chat_model)
        resp = self.openai_client.chat.completions.create(
            model=self.chat_model,
            messages=validated_messages,
            temperature=temperature,
        )
        if resp.usage:
            self._log_token_usage(
                model=self.chat_model,
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
                total_tokens=resp.usage.total_tokens,
            )
        return strip_think_tags(resp.choices[0].message.content)

    @retry_api
    def _gemini_chat(self, messages: list[dict[str, str]], temperature: float) -> str:
        system_instruction, contents = None, []
        for msg in messages:
            if msg["role"] == "system":
                system_instruction = msg["content"]
            else:
                role = "user" if msg["role"] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": msg["content"]}]})

        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0)
        )
        if system_instruction:
            config.system_instruction = system_instruction

        if "gemma" in self.chat_model and system_instruction:
            contents = [
                {
                    "role": "user",
                    "parts": [{"text": f"[System Instruction]\n{system_instruction}"}],
                }
            ] + contents
        try:
            if "gemma" in self.chat_model:
                response = self.genai_client.models.generate_content(
                    model=self.chat_model,
                    contents=contents,
                )
            else:
                response = self.genai_client.models.generate_content(
                    model=self.chat_model,
                    contents=contents,
                    config=config,
                )
            if response.usage_metadata:
                self._log_token_usage(
                    model=self.chat_model,
                    prompt_tokens=response.usage_metadata.prompt_token_count,
                    completion_tokens=response.usage_metadata.candidates_token_count,
                    total_tokens=response.usage_metadata.total_token_count,
                )
            return strip_think_tags(response.text)
        except Exception as e:
            print(e)
            raise

    def generate(self, messages: list[dict[str, str]], temperature=0.7) -> str:
        if self.provider == "google":
            return self._gemini_chat(messages, temperature)
        if self.provider == "openai":
            return self._hosted_chat(messages, temperature)
        return self._local_chat(messages, temperature)

    def structured_generate(self, messages, parser, schema, max_retries=3) -> dict:
        """Generate structured output with retry logic."""
        for attempt in range(max_retries):
            try:
                return parser.parse(self.generate(messages)).model_dump()
            except Exception as e:
                print(f"Attempt {attempt + 1}/{max_retries} - Parse error: {e}")
        return schema().model_dump()


class EmbeddingClient:
    """Client for getting embeddings from the embedding API."""

    def __init__(self, emb_api_base_url: str, emb_model_name: str) -> None:
        self.emb_client = OpenAI(base_url=f"{emb_api_base_url}/v1", api_key="")
        self.emb_model_name = emb_model_name

    @retry_api
    def get_embedding(self, texts: list[str]) -> list[list[float]]:
        resp = self.emb_client.embeddings.create(
            model=self.emb_model_name, input=truncate_text(texts)
        )
        return [item.embedding for item in resp.data]
