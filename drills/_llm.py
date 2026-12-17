"""Shared client factory for the drills: Azure OpenAI when AZURE_OPENAI_ENDPOINT is set, plain OpenAI otherwise.

AzureOpenAI reads AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and OPENAI_API_VERSION by itself. On Azure the
"model" argument is your deployment name, not the model family name.
"""

import os

from dotenv import load_dotenv
from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI

load_dotenv()

CHAT_MODEL = os.getenv("DRILLS_CHAT_MODEL", "gpt-4o")
EMBED_MODEL = os.getenv("DRILLS_EMBED_MODEL", "text-embedding-3-large")


def _azure() -> bool:
    return bool(os.getenv("AZURE_OPENAI_ENDPOINT"))


def client() -> OpenAI:
    return AzureOpenAI() if _azure() else OpenAI()


def async_client() -> AsyncOpenAI:
    return AsyncAzureOpenAI() if _azure() else AsyncOpenAI()
