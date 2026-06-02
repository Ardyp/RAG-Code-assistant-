"""Answer generation via Amazon Bedrock (Anthropic Claude).

Builds a grounded prompt from retrieved context and generates an answer. Keeps
only the last few turns of conversation memory to avoid context bloat.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Deque, Dict, List

from .config import Config, default_config

SYSTEM_PROMPT = (
    "You are a senior engineer answering questions about an internal codebase. "
    "Answer ONLY from the provided code context. Cite the [Package | File] of "
    "any code you reference. If the context does not contain the answer, say so "
    "plainly rather than guessing."
)


class Generator:
    def __init__(self, config: Config = default_config):
        self.config = config
        self._client = None
        # Short rolling memory of (role, content) message dicts.
        self.history: Deque[Dict[str, str]] = deque(
            maxlen=config.conversation_memory_turns * 2
        )

    @property
    def client(self):
        if self._client is None:
            import boto3
            self._client = boto3.client(
                "bedrock-runtime", region_name=self.config.aws_region
            )
        return self._client

    def _build_messages(self, question: str, context: str) -> List[Dict[str, str]]:
        user_content = (
            f"Code context:\n\n{context}\n\n"
            f"Question: {question}"
        )
        return list(self.history) + [{"role": "user", "content": user_content}]

    def generate(self, question: str, context: str) -> str:
        messages = self._build_messages(question, context)
        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self.config.max_output_tokens,
                "system": SYSTEM_PROMPT,
                "messages": [
                    {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                    for m in messages
                ],
            }
        )
        resp = self.client.invoke_model(
            modelId=self.config.generation_model_id,
            body=body,
            accept="application/json",
            contentType="application/json",
        )
        payload = json.loads(resp["body"].read())
        answer = "".join(
            block.get("text", "") for block in payload.get("content", [])
        )

        # Update rolling memory (store the bare question, not the full context).
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        return answer
