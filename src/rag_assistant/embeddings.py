"""Embeddings via Amazon Bedrock Titan Text Embeddings v2.

Titan Embed v2 returns 1,024-dimensional vectors that respond well to cosine
distance. We embed the full chunk text (metadata header + body) so location
context is baked into every vector.
"""

from __future__ import annotations

import json
from typing import List

import numpy as np

from .config import Config, default_config


class Embedder:
    """Thin wrapper around the Bedrock ``invoke_model`` embeddings call."""

    def __init__(self, config: Config = default_config):
        self.config = config
        self._client = None  # lazily created so importing this module is cheap

    @property
    def client(self):
        if self._client is None:
            import boto3  # imported lazily to keep unit tests dependency-free
            self._client = boto3.client(
                "bedrock-runtime", region_name=self.config.aws_region
            )
        return self._client

    def embed_one(self, text: str) -> np.ndarray:
        body = json.dumps(
            {"inputText": text, "dimensions": self.config.embedding_dimension,
             "normalize": True}
        )
        resp = self.client.invoke_model(
            modelId=self.config.embedding_model_id,
            body=body,
            accept="application/json",
            contentType="application/json",
        )
        payload = json.loads(resp["body"].read())
        return np.array(payload["embedding"], dtype="float32")

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts.

        Titan's runtime endpoint embeds one input per call, so we loop. For large
        corpora, parallelise with a thread pool or switch to a batch-inference job.
        """
        vectors = [self.embed_one(t) for t in texts]
        return np.vstack(vectors) if vectors else np.empty(
            (0, self.config.embedding_dimension), dtype="float32"
        )
