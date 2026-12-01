# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata-only `/inference/v1/generate` items on an EC consumer."""

import json
from http import HTTPStatus

import httpx
import numpy as np
import pytest
import pytest_asyncio

from tests.utils import RemoteOpenAIServer
from vllm.multimodal.utils import encode_video_url

# Its video metadata carries `second_per_grid_ts`, a `keep_on_cpu` field that is
# not placeholder metadata, so field names alone cannot tell the item has no
# pixels.
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
GEN_ENDPOINT = "/inference/v1/generate"
RENDER_ENDPOINT = "/v1/chat/completions/render"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    ec_config = {
        "ec_connector": "ECExampleConnector",
        "ec_role": "ec_consumer",
        "ec_connector_extra_config": {
            "shared_storage_path": str(tmp_path_factory.mktemp("ec_store")),
        },
    }
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        "--enable-scale-out",
        "--limit-mm-per-prompt",
        json.dumps({"image": 0, "video": 1}),
        "--ec-transfer-config",
        json.dumps(ec_config),
    ]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server: RemoteOpenAIServer):
    transport = httpx.AsyncHTTPTransport(uds=server.uds) if server.uds else None
    headers = {"Authorization": f"Bearer {server.DUMMY_API_KEY}"}
    async with httpx.AsyncClient(
        transport=transport,
        base_url=server.url_root,
        timeout=600,
        headers=headers,
    ) as c:
        yield c


@pytest.mark.asyncio
async def test_ec_miss_fails_metadata_only_video_request(client):
    """A video missing from the EC store fails its request, not the engine."""
    video_url = encode_video_url(np.zeros((4, 112, 112, 3), dtype=np.uint8))
    render_resp = await client.post(
        RENDER_ENDPOINT,
        json={
            "model": MODEL_NAME,
            "mm_payload": "metadata",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": video_url}},
                        {"type": "text", "text": "Describe the video."},
                    ],
                }
            ],
        },
    )
    render_resp.raise_for_status()

    gen_resp = await client.post(
        GEN_ENDPOINT,
        json={**render_resp.json(), "ec_transfer_params": {"do_remote": True}},
    )
    assert gen_resp.status_code == HTTPStatus.INTERNAL_SERVER_ERROR

    text_resp = await client.post(
        "/v1/completions",
        json={"model": MODEL_NAME, "prompt": "Hello", "max_tokens": 1},
    )
    assert text_resp.status_code == HTTPStatus.OK
