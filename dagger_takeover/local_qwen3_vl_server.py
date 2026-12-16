"""Loopback-only OpenAI-compatible server for local Qwen3-VL / Qwen3.5."""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import ipaddress
import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError

LOGGER = logging.getLogger("local_qwen3_vl")
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_NEW_TOKENS = 512


class RequestValidationError(ValueError):
    """Raised when an incoming chat-completions request is invalid."""


def _decode_image_data_url(url: str) -> Image.Image:
    prefix, separator, encoded = url.partition(",")
    if (
        not separator
        or not prefix.startswith("data:image/")
        or ";base64" not in prefix
    ):
        raise RequestValidationError(
            "Only base64-encoded data:image URLs are supported"
        )
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(image_bytes)) as image:
            return image.convert("RGB")
    except (binascii.Error, UnidentifiedImageError, OSError) as exc:
        raise RequestValidationError("Image data URL is invalid") from exc


def _normalise_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise RequestValidationError("messages must be a non-empty array")

    converted: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RequestValidationError(f"messages[{index}] must be an object")
        role = message.get("role")
        if role not in {"system", "user", "assistant"}:
            raise RequestValidationError(f"messages[{index}].role is invalid")
        content = message.get("content")
        if isinstance(content, str):
            converted.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise RequestValidationError(
                f"messages[{index}].content must be text or a content array"
            )

        parts: list[dict[str, Any]] = []
        for part_index, part in enumerate(content):
            if not isinstance(part, dict):
                raise RequestValidationError(
                    f"messages[{index}].content[{part_index}] must be an object"
                )
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})
            elif part.get("type") == "image_url":
                image_url = part.get("image_url")
                if isinstance(image_url, dict):
                    image_url = image_url.get("url")
                if not isinstance(image_url, str):
                    raise RequestValidationError("image_url must contain a URL")
                parts.append(
                    {
                        "type": "image",
                        "image": _decode_image_data_url(image_url),
                    }
                )
            else:
                raise RequestValidationError(
                    f"messages[{index}].content[{part_index}] has an unsupported type"
                )
        converted.append({"role": role, "content": parts})
    return converted


class LocalQwen3VL:
    def __init__(self, model_path: Path, *, model_id: str | None = None) -> None:
        if not model_path.is_dir() or not (model_path / "config.json").is_file():
            raise FileNotFoundError(f"Local model directory is invalid: {model_path}")

        try:
            import torch
            from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "The selected Python environment must include torch and "
                "Transformers with support for the checkpoint's Qwen architecture"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Local Qwen inference requires a visible CUDA GPU"
            )

        LOGGER.info("Loading local model from %s (network downloads disabled)", model_path)
        self._torch = torch
        self.model_id = model_id or model_path.name
        config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        if config.model_type not in {"qwen3_vl", "qwen3_5"}:
            raise ValueError(f"Unsupported local Qwen architecture: {config.model_type}")
        # Qwen3.5 defaults to thinking. The Planner expects only JSON, within
        # the existing 512-token budget; keep reasoning out of its response.
        self._chat_template_kwargs = (
            {"enable_thinking": False} if config.model_type == "qwen3_5" else {}
        )
        self._processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            local_files_only=True,
        )
        self._model.eval()
        LOGGER.info("Local %s model is ready on %s", self.model_id, self._model.device)

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **self._chat_template_kwargs,
        )
        inputs = inputs.to(self._model.device)
        generation_args: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature > 0:
            generation_args.update(do_sample=True, temperature=temperature)
        else:
            generation_args["do_sample"] = False

        with self._torch.inference_mode():
            generated = self._model.generate(**inputs, **generation_args)
        prompt_length = inputs["input_ids"].shape[1]
        completion_ids = generated[0][prompt_length:]
        return self._processor.decode(
            completion_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()


class QwenRequestHandler(BaseHTTPRequestHandler):
    server: "LocalQwenHTTPServer"

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send_json(404, {"error": {"message": "not found"}})
            return
        self._send_json(200, {"status": "ok", "model": self.server.model.model_id})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "not found"}})
            return
        try:
            request = self._read_json()
            if request.get("model", self.server.model.model_id) != self.server.model.model_id:
                raise RequestValidationError(
                    f"This server serves only {self.server.model.model_id}"
                )
            messages = _normalise_messages(request.get("messages"))
            max_new_tokens = request.get(
                "max_tokens",
                request.get("max_completion_tokens", MAX_NEW_TOKENS),
            )
            temperature = request.get("temperature", 0)
            if (
                isinstance(max_new_tokens, bool)
                or not isinstance(max_new_tokens, int)
                or not 1 <= max_new_tokens <= MAX_NEW_TOKENS
            ):
                raise RequestValidationError(
                    f"max_tokens must be an integer in [1, {MAX_NEW_TOKENS}]"
                )
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not 0 <= float(temperature) <= 2
            ):
                raise RequestValidationError("temperature must be between 0 and 2")
            content = self.server.model.complete(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=float(temperature),
            )
            self._send_json(
                200,
                {
                    "id": "local-qwen3-vl",
                    "object": "chat.completion",
                    "model": self.server.model.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        except RequestValidationError as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
        except Exception as exc:
            LOGGER.exception("Local model request failed")
            self._send_json(
                500,
                {"error": {"message": f"local model request failed: {type(exc).__name__}"}},
            )

    def _read_json(self) -> dict[str, Any]:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise RequestValidationError("Content-Length must be an integer") from exc
        if not 0 < content_length <= MAX_REQUEST_BYTES:
            raise RequestValidationError(
                f"Request body must be between 1 and {MAX_REQUEST_BYTES} bytes"
            )
        try:
            request = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RequestValidationError("Request body must be valid JSON") from exc
        if not isinstance(request, dict):
            raise RequestValidationError("Request body must be a JSON object")
        return request

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        LOGGER.info("HTTP %s %s", self.command, self.path)


class LocalQwenHTTPServer(HTTPServer):
    def __init__(self, address: tuple[str, int], model: LocalQwen3VL) -> None:
        super().__init__(address, QwenRequestHandler)
        self.model = model


def _loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve local Qwen3-VL / Qwen3.5 over a loopback OpenAI-compatible API."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            "/mnt_scalelab/zhangjifan/lerobot/checkpoints/Qwen3-VL-4B-Instruct"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--served-model-name",
        help="API model name (defaults to the checkpoint directory name)",
    )
    args = parser.parse_args()
    if not _loopback_host(args.host):
        raise ValueError("The local inference server must bind to a loopback address")
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be in [1, 65535]")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    model = LocalQwen3VL(
        args.model_path.expanduser().resolve(), model_id=args.served_model_name
    )
    server = LocalQwenHTTPServer((args.host, args.port), model)
    LOGGER.info("Serving %s at http://%s:%s/v1", model.model_id, args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down local inference server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
