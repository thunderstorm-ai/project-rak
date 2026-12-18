import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rak_engine import RAKEngine


def make_handler(engine: RAKEngine, gpu_lock: threading.Lock, default_mode: str):
    class RAKOpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_cors_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, status_code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "Project RAK v0.7",
                        "model": engine.model_id,
                        "default_mode": default_mode,
                        "last_telemetry": engine.last_stats,
                    },
                )
            elif path == "/v1/models":
                now = int(time.time())
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "created": now,
                                "owned_by": "project-rak",
                            },
                            {
                                "id": "project-rak",
                                "object": "model",
                                "created": now,
                                "owned_by": "project-rak",
                            },
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown endpoint: {path}"}})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON payload: {e}"}})
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list"}})
                return

            req_model = req.get("model", engine.model_id)
            max_tokens = int(req.get("max_tokens", 512))
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.9))
            stream = bool(req.get("stream", False))
            rak_mode = req.get("rak_mode", default_mode)
            if rak_mode not in ("auto", "vram", "nvme"):
                rak_mode = default_mode

            comp_id = f"chatcmpl-rak-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                try:
                    with gpu_lock:
                        init_chunk = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(init_chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                        for token_text in engine.stream_chat(
                            messages=messages,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            mode=rak_mode,
                        ):
                            chunk = {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req_model,
                                "choices": [{"index": 0, "delta": {"content": token_text}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        done_chunk = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            try:
                with gpu_lock:
                    reply_text = engine.generate(
                        messages=messages,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        mode=rak_mode,
                    )
                    stats = dict(engine.last_stats)
            except Exception as e:
                self._send_json(500, {"error": {"message": f"Inference failed: {e}"}})
                return

            prompt_toks = stats.get("prompt_tokens", 0)
            gen_toks = stats.get("gen_tokens", 0)
            self._send_json(
                200,
                {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply_text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": gen_toks,
                        "total_tokens": prompt_toks + gen_toks,
                    },
                    "rak_telemetry": stats,
                },
            )

        def log_message(self, format, *args):
            print(f"[API] {self.address_string()} - {format % args}", flush=True)

    return RAKOpenAIHandler


def main():
    parser = argparse.ArgumentParser(description="Project RAK v0.7 — OpenAI-Compatible Local API Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port")
    parser.add_argument("--mode", choices=["auto", "vram", "nvme"], default="auto")
    args = parser.parse_args()

    print("\n" + "=" * 78)
    print("[RAK v0.7] Starting OpenAI-Compatible Synthetic Memory API Server...")
    print("=" * 78)
    engine = RAKEngine()
    gpu_lock = threading.Lock()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, gpu_lock, args.mode))
    print(f"[READY] {engine.model_id} loaded in {engine.load_sec}s | Mode: {args.mode}")
    print(f"[LIVE ] Base URL : http://{args.host}:{args.port}/v1")
    print(f"[LIVE ] Endpoint : POST http://{args.host}:{args.port}/v1/chat/completions")
    print(f"[LIVE ] Health   : GET  http://{args.host}:{args.port}/health")
    print("Press Ctrl+C to stop.\n", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[RAK v0.7] Shutting down API server cleanly...")
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()