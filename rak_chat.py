import argparse
import os
import sys

from rak_engine import RAKEngine

ALLOWED_EXTS = {
    ".py", ".md", ".txt", ".csv", ".json", ".yaml", ".yml",
    ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".sql", ".log", ".sh",
}
SKIP_DIRS = {"venv", ".venv", ".git", "__pycache__", "node_modules", ".vscode", "dist", "build"}
MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB per file safety cap


def load_context_from_path(raw_path: str) -> tuple[str, list[str]]:
    """Loads a single text/code file or recursively collects code files from a directory."""
    path = os.path.abspath(raw_path.strip().strip('"').strip("'"))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path not found: {path}")

    loaded_files: list[str] = []
    chunks: list[str] = []

    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        name = os.path.basename(path)
        loaded_files.append(name)
        chunks.append(f"=== FILE: {name} ===\n{content}")
    else:
        for root, dirs, files in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for fname in sorted(files):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in ALLOWED_EXTS:
                    continue
                fpath = os.path.join(root, fname)
                if os.path.getsize(fpath) > MAX_FILE_BYTES:
                    continue
                rel = os.path.relpath(fpath, path)
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                loaded_files.append(rel)
                chunks.append(f"=== FILE: {rel} ===\n{content}")

    if not chunks:
        raise ValueError(f"No readable text/code files found at: {path}")

    return "\n\n".join(chunks), loaded_files


def print_help():
    print(
        "\nCommands:\n"
        "  /load <file_or_dir>   Load a document or entire codebase into context\n"
        "  /unload               Remove loaded document/codebase context\n"
        "  /clear                Clear chat history (keeps loaded document)\n"
        "  /mode <auto|vram|nvme> Switch memory routing mode\n"
        "  /temp <0.0-1.0>       Set sampling temperature (0.0 = exact factual)\n"
        "  /help                 Show this menu\n"
        "  /exit                 Quit RAK CLI\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Project RAK v0.7 — Offline Long-Context CLI")
    parser.add_argument("--file", default=None, help="Preload a single file at startup")
    parser.add_argument("--dir", default=None, help="Preload a codebase folder at startup")
    parser.add_argument("--mode", choices=["auto", "vram", "nvme"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temp", type=float, default=0.0)
    args = parser.parse_args()

    print("\n" + "=" * 78)
    print("[RAK v0.7] Booting Local Adaptive Synthetic Memory CLI...")
    print("=" * 78)
    engine = RAKEngine()
    print(f"[READY] {engine.model_id} loaded in {engine.load_sec}s | Mode: {args.mode} | Temp: {args.temp}")

    doc_context = ""
    doc_label = ""
    doc_tokens = 0
    mode = args.mode
    temperature = args.temp
    history: list[dict] = []

    def attach_path(target_path: str):
        nonlocal doc_context, doc_label, doc_tokens
        text, files = load_context_from_path(target_path)
        doc_tokens = len(engine.tokenizer(text, add_special_tokens=False).input_ids)
        doc_context = text
        doc_label = f"{len(files)} file(s)" if len(files) > 1 else files[0]
        route_hint = "NVMe_Async_Offload" if (mode == "nvme" or (mode == "auto" and doc_tokens >= engine.nvme_auto_threshold)) else "VRAM_4bit_Delta"
        print(f"[LOADED] {doc_label} ({doc_tokens:,} tokens) -> Route: {route_hint}")
        if doc_tokens > 30000:
            print("[WARN] Context exceeds Qwen2.5's 32k RoPE window; retrieval accuracy may degrade past 32k.")

    startup_target = args.file or args.dir
    if startup_target:
        try:
            attach_path(startup_target)
        except Exception as e:
            print(f"[LOAD ERROR] {e}")

    print("Type your prompt below, or /help for commands.\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[RAK v0.7] Exiting cleanly.")
            break

        if not user_input:
            continue

        # Handle slash commands
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/exit", "/quit"):
                print("[RAK v0.7] Exiting cleanly.")
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/clear":
                history.clear()
                print("[CLEARED] Chat history reset.")
            elif cmd == "/unload":
                doc_context, doc_label, doc_tokens = "", "", 0
                print("[UNLOADED] Document context cleared.")
            elif cmd == "/mode" and arg in ("auto", "vram", "nvme"):
                mode = arg
                print(f"[MODE] Routing switched to: {mode}")
            elif cmd == "/temp":
                try:
                    temperature = max(0.0, min(1.5, float(arg)))
                    print(f"[TEMP] Temperature set to: {temperature}")
                except ValueError:
                    print("[ERR] Usage: /temp 0.0 (or 0.7)")
            elif cmd == "/load" and arg:
                try:
                    attach_path(arg)
                except Exception as e:
                    print(f"[LOAD ERROR] {e}")
            else:
                print("[ERR] Unknown command or missing argument. Type /help.")
            continue

        # Build message payload with optional long-document/codebase context
        system_prompt = "You are Project RAK, a precise local AI engineering assistant. Answer concisely and accurately."
        if doc_context:
            system_prompt += (
                "\n\nUse the following loaded files to answer the user's questions accurately. "
                "Cite exact filenames, numbers, or functions when relevant.\n\n"
                f"{doc_context}"
            )

        messages = [{"role": "system", "content": system_prompt}] + history + [
            {"role": "user", "content": user_input}
        ]

        print("\nRAK > ", end="", flush=True)
        reply_chunks: list[str] = []
        try:
            for chunk in engine.stream_chat(
                messages,
                max_new_tokens=args.max_tokens,
                temperature=temperature,
                mode=mode,
            ):
                print(chunk, end="", flush=True)
                reply_chunks.append(chunk)
        except KeyboardInterrupt:
            print("\n[INTERRUPTED]")
            continue
        except Exception as e:
            print(f"\n[RUNTIME ERROR] {e}\n")
            continue

        reply = "".join(reply_chunks).strip()
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": reply})

        s = engine.last_stats
        print(
            f"\n\n  [{s['backend']} | Prompt: {s['prompt_tokens']:,} tok | Gen: {s['gen_tokens']} tok | "
            f"Prefill: {s['prefill_sec']}s | Speed: {s['decode_tok_s']} tok/s | "
            f"VRAM_KV: {s['vram_kv_mb']}MB | NVMe: {s['nvme_kv_mb']}MB | Peak: {s['peak_vram_mb']}MB]\n"
        )


if __name__ == "__main__":
    main()