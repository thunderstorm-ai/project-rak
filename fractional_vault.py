import argparse
import hashlib
import os
import shutil
import socket
import struct
import threading
import time

# Binary Wire Protocol Opcodes (zero JSON overhead for raw compressed KV slabs)
OP_PUT = 1
OP_GET = 2
OP_DEL = 3
OP_STATS = 4

STATUS_OK = 0
STATUS_OOM = 1
STATUS_NOT_FOUND = 2
STATUS_ERR = 3


def recv_exact(sock: socket.socket, n: int, running_flag=None) -> bytes:
    """Reads exactly n bytes from a TCP stream, cleanly supporting server shutdown checks."""
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            if running_flag is not None and not running_flag():
                raise ConnectionError("Server shutting down")
            continue
        if not chunk:
            raise ConnectionError("Socket closed by remote peer")
        buf.extend(chunk)
    return bytes(buf)


class PeerRAMVaultServer:
    """
    Tier-1 Liquidity Donor Node.
    Exposes a strict physical RAM quota over TCP (localhost or LAN IP) to the Clearinghouse.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9101, quota_mb: int = 64):
        self.host = host
        self.port = port
        self.quota_bytes = quota_mb * 1024 * 1024
        self._store: dict[str, bytes] = {}
        self._used_bytes = 0
        self._lock = threading.Lock()
        self._running = False
        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(16)
        self._server_sock.settimeout(0.25)
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        while self._running:
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.5)
            t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
            t.start()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            while self._running:
                op_byte = recv_exact(conn, 1, lambda: self._running)
                op = op_byte[0]

                if op == OP_PUT:
                    key_len, data_len = struct.unpack("!II", recv_exact(conn, 8, lambda: self._running))
                    key = recv_exact(conn, key_len, lambda: self._running).decode("utf-8")
                    payload = recv_exact(conn, data_len, lambda: self._running)

                    with self._lock:
                        old_size = len(self._store.get(key, b""))
                        projected = self._used_bytes - old_size + data_len
                        if projected > self.quota_bytes:
                            conn.sendall(struct.pack("!B", STATUS_OOM))
                        else:
                            self._store[key] = payload
                            self._used_bytes = projected
                            conn.sendall(struct.pack("!B", STATUS_OK))

                elif op == OP_GET:
                    (key_len,) = struct.unpack("!I", recv_exact(conn, 4, lambda: self._running))
                    key = recv_exact(conn, key_len, lambda: self._running).decode("utf-8")
                    with self._lock:
                        payload = self._store.get(key)
                    if payload is None:
                        conn.sendall(struct.pack("!BI", STATUS_NOT_FOUND, 0))
                    else:
                        conn.sendall(struct.pack("!BI", STATUS_OK, len(payload)) + payload)

                elif op == OP_DEL:
                    (key_len,) = struct.unpack("!I", recv_exact(conn, 4, lambda: self._running))
                    key = recv_exact(conn, key_len, lambda: self._running).decode("utf-8")
                    with self._lock:
                        old = self._store.pop(key, None)
                        if old is not None:
                            self._used_bytes -= len(old)
                    conn.sendall(struct.pack("!B", STATUS_OK))

                elif op == OP_STATS:
                    with self._lock:
                        used, quota = self._used_bytes, self.quota_bytes
                    conn.sendall(struct.pack("!BQQ", STATUS_OK, used, quota))

                else:
                    conn.sendall(struct.pack("!B", STATUS_ERR))
        except (ConnectionError, OSError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def stop(self) -> None:
        self._running = False
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        with self._lock:
            self._store.clear()
            self._used_bytes = 0


class PersistentPeerClient:
    """Thread-safe persistent TCP connection to a PeerRAMVaultServer (prevents port exhaustion)."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._sock = socket.create_connection((host, port), timeout=5.0)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(None)
        _, self.quota_bytes = self.stats()
        self.used_bytes = 0

    def put(self, key: str, payload: bytes) -> bool:
        key_b = key.encode("utf-8")
        header = struct.pack("!BII", OP_PUT, len(key_b), len(payload))
        with self._lock:
            self._sock.sendall(header + key_b + payload)
            (status,) = struct.unpack("!B", recv_exact(self._sock, 1))
            if status == STATUS_OK:
                self.used_bytes += len(payload)
                return True
            return False

    def get(self, key: str) -> bytes:
        key_b = key.encode("utf-8")
        header = struct.pack("!BI", OP_GET, len(key_b))
        with self._lock:
            self._sock.sendall(header + key_b)
            status, data_len = struct.unpack("!BI", recv_exact(self._sock, 5))
            if status != STATUS_OK:
                raise KeyError(f"Block {key} missing on peer {self.host}:{self.port}")
            return recv_exact(self._sock, data_len)

    def delete(self, key: str, size_bytes: int) -> None:
        key_b = key.encode("utf-8")
        header = struct.pack("!BI", OP_DEL, len(key_b))
        with self._lock:
            self._sock.sendall(header + key_b)
            recv_exact(self._sock, 1)
            self.used_bytes = max(0, self.used_bytes - size_bytes)

    def stats(self) -> tuple[int, int]:
        with self._lock:
            self._sock.sendall(struct.pack("!B", OP_STATS))
            _, used, quota = struct.unpack("!BQQ", recv_exact(self._sock, 17))
            self.used_bytes = used
            return used, quota

    def free_bytes(self) -> int:
        return max(0, self.quota_bytes - self.used_bytes)

    def close(self) -> None:
        with self._lock:
            try:
                self._sock.close()
            except OSError:
                pass


class NVMeColdTier:
    """Tier-2 Lender of Last Resort: Stores bank-run evicted slabs cleanly on local NVMe."""

    def __init__(self, vault_dir: str):
        self.vault_dir = vault_dir
        if os.path.exists(self.vault_dir):
            shutil.rmtree(self.vault_dir, ignore_errors=True)
        os.makedirs(self.vault_dir, exist_ok=True)
        self.used_bytes = 0

    def _path(self, key: str) -> str:
        safe = key.replace(":", "_").replace("/", "_")
        return os.path.join(self.vault_dir, f"{safe}.slab")

    def put(self, key: str, payload: bytes) -> None:
        path = self._path(key)
        with open(path, "wb") as f:
            f.write(payload)
        self.used_bytes += len(payload)

    def get(self, key: str) -> bytes:
        with open(self._path(key), "rb") as f:
            return f.read()

    def delete(self, key: str, size_bytes: int) -> None:
        path = self._path(key)
        if os.path.exists(path):
            os.remove(path)
            self.used_bytes = max(0, self.used_bytes - size_bytes)

    def close(self) -> None:
        shutil.rmtree(self.vault_dir, ignore_errors=True)
        self.used_bytes = 0


class FractionalClearinghouse:
    """
    Phase 2 Central Bank Memory Broker (Mixup 2).
    Over-subscribes physical Peer RAM across competing AI nodes and handles simultaneous
    bank-run spikes via cold LRU eviction to NVMe with strict SHA-256 verification.
    """

    def __init__(self, peer_endpoints: list[tuple[str, int]], cold_dir: str = "results/_rak_cold_tier"):
        self.peers = [PersistentPeerClient(h, p) for h, p in peer_endpoints]
        self.cold_tier = NVMeColdTier(cold_dir)
        self.total_physical_ram_bytes = sum(p.quota_bytes for p in self.peers)

        self._lock = threading.RLock()
        self._ledger: dict[str, dict] = {}
        self.evictions = 0
        self.promotions = 0
        self.ram_hits = 0
        self.nvme_hits = 0
        self.integrity_checks = 0

    def _select_peer_for_allocation(self, needed_bytes: int) -> int:
        # 1) Pick peer with most available free RAM
        best_idx = max(range(len(self.peers)), key=lambda i: self.peers[i].free_bytes())
        if self.peers[best_idx].free_bytes() >= needed_bytes:
            return best_idx

        # 2) BANK RUN DETECTED: Evict coldest blocks from target peer to NVMe Tier 2
        if self.peers[best_idx].quota_bytes < needed_bytes:
            raise MemoryError("Single slab exceeds largest peer RAM quota")

        while self.peers[best_idx].free_bytes() < needed_bytes:
            candidates = [
                (meta["last_access"], bid, meta)
                for bid, meta in self._ledger.items()
                if meta["tier"] == "PEER_RAM" and meta["peer_idx"] == best_idx
            ]
            if not candidates:
                raise MemoryError("Bank-run liquidity exhaustion: no evictable blocks remain")

            candidates.sort(key=lambda x: x[0])
            _, victim_id, victim_meta = candidates[0]

            raw_victim = self.peers[best_idx].get(victim_id)
            self.cold_tier.put(victim_id, raw_victim)
            self.peers[best_idx].delete(victim_id, victim_meta["size"])

            victim_meta["tier"] = "NVME_COLD"
            victim_meta["peer_idx"] = None
            self.evictions += 1

        return best_idx

    def put_slab(self, tenant_id: str, block_id: str, payload: bytes) -> dict:
        t0 = time.perf_counter()
        digest = hashlib.sha256(payload).hexdigest()
        size = len(payload)

        with self._lock:
            if block_id in self._ledger:
                self._remove_locked(block_id)

            peer_idx = self._select_peer_for_allocation(size)
            ok = self.peers[peer_idx].put(block_id, payload)
            if not ok:
                raise RuntimeError(f"Peer {peer_idx} rejected allocation unexpectedly")

            self._ledger[block_id] = {
                "tenant": tenant_id,
                "size": size,
                "tier": "PEER_RAM",
                "peer_idx": peer_idx,
                "last_access": time.perf_counter(),
                "sha256": digest,
            }

        return {"latency_ms": (time.perf_counter() - t0) * 1000.0, "peer_idx": peer_idx}

    def get_slab(self, block_id: str, promote_if_cold: bool = True, verify_hash: bool = True) -> tuple[bytes, str, float]:
        t0 = time.perf_counter()
        with self._lock:
            meta = self._ledger.get(block_id)
            if meta is None:
                raise KeyError(f"Unknown block_id: {block_id}")

            tier_served = meta["tier"]
            if tier_served == "PEER_RAM":
                payload = self.peers[meta["peer_idx"]].get(block_id)
                self.ram_hits += 1
            else:
                payload = self.cold_tier.get(block_id)
                self.nvme_hits += 1
                if promote_if_cold:
                    peer_idx = self._select_peer_for_allocation(meta["size"])
                    if self.peers[peer_idx].put(block_id, payload):
                        self.cold_tier.delete(block_id, meta["size"])
                        meta["tier"] = "PEER_RAM"
                        meta["peer_idx"] = peer_idx
                        self.promotions += 1

            meta["last_access"] = time.perf_counter()
            expected_hash = meta["sha256"]

        if verify_hash:
            if hashlib.sha256(payload).hexdigest() != expected_hash:
                raise RuntimeError(f"BIT CORRUPTION DETECTED on block {block_id}!")
            with self._lock:
                self.integrity_checks += 1

        return payload, tier_served, (time.perf_counter() - t0) * 1000.0

    def _remove_locked(self, block_id: str) -> None:
        meta = self._ledger.pop(block_id, None)
        if meta is None:
            return
        if meta["tier"] == "PEER_RAM":
            self.peers[meta["peer_idx"]].delete(block_id, meta["size"])
        else:
            self.cold_tier.delete(block_id, meta["size"])

    def telemetry_snapshot(self, phase1_compression_ratio: float = 3.12) -> dict:
        with self._lock:
            virtual_bytes = sum(m["size"] for m in self._ledger.values())
            peer_ram_used = sum(p.used_bytes for p in self.peers)
            nvme_used = self.cold_tier.used_bytes
            phys_cap = self.total_physical_ram_bytes

            leverage = virtual_bytes / max(phys_cap, 1)
            reserve_pct = (phys_cap / max(virtual_bytes, 1)) * 100.0 if virtual_bytes > 0 else 100.0
            combined_fp16_mb = (virtual_bytes * phase1_compression_ratio) / (1024 ** 2)
            combined_mult = leverage * phase1_compression_ratio

            return {
                "physical_pool_mb": round(phys_cap / (1024 ** 2), 1),
                "peer_ram_used_mb": round(peer_ram_used / (1024 ** 2), 1),
                "nvme_cold_mb": round(nvme_used / (1024 ** 2), 1),
                "virtual_committed_mb": round(virtual_bytes / (1024 ** 2), 1),
                "banking_leverage_x": round(leverage, 2),
                "reserve_ratio_pct": round(min(100.0, reserve_pct), 1),
                "combined_fp16_equiv_mb": round(combined_fp16_mb, 1),
                "combined_multiplier_x": round(combined_mult, 2),
                "evictions": self.evictions,
                "promotions": self.promotions,
                "ram_hits": self.ram_hits,
                "nvme_hits": self.nvme_hits,
                "integrity_verified": self.integrity_checks,
            }

    def close(self) -> None:
        for p in self.peers:
            p.close()
        self.cold_tier.close()


if __name__ == "__main__":
    # Standalone LAN Mode: run this on any second PC/laptop on the same Wi-Fi/Ethernet to donate idle RAM
    parser = argparse.ArgumentParser(description="Project RAK v0.5 — Peer RAM Vault Donor Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind IP (0.0.0.0 exposes to LAN)")
    parser.add_argument("--port", type=int, default=9101, help="TCP port")
    parser.add_argument("--quota-mb", type=int, default=256, help="Idle RAM quota to share (MB)")
    args = parser.parse_args()

    srv = PeerRAMVaultServer(host=args.host, port=args.port, quota_mb=args.quota_mb)
    srv.start()
    print(f"[RAK PEER VAULT] Sharing {args.quota_mb} MB idle RAM on {args.host}:{args.port} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[RAK PEER VAULT] Shutting down cleanly...")
        srv.stop()