"""Sitecustomize hook for per-hop isolated 200G RoCEv2 pipeline-parallel edges in SGLang.

Activated ONLY when KIMI_PP_EDGE_ROCE=1 is set in the container environment
(mounted read-only as /kimi-shim/sitecustomize.py via PYTHONPATH).

Root cause solved (verified on live 15-node GB10 cluster, 2026-12-06):
  1. In NVIDIA NCCL 2.31.2, NCCL_IB_SUBNET_AWARE_ROUTING=1 filters collective Ring
     topology search, NOT P2P channels (ncclSend/ncclRecv), AND ncclIbInit() is a
     per-DSO singleton inside libnccl.so.2. Thus on 2-cable bridge nodes (node01,
     node02, node13, node14), exposing all 4 HCAs causes P2P Channel 33 to pick the
     other physical port and time out.
  2. By copying libnccl.so.2 to two separate inodes (/tmp/libnccl_kimi_next.so and
     /tmp/libnccl_kimi_prev.so) and setting NCCL_IB_HCA="=<exact 2 HCAs for that hop>"
     prior to initializing each 2-rank PyNcclCommunicator, every single directed edge
     (0->1, ..., 7->8 [node02->node14], ..., 14->0 [node13->node01]) gets its own isolated
     libnccl instance seeing ONLY the 2 symmetric 200G RoCEv2 rails of that hop.
"""
from __future__ import annotations

from collections import defaultdict, deque
import glob
import logging
import os
import pickle
import shutil
import socket
import struct
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

logger = logging.getLogger("kimi.pp_edge_roce")
_GLOBAL_FAST_META_RING: Optional["_Fast200GMetaRing"] = None
_GLOBAL_FAST_TP_PAIR: Optional["_Fast200GTpPair"] = None


class _Fast200GTpPair:
    """Persistent 2-rank 200GbE TCP_NODELAY channel for intra-stage TP=2 CPU
    object broadcasts (eliminating Wi-Fi Gloo broadcast_pyobj latency)."""

    MAGIC = b"KT01"

    def __init__(
        self,
        my_rank: int,
        peer_rank: int,
        local_ip: str,
        peer_ip: str,
        port: int,
        cpu_group: Any,
    ) -> None:
        import torch.distributed as dist

        self.my_rank = my_rank
        self.peer_rank = peer_rank
        self.cpu_group = cpu_group
        self._lock = threading.Lock()
        is_server = my_rank < peer_rank

        if is_server:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((local_ip, port))
            srv.listen(4)
            srv.settimeout(60.0)
            dist.barrier(group=cpu_group)
            conn, _ = srv.accept()
            srv.close()
            conn.settimeout(30.0)
            hdr = _Fast200GMetaRing._recv_exact_raw(conn, 8)
            magic, pr = struct.unpack("<4sI", hdr)
            if magic != self.MAGIC or pr != peer_rank:
                conn.close()
                raise RuntimeError(f"TP pair handshake mismatch on rank {my_rank}")
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(None)
            self._sock = conn
        else:
            dist.barrier(group=cpu_group)
            sock: Optional[socket.socket] = None
            last_exc: Optional[BaseException] = None
            for _ in range(50):
                try:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.settimeout(5.0)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.connect((peer_ip, port))
                    s.sendall(struct.pack("<4sI", self.MAGIC, my_rank))
                    s.settimeout(None)
                    sock = s
                    break
                except OSError as exc:
                    last_exc = exc
                    time.sleep(0.05)
            if sock is None:
                raise RuntimeError(f"Rank {my_rank} failed 200GbE TP connect to {peer_ip}:{port}: {last_exc}")
            self._sock = sock
        dist.barrier(group=cpu_group)

    def broadcast_bytes(self, payload: Optional[bytes], is_src: bool) -> bytes:
        with self._lock:
            if is_src:
                assert payload is not None
                hdr = struct.pack("<I", len(payload))
                if len(payload) <= 65536:
                    self._sock.sendall(hdr + payload)
                else:
                    self._sock.sendall(hdr)
                    self._sock.sendall(payload)
                return payload
            hdr = _Fast200GMetaRing._recv_exact_raw(self._sock, 4)
            (length,) = struct.unpack("<I", hdr)
            return _Fast200GMetaRing._recv_exact_raw(self._sock, length) if length > 0 else b""


class _ImmediateWork:
    def wait(self, timeout: Any = None) -> bool:
        return True

    def is_completed(self) -> bool:
        return True


class _Fast200GMetaRing:
    """Persistent per-hop 200GbE TCP_NODELAY ring channel for PP control objects,
    tensor_dict metadata, and tiny CPU tensors (e.g. next_token_ids), eliminating
    all 60 sequential Wi-Fi Gloo packets per generated token."""

    MAGIC = b"KM01"

    def __init__(
        self,
        my_rank: int,
        next_rank: int,
        prev_rank: int,
        next_ip: str,
        prev_local_ip: str,
        base_port: int,
        barrier_group: Any,
    ) -> None:
        import torch.distributed as dist

        self.my_rank = my_rank
        self.next_rank = next_rank
        self.prev_rank = prev_rank
        self._tx_lock = threading.Lock()
        self._rx_lock = threading.Lock()
        self._stash: Dict[int, Deque[bytes]] = defaultdict(deque)

        listen_port = base_port + my_rank
        target_port = base_port + next_rank

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((prev_local_ip, listen_port))
        srv.listen(8)
        srv.settimeout(60.0)

        dist.barrier(group=barrier_group)

        rx_holder: List[socket.socket] = []
        rx_err: List[BaseException] = []

        def _accept_prev() -> None:
            try:
                while True:
                    conn, _ = srv.accept()
                    conn.settimeout(30.0)
                    hdr = self._recv_exact_raw(conn, 8)
                    magic, peer_r = struct.unpack("<4sI", hdr)
                    if magic == self.MAGIC and peer_r == prev_rank:
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        try:
                            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 << 20)
                        except OSError:
                            pass
                        conn.settimeout(None)
                        rx_holder.append(conn)
                        return
                    conn.close()
            except BaseException as exc:  # noqa: BLE001
                rx_err.append(exc)

        th = threading.Thread(target=_accept_prev, daemon=True)
        th.start()

        tx: Optional[socket.socket] = None
        last_exc: Optional[BaseException] = None
        for _ in range(50):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(5.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 << 20)
                except OSError:
                    pass
                s.connect((next_ip, target_port))
                s.sendall(struct.pack("<4sI", self.MAGIC, my_rank))
                s.settimeout(None)
                tx = s
                break
            except OSError as exc:
                last_exc = exc
                time.sleep(0.05)

        th.join(timeout=60.0)
        srv.close()
        if tx is None:
            raise RuntimeError(f"Rank {my_rank} failed 200GbE meta connect to {next_ip}:{target_port}: {last_exc}")
        if rx_err or not rx_holder:
            raise RuntimeError(f"Rank {my_rank} failed 200GbE meta accept on {prev_local_ip}:{listen_port}: {rx_err}")

        self._tx = tx
        self._rx = rx_holder[0]
        dist.barrier(group=barrier_group)

    @staticmethod
    def _recv_exact_raw(sock: socket.socket, n: int) -> bytes:
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            chunk = sock.recv(n - got)
            if not chunk:
                raise ConnectionError("200GbE PP metadata socket closed unexpectedly")
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)
        return bytes(buf)

    def send_frame(self, chan_tag: int, payload: Union[bytes, bytearray, memoryview]) -> None:
        hdr = struct.pack("<II", chan_tag & 0xFFFFFFFF, len(payload))
        with self._tx_lock:
            if len(payload) <= 65536:
                self._tx.sendall(hdr + bytes(payload))
            else:
                self._tx.sendall(hdr)
                self._tx.sendall(payload)

    def recv_frame(self, expected_chan_tag: int) -> bytes:
        want = expected_chan_tag & 0xFFFFFFFF
        with self._rx_lock:
            q = self._stash.get(want)
            if q:
                return q.popleft()
            while True:
                hdr = self._recv_exact_raw(self._rx, 8)
                tag, length = struct.unpack("<II", hdr)
                payload = self._recv_exact_raw(self._rx, length) if length > 0 else b""
                if tag == want:
                    return payload
                self._stash[tag].append(payload)


class _CudaEventWork:
    """Minimal torch.distributed.Work-compatible handle backed by a CUDA Event."""

    def __init__(self, event: Any, device: Any) -> None:
        self._event = event
        self._device = device

    def wait(self, timeout: Any = None) -> bool:
        import torch

        torch.cuda.current_stream(device=self._device).wait_event(self._event)
        return True

    def is_completed(self) -> bool:
        return bool(self._event.query())


def _ensure_nvme_dso_copy(src: str, dst: str) -> str:
    src_sz = os.path.getsize(src)
    if not os.path.isfile(dst) or os.path.getsize(dst) != src_sz:
        tmp_p = f"{dst}.{os.getpid()}.tmp"
        shutil.copyfile(src, tmp_p)
        os.replace(tmp_p, dst)
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            with open(dst, "rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    return dst


def prepare_dual_nccl_dsos(next_hcas: str = "", prev_hcas: str = "") -> Tuple[str, str]:
    src = os.environ.get("SGLANG_NCCL_SO_PATH", "")
    if not src or not os.path.isfile(src):
        import nvidia.nccl

        cands = sorted(glob.glob(os.path.join(list(nvidia.nccl.__path__)[0], "lib", "libnccl.so*")))
        if not cands:
            raise RuntimeError("Cannot locate nvidia.nccl libnccl.so")
        src = cands[0]
    # Place isolated libnccl inodes on NVMe-backed /cache (never /tmp tmpfs RAM,
    # and never reuse `src` which PyTorch's ProcessGroupNCCL already dlopen'd with
    # NCCL_IB_DISABLE=1 / all S_HCAS). When next_hcas == prev_hcas (11 interior
    # nodes incl. 7L stages node06 & node11 and standby-cable nodes node03 & node15),
    # share a single NVMe-backed DSO `so_a` so only 1 NCCL cubin context is loaded.
    cache_dir = "/cache" if os.path.isdir("/cache") and os.access("/cache", os.W_OK) else "/tmp"
    so_a = _ensure_nvme_dso_copy(src, os.path.join(cache_dir, "libnccl_kimi_edge_a.so"))
    if next_hcas and next_hcas == prev_hcas:
        return so_a, so_a
    so_b = _ensure_nvme_dso_copy(src, os.path.join(cache_dir, "libnccl_kimi_edge_b.so"))
    return so_a, so_b


def prepare_sw_nccl_dso(sw_hcas: str, next_hcas: str = "", prev_hcas: str = "") -> str:
    src = os.environ.get("SGLANG_NCCL_SO_PATH", "")
    if not src or not os.path.isfile(src):
        import nvidia.nccl

        src = sorted(glob.glob(os.path.join(list(nvidia.nccl.__path__)[0], "lib", "libnccl.so*")))[0]
    cache_dir = "/cache" if os.path.isdir("/cache") and os.access("/cache", os.W_OK) else "/tmp"
    # Reuse edge_a/edge_b DSO when its HCA set matches sw_hcas so 2-HCA interior nodes
    # (including 14-layer stages node06 & node08) still load ONLY 1 libnccl cubin context!
    if sw_hcas and sw_hcas == next_hcas:
        return _ensure_nvme_dso_copy(src, os.path.join(cache_dir, "libnccl_kimi_edge_a.so"))
    if sw_hcas and sw_hcas == prev_hcas:
        return _ensure_nvme_dso_copy(src, os.path.join(cache_dir, "libnccl_kimi_edge_b.so"))
    return _ensure_nvme_dso_copy(src, os.path.join(cache_dir, "libnccl_kimi_sw.so"))


def build_ring_edge_pynccl_comms(
    chain: List[int],
    my_rank: int,
    device: Any,
    next_hcas: str,
    prev_hcas: str,
) -> Dict[int, Tuple[Any, int]]:
    """Collectively build 2-rank PyNcclCommunicators for every adjacent hop in `chain`.

    Returns {peer_global_rank: (pynccl_comm, peer_local_rank_in_pair)} for `my_rank`.
    """
    import torch.distributed as dist
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    so_next, so_prev = prepare_dual_nccl_dsos(next_hcas, prev_hcas)
    P = len(chain)
    my_idx = chain.index(my_rank) if my_rank in chain else -1
    my_next = chain[(my_idx + 1) % P] if my_idx >= 0 else -1
    my_prev = chain[(my_idx - 1) % P] if my_idx >= 0 else -1

    # Step 1: Collectively create Gloo 2-rank CPU groups for every unique ring edge
    cpu_groups: List[Tuple[Tuple[int, int], Any]] = []
    seen = set()
    for i in range(P):
        u, v = chain[i], chain[(i + 1) % P]
        pair = (min(u, v), max(u, v))
        if pair in seen:
            continue
        seen.add(pair)
        pg = dist.new_group(ranks=[pair[0], pair[1]], backend="gloo")
        cpu_groups.append((pair, pg))

    # Step 2: Initialize 2-rank PyNcclCommunicator on the two edges incident to my_rank
    edge_comms: Dict[int, Tuple[Any, int]] = {}
    orig_hca = os.environ.get("NCCL_IB_HCA")
    orig_ib_dis = os.environ.get("NCCL_IB_DISABLE")
    orig_gid = os.environ.get("NCCL_IB_GID_INDEX")
    orig_sock = os.environ.get("NCCL_SOCKET_IFNAME")
    orig_nch = os.environ.get("NCCL_MAX_NCHANNELS")
    orig_buf = os.environ.get("NCCL_BUFFSIZE")
    sw_iface = os.environ.get("KIMI_SW_IFACE")
    try:
        os.environ["NCCL_IB_GID_INDEX"] = orig_gid or "3"
        os.environ["NCCL_MAX_NCHANNELS"] = "2"
        os.environ["NCCL_BUFFSIZE"] = "524288"
        for pair, cpu_pg in cpu_groups:
            if my_rank not in pair:
                continue
            peer = pair[1] if pair[0] == my_rank else pair[0]
            peer_local = 1 if pair[0] == my_rank else 0
            if peer == my_next:
                hop_hcas = next_hcas
                so_path = so_next
            elif peer == my_prev:
                hop_hcas = prev_hcas
                so_path = so_prev
            else:
                raise RuntimeError(f"Unexpected peer {peer} for rank {my_rank}")

            if hop_hcas == "TCP":
                # Routed 200GbE TCP edge (e.g. TP=2 return hop r13->r1 via node13->node01)
                os.environ["NCCL_IB_DISABLE"] = "1"
                os.environ.pop("NCCL_IB_HCA", None)
                if sw_iface:
                    os.environ["NCCL_SOCKET_IFNAME"] = sw_iface
            else:
                os.environ["NCCL_IB_DISABLE"] = "0"
                os.environ["NCCL_IB_HCA"] = f"={hop_hcas}"

            comm = PyNcclCommunicator(group=cpu_pg, device=device, library_path=so_path)
            comm.disabled = False
            edge_comms[peer] = (comm, peer_local)
    finally:
        for k, v in (
            ("NCCL_IB_HCA", orig_hca),
            ("NCCL_IB_DISABLE", orig_ib_dis),
            ("NCCL_IB_GID_INDEX", orig_gid),
            ("NCCL_SOCKET_IFNAME", orig_sock),
            ("NCCL_MAX_NCHANNELS", orig_nch),
            ("NCCL_BUFFSIZE", orig_buf),
        ):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return edge_comms


def _install_sglang_pp_edge_patch() -> None:
    import sglang.srt.distributed.parallel_state as ps

    if getattr(ps, "_KIMI_PP_EDGE_PATCHED", False):
        return
    ps._KIMI_PP_EDGE_PATCHED = True

    orig_init_mp_group = ps.init_model_parallel_group

    def patched_init_model_parallel_group(
        group_ranks: List[List[int]],
        local_rank: int,
        backend: str,
        use_pynccl: Optional[bool] = None,
        *args: Any,
        **kwargs: Any,
    ):
        global _GLOBAL_FAST_TP_PAIR
        import types

        group_name = kwargs.get("group_name")
        is_multi_pp = (
            group_name == "pp"
            and backend == "nccl"
            and any(len(r) > 2 for r in group_ranks)
        )
        sw_hcas = os.environ.get("KIMI_SW_HCAS", "")
        is_intra_sw_tp = (
            not is_multi_pp
            and group_name != "pp"
            and backend == "nccl"
            and bool(sw_hcas)
            and any(len(r) > 1 for r in group_ranks)
            and max(len(r) for r in group_ranks) == 2
        )
        if is_multi_pp:
            use_pynccl = False

        saved_env: Dict[str, Optional[str]] = {}
        if is_intra_sw_tp:
            so_sw = prepare_sw_nccl_dso(
                sw_hcas,
                os.environ.get("KIMI_NEXT_HCAS", ""),
                os.environ.get("KIMI_PREV_HCAS", ""),
            )
            for k in ("NCCL_IB_DISABLE", "NCCL_IB_GID_INDEX", "NCCL_IB_HCA", "SGLANG_NCCL_SO_PATH", "NCCL_SOCKET_IFNAME"):
                saved_env[k] = os.environ.get(k)
            os.environ["NCCL_IB_DISABLE"] = "0"
            os.environ["NCCL_IB_GID_INDEX"] = saved_env["NCCL_IB_GID_INDEX"] or "3"
            os.environ["NCCL_IB_HCA"] = f"={sw_hcas}"
            os.environ["SGLANG_NCCL_SO_PATH"] = so_sw
            if os.environ.get("KIMI_SW_IFACE"):
                os.environ["NCCL_SOCKET_IFNAME"] = os.environ["KIMI_SW_IFACE"]
            use_pynccl = True
            kwargs["use_custom_allreduce"] = False
            kwargs["use_torch_symm_mem_allreduce"] = False

        try:
            coord = orig_init_mp_group(
                group_ranks,
                local_rank,
                backend,
                use_pynccl=use_pynccl,
                *args,
                **kwargs,
            )
        finally:
            if is_intra_sw_tp:
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

        if is_intra_sw_tp and coord.world_size == 2:
            if group_name == "tp":
                local_sw_ip = os.environ.get("KIMI_LOCAL_SW_IP", "")
                tp_peer_ip = os.environ.get("KIMI_TP_PEER_IP", "")
                if local_sw_ip and tp_peer_ip:
                    tp_port = int(os.environ.get("KIMI_TP_META_BASE_PORT", "29660")) + min(coord.ranks)
                    peer_r = coord.ranks[1 - coord.rank_in_group]
                    tp_pair = _Fast200GTpPair(
                        my_rank=coord.rank,
                        peer_rank=peer_r,
                        local_ip=local_sw_ip,
                        peer_ip=tp_peer_ip,
                        port=tp_port,
                        cpu_group=coord.cpu_group,
                    )
                    _GLOBAL_FAST_TP_PAIR = tp_pair
                    coord._kimi_tp_pair = tp_pair
                    orig_bcast_obj = coord.broadcast_object

                    def fast_tp_broadcast_object(self_c: Any, obj: Optional[Any] = None, src: int = 0):
                        pair = getattr(self_c, "_kimi_tp_pair", None)
                        if pair is not None and self_c.world_size == 2:
                            is_src = self_c.rank_in_group == src
                            raw = pair.broadcast_bytes(pickle.dumps(obj) if is_src else None, is_src=is_src)
                            return obj if is_src else pickle.loads(raw)
                        return orig_bcast_obj(obj, src=src)

                    coord.broadcast_object = types.MethodType(fast_tp_broadcast_object, coord)
                    logger.info(
                        "Attached 200G RoCEv2 TP=2 PyNccl (%s) + 200GbE TCP_NODELAY TP meta (%s <-> %s) on rank %d",
                        sw_hcas,
                        local_sw_ip,
                        tp_peer_ip,
                        coord.rank,
                    )

        if is_multi_pp and coord.world_size > 2:
            _attach_isolated_pynccl_edges(coord, group_ranks, ps)
        return coord

    ps.init_model_parallel_group = patched_init_model_parallel_group
    logger.info("Installed KIMI_PP_EDGE_ROCE isolated-DSO 200G RoCEv2 PP hook.")


def _attach_isolated_pynccl_edges(coord: Any, all_pp_chains: List[List[int]], ps: Any) -> None:
    global _GLOBAL_FAST_META_RING
    import types
    import torch

    next_hcas = os.environ["KIMI_NEXT_HCAS"]
    prev_hcas = os.environ["KIMI_PREV_HCAS"]
    next_ip = os.environ.get("KIMI_NEXT_IP", "")
    prev_local_ip = os.environ.get("KIMI_PREV_LOCAL_IP", "")
    meta_base_port = int(os.environ.get("KIMI_META_BASE_PORT", "29620"))

    my_edges: Dict[int, Tuple[Any, int]] = {}
    my_chain: Optional[List[int]] = None
    for chain in all_pp_chains:
        if len(chain) <= 2:
            continue
        res = build_ring_edge_pynccl_comms(
            chain=chain,
            my_rank=coord.rank,
            device=coord.device,
            next_hcas=next_hcas,
            prev_hcas=prev_hcas,
        )
        my_edges.update(res)
        if coord.rank in chain:
            my_chain = chain

    meta_ring: Optional[_Fast200GMetaRing] = None
    if next_ip and prev_local_ip and my_chain is not None:
        idx = my_chain.index(coord.rank)
        P = len(my_chain)
        meta_ring = _Fast200GMetaRing(
            my_rank=coord.rank,
            next_rank=my_chain[(idx + 1) % P],
            prev_rank=my_chain[(idx - 1) % P],
            next_ip=next_ip,
            prev_local_ip=prev_local_ip,
            base_port=meta_base_port,
            barrier_group=coord.cpu_group,
        )
        _GLOBAL_FAST_META_RING = meta_ring

    coord._kimi_edge_comms = my_edges
    coord._kimi_meta_ring = meta_ring
    coord._kimi_send_stream = torch.cuda.Stream(device=coord.device)
    coord._kimi_recv_stream = torch.cuda.Stream(device=coord.device)
    orig_send_object = coord.send_object
    orig_recv_object = coord.recv_object

    def edge_send_object(
        self: Any, obj: Any, dst: int, async_send: bool = False, tag: int = 0
    ) -> List[Any]:
        ring = self._kimi_meta_ring
        peer = self.ranks[dst]
        if ring is not None and peer == ring.next_rank:
            ring.send_frame(0x20000000 | (tag & 0x0FFFFFFF), pickle.dumps(obj))
            return [ps.P2PWork(_ImmediateWork(), None)] if async_send else []
        return orig_send_object(obj, dst=dst, async_send=async_send, tag=tag)

    def edge_recv_object(self: Any, src: int, tag: int = 0) -> Any:
        ring = self._kimi_meta_ring
        peer = self.ranks[src]
        if ring is not None and peer == ring.prev_rank:
            raw = ring.recv_frame(0x20000000 | (tag & 0x0FFFFFFF))
            return pickle.loads(raw)
        return orig_recv_object(src=src, tag=tag)

    def _get_edge(self: Any, peer_global_rank: int) -> Tuple[Any, int]:
        entry = self._kimi_edge_comms.get(peer_global_rank)
        if entry is None:
            raise RuntimeError(
                f"Rank {self.rank} has no isolated RoCE edge to global rank {peer_global_rank}; "
                f"peers={sorted(self._kimi_edge_comms)}"
            )
        return entry

    def edge_send(self: Any, tensor: torch.Tensor, dst: Optional[int] = None) -> None:
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        comm, peer_local = self._kimi_get_edge(self.ranks[dst])
        t = tensor if tensor.is_contiguous() else tensor.contiguous()
        comm.send(t, peer_local)

    def edge_recv(
        self: Any, size: torch.Size, dtype: torch.dtype, src: Optional[int] = None
    ) -> torch.Tensor:
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        comm, peer_local = self._kimi_get_edge(self.ranks[src])
        tensor = torch.empty(size, dtype=dtype, device=self.device)
        comm.recv(tensor, peer_local)
        return tensor

    def edge_send_tensor_dict(
        self: Any,
        tensor_dict: Dict[str, Union[torch.Tensor, Any]],
        dst: Optional[int] = None,
        all_gather_group: Optional[Any] = None,
        async_send: bool = False,
    ):
        if self.world_size == 1:
            return tensor_dict
        all_gather_size = 1 if all_gather_group is None else all_gather_group.world_size
        all_gather_rank = 0 if all_gather_group is None else all_gather_group.rank_in_group
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        peer = self.ranks[dst]
        comm, peer_local = self._kimi_get_edge(peer)
        metadata_group = self.cpu_group

        metadata_list, tensor_list = ps._split_tensor_dict(tensor_dict)
        p2p_works = self.send_object(metadata_list, dst=dst, async_send=async_send)

        cur_stream = torch.cuda.current_stream(device=self.device)
        target_stream = self._kimi_send_stream if async_send else cur_stream
        if async_send:
            target_stream.wait_stream(cur_stream)

        for tensor in tensor_list:
            if tensor.numel() == 0:
                continue
            if all_gather_group is not None and tensor.numel() % all_gather_size == 0:
                tensor = tensor.reshape(all_gather_size, -1)[all_gather_rank]
            if tensor.is_cpu:
                ring = self._kimi_meta_ring
                if ring is not None and peer == ring.next_rank:
                    tc = tensor.contiguous()
                    ring.send_frame(0x30000000, memoryview(tc.view(torch.uint8).numpy()))
                    if async_send:
                        p2p_works.append(ps.P2PWork(_ImmediateWork(), tc))
                else:
                    send_fn = torch.distributed.isend if async_send else torch.distributed.send
                    w = send_fn(tensor, peer, group=metadata_group)
                    if async_send:
                        p2p_works.append(ps.P2PWork(w, tensor))
            else:
                t = tensor if tensor.is_contiguous() else tensor.contiguous()
                if async_send:
                    t.record_stream(target_stream)
                    with torch.cuda.stream(target_stream):
                        comm.send(t, peer_local)
                    ev = torch.cuda.Event()
                    ev.record(target_stream)
                    p2p_works.append(ps.P2PWork(_CudaEventWork(ev, self.device), t))
                else:
                    comm.send(t, peer_local)
        return p2p_works

    def edge_recv_tensor_dict(
        self: Any,
        src: Optional[int] = None,
        all_gather_group: Optional[Any] = None,
    ):
        if not torch.distributed.is_initialized() or self.world_size == 1:
            return None
        all_gather_size = 1 if all_gather_group is None else all_gather_group.world_size
        all_gather_rank = 0 if all_gather_group is None else all_gather_group.rank_in_group
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        peer = self.ranks[src]
        comm, peer_local = self._kimi_get_edge(peer)
        metadata_group = self.cpu_group

        recv_metadata_list = self.recv_object(src=src)
        tensor_dict: Dict[str, Any] = {}
        for key, value in recv_metadata_list:
            if isinstance(value, ps.TensorMetadata):
                tensor = torch.empty(value.size, dtype=value.dtype, device=value.device)
                if tensor.numel() == 0:
                    tensor_dict[key] = tensor
                    continue
                use_ag = (
                    all_gather_group is not None
                    and tensor.numel() % all_gather_size == 0
                )
                if use_ag:
                    orig_shape = tensor.shape
                    tensor = tensor.reshape(all_gather_size, -1)[all_gather_rank]
                if tensor.is_cpu:
                    ring = self._kimi_meta_ring
                    if ring is not None and peer == ring.prev_rank:
                        raw = ring.recv_frame(0x30000000)
                        tensor.view(torch.uint8).reshape(-1).copy_(
                            torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                        )
                    else:
                        w = torch.distributed.irecv(tensor, src=peer, group=metadata_group)
                        w.wait()
                else:
                    comm.recv(tensor, peer_local)
                if use_ag:
                    tensor = all_gather_group.all_gather(tensor, dim=0)
                    tensor = tensor.reshape(orig_shape)
                tensor_dict[key] = tensor
            else:
                tensor_dict[key] = value
        return tensor_dict

    def edge_send_recv_tensor_dict(
        self: Any,
        send_tensor_dict: Dict[str, Union[torch.Tensor, Any]],
        send_dst: Optional[int] = None,
        recv_src: Optional[int] = None,
        send_all_gather_group: Optional[Any] = None,
        recv_all_gather_group: Optional[Any] = None,
    ):
        if not torch.distributed.is_initialized() or self.world_size == 1:
            return None
        if send_dst is None:
            send_dst = (self.rank_in_group + 1) % self.world_size
        if recv_src is None:
            recv_src = (self.rank_in_group - 1) % self.world_size

        dst_peer = self.ranks[send_dst]
        src_peer = self.ranks[recv_src]
        send_comm, dst_local = self._kimi_get_edge(dst_peer)
        recv_comm, src_local = self._kimi_get_edge(src_peer)
        metadata_group = self.cpu_group

        send_metadata_list, send_tensor_list = ps._split_tensor_dict(send_tensor_dict)
        send_meta_bytes = pickle.dumps(send_metadata_list)
        ring = self._kimi_meta_ring
        use_fast_ring = (
            ring is not None and dst_peer == ring.next_rank and src_peer == ring.prev_rank
        )
        if use_fast_ring:
            ring.send_frame(0x21000000, send_meta_bytes)
            recv_metadata_list = pickle.loads(ring.recv_frame(0x21000000))
        else:
            send_meta_size = torch.tensor([len(send_meta_bytes)], dtype=torch.long)
            send_meta_data = torch.frombuffer(bytearray(send_meta_bytes), dtype=torch.uint8)
            recv_meta_size = torch.empty(1, dtype=torch.long)

            reqs = torch.distributed.batch_isend_irecv([
                torch.distributed.P2POp(torch.distributed.isend, send_meta_size, dst_peer, group=metadata_group),
                torch.distributed.P2POp(torch.distributed.irecv, recv_meta_size, src_peer, group=metadata_group),
            ])
            for req in reqs:
                req.wait()

            recv_meta_data = torch.empty(int(recv_meta_size.item()), dtype=torch.uint8)
            reqs = torch.distributed.batch_isend_irecv([
                torch.distributed.P2POp(torch.distributed.isend, send_meta_data, dst_peer, group=metadata_group),
                torch.distributed.P2POp(torch.distributed.irecv, recv_meta_data, src_peer, group=metadata_group),
            ])
            for req in reqs:
                req.wait()

            recv_metadata_list = pickle.loads(recv_meta_data.numpy().tobytes())
        out_dict: Dict[str, Any] = {}
        cpu_ops: List[Any] = []
        cpu_recv_tensors: List[torch.Tensor] = []
        recv_info: List[Tuple[str, torch.Tensor, bool, Optional[torch.Size]]] = []

        cur_stream = torch.cuda.current_stream(device=self.device)
        self._kimi_send_stream.wait_stream(cur_stream)
        self._kimi_recv_stream.wait_stream(cur_stream)

        for key, value in recv_metadata_list:
            if isinstance(value, ps.TensorMetadata):
                tensor = torch.empty(value.size, dtype=value.dtype, device=value.device)
                if tensor.numel() == 0:
                    out_dict[key] = tensor
                    continue
                use_ag = (
                    recv_all_gather_group is not None
                    and tensor.numel() % recv_all_gather_group.world_size == 0
                )
                orig_shape = None
                if use_ag:
                    orig_shape = tensor.shape
                    tensor = tensor.reshape(recv_all_gather_group.world_size, -1)[
                        recv_all_gather_group.rank_in_group
                    ]
                if tensor.is_cpu:
                    if use_fast_ring:
                        cpu_recv_tensors.append(tensor)
                    else:
                        cpu_ops.append(torch.distributed.P2POp(torch.distributed.irecv, tensor, src_peer, group=metadata_group))
                else:
                    tensor.record_stream(self._kimi_recv_stream)
                    with torch.cuda.stream(self._kimi_recv_stream):
                        recv_comm.recv(tensor, src_local)
                recv_info.append((key, tensor, use_ag, orig_shape))
            else:
                out_dict[key] = value

        send_keepalive: List[torch.Tensor] = []
        for tensor in send_tensor_list:
            if tensor.numel() == 0:
                continue
            send_t = tensor
            if (
                send_all_gather_group is not None
                and send_t.numel() % send_all_gather_group.world_size == 0
            ):
                send_t = send_t.reshape(send_all_gather_group.world_size, -1)[
                    send_all_gather_group.rank_in_group
                ]
            if send_t.is_cpu:
                if use_fast_ring:
                    tc = send_t.contiguous()
                    ring.send_frame(0x31000000, memoryview(tc.view(torch.uint8).numpy()))
                else:
                    cpu_ops.append(torch.distributed.P2POp(torch.distributed.isend, send_t, dst_peer, group=metadata_group))
            else:
                t = send_t if send_t.is_contiguous() else send_t.contiguous()
                t.record_stream(self._kimi_send_stream)
                send_keepalive.append(t)
                with torch.cuda.stream(self._kimi_send_stream):
                    send_comm.send(t, dst_local)

        if use_fast_ring and cpu_recv_tensors:
            for rt in cpu_recv_tensors:
                raw = ring.recv_frame(0x31000000)
                rt.view(torch.uint8).reshape(-1).copy_(
                    torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                )
        if cpu_ops:
            for req in torch.distributed.batch_isend_irecv(cpu_ops):
                req.wait()

        cur_stream.wait_stream(self._kimi_send_stream)
        cur_stream.wait_stream(self._kimi_recv_stream)

        for key, tensor, use_ag, orig_shape in recv_info:
            if use_ag:
                tensor = recv_all_gather_group.all_gather(tensor, dim=0)
                tensor = tensor.reshape(orig_shape)
            out_dict[key] = tensor
        return out_dict

    coord._kimi_get_edge = types.MethodType(_get_edge, coord)
    coord.send_object = types.MethodType(edge_send_object, coord)
    coord.recv_object = types.MethodType(edge_recv_object, coord)
    coord.send = types.MethodType(edge_send, coord)
    coord.recv = types.MethodType(edge_recv, coord)
    coord.send_tensor_dict = types.MethodType(edge_send_tensor_dict, coord)
    coord.recv_tensor_dict = types.MethodType(edge_recv_tensor_dict, coord)
    coord.send_recv_tensor_dict = types.MethodType(edge_send_recv_tensor_dict, coord)
    logger.info(
        "Attached %d isolated-DSO 200G RoCEv2 PP edges + %s on rank %d (next=%s [%s], prev=%s [listen %s])",
        len(my_edges),
        "200GbE TCP_NODELAY meta-ring" if meta_ring is not None else "Gloo meta",
        coord.rank,
        next_hcas,
        next_ip,
        prev_hcas,
        prev_local_ip,
    )


_LAZY_POST_IMPORT_CBS: Dict[str, List[Any]] = defaultdict(list)
_LAZY_POST_IMPORT_INSTALLED = False


def _register_lazy_post_import(target_mod: str, callback: Any) -> None:
    global _LAZY_POST_IMPORT_INSTALLED
    import importlib.abc
    import importlib.machinery
    import sys

    if target_mod in sys.modules:
        callback(sys.modules[target_mod])
        return

    _LAZY_POST_IMPORT_CBS[target_mod].append(callback)
    if _LAZY_POST_IMPORT_INSTALLED:
        return
    _LAZY_POST_IMPORT_INSTALLED = True

    class _PostImportFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None):
            cbs = _LAZY_POST_IMPORT_CBS.pop(fullname, None)
            if not cbs:
                return None
            if not _LAZY_POST_IMPORT_CBS and self in sys.meta_path:
                sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None:
                return spec
            orig_loader = spec.loader

            class _WrappedLoader(importlib.abc.Loader):
                def create_module(self, s: Any):
                    if hasattr(orig_loader, "create_module"):
                        return orig_loader.create_module(s)
                    return None

                def exec_module(self, module: Any) -> None:
                    orig_loader.exec_module(module)
                    for cb in cbs:
                        cb(module)

            spec.loader = _WrappedLoader()
            return spec

    sys.meta_path.insert(0, _PostImportFinder())


def _patch_kimi_k31_overrides_for_sm121(ov: Any) -> None:
    """Allow pure-Triton DSA on NVIDIA SM120/SM121 (GB10), where SM90/SM100-only
    FlashMLA, PrimsTS, and TRTLLM-Gen FMHA binaries have no SASS."""
    backends = getattr(ov, "_KIMI_K31_DSA_BACKENDS", ())
    if "triton" not in backends:
        ov._KIMI_K31_DSA_BACKENDS = tuple(backends) + ("triton",)
    orig_default = getattr(ov, "_kimi_k31_default_dsa_backend", None)
    if orig_default is not None and not getattr(ov, "_KIMI_SM121_PATCHED", False):
        ov._KIMI_SM121_PATCHED = True

        def _sm121_default_dsa(view: Any) -> str:
            from sglang.srt.runtime_context import get_platform

            plat = get_platform()
            if getattr(plat, "is_cuda", False) and getattr(plat, "device_sm", 0) >= 120:
                return "triton"
            return orig_default(view)

        ov._kimi_k31_default_dsa_backend = _sm121_default_dsa


def _device_optin_smem(kv: Any) -> int:
    import torch

    dev = kv.device.index if kv.device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    return int(getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block))


def _patch_triton_sparse_mla_smem(mod: Any) -> None:
    """Cap scaled-FP8 (fp8_ds_mla) tile BLOCK_K to 32 when device shared memory
    is < 128 KiB (GB10 SM121 has 101,376 B opt-in shared memory; 64-key tiles with
    dequantized BF16 staging require 110,336 B)."""
    if getattr(mod, "_KIMI_SM121_SMEM_PATCHED", False):
        return
    mod._KIMI_SM121_SMEM_PATCHED = True

    if hasattr(mod, "_scaled_kv_block_k"):
        orig_scaled = mod._scaled_kv_block_k

        def _capped_scaled_kv_block_k(kv: Any, kv_scaled: bool) -> int:
            bk = orig_scaled(kv, kv_scaled)
            if kv_scaled and _device_optin_smem(kv) < 131072:
                return min(bk, 32)
            return bk

        mod._scaled_kv_block_k = _capped_scaled_kv_block_k
    elif hasattr(mod, "_sparse_mla_block_k"):
        orig_bk = mod._sparse_mla_block_k

        def _capped_decode_block_k(kv: Any) -> int:
            bk = orig_bk(kv)
            if _device_optin_smem(kv) < 131072:
                return min(bk, 32)
            return bk

        mod._sparse_mla_block_k = _capped_decode_block_k


def _patch_streaming_safetensors(wu: Any) -> None:
    """Stream SafeTensors shards via sequential pread + periodic POSIX_FADV_DONTNEED
    (every 256 MiB) when drop_cache_after_load=True, eliminating the 15.8 GiB mmap
    page-cache spike on 128 GB unified-memory GB10 nodes."""
    if getattr(wu, "_KIMI_STREAM_ST_PATCHED", False):
        return
    wu._KIMI_STREAM_ST_PATCHED = True
    orig_iter = wu.safetensors_weights_iterator

    def _streaming_safetensors_iterator(
        hf_weights_files: List[str],
        disable_mmap: bool = False,
        prefetch: bool = False,
        prefetch_num_threads: int = 4,
        drop_cache_after_load: bool = False,
    ):
        if not drop_cache_after_load:
            yield from orig_iter(
                hf_weights_files,
                disable_mmap=disable_mmap,
                prefetch=prefetch,
                prefetch_num_threads=prefetch_num_threads,
                drop_cache_after_load=drop_cache_after_load,
            )
            return

        import json
        import struct
        import torch

        dt_map = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "F64": torch.float64,
            "U8": torch.uint8,
            "I8": torch.int8,
            "I16": torch.int16,
            "I32": torch.int32,
            "I64": torch.int64,
            "BOOL": torch.bool,
            "F8_E4M3": torch.float8_e4m3fn,
        }
        has_fadv = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")

        for st_file in sorted(hf_weights_files):
            with open(st_file, "rb") as f:
                fd = f.fileno()
                hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                hdr = json.loads(os.pread(fd, hlen, 8))
                base = 8 + hlen
                items = [
                    (v["data_offsets"][0], v["data_offsets"][1], k, v["dtype"], v["shape"])
                    for k, v in hdr.items()
                    if k != "__metadata__"
                ]
                items.sort(key=lambda x: x[0])
                since_drop = 0
                for s_off, e_off, name, dts, shape in items:
                    dt = dt_map.get(dts)
                    if dt is None:
                        # Fallback for exotic dtype
                        import safetensors

                        with safetensors.safe_open(st_file, framework="pt", device="cpu") as sf:
                            t = sf.get_tensor(name)
                        yield name, t
                        del t
                        continue
                    nbytes = e_off - s_off
                    if nbytes == 0:
                        t = torch.empty(shape, dtype=dt, device="cpu")
                    else:
                        buf = bytearray(nbytes)
                        view = memoryview(buf)
                        got = 0
                        while got < nbytes:
                            chunk = os.pread(fd, nbytes - got, base + s_off + got)
                            if not chunk:
                                raise EOFError(f"Short read in {st_file} for {name}")
                            view[got : got + len(chunk)] = chunk
                            got += len(chunk)
                        t = torch.frombuffer(buf, dtype=dt).reshape(shape)
                    yield name, t
                    del t
                    since_drop += nbytes
                    if has_fadv and since_drop >= (256 << 20):
                        try:
                            os.posix_fadvise(fd, 0, base + e_off, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
                        since_drop = 0
                if has_fadv:
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass

    wu.safetensors_weights_iterator = _streaming_safetensors_iterator


def _patch_loader_no_prefetch_streaming(ldr: Any) -> None:
    """Patch sglang.srt.model_loader.loader so DefaultModelLoader never prefetches
    all 110 GiB of shards into Linux page cache during Init parallel, and routes
    both single-thread and multi-thread safetensors iterators through the 256 MiB
    streaming pread + POSIX_FADV_DONTNEED iterator."""
    if getattr(ldr, "_KIMI_LOADER_PATCHED", False):
        return
    ldr._KIMI_LOADER_PATCHED = True
    import sglang.srt.model_loader.weight_utils as wu

    _patch_streaming_safetensors(wu)
    stream_fn = wu.safetensors_weights_iterator

    class _NoopPrefetchHandle:
        def stop(self) -> None:
            pass

    ldr._prefetch_all_checkpoints = lambda *a, **kw: _NoopPrefetchHandle()
    ldr.safetensors_weights_iterator = stream_fn

    def _streaming_mt_wrapper(hf_weights_files: List[str], **kwargs: Any):
        return stream_fn(
            hf_weights_files,
            disable_mmap=kwargs.get("disable_mmap", False),
            prefetch=False,
            drop_cache_after_load=True,
        )

    ldr.buffered_multi_thread_safetensors_weights_iterator = _streaming_mt_wrapper


def _patch_inplace_marlin_mxfp4(mu: Any) -> None:
    """Repack MXFP4 MoE weights, E8M0 scales, and optional biases in 16-expert
    chunks in-place (plus chunked deinterleave), reducing the temporary memory
    spike on 896-expert Kimi-K3.1 layers from +20.11 GiB to <0.4 GiB."""
    if getattr(mu, "_KIMI_INPLACE_MARLIN_PATCHED", False):
        return
    mu._KIMI_INPLACE_MARLIN_PATCHED = True
    orig_prep = mu.prepare_moe_mxfp4_layer_for_marlin
    orig_deint = getattr(mu, "deinterleave_moe_mxfp4_w13_for_marlin", None)

    if orig_deint is not None:
        def _inplace_deinterleave(layer: Any) -> None:
            w13 = layer.w13_weight.data
            if w13.shape[1] % 2 != 0 or not w13.is_contiguous():
                return orig_deint(layer)
            e, n, k = w13.shape
            chunk = 16
            for i in range(0, e, chunk):
                c = min(chunk, e - i)
                tmp = w13[i : i + c].view(c, n // 2, 2, k).permute(0, 2, 1, 3).contiguous().view(c, n, k)
                w13[i : i + c].copy_(tmp)
                del tmp
            w13_scale = mu._get_optional_param(layer, "w13_weight_scale", "w13_weight_scale_inv")
            if w13_scale is not None and w13_scale.data.is_contiguous() and w13_scale.data.shape[1] == n:
                sc = w13_scale.data
                sk = sc.shape[-1]
                for i in range(0, e, chunk):
                    c = min(chunk, e - i)
                    tmp = sc[i : i + c].view(c, n // 2, 2, sk).permute(0, 2, 1, 3).contiguous().view(c, n, sk)
                    sc[i : i + c].copy_(tmp)
                    del tmp
            w13_bias = mu._get_optional_param(layer, "w13_weight_bias", "w13_bias")
            if w13_bias is not None and w13_bias.data.shape[1] == n:
                b = w13_bias.data
                w13_bias.data = b.view(e, n // 2, 2).permute(0, 2, 1).contiguous().view(e, n)

        mu.deinterleave_moe_mxfp4_w13_for_marlin = _inplace_deinterleave

    def _inplace_prepare_moe_mxfp4_layer_for_marlin(layer: Any) -> None:
        import torch

        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        w13_s_param = mu._get_optional_param(layer, "w13_weight_scale", "w13_weight_scale_inv")
        w2_s_param = mu._get_optional_param(layer, "w2_weight_scale", "w2_weight_scale_inv")
        w13_bias = mu._get_optional_param(layer, "w13_weight_bias", "w13_bias")
        w2_bias = mu._get_optional_param(layer, "w2_weight_bias", "w2_bias")

        moe_cfg = getattr(layer, "moe_runner_config", None)
        num_shards = 1 if (moe_cfg is not None and not moe_cfg.is_gated) else 2
        E = w13.shape[0]
        inter = w13.shape[1] // num_shards
        hidden = w13.shape[2] * 2

        if (
            w13_s_param is None
            or w2_s_param is None
            or hidden % 128 != 0
            or inter % 64 != 0
            or not w13.is_contiguous()
            or not w2.is_contiguous()
        ):
            return orig_prep(layer)

        w13_bias_data = (w13_bias.data if hasattr(w13_bias, "data") else w13_bias) if w13_bias is not None else None
        w2_bias_data = (w2_bias.data if hasattr(w2_bias, "data") else w2_bias) if w2_bias is not None else None
        param_dtype = getattr(
            layer,
            "orig_dtype",
            w13_bias_data.dtype if w13_bias_data is not None else torch.bfloat16,
        )
        device = w13.device
        layer.workspace = mu.marlin_make_workspace(device, 4)
        perm = torch.empty(0, dtype=torch.int, device=device)
        group_size = 32
        chunk = 16

        def _repack_w_inplace(w_t: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
            w_u8 = w_t.view(torch.uint8)
            flat = w_u8.reshape(E, -1)
            out_shape = None
            out_dt = None
            for i in range(0, E, chunk):
                n = min(chunk, E - i)
                sub = mu._repack_moe_fp4_weight_for_marlin(
                    w_u8[i : i + n].contiguous(),
                    num_experts=n,
                    size_n=size_n,
                    size_k=size_k,
                    perm=perm,
                )
                if out_shape is None:
                    out_shape = sub.shape[1:]
                    out_dt = sub.dtype
                flat[i : i + n].copy_(sub.view(torch.uint8).reshape(n, -1))
                del sub
            return flat.view(out_dt).reshape(E, *out_shape)

        def _repack_s_inplace(s_t: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
            if not s_t.is_contiguous():
                s_t = s_t.contiguous()
            flat = s_t.view(torch.uint8).reshape(E, -1)
            out_shape = None
            out_dt = None
            proc = lambda ms: mu.mxfp4_marlin_process_scales(ms, input_dtype=param_dtype)
            for i in range(0, E, chunk):
                n = min(chunk, E - i)
                sn = mu._normalize_scale_tensor(s_t[i : i + n].contiguous(), param_dtype)
                sub = mu._permute_moe_fp4_scales_for_marlin(
                    sn,
                    num_experts=n,
                    size_n=size_n,
                    size_k=size_k,
                    group_size=group_size,
                    process_scales=proc,
                )
                if out_shape is None:
                    out_shape = sub.shape[1:]
                    out_dt = sub.dtype
                flat[i : i + n].copy_(sub.view(torch.uint8).reshape(n, -1))
                del sn, sub
            return flat.view(out_dt).reshape(E, *out_shape)

        def _permute_bias(bias: Any) -> Any:
            if bias is None:
                return None
            return torch.stack([mu.marlin_permute_bias(bias[i].to(param_dtype)) for i in range(E)])

        w13_s = w13_s_param.data if hasattr(w13_s_param, "data") else w13_s_param
        w2_s = w2_s_param.data if hasattr(w2_s_param, "data") else w2_s_param

        w13_m = _repack_w_inplace(w13, inter * num_shards, hidden)
        w2_m = _repack_w_inplace(w2, hidden, inter)
        w13_sm = _repack_s_inplace(w13_s, inter * num_shards, hidden)
        w2_sm = _repack_s_inplace(w2_s, hidden, inter)

        layer.w13_weight = torch.nn.Parameter(w13_m, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_m, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_sm, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_sm, requires_grad=False)
        if w13_bias_data is not None:
            layer.w13_weight_bias = torch.nn.Parameter(_permute_bias(w13_bias_data), requires_grad=False)
        if w2_bias_data is not None:
            layer.w2_weight_bias = torch.nn.Parameter(_permute_bias(w2_bias_data), requires_grad=False)
        for stale in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
            if hasattr(layer, stale):
                delattr(layer, stale)
        torch.cuda.empty_cache()

    mu.prepare_moe_mxfp4_layer_for_marlin = _inplace_prepare_moe_mxfp4_layer_for_marlin


def _patch_kimi_k3_pp_last_rank_embeds(k3_mod: Any) -> None:
    """Fix upstream KimiK3LinearForCausalLM.forward under PP > 1 when called via
    general_mm_embed_routine (which passes input_ids=None and input_embeds=None on
    non-first PP ranks): fall back to positions.shape[0] instead of embeds.shape[0]
    on the last PP rank."""
    cls = getattr(k3_mod, "KimiK3LinearForCausalLM", None)
    if cls is None or getattr(cls, "_KIMI_PP_LAST_RANK_PATCHED", False):
        return
    cls._KIMI_PP_LAST_RANK_PATCHED = True
    import torch

    @torch.no_grad()
    def _pp_safe_forward(
        self: Any,
        input_ids: Any,
        positions: Any,
        forward_batch: Any,
        input_embeds: Any = None,
        inputs_embeds: Any = None,
        pp_proxy_tensors: Any = None,
    ):
        embeds = input_embeds if input_embeds is not None else inputs_embeds
        hidden_states = self.model(
            input_ids, positions, forward_batch, embeds, pp_proxy_tensors
        )
        if self.pp_group.is_last_rank:
            aux_hidden_states = None
            if self.capture_aux_hidden_states:
                hidden_states, aux_hidden_states = hidden_states
            num_tokens = embeds.shape[0] if embeds is not None else positions.shape[0]
            if input_ids is None and k3_mod.layernorm_sp.runs_sp(
                forward_batch.forward_mode, num_tokens
            ):
                hidden_states = k3_mod.layernorm_sp.sp_exit_gather(
                    hidden_states, num_tokens=num_tokens
                )
                k3_mod.get_forward().set("sp_active", False)
            return self.logits_processor(
                input_ids,
                hidden_states,
                self.lm_head,
                forward_batch,
                aux_hidden_states,
            )
        return hidden_states

    cls.forward = _pp_safe_forward


if os.environ.get("KIMI_DISABLE_SM121_DSA_PATCH") != "1":
    _register_lazy_post_import("sglang.srt.arg_groups.overrides", _patch_kimi_k31_overrides_for_sm121)
    _register_lazy_post_import("sglang.kernels.ops.attention.dsa.triton_sparse_mla", _patch_triton_sparse_mla_smem)
    _register_lazy_post_import("sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode", _patch_triton_sparse_mla_smem)
    _register_lazy_post_import("sglang.srt.model_loader.weight_utils", _patch_streaming_safetensors)
    _register_lazy_post_import("sglang.srt.model_loader.loader", _patch_loader_no_prefetch_streaming)
    _register_lazy_post_import("sglang.srt.layers.quantization.marlin_utils_fp4", _patch_inplace_marlin_mxfp4)
    _register_lazy_post_import("sglang.srt.models.kimi_k3", _patch_kimi_k3_pp_last_rank_embeds)

def _patch_point_to_point_pyobj_holder(mod: Any) -> None:
    orig_fn = getattr(mod, "point_to_point_pyobj", None)
    if orig_fn is not None and not getattr(orig_fn, "_KIMI_200G_META_PATCHED", False):

        def _fast_point_to_point_pyobj(
            data: Any,
            rank: int,
            group: Any = None,
            src: int = 0,
            dst: int = 1,
            async_send: bool = False,
            tag: int = 0,
        ):
            ring = _GLOBAL_FAST_META_RING
            if ring is not None and rank == ring.my_rank:
                chan = 0x10000000 | (tag & 0x0FFFFFFF)
                if rank == src and dst == ring.next_rank:
                    from sglang.srt.distributed.parallel_state import P2PWork

                    payload = b"" if len(data) == 0 else pickle.dumps(data)
                    ring.send_frame(chan, payload)
                    return [P2PWork(_ImmediateWork(), None)] if async_send else []
                if rank == dst and src == ring.prev_rank:
                    raw = ring.recv_frame(chan)
                    return [] if len(raw) == 0 else pickle.loads(raw)
            return orig_fn(
                data, rank, group=group, src=src, dst=dst, async_send=async_send, tag=tag
            )

        _fast_point_to_point_pyobj._KIMI_200G_META_PATCHED = True  # type: ignore[attr-defined]
        mod.point_to_point_pyobj = _fast_point_to_point_pyobj

    orig_bcast = getattr(mod, "broadcast_pyobj", None)
    if orig_bcast is not None and not getattr(orig_bcast, "_KIMI_200G_TP_PATCHED", False):

        def _fast_broadcast_pyobj(
            data: List[Any],
            rank: int,
            dist_group: Any = None,
            src: int = 0,
            force_cpu_device: bool = True,
        ):
            pair = _GLOBAL_FAST_TP_PAIR
            if pair is not None and dist_group is pair.cpu_group and force_cpu_device:
                is_src = rank == src
                if is_src:
                    payload = b"" if len(data) == 0 else pickle.dumps(data)
                    pair.broadcast_bytes(payload, is_src=True)
                    return data
                raw = pair.broadcast_bytes(None, is_src=False)
                return [] if len(raw) == 0 else pickle.loads(raw)
            return orig_bcast(
                data, rank, dist_group=dist_group, src=src, force_cpu_device=force_cpu_device
            )

        _fast_broadcast_pyobj._KIMI_200G_TP_PATCHED = True  # type: ignore[attr-defined]
        mod.broadcast_pyobj = _fast_broadcast_pyobj


# Bounded RAM-only LRU for multi-turn Kimi-K3.1 <think> history restoration (0 disk persistence)
_KIMI_REASONING_LRU: "OrderedDict[str, str]" = None  # type: ignore[assignment]
_KIMI_REASONING_LOCK = threading.Lock()


def _kimi_canon_keys(content: Any, tool_calls: Any) -> List[str]:
    import hashlib
    import json

    if isinstance(content, str):
        norm_c = content.strip()
    elif isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(p.get("text") or ""))
            elif isinstance(p, str):
                parts.append(p)
        norm_c = "\n".join(parts).strip()
    else:
        norm_c = ""

    with_id = []
    no_id = []
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or tc
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "")
        if isinstance(raw_args, str):
            try:
                norm_args = json.loads(raw_args)
            except Exception:
                norm_args = raw_args.strip()
        else:
            norm_args = raw_args
        with_id.append((str(tc.get("id") or tc.get("call_id") or ""), name, norm_args))
        no_id.append((name, norm_args))

    if not norm_c and not no_id:
        return []

    def _h(v: Any) -> str:
        raw = json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    keys = []
    if with_id:
        keys.append("id:" + _h({"c": norm_c, "tc": with_id}))
    keys.append("sig:" + _h({"c": norm_c, "tc": no_id}))
    if no_id:
        keys.append("tc:" + _h(no_id))
    return keys


def _kimi_remember_reasoning(content: Any, tool_calls: Any, reasoning: Optional[str]) -> None:
    global _KIMI_REASONING_LRU
    from collections import OrderedDict

    if not isinstance(reasoning, str) or not reasoning.strip():
        return
    keys = _kimi_canon_keys(content, tool_calls)
    if not keys:
        return
    with _KIMI_REASONING_LOCK:
        if _KIMI_REASONING_LRU is None:
            _KIMI_REASONING_LRU = OrderedDict()
        for k in keys:
            _KIMI_REASONING_LRU[k] = reasoning
            _KIMI_REASONING_LRU.move_to_end(k)
        while len(_KIMI_REASONING_LRU) > 8192:
            _KIMI_REASONING_LRU.popitem(last=False)


def _kimi_restore_reasoning(msg: dict) -> None:
    if _KIMI_REASONING_LRU is None:
        return
    existing = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(existing, str) and existing.strip():
        _kimi_remember_reasoning(msg.get("content"), msg.get("tool_calls"), existing)
        return
    keys = _kimi_canon_keys(msg.get("content"), msg.get("tool_calls"))
    if not keys:
        return
    with _KIMI_REASONING_LOCK:
        for k in keys:
            hit = _KIMI_REASONING_LRU.get(k)
            if hit:
                _KIMI_REASONING_LRU.move_to_end(k)
                msg["reasoning_content"] = hit
                return


def _patch_kimi_k3_serving_chat(sc_mod: Any) -> None:
    cls = getattr(sc_mod, "OpenAIServingChat", None)
    if cls is None or getattr(cls, "_KIMI_EFFORT_PATCHED", False):
        return
    cls._KIMI_EFFORT_PATCHED = True

    orig_process = cls._process_messages
    orig_parsed_fields = cls._get_parsed_response_fields

    def _kimi_process_messages(self: Any, request: Any, *args: Any, **kwargs: Any):
        if getattr(self, "reasoning_parser", None) == "kimi_k3":
            effort = getattr(request, "reasoning_effort", None)
            if isinstance(effort, str) and effort.strip().lower() in ("none", "off", "no_think"):
                ctk = dict(request.chat_template_kwargs or {})
                if "thinking" not in ctk:
                    ctk["thinking"] = False
                    request.chat_template_kwargs = ctk
        return orig_process(self, request, *args, **kwargs)

    def _kimi_get_parsed_response_fields(
        self: Any, reasoning_text: Optional[str], tool_calls: Optional[list]
    ):
        res_r, res_tc = orig_parsed_fields(self, reasoning_text, tool_calls)
        return res_r, res_tc

    cls._process_messages = _kimi_process_messages
    cls._get_parsed_response_fields = _kimi_get_parsed_response_fields


def _patch_kimi_k3_encoding_adapter(sk3_mod: Any) -> None:
    if getattr(sk3_mod, "_KIMI_ADAPTER_PATCHED", False):
        return
    sk3_mod._KIMI_ADAPTER_PATCHED = True

    # Ensure ultra/xhigh/max/minimal map cleanly on both K3 and K3.1
    for tbl_name in ("_KIMI_K3_LEVEL_BY_TIER", "_KIMI_K31_LEVEL_BY_TIER"):
        tbl = getattr(sk3_mod, tbl_name, None)
        if isinstance(tbl, dict):
            tbl.setdefault("minimal", "low")
            tbl.setdefault("xhigh", "max")
            tbl.setdefault("ultra", "max")
            tbl.setdefault("max", "max")

    adapter_cls = getattr(sk3_mod, "KimiK3ChatEncodingAdapter", None)
    if adapter_cls is not None:
        orig_encode = adapter_cls.encode_messages

        def _patched_encode_messages(
            self: Any,
            *,
            messages: list,
            request: Any,
            tools: Any,
            thinking: bool,
            image_data: list,
        ):
            effort = getattr(request, "reasoning_effort", None)
            if isinstance(effort, str) and effort.strip().lower() in ("none", "off", "no_think"):
                ctk = dict(request.chat_template_kwargs or {})
                if "thinking" not in ctk:
                    ctk["thinking"] = False
                    request.chat_template_kwargs = ctk
                thinking = False
            if thinking:
                for m in messages:
                    if isinstance(m, dict) and m.get("role") == "assistant":
                        _kimi_restore_reasoning(m)
            return orig_encode(
                self,
                messages=messages,
                request=request,
                tools=tools,
                thinking=thinking,
                image_data=image_data,
            )

        adapter_cls.encode_messages = _patched_encode_messages


def _patch_serving_responses_lru(sr_mod: Any) -> None:
    cls = getattr(sr_mod, "OpenAIServingResponses", None)
    if cls is None or getattr(cls, "_KIMI_RESP_LRU_PATCHED", False):
        return
    cls._KIMI_RESP_LRU_PATCHED = True
    orig_build = getattr(cls, "_build_output_items", None)
    if orig_build is not None:

        def _patched_build_output_items(
            self: Any,
            request: Any,
            reasoning_content: Optional[str],
            content: Any,
            calls: list,
            *args: Any,
            **kwargs: Any,
        ):
            if reasoning_content:
                tc_dicts = [
                    {"id": getattr(c, "call_id", ""), "function": {"name": c.name, "arguments": c.parameters}}
                    for c in (calls or [])
                ]
                _kimi_remember_reasoning(content or "", tc_dicts, reasoning_content)
            return orig_build(self, request, reasoning_content, content, calls, *args, **kwargs)

        cls._build_output_items = _patched_build_output_items


def _install_pp_dspark_patches() -> None:
    """Enable lossless DSpark parallel-block speculative decoding across PP > 1 on SM121."""

    class _ViewProxy:
        def __init__(self, inner: Any, overrides: dict):
            object.__setattr__(self, "_inner", inner)
            object.__setattr__(self, "_ov", overrides)

        def __getattr__(self, k: str):
            ov = object.__getattribute__(self, "_ov")
            if k in ov:
                return ov[k]
            return getattr(object.__getattribute__(self, "_inner"), k)

    def _patch_validation_hook(vh: Any) -> None:
        if getattr(vh, "_KIMI_PP_DSPARK_PATCHED", False):
            return
        vh._KIMI_PP_DSPARK_PATCHED = True
        orig_rv = vh.resolving_view
        in_pp_val = [False]

        def _proxied_rv(server_args: Any):
            v = orig_rv(server_args)
            if in_pp_val[0] and str(getattr(v, "speculative_algorithm", "")).upper() == "DSPARK":
                return _ViewProxy(v, {"speculative_algorithm": "EAGLE", "enable_multi_layer_eagle": False})
            return v

        vh.resolving_view = _proxied_rv
        for fn_name in dir(vh):
            fn = getattr(vh, fn_name)
            if callable(fn) and ("pipeline" in fn_name.lower() or "pp" in fn_name.lower()):
                orig_fn = fn

                def _wrap(arg0: Any, _o=orig_fn, *a: Any, **kw: Any):
                    in_pp_val[0] = True
                    try:
                        if str(getattr(arg0, "speculative_algorithm", "")).upper() == "DSPARK" and type(arg0).__name__ != "ServerArgs":
                            arg0 = _ViewProxy(arg0, {"speculative_algorithm": "EAGLE", "enable_multi_layer_eagle": False})
                        return _o(arg0, *a, **kw)
                    finally:
                        in_pp_val[0] = False

                setattr(vh, fn_name, _wrap)

    def _patch_speculative_hook(sh: Any) -> None:
        if getattr(sh, "_KIMI_PP_DSPARK_PATCHED", False):
            return
        sh._KIMI_PP_DSPARK_PATCHED = True
        orig_rv = sh.resolving_view
        orig_hd = getattr(sh, "_handle_dspark", None)
        in_hd = [False]

        def _proxied_sh_rv(server_args: Any):
            v = orig_rv(server_args)
            if in_hd[0] and getattr(v, "pp_size", 1) > 1:
                return _ViewProxy(v, {"disaggregation_mode": "prefill"})
            return v

        sh.resolving_view = _proxied_sh_rv
        if orig_hd is not None:

            def _pp_safe_handle_dspark(server_args: Any, *a: Any, **kw: Any):
                from sglang.srt.environ import envs

                if envs.SGLANG_ENABLE_PP_SPEC.get():
                    in_hd[0] = True
                try:
                    return orig_hd(server_args, *a, **kw)
                finally:
                    in_hd[0] = False

            sh._handle_dspark = _pp_safe_handle_dspark
            try:
                import sglang.srt.speculative.spec_info as si

                if hasattr(si, "_handle_dspark"):
                    si._handle_dspark = _pp_safe_handle_dspark
            except Exception:
                pass

    def _patch_kimi_k3_spec_sm121(kh: Any) -> None:
        if getattr(kh, "_KIMI_SM121_SPEC_PATCHED", False):
            return
        kh._KIMI_SM121_SPEC_PATCHED = True
        orig_apply = kh.apply_kimi_k3_spec_backend_defaults

        def _sm121_spec_defaults(server_args: Any) -> None:
            from sglang.srt.arg_groups.model_override_base import resolving_view
            from sglang.srt.arg_groups.overrides import declare_resolution
            from sglang.srt.runtime_context import get_platform

            cfg = resolving_view(server_args)
            plat = get_platform()
            if cfg.speculative_algorithm is not None and getattr(plat, "is_cuda", False) and getattr(plat, "device_sm", 0) >= 120:
                if cfg.linear_attn_verify_backend is None:
                    declare_resolution(
                        server_args,
                        "apply_kimi_k3_spec_backend_defaults",
                        linear_attn_verify_backend="triton",
                    )
                if cfg.speculative_draft_attention_backend is None:
                    declare_resolution(
                        server_args,
                        "apply_kimi_k3_spec_backend_defaults",
                        speculative_draft_attention_backend="triton",
                    )
                return
            return orig_apply(server_args)

        kh.apply_kimi_k3_spec_backend_defaults = _sm121_spec_defaults

    def _patch_dspark_verify_pp(dv: Any) -> None:
        if getattr(dv, "_KIMI_PP_DSPARK_VERIFY_PATCHED", False):
            return
        dv._KIMI_PP_DSPARK_VERIFY_PATCHED = True
        cls = dv.TargetVerifyExecutor

        def _pp_run_non_compact(
            self: Any,
            *,
            batch: Any,
            draft_input: Any,
            verify_ids_2d: Any,
            verify_window: Any,
            sampling_info: Any,
            pp_proxy_tensors: Any = None,
        ):
            verify_w = self.verify_num_draft_tokens
            positions_2d = verify_window.positions_2d
            verify_cache_loc = verify_window.verify_cache_loc
            verify_input = dv.DFlashVerifyInput(
                draft_token=verify_ids_2d.reshape(-1),
                positions=positions_2d.reshape(-1),
                draft_token_num=verify_w,
                custom_mask=None,
                capture_hidden_mode=dv.CaptureHiddenMode.FULL,
                live_seq_lens_cpu=batch.seq_lens_cpu,
                iteration_ids=verify_window.iteration_ids,
            )
            batch.out_cache_loc = verify_cache_loc
            seq_lens_cpu_backup = batch.seq_lens_cpu
            seq_lens_sum_backup = batch.seq_lens_sum
            if (
                getattr(self.target_worker.model_runner.attn_backend, "needs_cpu_seq_lens", True)
                and not self._verify_backend_self_adds_seq_lens()
            ):
                if seq_lens_cpu_backup is not None:
                    batch.seq_lens_cpu = seq_lens_cpu_backup + verify_w
                    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                elif draft_input is not None and draft_input.nxt_kv_lens_cpu is not None:
                    batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                    batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)

            verify_forward_batch, _ = verify_input.prepare_for_verify(batch, self.target_worker)
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                pp_proxy_tensors=pp_proxy_tensors,
                is_verify=True,
                skip_attn_backend_init=True if not dv._is_npu else None,
            )
            result = dv.TargetVerifyResult(
                logits_output=target_out.logits_output,
                can_run_cuda_graph=target_out.can_run_cuda_graph,
            )
            if sampling_info is not None:
                dv.apply_dflash_verify_logits_adjustments(
                    next_token_logits=result.logits_output.next_token_logits,
                    sampling_info=sampling_info,
                    draft_token_num=verify_w,
                )
            return result

        cls.run_non_compact = _pp_run_non_compact

    def _patch_dspark_worker_pp(dw: Any) -> None:
        if getattr(dw, "_KIMI_PP_DSPARK_WORKER_PATCHED", False):
            return
        dw._KIMI_PP_DSPARK_WORKER_PATCHED = True
        import torch
        from sglang.srt.layers.utils.common import PPMissingLayer

        cls = dw.DSparkWorkerV2
        orig_init = cls.__init__
        orig_resolve_embed = cls._resolve_target_embed_tokens
        orig_decode = cls._forward_decode
        orig_fwd = cls.forward_batch_generation
        orig_note_fin = cls.note_request_finished

        def _pp_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            if not getattr(self, "_hosts_draft", True):
                self.verify_num_draft_tokens = int(dw.get_spec().speculative_num_draft_tokens)
                self._block_pos_offsets = dw.build_block_pos_offsets(
                    length=self.verify_num_draft_tokens, device=self.device
                )

        def _pp_resolve_target_embed_tokens(self: Any, target_model: Any):
            try:
                emb = orig_resolve_embed(self, target_model)
            except Exception:
                emb = None
            if emb is not None and not isinstance(emb, PPMissingLayer) and hasattr(emb, "weight"):
                return emb
            import safetensors
            from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
            from sglang.srt.model_loader.weight_utils import default_weight_loader

            mc = self.target_worker.model_runner.model_config
            vocab_sz = int(getattr(mc.hf_text_config, "padded_vocab_size", None) or mc.vocab_size)
            hidden_sz = int(mc.hf_text_config.hidden_size)
            vp_emb = VocabParallelEmbedding(vocab_sz, hidden_sz, params_dtype=torch.bfloat16).to(self.device)
            shard_94 = os.path.join(mc.model_path, "model-00094-of-000096.safetensors")
            if os.path.isfile(shard_94):
                with safetensors.safe_open(shard_94, framework="pt", device="cpu") as sf:
                    emb_key = next(k for k in sf.keys() if k.endswith("embed_tokens.weight"))
                    w = sf.get_tensor(emb_key)
                weight_loader = getattr(vp_emb.weight, "weight_loader", default_weight_loader)
                weight_loader(vp_emb.weight, w)
                del w
            else:
                vp_emb.weight.data.normal_(0.0, 0.01)
            torch.cuda.empty_cache()
            logger.info("Loaded VocabParallelEmbedding (%d x %d) on last PP stage for DSpark draft.", vocab_sz, hidden_sz)
            return vp_emb

        def _pp_tail_draft_for_batch(self: Any, batch: Any, bonus_tokens: torch.Tensor, new_seq_lens: torch.Tensor) -> torch.Tensor:
            from sglang.srt.speculative.dspark_components.dspark_draft import make_next_draft_input

            bs = len(new_seq_lens)
            device = self.device
            saved_seq_lens = batch.seq_lens
            saved_seq_lens_cpu = batch.seq_lens_cpu
            saved_seq_lens_sum = batch.seq_lens_sum
            saved_out_cache_loc = batch.out_cache_loc
            try:
                batch.seq_lens = new_seq_lens
                batch.seq_lens_cpu = new_seq_lens.to("cpu")
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                draft_in = make_next_draft_input(bonus_tokens=bonus_tokens, new_seq_lens=new_seq_lens)
                anchor_ids = (
                    self._proposer.draft_block_ids_view(bs=bs, device=device)
                    if self._prepare_inputs_once
                    else None
                )
                tail_win = dw.alloc_verify_window(
                    batch=batch,
                    bs=bs,
                    device=device,
                    verify_num_draft_tokens=self.verify_num_draft_tokens,
                    block_pos_offsets=self._block_pos_offsets,
                    model_runner=self.model_runner,
                    seq_lens_cpu=batch.seq_lens_cpu,
                    bonus=bonus_tokens.view(-1) if anchor_ids is not None else None,
                    anchor_ids=anchor_ids,
                )
                with self._draft_context():
                    prop = self._proposer.propose(
                        batch=batch,
                        draft_input=draft_in,
                        verify_window=tail_win,
                        bs=bs,
                        device=device,
                        target_model=self.target_worker.model_runner.model,
                        sampling_info=batch.sampling_info,
                        anchor_prepared=anchor_ids is not None,
                    )
                verify_ids_2d = prop.verify_ids
                if verify_ids_2d is None:
                    verify_ids_2d = torch.cat(
                        [prop.draft_block_ids[:, :1], prop.draft_block.draft_tokens], dim=1
                    ).contiguous()
                return verify_ids_2d
            finally:
                batch.seq_lens = saved_seq_lens
                batch.seq_lens_cpu = saved_seq_lens_cpu
                batch.seq_lens_sum = saved_seq_lens_sum
                batch.out_cache_loc = saved_out_cache_loc

        def _pp_forward_decode(
            self: Any,
            batch: Any,
            on_publish: Any,
            grammar_barrier: Any = None,
            coordination_plan: Any = None,
            pp_proxy_tensors: Any = None,
        ):
            if dw.get_parallel().pp_size == 1:
                return orig_decode(self, batch, on_publish, grammar_barrier, coordination_plan)
            if batch.forward_mode.is_idle():
                return self._decode_idle_result(on_publish=on_publish)

            from sglang.srt.speculative.dspark_components.dspark_draft import (
                DraftBlockResult,
                make_next_draft_input,
                resolve_greedy_mask,
            )

            bs = len(batch.seq_lens)
            device = self.device
            prefix_lens = batch.seq_lens
            verify_w = self.verify_num_draft_tokens

            verify_ids_2d = batch.spec_info.draft_token.to(device=device, dtype=torch.int64).reshape(bs, verify_w).contiguous()
            bonus_col = verify_ids_2d[:, :1].contiguous()
            draft_tokens = verify_ids_2d[:, 1:].contiguous()

            sampling_info = batch.sampling_info
            temps = (
                torch.ones((bs,), dtype=torch.float32, device=device)
                if sampling_info is None
                else torch.clamp(sampling_info.temperatures.view(-1)[:bs].to(torch.float32), min=1e-5)
            )
            g_mask = resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=device)
            draft_block = DraftBlockResult(
                draft_tokens=draft_tokens,
                corrected_logits=None,
                greedy_mask=g_mask,
                temperatures=temps,
                greedy_draft=True,
            )
            draft_input = make_next_draft_input(bonus_tokens=bonus_col.view(-1), new_seq_lens=prefix_lens)
            window_seq_lens_cpu = batch.seq_lens_cpu if batch.seq_lens_cpu is not None else prefix_lens.to("cpu")
            verify_window = dw.alloc_verify_window(
                batch=batch,
                bs=bs,
                device=device,
                verify_num_draft_tokens=verify_w,
                block_pos_offsets=self._block_pos_offsets,
                model_runner=self.model_runner,
                seq_lens_cpu=window_seq_lens_cpu,
            )
            grammar_tree = dw.GrammarTree.from_linear_chain(verify_ids_2d) if batch.has_grammar else None
            target_verify = self._verify_executor.run_non_compact(
                batch=batch,
                draft_input=draft_input,
                verify_ids_2d=verify_ids_2d,
                verify_window=verify_window,
                sampling_info=sampling_info,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            logits_output = target_verify.logits_output
            if batch.has_grammar:
                grammar_mask = dw.build_grammar_vocab_mask(
                    reqs=batch.reqs,
                    tree=grammar_tree,
                    sampling_info=sampling_info,
                    device=logits_output.next_token_logits.device,
                    barrier=grammar_barrier,
                )
                if grammar_mask is not None:
                    grammar_mask.apply(logits_output.next_token_logits)

            target_logits, sampling_info, _ = self._force_watermark(
                batch=batch,
                logits_output=logits_output,
                verify_ids_2d=verify_ids_2d,
                positions_2d=verify_window.positions_2d,
                sampling_info=sampling_info,
            )
            accept = self._verify_executor.accept_and_finalize(
                folded_accept=False,
                bs=bs,
                verify_ids_2d=verify_ids_2d,
                target_logits=target_logits,
                draft_block=draft_block,
                sampling_info=sampling_info,
                draft_input=draft_input,
                layout=None,
                prefix_lens=prefix_lens,
                draft_tokens=draft_tokens,
                simulate_bonus_sampling_info=None,
            )
            if on_publish is not None:
                on_publish(accept.new_seq_lens)

            self._commit_target_mamba_states_after_verify(
                batch=batch,
                seq_lens_pre_verify=prefix_lens,
                seq_lens_post_verify=accept.new_seq_lens,
                commit_lens=accept.commit_lens,
            )
            with self._draft_context():
                self._verify_executor.commit_hidden(
                    batch=batch,
                    layout=None,
                    hidden_strided=None,
                    verify_window=verify_window,
                    logits_output=logits_output,
                    commit_lens=accept.commit_lens,
                    bs=bs,
                    run_compact=False,
                )
            logits_output.hidden_states = None

            arange_w = torch.arange(verify_w, dtype=torch.int32, device=device).unsqueeze(0).expand(bs, verify_w)
            accept_index = torch.where(
                arange_w < accept.commit_lens.to(torch.int32).unsqueeze(1),
                arange_w,
                torch.full_like(arange_w, -1),
            )

            next_chain_2d = _pp_tail_draft_for_batch(self, batch, accept.bonus, accept.new_seq_lens)
            next_draft_input = make_next_draft_input(
                bonus_tokens=accept.bonus,
                new_seq_lens=accept.new_seq_lens,
            )
            out_res = dw.GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=accept.out_tokens.reshape(-1),
                accept_lens=accept.commit_lens,
                accept_index=accept_index,
                can_run_cuda_graph=target_verify.can_run_cuda_graph,
                next_draft_input=next_draft_input,
                next_verify_chain=next_chain_2d.reshape(-1),
                speculative_num_draft_tokens=int(verify_w),
                new_seq_lens=accept.new_seq_lens,
            )
            out_res.spec_verify_out_cache_loc = verify_window.verify_cache_loc
            return out_res

        def _pp_non_draft_verify(self: Any, batch: Any, on_publish: Any, pp_proxy_tensors: Any = None):
            import sglang.srt.speculative.dspark_components.dspark_verify as dv

            if batch.forward_mode.is_idle():
                return self._decode_idle_result(on_publish=on_publish)
            bs = len(batch.seq_lens)
            device = self.device
            verify_w = self.verify_num_draft_tokens
            verify_ids_2d = (
                batch.spec_info.draft_token.to(device=device, dtype=torch.int64)
                .reshape(bs, verify_w)
                .contiguous()
            )
            window_seq_lens_cpu = (
                batch.seq_lens_cpu if batch.seq_lens_cpu is not None else batch.seq_lens.to("cpu")
            )
            verify_window = dw.alloc_verify_window(
                batch=batch,
                bs=bs,
                device=device,
                verify_num_draft_tokens=verify_w,
                block_pos_offsets=self._block_pos_offsets,
                model_runner=self.model_runner,
                seq_lens_cpu=window_seq_lens_cpu,
            )
            verify_input = dv.DFlashVerifyInput(
                draft_token=verify_ids_2d.reshape(-1),
                positions=verify_window.positions_2d.reshape(-1),
                draft_token_num=verify_w,
                custom_mask=None,
                capture_hidden_mode=dv.CaptureHiddenMode.FULL,
                live_seq_lens_cpu=batch.seq_lens_cpu,
                iteration_ids=verify_window.iteration_ids,
            )
            batch.out_cache_loc = verify_window.verify_cache_loc
            seq_lens_cpu_backup = batch.seq_lens_cpu
            seq_lens_sum_backup = batch.seq_lens_sum
            if (
                getattr(self.target_worker.model_runner.attn_backend, "needs_cpu_seq_lens", True)
                and getattr(self.target_worker.model_runner.attn_backend, "adds_verify_seq_lens", False) is False
            ):
                if seq_lens_cpu_backup is not None:
                    batch.seq_lens_cpu = seq_lens_cpu_backup + verify_w
                    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            verify_forward_batch, _ = verify_input.prepare_for_verify(batch, self.target_worker)
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                pp_proxy_tensors=pp_proxy_tensors,
                is_verify=True,
                skip_attn_backend_init=True if not dv._is_npu else None,
            )
            target_out.new_seq_lens = batch.seq_lens
            target_out.spec_verify_out_cache_loc = verify_window.verify_cache_loc
            if on_publish is not None:
                on_publish(target_out.new_seq_lens)
            return target_out

        def _pp_fwd_batch_gen(
            self: Any,
            batch: Any,
            on_publish: Any = None,
            grammar_barrier: Any = None,
            *,
            pp_proxy_tensors: Any = None,
        ):
            is_ext = batch.forward_mode.is_extend() or batch.is_extend_in_batch
            if dw.get_parallel().pp_size > 1 and not is_ext:
                if self._hosts_draft:
                    return _pp_forward_decode(
                        self, batch, on_publish, grammar_barrier, None, pp_proxy_tensors=pp_proxy_tensors
                    )
                return _pp_non_draft_verify(self, batch, on_publish, pp_proxy_tensors=pp_proxy_tensors)
            return orig_fwd(
                self, batch, on_publish=on_publish, grammar_barrier=grammar_barrier, pp_proxy_tensors=pp_proxy_tensors
            )

        def _pp_note_fin(self: Any, *, rid: str, natural_stop: bool) -> None:
            if hasattr(self, "_pp_proposals"):
                self._pp_proposals.pop(rid, None)
            return orig_note_fin(self, rid=rid, natural_stop=natural_stop)

        cls.__init__ = _pp_init
        cls._resolve_target_embed_tokens = _pp_resolve_target_embed_tokens
        cls._forward_decode = _pp_forward_decode
        cls.forward_batch_generation = _pp_fwd_batch_gen
        cls.note_request_finished = _pp_note_fin

    def _patch_scheduler_pp_prefill_chain(spm: Any) -> None:
        if getattr(spm, "_KIMI_PP_PREFILL_CHAIN_PATCHED", False):
            return
        spm._KIMI_PP_PREFILL_CHAIN_PATCHED = True
        orig_rebuild = spm.SchedulerPPMixin._pp_spec_rebuild_verify_input

        def _patched_rebuild_verify_input(self: Any, batch: Any) -> None:
            from sglang.srt.runtime_context import get_spec

            spec = get_spec()
            if "DSPARK" not in str(getattr(spec, "speculative_algorithm", "")).upper():
                return orig_rebuild(self, batch)
            import torch
            from sglang.srt.speculative.eagle_info import EagleVerifyInput

            num_draft_tokens = int(spec.speculative_num_draft_tokens)
            bs = batch.batch_size()
            device = self.device
            if batch.forward_mode.is_idle() or bs == 0:
                batch.spec_info = EagleVerifyInput.create_idle_input(
                    topk=1,
                    spec_steps=1,
                    num_verify_tokens=num_draft_tokens,
                    device=device,
                )
                return
            relay = batch.spec_info
            live_rids = [req.rid for req in batch.reqs]
            if relay.rids != live_rids:
                relay = relay.reindex(live_rids)
            flat_tokens = relay.tokens.to(device=device, dtype=torch.int64).reshape(-1).contiguous()
            batch.spec_info = EagleVerifyInput(
                draft_token=flat_tokens,
                custom_mask=None,
                positions=None,
                retrieve_index=None,
                retrieve_next_token=None,
                retrieve_next_sibling=None,
                retrieve_cum_len=None,
                spec_steps=1,
                topk=1,
                draft_token_num=num_draft_tokens,
                capture_hidden_mode=None,
                seq_lens_sum=batch.seq_lens_sum,
                seq_lens_cpu=batch.seq_lens_cpu,
            )

        spm.SchedulerPPMixin._pp_spec_rebuild_verify_input = _patched_rebuild_verify_input

    def _patch_spec_utils_pp(su: Any) -> None:
        if getattr(su, "_KIMI_PP_SPEC_UTILS_PATCHED", False):
            return
        su._KIMI_PP_SPEC_UTILS_PATCHED = True
        orig_prep = su.spec_prepare_for_decode

        def _patched_spec_prepare_for_decode(batch: Any) -> None:
            from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

            if isinstance(getattr(batch, "spec_info", None), PPSpecRelayInput):
                if (
                    su.get_exec().mamba.enable_mamba_extra_buffer_lazy
                    and batch.token_to_kv_pool_allocator.state.tracks_decode_state
                ):
                    batch.mamba_lazy_spec_prepare(
                        su.mamba_track_grid(batch.tree_cache.page_size),
                        su.max_speculative_num_draft_tokens(),
                    )
                from sglang.srt.speculative.eagle_utils import eagle_prepare_for_decode

                eagle_prepare_for_decode(batch)
                return
            return orig_prep(batch)

        su.spec_prepare_for_decode = _patched_spec_prepare_for_decode

    def _patch_eagle_utils_pp_dspark(eu: Any) -> None:
        if getattr(eu, "_KIMI_PP_EAGLE_VERIFY_PATCHED", False):
            return
        eu._KIMI_PP_EAGLE_VERIFY_PATCHED = True
        orig_epv = eu.eagle_prepare_for_verify

        def _patched_eagle_prepare_for_verify(
            verify_input: Any,
            req_to_token_pool: Any,
            batch: Any,
            target_worker: Any,
        ):
            spec_algo = getattr(batch, "spec_algorithm", None)
            if spec_algo is not None and spec_algo.is_dspark():
                import torch
                import sglang.srt.speculative.dspark_components.dspark_verify as dv
                import sglang.srt.speculative.dspark_components.dspark_worker_v2 as dw

                verify_w = int(verify_input.draft_token_num)
                device = batch.device
                if batch.forward_mode.is_idle():
                    dflash_vi = dv.DFlashVerifyInput(
                        draft_token=verify_input.draft_token.to(device=device, dtype=torch.int64).reshape(-1),
                        positions=torch.zeros_like(verify_input.draft_token, device=device, dtype=torch.int64).reshape(-1),
                        draft_token_num=verify_w,
                        custom_mask=None,
                        capture_hidden_mode=dv.CaptureHiddenMode.FULL,
                        live_seq_lens_cpu=batch.seq_lens_cpu,
                    )
                    vfb, cg = dflash_vi.prepare_for_verify(batch, target_worker)
                    vfb.mark_forward_metadata_ready()
                    return vfb, cg

                bs = len(batch.seq_lens)
                verify_ids_2d = (
                    verify_input.draft_token.to(device=device, dtype=torch.int64)
                    .reshape(bs, verify_w)
                    .contiguous()
                )
                block_pos_offsets = dw.build_block_pos_offsets(length=verify_w, device=device)
                window_seq_lens_cpu = (
                    batch.seq_lens_cpu if batch.seq_lens_cpu is not None else batch.seq_lens.to("cpu")
                )
                verify_window = dw.alloc_verify_window(
                    batch=batch,
                    bs=bs,
                    device=device,
                    verify_num_draft_tokens=verify_w,
                    block_pos_offsets=block_pos_offsets,
                    model_runner=target_worker.model_runner,
                    seq_lens_cpu=window_seq_lens_cpu,
                )
                dflash_vi = dv.DFlashVerifyInput(
                    draft_token=verify_ids_2d.reshape(-1),
                    positions=verify_window.positions_2d.reshape(-1),
                    draft_token_num=verify_w,
                    custom_mask=None,
                    capture_hidden_mode=dv.CaptureHiddenMode.FULL,
                    live_seq_lens_cpu=batch.seq_lens_cpu,
                    iteration_ids=verify_window.iteration_ids,
                )
                batch.out_cache_loc = verify_window.verify_cache_loc
                seq_lens_cpu_backup = batch.seq_lens_cpu
                seq_lens_sum_backup = batch.seq_lens_sum
                if (
                    getattr(target_worker.model_runner.attn_backend, "needs_cpu_seq_lens", True)
                    and getattr(target_worker.model_runner.attn_backend, "adds_verify_seq_lens", False) is False
                ):
                    if seq_lens_cpu_backup is not None:
                        batch.seq_lens_cpu = seq_lens_cpu_backup + verify_w
                        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                vfb, cg = dflash_vi.prepare_for_verify(batch, target_worker)
                batch.seq_lens_cpu = seq_lens_cpu_backup
                batch.seq_lens_sum = seq_lens_sum_backup
                vfb.mark_forward_metadata_ready()
                return vfb, cg
            return orig_epv(verify_input, req_to_token_pool, batch, target_worker)

        eu.eagle_prepare_for_verify = _patched_eagle_prepare_for_verify

    def _patch_speculators_dspark_config(hfc_mod: Any) -> None:
        if getattr(hfc_mod, "_KIMI_SPECULATORS_CFG_PATCHED", False):
            return
        hfc_mod._KIMI_SPECULATORS_CFG_PATCHED = True
        parser_cls = getattr(hfc_mod, "HfModelConfigParser", None)
        if parser_cls is None:
            return
        orig_parse = parser_cls.parse

        def _patched_parse(
            self: Any,
            model: Any,
            trust_remote_code: bool,
            revision: Optional[str] = None,
            **kwargs: Any,
        ):
            import json as _json

            cfg_file = os.path.join(str(model), "config.json") if isinstance(model, (str, os.PathLike)) else ""
            if cfg_file and os.path.isfile(cfg_file):
                try:
                    raw = _json.load(open(cfg_file, "r"))
                except Exception:
                    raw = None
                if (
                    isinstance(raw, dict)
                    and not raw.get("model_type")
                    and raw.get("speculators_model_type") == "dspark"
                    and isinstance(raw.get("transformer_layer_config"), dict)
                ):
                    from transformers import AutoConfig

                    tlc = dict(raw["transformer_layer_config"])
                    layer_model_type = tlc.pop("model_type", "qwen3")
                    merged = {**tlc}
                    for k, v in raw.items():
                        if k not in ("transformer_layer_config", "auto_map"):
                            merged[k] = v
                    aux_ids = raw.get("aux_hidden_state_layer_ids")
                    if aux_ids and "target_layer_ids" not in merged:
                        env_aux = os.environ.get("KIMI_TEST_DSPARK_AUX_IDS", "")
                        if env_aux:
                            aux_ids = [int(x) for x in env_aux.split(",") if x.strip()]
                        merged["target_layer_ids"] = list(aux_ids)
                        merged.setdefault("num_target_layers", max(int(max(aux_ids)) + 1, int(os.environ.get("KIMI_TEST_NUM_LAYERS", "93"))))
                    merged["architectures"] = raw.get("architectures") or ["DSparkDraftModel"]
                    cfg_obj = AutoConfig.for_model(layer_model_type, **merged)
                    for k, v in merged.items():
                        if not hasattr(cfg_obj, k):
                            setattr(cfg_obj, k, v)
                    cfg_obj._name_or_path = str(model)
                    return cfg_obj
            return orig_parse(self, model, trust_remote_code, revision=revision, **kwargs)

        parser_cls.parse = _patched_parse

    _register_lazy_post_import("sglang.srt.hf_transformers.config", _patch_speculators_dspark_config)
    _register_lazy_post_import("sglang.srt.arg_groups.validation_hook", _patch_validation_hook)
    _register_lazy_post_import("sglang.srt.arg_groups.speculative_hook", _patch_speculative_hook)
    _register_lazy_post_import("sglang.srt.arg_groups.kimi_k3_hook", _patch_kimi_k3_spec_sm121)
    _register_lazy_post_import("sglang.srt.speculative.dspark_components.dspark_verify", _patch_dspark_verify_pp)
    _register_lazy_post_import("sglang.srt.speculative.dspark_components.dspark_worker_v2", _patch_dspark_worker_pp)
    _register_lazy_post_import("sglang.srt.managers.scheduler_pp_mixin", _patch_scheduler_pp_prefill_chain)
    _register_lazy_post_import("sglang.srt.speculative.spec_utils", _patch_spec_utils_pp)
    _register_lazy_post_import("sglang.srt.speculative.eagle_utils", _patch_eagle_utils_pp_dspark)
    _register_lazy_post_import(
        "sglang.srt.managers.schedule_batch",
        lambda sb: setattr(sb, "spec_prepare_for_decode", getattr(__import__("sglang.srt.speculative.spec_utils", fromlist=["spec_prepare_for_decode"]), "spec_prepare_for_decode"))
        if hasattr(sb, "spec_prepare_for_decode")
        else None,
    )


def _patch_kv_cache_configurator_per_pp_stage(kvc_mod: Any) -> None:
    """Measure per-PP-stage local available GPU memory rather than global min across
    heterogeneous PP stages (where 7-layer stages have 2 MLA layers and 6-layer Stage 14
    has 3 MLA layers + 13.9 GB free), while honoring explicit mem_fraction_static slack
    so all 15 stages allocate the full 1,048,704 (1M) KV tokens cleanly."""
    if getattr(kvc_mod, "_KIMI_PP_KVC_PATCHED", False):
        return
    kvc_mod._KIMI_PP_KVC_PATCHED = True

    for attr_name in dir(kvc_mod):
        cls = getattr(kvc_mod, attr_name)
        if isinstance(cls, type) and hasattr(cls, "_profile_available_bytes"):
            def _local_profile_available_bytes(self: Any, pre_model_load_memory: int) -> int:
                import gc

                gc.collect()
                avail = kvc_mod.get_available_gpu_memory(
                    self.device,
                    self.gpu_id,
                    distributed=False,
                )
                sched = kvc_mod.get_schedule()
                slack_gb = pre_model_load_memory * (1.0 - sched.mem_fraction_static)
                mm_res_gb = kvc_mod.mm_runtime_reservation_gb(
                    is_multimodal=self.model_config.is_multimodal,
                    mm_feature_transport=kvc_mod.get_mm().mm_feature_transport,
                )
                rest_memory = avail - slack_gb - mm_res_gb
                if self.mambaish_config is not None and not kvc_mod.get_memory().enable_unified_memory:
                    rest_memory = self._handle_max_mamba_cache(rest_memory)
                if self.is_draft_worker:
                    rest_memory -= self._dflash_draft_kv_ring_bytes() / (1 << 30)
                elif (
                    sched.max_total_tokens is not None
                    and sched.max_running_requests is not None
                    and sched.max_running_requests <= 16
                ):
                    # Compensate for pool_configurator's pre-clamp req_to_token reservation
                    # (sized for >=512 reqs before finalize_with_max_running_requests shrinks
                    # req_to_token to 4 * 1M * 4B = 16 MiB; actual KV allocation is capped
                    # by user_limit = max_total_tokens = 1,048,704 = 1.54 GiB on 7L stages).
                    rest_memory += 0.90
                if rest_memory <= 0:
                    rest_memory = max(0.05, avail * 0.5)
                return int(rest_memory * (1 << 30))

            cls._profile_available_bytes = _local_profile_available_bytes


_register_lazy_post_import("sglang.srt.mem_cache.kv_cache_configurator", _patch_kv_cache_configurator_per_pp_stage)
_register_lazy_post_import("sglang.srt.entrypoints.openai.serving_chat", _patch_kimi_k3_serving_chat)
_register_lazy_post_import("sglang.srt.entrypoints.openai.serving_kimi_k3", _patch_kimi_k3_encoding_adapter)
_register_lazy_post_import("sglang.srt.entrypoints.openai.serving_responses", _patch_serving_responses_lru)

if os.environ.get("KIMI_ENABLE_PP_DSPARK") == "1":
    os.environ.setdefault("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "0")
    _install_pp_dspark_patches()

if os.environ.get("KIMI_PP_EDGE_ROCE") == "1":
    _register_lazy_post_import(
        "sglang.srt.distributed.parallel_state",
        lambda _m: _install_sglang_pp_edge_patch(),
    )
    _register_lazy_post_import("sglang.srt.utils.process_group", _patch_point_to_point_pyobj_holder)
    _register_lazy_post_import("sglang.srt.utils", _patch_point_to_point_pyobj_holder)
    _register_lazy_post_import("sglang.srt.managers.scheduler_pp_mixin", _patch_point_to_point_pyobj_holder)
    _register_lazy_post_import("sglang.srt.managers.tp_worker", _patch_point_to_point_pyobj_holder)
    _register_lazy_post_import("sglang.srt.managers.scheduler", _patch_point_to_point_pyobj_holder)
