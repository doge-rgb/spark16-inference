// CUDA-graph-compatible 16-rank RoCEv2 libibverbs RC collectives & fused kernels on two 8-port
// 200 GbE switches plus 7 or 8 dedicated 200 GbE cross-island direct links (Blackwell GB10 sm_121).
//
// Operations:
//   - mode == 1 (SCATTER + PAIR + COLLECT): 16-rank deterministic FP32 tree AllReduce.
//     Supports zero-copy in-place execution (out == x).
//   - mode == 0 (GATHER): 8-rank intra-switch AllGather.
//   - mode == 2 (PAIR_LOCAL): 2-rank intra-switch AllGather between (pos, pos ^ 1), ordered by
//     (tp_rank & 1) == 0 first and (tp_rank & 1) == 1 second, assembling [M, 2 * cols] directly.
//   - mode == 3 (ALLGATHER_16_STACKED, LANES == 8): 2-hop 16-rank AllGather (1-hop cross-island
//     PAIR_AG16 from m->full + 1-hop intra-switch GATHER) with negotiated ConnectX-7 IBV_SEND_INLINE
//     for <= 288 B payloads, reordered directly into TP rank order [0..15] as [16 * rows, cols].
//   - c16_pair_wo_a (PAIR_LOCAL + fused SM121 warp-coalesced wo_a GEMV/small-batch GEMM for 1 <= M <= 8):
//     Eliminates unpack_pair_interleaved, the [M, 4096] HBM round-trip, and cuBLAS dispatch overhead.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <infiniband/verbs.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <stdexcept>
#include <string>
#include <sys/random.h>
#include <unistd.h>

namespace ds16 {
constexpr unsigned CAP = 98304;       // 64 rows * 1536 B/stripe (covers width=5120 up to M=76, width=6144 up to M=64)
constexpr unsigned PAIR_CAP = 262144; // up to M=64 rows * 2048 BF16 (4096 B/row = 256 KiB) for 2-rank intra-switch wo_a
constexpr int N = 8, LINK = 8, WIDTH = 9;
#ifndef C16_DIRECT_LANES
#define C16_DIRECT_LANES 8
#endif
constexpr unsigned LANES = C16_DIRECT_LANES;
static_assert(LANES == 7 || LANES == 8, "invalid direct link count");

enum Op : unsigned { SCATTER = 1, PAIR = 2, COLLECT = 3, GATHER = 4, PAIR_LOCAL = 5, PAIR_AG16 = 6 };

struct alignas(128) Request { unsigned seq, op, bytes; };
struct alignas(128) Response { unsigned done, err, bank; };
struct alignas(128) Staging {
    Request req;
    Response ack;
    alignas(128) unsigned rank_to_slot[16];
    alignas(128) char full[N * CAP];
    alignas(128) char part[CAP];
    alignas(128) char incoming[2][WIDTH][CAP];
    alignas(128) char pair_out[PAIR_CAP];
    alignas(128) char pair_in[2][PAIR_CAP];
};

struct Address {
    unsigned qpn, psn;
    ibv_gid gid;
};
struct Endpoint {
    Address peers[WIDTH];
    Address pair_qp;
    unsigned pos, group, rails, half, tp_rank, pad;
};
static_assert(sizeof(Address) == 24, "unexpected GID ABI");

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string(what) + " errno=" + std::to_string(errno));
}
static void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Port {
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    ibv_mr* mr = nullptr;
    ibv_gid gid{};
    void open(ibv_device** devices, const char* name, Staging* host) {
        for (auto d = devices; *d; ++d) {
            if (!strcmp(ibv_get_device_name(*d), name)) {
                ctx = ibv_open_device(*d);
                break;
            }
        }
        check(ctx, "open HCA");
        ibv_port_attr attr{};
        check(!ibv_query_port(ctx, 1, &attr) && attr.state == IBV_PORT_ACTIVE &&
              attr.link_layer == IBV_LINK_LAYER_ETHERNET && attr.active_mtu >= IBV_MTU_1024, "port");
        check(!ibv_query_gid(ctx, 1, 3, &gid) && gid.global.interface_id, "IPv4 RoCE GID");
        pd = ibv_alloc_pd(ctx); check(pd, "allocate PD");
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0); check(cq, "create CQ");
        mr = ibv_reg_mr(pd, host, sizeof(*host), IBV_ACCESS_LOCAL_WRITE);
        check(mr, "register local buffer");
    }
    void close() {
        if (mr) ibv_dereg_mr(mr);
        if (cq) ibv_destroy_cq(cq);
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }
};

struct Peer {
    Port* port = nullptr;
    ibv_qp* qp = nullptr;
    uint64_t calls = 0, rx_count = 0;
    bool has_sent = false;
    bool pending[2] = {};
    unsigned tags[2] = {}, lengths[2] = {};
    unsigned my_psn = 0;
    unsigned id = 0;
    unsigned inline_cap = 0;
    bool is_pair_local = false;

    void init(Port* p, unsigned idx, Address& out, bool pair_mode = false) {
        id = idx; port = p; is_pair_local = pair_mode;
        for (unsigned req_inl : {288u, 128u, 0u}) {
            ibv_qp_init_attr config{};
            config.send_cq = p->cq; config.recv_cq = p->cq; config.qp_type = IBV_QPT_RC;
            config.cap.max_send_wr = 16; config.cap.max_recv_wr = 16;
            config.cap.max_send_sge = 1; config.cap.max_recv_sge = 1;
            config.cap.max_inline_data = req_inl;
            qp = ibv_create_qp(p->pd, &config);
            if (qp) {
                inline_cap = config.cap.max_inline_data;
                break;
            }
        }
        check(qp, "create QP");
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT; attr.port_num = 1; attr.pkey_index = 0; attr.qp_access_flags = 0;
        check(!ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS), "QP INIT");
        check(getrandom(&my_psn, sizeof(my_psn), 0) == sizeof(my_psn), "PSN");
        my_psn &= 0xffffff;
        out = {qp->qp_num, my_psn, p->gid};
    }
    void receive(Staging* h, unsigned bank) {
        uintptr_t addr = is_pair_local ? (uintptr_t)h->pair_in[bank] : (uintptr_t)h->incoming[bank][id];
        unsigned cap = is_pair_local ? PAIR_CAP : CAP;
        ibv_sge dest{addr, cap, port->mr->lkey};
        ibv_recv_wr wr{}, *bad = nullptr;
        wr.wr_id = id + (bank << 8); wr.sg_list = &dest; wr.num_sge = 1;
        check(!ibv_post_recv(qp, &wr, &bad), "post receive");
    }
    void connect(const Address& remote, Staging* h) {
        check(remote.qpn != 0 && remote.gid.global.interface_id != 0, "invalid peer");
        receive(h, 0); receive(h, 1);
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_RTR; a.path_mtu = IBV_MTU_1024;
        a.dest_qp_num = remote.qpn; a.rq_psn = remote.psn;
        a.max_dest_rd_atomic = 0; a.min_rnr_timer = 2;
        a.ah_attr.is_global = 1; a.ah_attr.port_num = 1;
        a.ah_attr.grh.dgid = remote.gid; a.ah_attr.grh.sgid_index = 3; a.ah_attr.grh.hop_limit = 1;
        check(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER), "QP RTR");
        a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 18; a.retry_cnt = 6; a.rnr_retry = 6;
        a.sq_psn = my_psn; a.max_rd_atomic = 0;
        check(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC), "QP RTS");
    }
    void send_now(void* buf, unsigned bytes, unsigned tag) {
        ++calls;
        ibv_sge src{(uintptr_t)buf, bytes, port->mr->lkey};
        ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id = id; wr.opcode = IBV_WR_SEND_WITH_IMM; wr.imm_data = tag;
        wr.sg_list = &src; wr.num_sge = 1;
        wr.send_flags = IBV_SEND_SIGNALED | ((bytes <= inline_cap) ? IBV_SEND_INLINE : 0);
        check(!ibv_post_send(qp, &wr, &bad), "post send");
    }
};

constexpr int PAIR_ID = 9;
constexpr int TOTAL_PEERS = 10;

struct Worker {
    Port ports[3];
    Peer peers[TOTAL_PEERS];
    unsigned pos = 0, nrail = 0, group = 0, half = 0, tp_rank = 0;
    Staging* host = nullptr;
    Staging* gpu = nullptr;
    std::atomic<bool> stop{false};
    std::thread proxy;
    bool mapped = false;
    using Clock = std::chrono::steady_clock;

    void init(unsigned local, unsigned island, unsigned tp_half, unsigned rank, const char* h0, const char* h1, const char* bridge, Endpoint& out) {
        check(local < N && island < 2 && tp_half < 2 && rank < 16, "island slot");
        check((local < LANES) == bool(bridge && *bridge), "bridge placement");
        pos = local; group = island; half = tp_half; tp_rank = rank; nrail = (h1 && *h1) ? 2 : 1;
        check(!posix_memalign((void**)&host, 65536, sizeof(Staging)), "staging allocation");
        std::memset(host, 0, sizeof(Staging));
        cuda_check(cudaHostRegister(host, sizeof(Staging), cudaHostRegisterMapped));
        mapped = true;
        cuda_check(cudaHostGetDevicePointer((void**)&gpu, host, 0));
        int count = 0;
        auto devs = ibv_get_device_list(&count); check(devs && count > 0, "HCA list");
        try {
            ports[0].open(devs, h0, host);
            if (nrail > 1) ports[1].open(devs, h1, host);
            if (pos < LANES) ports[2].open(devs, bridge, host);
        } catch (...) { ibv_free_device_list(devs); throw; }
        ibv_free_device_list(devs);
        out = {}; out.pos = pos; out.group = island; out.rails = nrail; out.half = half; out.tp_rank = rank;
        for (unsigned p = 0; p < N; p++) if (p != pos)
            peers[p].init(&ports[(p + pos) % nrail], p, out.peers[p]);
        if (pos < LANES) peers[LINK].init(&ports[2], LINK, out.peers[LINK]);
        peers[PAIR_ID].init(&ports[0], PAIR_ID, out.pair_qp, true);
    }

    void start(const Endpoint* list) {
        unsigned seen_mask = 0;
        for (unsigned slot = 0; slot < 16; slot++) {
            unsigned r = list[slot].tp_rank;
            check(r < 16 && !(seen_mask & (1u << r)), "duplicate tp_rank in endpoint list");
            check(list[slot].group == (slot >> 3) && list[slot].pos == (slot & 7u), "endpoint slot order");
            seen_mask |= (1u << r);
            host->rank_to_slot[r] = slot;
        }
        check(seen_mask == 0xffffu, "incomplete tp_rank map");

        for (unsigned p = 0; p < N; p++) if (p != pos) {
            auto& dst = list[group * N + p];
            check(dst.pos == p && dst.group == group && dst.rails == nrail, "local peer mismatch");
            peers[p].connect(dst.peers[pos], host);
        }
        if (pos < LANES) {
            auto& dst = list[(1 - group) * N + pos];
            check(dst.pos == pos && dst.group != group, "direct peer mismatch");
            peers[LINK].connect(dst.peers[LINK], host);
        }
        auto& sib = list[group * N + (pos ^ 1u)];
        check(sib.pos == (pos ^ 1u) && sib.group == group && sib.half == (half ^ 1u), "sibling half mismatch");
        check((sib.tp_rank ^ 1u) == tp_rank, "sibling must be exact {2g, 2g+1} TP pair");
        peers[PAIR_ID].connect(sib.pair_qp, host);
        proxy = std::thread([this]{ this->serve(); });
    }

    int poll(Port& port, unsigned bank, unsigned& awaiting, unsigned& sending) {
        ibv_wc wc[16];
        int n = ibv_poll_cq(port.cq, 16, wc); check(n >= 0, "poll completion");
        for (int i = 0; i < n; i++) {
            const auto& w = wc[i];
            if (w.status != IBV_WC_SUCCESS) throw std::runtime_error(ibv_wc_status_str(w.status));
            unsigned p = w.wr_id & 255u, b = w.wr_id >> 8;
            check(p < TOTAL_PEERS && b < 2 && peers[p].port == &port, "completion peer");
            auto& peer = peers[p];
            if (w.opcode == IBV_WC_RECV) {
                check((w.wc_flags & IBV_WC_WITH_IMM) && b == unsigned(peer.rx_count & 1ULL) && !peer.pending[b], "receive order");
                peer.pending[b] = true; ++peer.rx_count;
                peer.tags[b] = w.imm_data;
                peer.lengths[b] = w.byte_len;
                if (b == bank) awaiting &= ~(1u << p);
            } else {
                check(w.opcode == IBV_WC_SEND && (sending & (1u << p)), "send completion");
                sending &= ~(1u << p);
            }
        }
        return n;
    }

    void exchange(unsigned seq) {
        const unsigned op = host->req.op, bytes = host->req.bytes;
        const bool is_pair2 = (op == PAIR_LOCAL);
        const unsigned limit = is_pair2 ? PAIR_CAP : CAP;
        check(op >= SCATTER && op <= PAIR_AG16 && bytes && bytes <= limit && (bytes % 16) == 0, "collective shape");
        const unsigned tag = (seq << 3) | op;
        const bool direct = (op == PAIR || op == PAIR_AG16);
        if (direct && pos >= LANES) return;

        unsigned first_id = is_pair2 ? PAIR_ID : (direct ? LINK : ((pos + 1) % N));
        const unsigned bank = unsigned(peers[first_id].calls & 1ULL);
        unsigned sending = 0, awaiting = 0;

        if (is_pair2) {
            auto& peer = peers[PAIR_ID];
            check(unsigned(peer.calls & 1ULL) == bank, "pair bank");
            if (peer.has_sent) peer.receive(host, bank ^ 1u);
            peer.has_sent = true;
            peer.send_now(host->pair_out, bytes, tag);
            sending |= (1u << PAIR_ID);
            if (!peer.pending[bank]) awaiting |= (1u << PAIR_ID);
        } else {
            for (unsigned i = 1; i <= (direct ? 1u : N - 1u); i++) {
                auto& peer = peers[direct ? LINK : ((pos + i) % N)];
                check(unsigned(peer.calls & 1ULL) == bank, "exchange bank");
                if (peer.has_sent) peer.receive(host, bank ^ 1u);
                peer.has_sent = true;
            }
            for (unsigned i = 1; i <= (direct ? 1u : N - 1u); i++) {
                const unsigned p = direct ? LINK : ((pos + i) % N);
                auto& peer = peers[p];
                const bool marker = (op == SCATTER && p >= LANES) || (op == COLLECT && pos >= LANES);
                char* src = (op == GATHER) ? host->full
                          : (op == SCATTER) ? (host->full + p * bytes)
                          : (op == PAIR_AG16) ? (host->full + group * bytes)
                          : host->part;
                if (marker) src = host->full + (N - 1) * CAP;
                peer.send_now(src, marker ? 16 : bytes, tag);
                sending |= (1u << p);
                if (!peer.pending[bank]) awaiting |= (1u << p);
            }
        }

        auto deadline = Clock::now() + std::chrono::seconds(45);
        unsigned loops = 0;
        const bool early = (op == SCATTER);
        while (awaiting || (!early && sending)) {
            if (direct) poll(ports[2], bank, awaiting, sending);
            else if (is_pair2) poll(ports[0], bank, awaiting, sending);
            else {
                poll(ports[0], bank, awaiting, sending);
                if (nrail == 2) poll(ports[1], bank, awaiting, sending);
            }
            if ((++loops & 4095u) == 0) check(!stop.load() && Clock::now() < deadline, "peer timeout");
        }
        if (is_pair2) {
            auto& peer = peers[PAIR_ID];
            check(peer.pending[bank] && peer.tags[bank] == tag && peer.lengths[bank] == bytes, "pair2 sequence/size");
            peer.pending[bank] = false;
        } else {
            for (unsigned p = direct ? unsigned(LINK) : 0u; p < (direct ? unsigned(WIDTH) : unsigned(N)); p++) if (p != pos) {
                auto& peer = peers[p];
                bool marker = (op == SCATTER && pos >= LANES) || (op == COLLECT && p >= LANES);
                check(peer.pending[bank] && peer.tags[bank] == tag && peer.lengths[bank] == (marker ? 16 : bytes),
                      "collective sequence/size");
                peer.pending[bank] = false;
            }
        }
        host->ack.bank = bank;
        if (sending) {
            check(early && !direct && !is_pair2, "invalid late send");
            __atomic_store_n(&host->ack.done, seq, __ATOMIC_RELEASE);
            while (sending) {
                poll(ports[0], bank, awaiting, sending);
                if (nrail == 2) poll(ports[1], bank, awaiting, sending);
                if ((++loops & 4095u) == 0) check(Clock::now() < deadline, "late send timeout");
            }
        }
    }

    void serve() {
        unsigned seq = 0, loops = 0;
        auto last = Clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            unsigned request = __atomic_load_n(&host->req.seq, __ATOMIC_ACQUIRE);
            if (request == seq) {
                if ((++loops & 255u) == 0) {
                    auto idle = Clock::now() - last;
                    if (idle > std::chrono::milliseconds(120))
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    else if (idle > std::chrono::milliseconds(4))
                        std::this_thread::sleep_for(std::chrono::microseconds(60));
                }
                continue;
            }
            try {
                check(request == seq + 1, "non-serial dispatch");
                exchange(request);
            } catch (const std::exception& e) {
                fprintf(stderr, "transport failed group=%u slot=%u seq=%u %s\n", group, pos, request, e.what());
                __atomic_store_n(&host->ack.err, 1, __ATOMIC_RELEASE);
                return;
            }
            seq = request;
            __atomic_store_n(&host->ack.done, seq, __ATOMIC_RELEASE);
            last = Clock::now();
        }
    }

    ~Worker() {
        stop.store(true);
        if (proxy.joinable()) proxy.join();
        for (auto& p : peers) if (p.qp) ibv_destroy_qp(p.qp);
        for (auto& p : ports) p.close();
        if (mapped) cudaHostUnregister(host);
        if (host) free(host);
    }
};

__device__ __forceinline__ unsigned acquire(unsigned* ptr) {
    unsigned out;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
    return out;
}
__device__ __forceinline__ void release(unsigned* ptr, unsigned value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}

__global__ void handshake(Staging* m, unsigned op, unsigned bytes) {
    const unsigned next = acquire(&m->ack.done) + 1;
    if (acquire(&m->req.seq) != next - 1) asm volatile("trap;");
    m->req.op = op; m->req.bytes = bytes;
    release(&m->req.seq, next);
    unsigned long long start = clock64();
    for (unsigned spins = 0; acquire(&m->ack.done) != next; spins++) {
        if ((spins & 4095u) == 0 && (acquire(&m->ack.err) || clock64() - start > 145000000000ULL))
            asm volatile("trap;");
        __nanosleep(64);
    }
}

__global__ void stage(const uint4* src, Staging* m, int count, int pair_mode) {
    uint4* dst = reinterpret_cast<uint4*>(pair_mode ? m->pair_out : m->full);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void stage_ag16(const uint4* src, Staging* m, int vecs, unsigned group) {
    auto* full_dst = reinterpret_cast<uint4*>(m->full) + group * vecs;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vecs; i += gridDim.x * blockDim.x)
        full_dst[i] = src[i];
}

__global__ void merge_ag16(Staging* m, int vecs, unsigned group) {
    const unsigned bank = m->ack.bank;
    const auto* remote = reinterpret_cast<const uint4*>(m->incoming[bank][LINK]);
    auto* full_dst = reinterpret_cast<uint4*>(m->full) + (1u - group) * vecs;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vecs; i += gridDim.x * blockDim.x)
        full_dst[i] = remote[i];
}

__global__ void unpack_ag16(const Staging* m, uint4* out, unsigned pos, int vecs) {
    const unsigned bank = m->ack.bank;
    const unsigned r = blockIdx.y;
    const unsigned slot = m->rank_to_slot[r];
    const unsigned g = slot >> 3;
    const unsigned p = slot & 7u;
    const char* base = (p == pos) ? m->full : m->incoming[bank][p];
    const auto* src = reinterpret_cast<const uint4*>(base) + g * vecs;
    uint4* dst = out + r * vecs;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vecs; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void sum8(Staging* m, unsigned pos, int pairs) {
    const unsigned bank = m->ack.bank;
    auto* dst = reinterpret_cast<__nv_bfloat162*>(m->part);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
        float2 acc{0.f, 0.f};
        for (unsigned p = 0; p < N; p++) {
            const char* raw = (p == pos) ? (m->full + pos * (pairs * 4)) : m->incoming[bank][p];
            float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(raw)[i]);
            acc.x += v.x; acc.y += v.y;
        }
        dst[i] = __floats2bfloat162_rn(acc.x, acc.y);
    }
}

__global__ void sum2(Staging* m, int pairs) {
    const unsigned bank = m->ack.bank;
    auto* local = reinterpret_cast<__nv_bfloat162*>(m->part);
    const auto* remote = reinterpret_cast<const __nv_bfloat162*>(m->incoming[bank][LINK]);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
        float2 a = __bfloat1622float2(local[i]);
        float2 b = __bfloat1622float2(remote[i]);
        local[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    }
}

__global__ void unpack(const Staging* m, uint4* out, unsigned pos, int vecs, bool gather) {
    const unsigned bank = m->ack.bank;
    const unsigned p = blockIdx.y;
    const char* raw = (p == pos) ? (gather ? m->full : m->part) : m->incoming[bank][p];
    const auto* src = reinterpret_cast<const uint4*>(raw);
    uint4* dst = out + p * vecs;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vecs; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void unpack_pair_interleaved(
    const Staging* m, uint4* __restrict__ out, unsigned half, int rows, int row_vecs
) {
    const unsigned bank = m->ack.bank;
    const auto* own = reinterpret_cast<const uint4*>(m->pair_out);
    const auto* sib = reinterpret_cast<const uint4*>(m->pair_in[bank]);
    const auto* first = (half == 0) ? own : sib;
    const auto* second = (half == 0) ? sib : own;
    const int total = rows * row_vecs;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        int r = idx / row_vecs;
        int c = idx % row_vecs;
        out[r * (2 * row_vecs) + c] = first[idx];
        out[r * (2 * row_vecs) + row_vecs + c] = second[idx];
    }
}

__device__ __forceinline__ float dot8_bf16(uint4 xv, uint4 wv) {
    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 x0 = __bfloat1622float2(xp[0]), w0 = __bfloat1622float2(wp[0]);
    float2 x1 = __bfloat1622float2(xp[1]), w1 = __bfloat1622float2(wp[1]);
    float2 x2 = __bfloat1622float2(xp[2]), w2 = __bfloat1622float2(wp[2]);
    float2 x3 = __bfloat1622float2(xp[3]), w3 = __bfloat1622float2(wp[3]);
    float s = fmaf(x0.x, w0.x, x0.y * w0.y);
    s = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, s));
    s = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, s));
    s = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, s));
    return s;
}

template <int ROWS>
__global__ void fused_pair_wo_a_bf16(
    const Staging* __restrict__ m,
    const uint4* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    unsigned half
) {
    __shared__ uint4 sx[ROWS][64];
    const unsigned bank = m->ack.bank;
    const auto* own = reinterpret_cast<const uint4*>(m->pair_out);
    const auto* sib = reinterpret_cast<const uint4*>(m->pair_in[bank]);
    const auto* first = (half == 0) ? own : sib;
    const auto* second = (half == 0) ? sib : own;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = blockIdx.x * 4 + warp_id;
    const uint4* w_row = w + col * 512;

    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; r++) acc[r] = 0.f;

    for (int tile = 0; tile < 8; tile++) {
        const uint4* x_half = (tile < 4) ? first : second;
        const int base_v = (tile & 3) * 64;
        for (int idx = tid; idx < ROWS * 64; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            sx[r][c] = x_half[r * 256 + base_v + c];
        }
        __syncthreads();

        const int w_off = tile * 64;
        uint4 w0 = w_row[w_off + lane];
        uint4 w1 = w_row[w_off + 32 + lane];
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            acc[r] += dot8_bf16(sx[r][lane], w0) + dot8_bf16(sx[r][32 + lane], w1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        float v = acc[r];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, mask);
        if (lane == 0)
            out[r * 512 + col] = __float2bfloat16_rn(v);
    }
}

static thread_local std::string last_error;

extern "C" size_t c16_bytes() { return sizeof(Endpoint); }
extern "C" const char* c16_error() { return last_error.c_str(); }

extern "C" Worker* c16_open(
    unsigned pos, unsigned group, unsigned half, unsigned tp_rank,
    const char* h0, const char* h1, const char* direct, Endpoint* ep
) {
    Worker* w = nullptr;
    try {
        w = new Worker();
        w->init(pos, group, half, tp_rank, h0, h1, direct, *ep);
        return w;
    } catch (const std::exception& e) {
        last_error = e.what();
        delete w;
        return nullptr;
    }
}

extern "C" int c16_start(Worker* p, const Endpoint* all) {
    try { p->start(all); return 0; }
    catch (const std::exception& e) { last_error = e.what(); return -1; }
}

extern "C" void c16_close(Worker* p) { delete p; }

extern "C" int c16_launch(
    Worker* p, const uint4* x, uint4* out, unsigned bytes, int mode, int rows, cudaStream_t s
) {
    if (!p || !x || !out || !bytes || (uintptr_t)x % 16 || (uintptr_t)out % 16) return -1;
    if (mode < 0 || mode > 3) return -6;
    auto* m = p->gpu;
    if (mode == 2) {
        if (rows <= 0 || bytes > PAIR_CAP || (bytes % 16) != 0 || (bytes / 16) % unsigned(rows) != 0 || x == out) return -2;
        const int v = bytes / 16;
        const int row_vecs = v / rows;
        stage<<<(v + 127) / 128, 128, 0, s>>>(x, m, v, 1);
        handshake<<<1, 1, 0, s>>>(m, PAIR_LOCAL, bytes);
        unpack_pair_interleaved<<<(v + 127) / 128, 128, 0, s>>>(m, out, p->half, rows, row_vecs);
        return int(cudaPeekAtLastError());
    }
    if (mode == 3) {
        if (LANES != 8 || (bytes % 16) != 0 || bytes > (CAP / 2) || x == out) return -4;
        const int v = bytes / 16;
        const int grid = (v + 127) / 128;
        stage_ag16<<<grid, 128, 0, s>>>(x, m, v, p->group);
        handshake<<<1, 1, 0, s>>>(m, PAIR_AG16, bytes);
        merge_ag16<<<grid, 128, 0, s>>>(m, v, p->group);
        handshake<<<1, 1, 0, s>>>(m, GATHER, bytes * 2);
        unpack_ag16<<<dim3(grid, 16), 128, 0, s>>>(m, out, p->pos, v);
        return int(cudaPeekAtLastError());
    }
    const bool reduce = (mode == 1);
    if (!reduce && x == out) return -5;
    if (bytes % (reduce ? LANES * 16 : 16) || bytes > (reduce ? LANES : 1) * CAP) return -3;
    const unsigned pos = p->pos;
    const unsigned part = reduce ? bytes / LANES : bytes;
    const int v = bytes / 16;
    stage<<<(v + 127) / 128, 128, 0, s>>>(x, m, v, 0);
    if (reduce) {
        int n = part / 4, grid = (n + 127) / 128;
        handshake<<<1, 1, 0, s>>>(m, SCATTER, part);
        if (pos < LANES) sum8<<<grid, 128, 0, s>>>(m, pos, n);
        handshake<<<1, 1, 0, s>>>(m, PAIR, part);
        if (pos < LANES) sum2<<<grid, 128, 0, s>>>(m, n);
    }
    handshake<<<1, 1, 0, s>>>(m, reduce ? COLLECT : GATHER, part);
    unpack<<<dim3((part / 16 + 127) / 128, reduce ? LANES : N), 128, 0, s>>>(m, out, pos, part / 16, !reduce);
    return int(cudaPeekAtLastError());
}

extern "C" int c16_pair_wo_a(
    Worker* p, const uint4* x, const uint4* w, __nv_bfloat16* out, int rows, cudaStream_t s
) {
    if (!p || !x || !w || !out || rows < 1 || rows > 8) return -1;
    if ((uintptr_t)x % 16 || (uintptr_t)w % 16 || (uintptr_t)out % 4) return -2;
    auto* m = p->gpu;
    const unsigned bytes = unsigned(rows) * 4096u;
    const int v = bytes / 16;
    stage<<<(v + 127) / 128, 128, 0, s>>>(x, m, v, 1);
    handshake<<<1, 1, 0, s>>>(m, PAIR_LOCAL, bytes);
    switch (rows) {
        case 1: fused_pair_wo_a_bf16<1><<<128, 128, 0, s>>>(m, w, out, p->half); break;
        case 2: fused_pair_wo_a_bf16<2><<<128, 128, 0, s>>>(m, w, out, p->half); break;
        case 3: fused_pair_wo_a_bf16<3><<<128, 128, 0, s>>>(m, w, out, p->half); break;
        case 4: fused_pair_wo_a_bf16<4><<<128, 128, 0, s>>>(m, w, out, p->half); break;
        case 5: fused_pair_wo_a_bf16<5><<<128, 128, 0, s>>>(m, w, out, p->half); break;
        case 6: fused_pair_wo_a_bf16<6><<<128, 128, 0, s>>>(m, w, out, p->half); break;
        case 7: fused_pair_wo_a_bf16<7><<<128, 128, 0, s>>>(m, w, out, p->half); break;
        case 8: fused_pair_wo_a_bf16<8><<<128, 128, 0, s>>>(m, w, out, p->half); break;
    }
    return int(cudaPeekAtLastError());
}
}  // namespace ds16
