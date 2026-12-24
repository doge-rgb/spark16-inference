// Strict O(1) Bounded Circular 6-Gram Continuation Index for deterministic GLM-5.4 speculative drafting.
// Fixed 32,768-token circular buffer + 16,384-set x 4-way set-associative hash table storing most-recent
// eligible occurrence positions (only positions with >= gamma continuation tokens), backward extension
// up to 24 tokens, overflow guards, and explicit epoch-based request isolation.
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>

namespace {

constexpr int MAX_REQS = 16;
constexpr int64_t WIN_SIZE = 32768;
constexpr int64_t WIN_MASK = WIN_SIZE - 1;
constexpr int NUM_SETS = 16384;
constexpr int SET_MASK = NUM_SETS - 1;
constexpr int WAYS = 4;

static inline uint64_t hash6(const int64_t* t) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 6; i++) {
        uint64_t x = static_cast<uint64_t>(t[i]) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h ^= x ^ (x >> 31);
        h = (h << 13) | (h >> 51);
    }
    return h ? h : 1ULL;
}

struct Entry {
    uint32_t tag = 0;
    int64_t end_pos = -1;
};

struct ReqIndex {
    uint64_t rid_hash = 0;
    uint64_t req_epoch = 0;
    uint64_t prefix_fp = 0;
    uint64_t last_touch = 0;
    int64_t ingested_end = 0;
    int64_t indexed_end = 0;
    int64_t ring[WIN_SIZE];
    Entry table[NUM_SETS][WAYS];

    void reset(uint64_t rh, uint64_t ep, uint64_t fp, int64_t start_pos) {
        rid_hash = rh;
        req_epoch = ep;
        prefix_fp = fp;
        ingested_end = start_pos;
        indexed_end = start_pos + 5;
        std::memset(table, 0, sizeof(table));
    }

    void index_6gram_ending_at(int64_t end_pos, int64_t min_valid_pos) {
        if (end_pos - 5 < min_valid_pos) return;
        int64_t gram[6];
        for (int k = 0; k < 6; k++) {
            gram[k] = ring[(end_pos - 5 + k) & WIN_MASK];
        }
        uint64_t h = hash6(gram);
        uint32_t set_idx = static_cast<uint32_t>(h) & SET_MASK;
        uint32_t tag = static_cast<uint32_t>(h >> 32) | 1u;
        auto* ways = table[set_idx];
        int victim = 0;
        int64_t oldest = std::numeric_limits<int64_t>::max();
        for (int w = 0; w < WAYS; w++) {
            if (ways[w].tag == tag && ways[w].end_pos == end_pos) {
                return;
            }
            if (ways[w].tag == tag) {
                victim = w;
                break;
            }
            if (ways[w].tag == 0 || ways[w].end_pos < oldest) {
                oldest = ways[w].end_pos;
                victim = w;
                if (ways[w].tag == 0) break;
            }
        }
        ways[victim].tag = tag;
        ways[victim].end_pos = end_pos;
    }
};

static ReqIndex g_pool[MAX_REQS];
static uint64_t g_tick = 0;
static std::mutex g_mu;

}  // namespace

extern "C" int glm16_sam_predict(
    uint64_t rid_hash,
    uint64_t req_epoch,
    const int64_t* origin_ptr,
    int64_t origin_len,
    const int64_t* output_ptr,
    int64_t output_len,
    int min_match,
    int gamma,
    int64_t* out_tokens,
    int out_cap
) {
    if (rid_hash == 0 || origin_len < 0 || output_len < 0 ||
        (origin_len > 0 && !origin_ptr) || (output_len > 0 && !output_ptr) ||
        min_match < 6 || min_match > 24 || gamma < 1 || gamma > 16 ||
        !out_tokens || out_cap < gamma) {
        return 0;
    }
    if (origin_len > std::numeric_limits<int64_t>::max() - output_len) {
        return 0;
    }
    const int64_t full_len = origin_len + output_len;
    if (full_len < min_match + gamma + 1) return 0;

    auto get_tok = [&](int64_t idx) -> int64_t {
        return (idx < origin_len) ? origin_ptr[idx] : output_ptr[idx - origin_len];
    };

    uint64_t fp = static_cast<uint64_t>(origin_len) * 0x9E3779B97F4A7C15ULL;
    if (origin_len > 0) {
        fp ^= static_cast<uint64_t>(origin_ptr[0]) + 0x517CC1B727220A95ULL;
        fp ^= (static_cast<uint64_t>(origin_ptr[origin_len >> 1]) << 17);
        fp ^= (static_cast<uint64_t>(origin_ptr[origin_len - 1]) << 33);
    }

    std::lock_guard<std::mutex> lk(g_mu);
    ++g_tick;
    int slot = -1;
    for (int i = 0; i < MAX_REQS; i++) {
        if (g_pool[i].rid_hash == rid_hash) {
            slot = i;
            break;
        }
    }
    const int64_t win_start = (full_len > WIN_SIZE) ? (full_len - WIN_SIZE) : 0;
    if (slot == -1) {
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        slot = 0;
        for (int i = 0; i < MAX_REQS; i++) {
            if (g_pool[i].last_touch < oldest) {
                oldest = g_pool[i].last_touch;
                slot = i;
            }
        }
        g_pool[slot].reset(rid_hash, req_epoch, fp, win_start);
    }
    auto& idx_st = g_pool[slot];
    idx_st.last_touch = g_tick;

    if (idx_st.req_epoch != req_epoch || idx_st.prefix_fp != fp ||
        full_len < idx_st.ingested_end || idx_st.ingested_end < win_start) {
        idx_st.reset(rid_hash, req_epoch, fp, win_start);
    }

    // Ingest new tokens into the ring buffer, indexing only eligible endpoints `p`
    // where `p + gamma <= full_len - 1` (so the most recent eligible occurrence is never
    // overwritten by a tail occurrence that lacks `gamma` continuation tokens).
    const int64_t hist_end = full_len - 1;
    const int64_t eligible_limit = full_len - 1 - gamma;
    while (idx_st.ingested_end <= hist_end) {
        int64_t p = idx_st.ingested_end;
        idx_st.ring[p & WIN_MASK] = get_tok(p);
        idx_st.ingested_end++;
    }
    // Index EVERY newly eligible endpoint from `indexed_end` up to `eligible_limit`
    // (including the full live window on initial load or after reset!).
    if (idx_st.indexed_end < win_start + 5) {
        idx_st.indexed_end = win_start + 5;
    }
    while (idx_st.indexed_end <= eligible_limit) {
        idx_st.index_6gram_ending_at(idx_st.indexed_end, win_start);
        idx_st.indexed_end++;
    }

    int64_t q6[6];
    for (int k = 0; k < 6; k++) {
        q6[k] = get_tok(full_len - 6 + k);
    }
    uint64_t h = hash6(q6);
    uint32_t set_idx = static_cast<uint32_t>(h) & SET_MASK;
    uint32_t tag = static_cast<uint32_t>(h >> 32) | 1u;
    const auto* ways = idx_st.table[set_idx];

    int best_len = 0;
    int64_t best_ep = -1;
    const int max_ext = (full_len < 24) ? static_cast<int>(full_len) : 24;

    for (int w = 0; w < WAYS; w++) {
        if (ways[w].tag != tag) continue;
        int64_t ep = ways[w].end_pos;
        if (ep < win_start + 5 || ep + gamma > hist_end) continue;
        bool exact6 = true;
        for (int k = 0; k < 6; k++) {
            if (idx_st.ring[(ep - 5 + k) & WIN_MASK] != q6[k]) {
                exact6 = false;
                break;
            }
        }
        if (!exact6) continue;
        int cur_len = 6;
        while (cur_len < max_ext && (ep - cur_len) >= win_start) {
            if (idx_st.ring[(ep - cur_len) & WIN_MASK] != get_tok(full_len - 1 - cur_len)) break;
            cur_len++;
        }
        if (cur_len >= min_match && (cur_len > best_len || (cur_len == best_len && ep > best_ep))) {
            best_len = cur_len;
            best_ep = ep;
        }
    }

    if (best_ep >= 0 && best_len >= min_match) {
        for (int j = 0; j < gamma; j++) {
            out_tokens[j] = idx_st.ring[(best_ep + 1 + j) & WIN_MASK];
        }
        return best_len;
    }
    return 0;
}
