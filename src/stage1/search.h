/* Stage 1 for one leading coefficient: msieve's sieve_lattice_gpu_core, sieve_specialq,
 * handle_special_q_batch's batch shape and check_found_array, on the host, with the
 * collision search itself behind CollisionBackend (the GPU's in stage1_gpu.cu, or the
 * exact host reference here). Host code.
 *
 * The hits of a coefficient are a function of the search parameters alone. One of them
 * is the batch capacity (msieve's max_sort_entries, 50M 32-bit or 35M 64-bit entries
 * on any card above about 3 GB with one GPU thread), because a batch too small to fill
 * the card makes each progression contribute several offsets; it is a fixed setting
 * here, not taken from the card. */
#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/mpz.h"
#include "stage1/coeff.h"
#include "stage1/trans.h"

namespace ps { namespace s1 {

const uint32_t kMinKeyBits = 20; /* COLLISION_ENGINE_MIN_KEY_BITS */

/* the bytes per entry of a batch's root (key) array. msieve uses 8 only when key_bits >
   32, but its pp64 kernel always writes 8-byte roots: with p_max exactly 65536 and one
   offset per progression key_bits is 32, and msieve's engine would read those roots as
   4-byte keys. The port uses 8 whenever p is 64-bit; every other batch is msieve's. */
inline uint32_t batch_root_bytes(bool pp_is_64, uint32_t key_bits)
{
    return pp_is_64 || key_bits > 32 ? 8 : 4;
}

/* one group of progressions with the same number of roots per p: p[i] and its roots at
   start_roots[i * num_roots ...] */
struct PGroup {
    uint32_t num_roots = 0;
    std::vector<uint32_t> p;
    std::vector<uint64_t> start_roots;
    /* the first index of p whose coprimality to every special-q is proven, so the pp64
       transforms can skip gcd(p, q) from there on; p.size() means none is, which is what
       a group gets whenever the proof does not apply. See trans.h's PpInfo.
       The default is deliberately not 0: 0 would mean "skip every gcd", so a group that
       reached a backend without search.cpp having proved anything would silently drop
       every check. UINT32_MAX exceeds any index, so an unset group takes the gcd path. */
    uint32_t coprime_from = 0xffffffffu;
};

/* one batch of special-q: everything the backend needs. q_hi: the high words of q^2
   and the roots, only when one of them is nonzero (special-q above 2^32); null
   otherwise, and the backends then run msieve's kernels. */
struct Batch {
    const SpecialQ *q = nullptr;
    const SpecialQHi *q_hi = nullptr;
    uint32_t num_specialq = 0;
    uint32_t num_q = 0; /* distinct q values among them */
    uint32_t shift = 0, key_bits = 0, num_aprog_vals = 1;
    bool quarter_offset = false;
};

/* what a backend counted for one batch (the engine's statistics, and capacity events:
   every one is a replay, never a drop) */
struct BatchStats {
    uint64_t candidates = 0, dedup = 0, matched = 0;
    uint32_t bucket_max = 0;
    uint32_t bucket_grows = 0, candidate_grows = 0, found_grows = 0;
    uint32_t hash_caps = 0, hash_cuts = 0; /* batches whose filter had a capped table, or fewer hash bits */
    /* lanes that gave up the cooperative filter mid-run, once each: the device answered
       the capability query but refused the launch, so that lane finished on the packed
       path. Not a drop -- the hit set is the same, the lane is just slower -- but it is a
       fallback, so it is logged. Deliberately absent from partial.cpp's replay_counters,
       whose checkpoint format is positional: a resumed process re-decides the engine from
       the device, so the count describes this invocation, as the resume line already says
       of the non-replay counters. */
    uint32_t filter_fallbacks = 0;
    /* The filter's record geometry, the largest any batch of the coefficient had: the
       entries in one record, and the two numbers bloom_filter_slice_bits/_chunk_records
       derive from it. All three describe the cooperative filter, which is the only one with
       a record geometry -- the packed path walks the batch itself -- so they stay 0 on a
       coefficient that never ran it, and the log says "record n/a" rather than printing a
       "slices 1" that would read as "slicing did not engage".
       Logged because slice_bits > 0 means a record exceeded kMaxSliceEntries and the
       filter is making P = 2 or more passes over every key, measured at 1.26x the filter's
       time on 2026-12-21 -- and nothing else in the log would say so. The cap is not
       reached by any window this project has run (C217's record is about 3.4M at
       production's m48_s6.0 against a 4,000,000 cap), so these are expected to read
       slice_bits 0; the point is that a larger job says otherwise in its own log rather
       than silently running slower. Host-side arithmetic, no device round trip. */
    uint32_t filter_record_size = 0, filter_slice_bits = 0, filter_chunk_records = 0;
    /* the GPU's time from the engine's start to its end on the lane's stream; on several
       lanes the others' work runs in between, so summed over a coefficient's batches it
       is more than the GPU's busy time and can pass the wall time */
    double engine_ms = 0;
};

class CollisionBackend {
  public:
    virtual ~CollisionBackend() = default;
    /* the coefficient's progressions; groups are the active ones in msieve's order
       (fewer than 50 entries in a group: not searched), pp_is_64 when p_max >= 2^16.
       No batch is running. */
    virtual void begin_coefficient(const std::vector<const PGroup *> &groups, bool pp_is_64,
                                   uint32_t num_entries) = 0;
    /* how many batches can run at once: search_coefficient runs lane k's on a thread of
       its own when there is more than one (STANDALONE_PLAN.md, M7: lanes) */
    virtual unsigned lanes() const { return 1; }
    /* every collision of the batch, appended to out (no capacity limit: a backend that
       runs out of room replays the batch with more), on lane < lanes(); calls on
       different lanes may run at once */
    virtual void run_batch(unsigned lane, const Batch &b, std::vector<Found> &out, BatchStats &stats) = 0;
    virtual const char *name() const = 0;
};

/* the exact host reference: the same transform, then every pair of equal nonzero keys
   with the same special-q and coprime p. For tests and small searches; lanes > 1 runs
   that many batches at once, to test the lanes. */
std::unique_ptr<CollisionBackend> make_host_backend(unsigned lanes = 1);

/* Progression range parameters (STANDALONE_PLAN.md, item 4):
   p_max = min(base_p_max * p_max_mult, kMaxPMax), p_min = max(1, p_max / p_scale).
   Automatic offset-plane expansion on small/tail batches is capped separately at
   kMaxAutoAprogVals (= ceil(2 * 2.4) = 5) on the 32-bit-key path (key_bits <= 32),
   decoupled from p_scale so sweeping p_scale does not shift that cap. On the 64-bit-key
   path (key_bits > 32), msieve's branch in search.cpp re-derives num_aprog_vals from
   min(max_batch_size, max_batch_specialq64) / batch_size without clamping to
   kMaxAutoAprogVals (kept verbatim for golden parity; affects at most one tail batch).

   kMsievePScale / kMsievePMaxMult are frozen historical constants: stage1/settings.json
   omits the "progression" block only when effective values equal them, and pre-existing
   runs lacking that block always restore them on resume. kDefaultPScale / kDefaultPMaxMult
   are the mutable default values compiled into search.cpp and may change independently. */
inline constexpr double kMsievePScale = 2.4;
inline constexpr uint32_t kMsievePMaxMult = 64;
inline constexpr double kDefaultPScale = kMsievePScale;
inline constexpr uint32_t kDefaultPMaxMult = kMsievePMaxMult;
inline constexpr double kMinPScale = 1.0;
inline constexpr double kMaxPScale = 1000.0;
inline constexpr uint32_t kMinPMaxMult = 1;
inline constexpr uint32_t kMaxPMaxMult = 1024;
inline constexpr uint32_t kMaxAutoAprogVals = 5;
inline constexpr uint32_t kMaxPMax = 0x7fffffffu;

inline bool is_valid_p_scale(double v)
{
    return std::isfinite(v) && v > kMinPScale && v <= kMaxPScale;
}

inline bool is_valid_p_max_mult(long long v)
{
    return v >= (long long)kMinPMaxMult && v <= (long long)kMaxPMaxMult;
}

/* The compile-time progression range defaults built into search.cpp (PS_STAGE1_P_SCALE,
   PS_STAGE1_P_MAX_MULT), used by stage1_cmd to record non-default builds in settings.json. */
double compiled_p_scale();
uint32_t compiled_p_max_mult();

struct SearchOptions {
    double stage1_norm = 0;                 /* the configured norm (msieve's stage1_norm) */
    uint64_t max_entries32 = 50000000;      /* the batch capacity: see above */
    uint64_t max_entries64 = 35000000;
    /* msieve-s's stage1_qmin/stage1_qmax, the special-q window. A qmax above 2^32 - 1
       also lifts msieve's MAX_SPECIAL_Q clamp to it (64-bit special-q, this project's:
       coefficient_ranges) */
    uint64_t qmin = 1, qmax = 0xffffffffu;
    uint32_t aprog = 0;                     /* stage1_aprog: offsets per progression, 0 auto */
    /* msieve's size formula bounds special-q (coefficient_ranges). false (--no-q-bound,
       this project's) makes [qmin, qmax] absolute: the window may pass the formula's
       bound and, with qmax above 2^32 - 1, msieve's clamp too. The hits are still
       checked as always (the c_{d-2} bound, Kleinjung's check) */
    bool q_bound = true;
    bool quarter_offset = false;            /* use [-p^2/4, 3*p^2/4) with aprog == 1 */
    double p_scale = 0;                     /* 0 -> default (2.4); otherwise must be > 1.0 */
    uint32_t p_max_mult = 0;                /* 0 -> default (64); multiplier on base p_max */
};

/* a coefficient's outcome */
struct CoeffResult {
    std::vector<std::string> records; /* record_text of each polynomial, as found */
    uint64_t special_q_min = 0, special_q_max = 0;
    uint32_t p_min = 0, p_max = 0;
    bool skipped = false;     /* the q window misses this coefficient's range */
    bool empty_p = false;     /* no active progression group */
    uint64_t qroots_total = 0, qroots_done = 0;
    uint64_t batches = 0, found = 0, found_peak = 0;
    uint64_t admitted = 0, valid = 0;   /* coeff <= coeff_max; and handle_collision passed */
    uint64_t not_coprime = 0, crap = 0; /* handle_collision failures */
    uint64_t filtered = 0, expand_failed = 0; /* pol_expand: |c3| over the norm; failed */
    BatchStats engine;                  /* summed */
    uint32_t max_aprog_vals = 0;        /* peak num_aprog_vals across batches */
    uint64_t multi_plane_batches = 0;   /* batches with num_aprog_vals > 1 */
    double seconds = 0;
};

/* A batch boundary in the special-q stream. Only the suffix of the last
   emitted q can still be queued. The factory reconstructs the suffix and
   enumeration stack from that q on resume. */
struct SearchPosition {
    uint64_t batches = 0, roots = 0, total = 0, q = 0, remaining = 0;
};

struct SearchCheckpoint {
    SearchPosition position;
    CoeffResult saved; /* consumed by search_coefficient on entry */
    uint64_t interval = 0; /* batches between writes; 0 disables writes */
    std::function<void(const SearchPosition &, const CoeffResult &)> save;
    std::function<void()> on_resume; /* called after validating the saved position */
};

/* a coefficient's search ranges: special-q in [1, special_q_max] (cut to [q_lo, q_hi]
   by the audit window; empty if q_lo > q_hi), progressions p in [p_min, p_max].
   special_q_max is msieve's: the size formula's, at most MAX_SPECIAL_Q = 2^32 - 1.
   q_formula is the formula's bound alone; a window with qmax above 2^32 - 1 is cut to
   it instead (this project's special-q above 2^32). Both depend on the coefficient
   only; q_lo and q_hi on the window too. Without the bound (SearchOptions::q_bound
   false) q_hi is the window's qmax. */
struct CoeffRanges {
    uint64_t special_q_max = 0, q_formula = 0, q_lo = 0, q_hi = 0;
    uint32_t p_min = 0, p_max = 0;
};
CoeffRanges coefficient_ranges(const Coeff &c, const SearchOptions &o);

/* Sub-coefficient work units (STANDALONE_PLAN.md, M8 Piece 1): slice `slice` of `slices`
   over a coefficient's effective special-q window, which is CoeffRanges' [q_lo, q_hi] --
   already cut by the size formula's bound and the audit window, so slices are taken from
   what the coefficient will really search rather than from the raw --qmin/--qmax.
   Equal width in q, which is near-equal work because the roots of a q are flat on average:
   a midpoint split of the C157 golden window gave 2,276,396 roots against 2,157,620
   (measurements/20270101_slice_parity/). The bounds are a function of the window and the
   slice index alone, computed in 128 bits because q_hi reaches kStage1QLimit = 2^62 and
   slice * width would overflow 64 -- so every machine derives the same boundaries and
   canonical-v1 holds across them.
   `empty` marks a slice with no special-q at all: a window narrower than `slices`, or a
   coefficient whose bound misses the window entirely (q_lo > q_hi, which
   check_window_reaches already treats as "missed"). The caller commits such a unit with no
   hits instead of calling the search with an impossible window.
   NB a sliced search must pin `aprog`: with the automatic offset-plane expansion the hit
   set depends on the partition, because only a batch below a third of the batch size
   expands and that is the tail, one per search_coefficient call. Slicing gives each slice
   its own tail. measurements/20270101_slice_parity/ has the numbers. */
struct QSlice {
    uint64_t q_lo = 0, q_hi = 0;
    bool empty = true;
};
QSlice q_slice(const CoeffRanges &r, uint32_t slice, uint32_t slices);

inline constexpr uint32_t kMinQSlices = 1;
inline constexpr uint32_t kMaxQSlices = 1024;

inline bool is_valid_q_slices(long long v)
{
    return v >= (long long)kMinQSlices && v <= (long long)kMaxQSlices;
}

/* Search one coefficient (c from coeff_bounds). logfile gets msieve's coefficient line.
   stop: checked between batches; when set the search ends early and returns false (the
   result is incomplete). The batches are made in order on this thread, which also
   checks each one's collisions, in batch order; with several lanes up to two batches
   per lane are made ahead while the lanes run them, batch i on lane i mod lanes. A
   coefficient's batches, and so its hits, don't depend on the lanes (out.records' order
   may: the GPU's within a batch already does); its capacity replays do, since each lane
   grows its own buffers, but not on the run. */
/* The optional progress callback receives completed roots, total roots, and wall
   seconds since the total was established. It runs on the batch consumer. */
bool search_coefficient(const Mpz &n, Coeff &c, CollisionBackend &backend, const SearchOptions &o,
                        CoeffResult &out, FILE *logfile, const std::atomic<bool> *stop = nullptr,
                        const std::function<void(uint64_t, uint64_t, double)> &progress = {},
                        SearchCheckpoint *checkpoint = nullptr);

/* stage1_audit_batch_limit: fixed progressions may need 64-bit keys with 32-bit p^2 */
uint32_t audit_batch_limit(uint32_t pmax, uint32_t aprog, uint32_t limit32, uint32_t limit64);

}} // namespace ps::s1
