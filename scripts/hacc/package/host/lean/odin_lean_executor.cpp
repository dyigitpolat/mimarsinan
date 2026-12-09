// HACC NUS - ODIN inference-mode executor: what a deployment needs, and nothing else.
//
// The certified executor (odin_deployment_executor.py) certifies every pass against frozen counts, re-derives
// and records a census of every stimulus, keeps every pass's rows in Python objects and re-allocates buffers per
// campaign. A deployment needs none of that on every inference. This program reads a plan prepared ahead of time
// (make_lean_plan.py: the passes, their fabric cores, routing tables, spike words, CLEAR prefixes, programs, and
// per sample the entry raster and the frozen expectations) and per inference does only:
//   per pass: the transcode (the producers' per-cycle counts gathered through the routing table, worded straight
//   into the mapped stimulus buffer), one stimulus sync, the capture header's no-verdict sentinel, ONE launch,
//   the capture sync, the decode into per-cycle counts; after the last pass, the readout.
// Buffers and run objects are allocated once per unit. A core is programmed only when it does not hold its pass
// already (once per session when every pass is resident, once per batch where passes share a fabric core).
// N compute units run N copies of the campaign at the same time, one thread per unit, each on its own unit's
// buffers.
//
// Exactness is not assumed: --check runs one campaign per unit and writes every pass's per-cycle counts, device
// cycles, capture events and stimulus census, which check_lean.py compares with the certified executor's dump of
// the same bitstream and bundle, with the frozen readouts (the golden model's) and with the pass-time law.
//
// Plan layout (little-endian uint32):
//   MAGIC VERSION P C L S NIN EMITS_TREF TREF READOUT_POS R readout_neurons[R] WITH_FROZEN NC OFFSET
//   per pass: logical fabric neurons latency barrier max_words n_slots kinds[n_slots] (int32: -1 off, -2 input,
//             -3 always on, >= 0 producer pass position) indices[n_slots] n_rowwords offsets[n_slots+1]
//             rowwords[n_rowwords] n_clear clear[n_clear] n_program program[n_program]
//   per sample: index label expected_predicted expected_scores[R] raster[C*NIN] (if WITH_FROZEN: n w[n])
//
// Build: g++ -O2 -std=c++17 -I/opt/xilinx/xrt/include odin_lean_executor.cpp -L/opt/xilinx/xrt/lib
//        -lxrt_coreutil -pthread -o odin_lean_executor

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <experimental/xrt_xclbin.h>

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t MAGIC = 0x31504E4C;
constexpr uint32_t OP_END = 0, OP_AER = 3, OP_WAIT = 4, OP_TAG = 5;
constexpr uint32_t NO_VERDICT = 0xFFFFFFFFu;
constexpr uint32_t CAPTURE_HEADER_WORDS = 2, CAPTURE_RECORD_WORDS = 4;
constexpr const char* KERNEL_NAME = "odin_fpga_kernel_top";

using Clock = std::chrono::steady_clock;
inline int64_t ns_since(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

struct Pass {
    uint32_t logical, fabric, slot, level, neurons, latency, barrier, max_words, n_slots;
    std::vector<int32_t> kind;
    std::vector<uint32_t> index, offsets, rowwords, clear, program;
    size_t out_offset = 0;  // offset of this pass's C x neurons block inside one sample's outputs
};

struct Sample {
    uint32_t index, label, expected_predicted;
    std::vector<uint32_t> expected_scores, raster, frozen;
};

struct Plan {
    uint32_t P, C, L, S, NIN, emits_tref, tref, readout_pos, R, with_frozen, NC, offset, spread, levels;
    std::vector<uint32_t> readout_neurons;
    std::vector<Pass> passes;
    std::vector<Sample> samples;
    size_t sample_stride = 0;  // words of per-cycle counts per sample over all passes
};

struct Reader {
    std::vector<uint32_t> w;
    size_t at = 0;
    uint32_t next() {
        if (at >= w.size()) throw std::runtime_error("plan truncated");
        return w[at++];
    }
    std::vector<uint32_t> take(size_t n) {
        if (at + n > w.size()) throw std::runtime_error("plan truncated");
        std::vector<uint32_t> v(w.begin() + at, w.begin() + at + n);
        at += n;
        return v;
    }
};

Plan load_plan(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open plan " + path);
    size_t bytes = f.tellg();
    f.seekg(0);
    Reader r;
    r.w.resize(bytes / 4);
    f.read(reinterpret_cast<char*>(r.w.data()), bytes);
    Plan p{};
    if (r.next() != MAGIC) throw std::runtime_error("not a lean plan");
    if (r.next() != 2) throw std::runtime_error("plan version");
    p.P = r.next(); p.C = r.next(); p.L = r.next(); p.S = r.next(); p.NIN = r.next();
    p.emits_tref = r.next(); p.tref = r.next(); p.readout_pos = r.next(); p.R = r.next();
    p.readout_neurons = r.take(p.R);
    p.with_frozen = r.next(); p.NC = r.next(); p.offset = r.next(); p.spread = r.next();
    p.levels = 0;
    size_t stride = 0;
    for (uint32_t k = 0; k < p.P; ++k) {
        Pass q;
        q.logical = r.next(); q.fabric = r.next(); q.slot = r.next(); q.level = r.next();
        p.levels = std::max(p.levels, q.level + 1);
        q.neurons = r.next(); q.latency = r.next();
        q.barrier = r.next(); q.max_words = r.next(); q.n_slots = r.next();
        auto kinds = r.take(q.n_slots);
        q.kind.assign(kinds.begin(), kinds.end());
        q.index = r.take(q.n_slots);
        uint32_t nrow = r.next();
        q.offsets = r.take(q.n_slots + 1);
        q.rowwords = r.take(nrow);
        q.clear = r.take(r.next());
        q.program = r.take(r.next());
        q.out_offset = stride;
        stride += size_t(p.C) * q.neurons;
        p.passes.push_back(std::move(q));
    }
    p.sample_stride = stride;
    for (uint32_t s = 0; s < p.S; ++s) {
        Sample x;
        x.index = r.next(); x.label = r.next(); x.expected_predicted = r.next();
        x.expected_scores = r.take(p.R);
        x.raster = r.take(size_t(p.C) * p.NIN);
        if (p.with_frozen) x.frozen = r.take(r.next());
        p.samples.push_back(std::move(x));
    }
    if (r.at != r.w.size()) throw std::runtime_error("plan has trailing words");
    return p;
}

// One pass occurrence's record: what the timed loop keeps (ns) and what the check run writes.
struct PassRecord {
    uint32_t unit, campaign, sample, pass, words, events, device_cycles, anomalies, batch, pad;
    int64_t t_build, t_sync_in, t_poison, t_run, t_sync_out, t_decode, t_total;
};

struct Census {
    uint32_t clear_words, tags, spikes, trefs, waits, wait_cycles, words;
};

struct Options {
    std::string xclbin, plan, out_prefix;
    int device = 0;
    int units = 1;
    std::vector<int> unit_indices;
    bool named_units = false;
    double loop_s = 0.0;
    bool check = false;
    std::string wait_mode = "wait";  // wait | poll
    std::string capture_sync = "exact";  // exact | full
    std::vector<int> cpus;  // pin unit k's thread to cpus[k]
    uint32_t capture_events = 4095;
    size_t record_cap = 600000;
    std::string bench;  // launch | sync | ops
    uint64_t seed = 1;
    uint32_t batch = 1;  // samples per launch: their stimuli back to back in one run, tags numbering on
    std::vector<int> batches;  // per pass position, overriding batch
    bool pipeline = false;  // two buffer sets: the next launch is prepared and queued while the current one runs
    uint32_t batch_of(uint32_t p) const {
        return std::max<uint32_t>(1, batches.empty() ? batch : uint32_t(batches.at(p)));
    }
};

std::atomic<bool> g_abort{false};

struct Barrier {
    std::mutex m;
    std::condition_variable cv;
    int count = 0, total = 0, generation = 0;
    explicit Barrier(int n) : total(n) {}
    void arrive() {
        std::unique_lock<std::mutex> lock(m);
        int gen = generation;
        if (++count == total) { count = 0; ++generation; cv.notify_all(); return; }
        while (gen == generation) {
            cv.wait_for(lock, std::chrono::milliseconds(100));
            if (g_abort.load()) throw std::runtime_error("another unit failed");
        }
    }
};

struct UnitResult {
    std::vector<PassRecord> records;
    std::vector<uint32_t> check_counts;   // S * stride, check run only
    std::vector<uint32_t> check_cycles;   // S * P
    std::vector<uint32_t> check_events;   // S * P
    std::vector<Census> check_census;     // S * P
    std::vector<uint32_t> check_scores;   // S * R
    std::vector<uint32_t> check_predicted;
    uint32_t frozen_first_mismatch = 0, frozen_first_checked = 0;
    uint64_t campaigns = 0, inferences = 0, passes = 0, readout_mismatch = 0, correct = 0;
    uint64_t cycle_mismatch = 0, device_cycles = 0, programming_runs = 0;
    int64_t programming_ns = 0, loop_ns = 0;
    int64_t t_start_ns = 0, t_end_ns = 0;
    std::string error;
};

class Unit {
public:
    Unit(const Plan& plan, const Options& o, xrt::device& dev, const xrt::uuid& uuid, int slot)
        : plan_(plan), o_(o), slot_(slot) {
        std::string name = KERNEL_NAME;
        if (o.named_units) name += ":{odin_" + std::to_string(o.unit_indices[slot]) + "}";
        kernel_ = xrt::kernel(dev, uuid, name, xrt::kernel::cu_access_mode::exclusive);
        size_t max_words = 1;
        for (uint32_t p = 0; p < plan.P; ++p)
            max_words = std::max<size_t>(max_words, size_t(o.batch_of(p)) * plan.passes[p].max_words);
        stim_bytes_ = max_words * 4;
        cap_bytes_ = 4 * (CAPTURE_HEADER_WORDS + CAPTURE_RECORD_WORDS * size_t(o.capture_events));
        for (auto& q : plan.passes) {
            prog_.emplace_back(dev, q.program.size() * 4, xrt::bo::flags::normal, kernel_.group_id(0));
            std::memcpy(prog_.back().map<uint32_t*>(), q.program.data(), q.program.size() * 4);
            prog_.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        for (int k = 0; k < (o.pipeline ? 2 : 1); ++k) {
            st_[k] = xrt::bo(dev, stim_bytes_, xrt::bo::flags::normal, kernel_.group_id(1));
            ca_[k] = xrt::bo(dev, cap_bytes_, xrt::bo::flags::normal, kernel_.group_id(2));
            sm_[k] = st_[k].map<uint32_t*>();
            cm_[k] = ca_[k].map<uint32_t*>();
            ru_[k] = xrt::run(kernel_);
            ru_[k].set_arg(1, st_[k]);
            ru_[k].set_arg(2, ca_[k]);
            ru_[k].set_arg(5, o.capture_events);
        }
        use(0);
        holds_.assign(plan.NC, -1);
        outputs_.assign(size_t(plan.S) * plan.sample_stride, 0);
        out_ = outputs_.data();
    }

    // Spread: every unit reads and writes one shared table of per-cycle counts (each pass's block by one unit).
    void share_outputs(uint32_t* shared) { out_ = shared; }

    // Host only (the operators' micro-benchmark): the stimulus and capture buffers in plain host memory.
    Unit(const Plan& plan, const Options& o) : plan_(plan), o_(o), slot_(0) {
        size_t max_words = 1;
        for (auto& q : plan.passes) max_words = std::max<size_t>(max_words, q.max_words);
        stim_bytes_ = 16 * max_words * 4;
        cap_bytes_ = 4 * (CAPTURE_HEADER_WORDS + CAPTURE_RECORD_WORDS * size_t(o.capture_events));
        host_stim_.assign(stim_bytes_ / 4, 0);
        host_cap_.assign(cap_bytes_ / 4, 0);
        stim_map_ = host_stim_.data();
        cap_map_ = host_cap_.data();
        outputs_.assign(size_t(plan.S) * plan.sample_stride, 0);
        out_ = outputs_.data();
        ceiling_ = false;
    }

    std::vector<uint32_t>& outputs() { return outputs_; }
    uint32_t* capture_map() { return cap_map_; }
    uint32_t* stimulus_map() { return stim_map_; }
    xrt::bo& stimulus_bo() { return stim_; }
    xrt::bo& capture_bo() { return cap_; }
    size_t capture_bytes() const { return cap_bytes_; }

    // Launch and wait for one run of the kernel; the wait is the run object's blocking wait or a spin on its state.
    void launch(uint32_t pass, uint32_t program_words, uint32_t stimulus_words) {
        launch_mode(pass, program_words, stimulus_words, o_.wait_mode);
    }

    int group(int arg) { return kernel_.group_id(arg); }

    // The buffer set (stimulus, capture, run) the next operations use: set 0, or set 1 in pipeline mode.
    void use(int k) {
        stim_ = st_[k]; cap_ = ca_[k]; run_ = ru_[k]; stim_map_ = sm_[k]; cap_map_ = cm_[k];
    }

    void start_run(uint32_t pass, uint32_t program_words, uint32_t stimulus_words) {
        run_.set_arg(0, prog_[pass]);
        run_.set_arg(3, program_words);
        run_.set_arg(4, stimulus_words);
        run_.start();
    }

    void launch_mode(uint32_t pass, uint32_t program_words, uint32_t stimulus_words, const std::string& mode) {
        start_run(pass, program_words, stimulus_words);
        finish_run(mode);
    }

    void finish_run(const std::string& mode) {
        ert_cmd_state state;
        if (mode == "poll") {
            auto begun = Clock::now();
            while (true) {
                state = run_.state();
                if (state != ERT_CMD_STATE_NEW && state != ERT_CMD_STATE_QUEUED &&
                    state != ERT_CMD_STATE_RUNNING && state != ERT_CMD_STATE_SUBMITTED) break;
                if (ns_since(begun, Clock::now()) > 2'000'000'000LL) { state = run_.wait(); break; }
            }
        } else {
            state = run_.wait();
        }
        if (state != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error("kernel run ended in state " + std::to_string(int(state)));
    }

    void program(uint32_t p) {
        const Pass& q = plan_.passes[p];
        if (holds_[q.fabric] == int(p)) return;
        auto t0 = Clock::now();
        stim_map_[0] = OP_END;
        stim_.sync(XCL_BO_SYNC_BO_TO_DEVICE, 4, 0);
        cap_map_[0] = cap_map_[1] = NO_VERDICT;
        cap_.sync(XCL_BO_SYNC_BO_TO_DEVICE, 8, 0);
        launch(p, uint32_t(q.program.size()), 1);
        cap_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 8, 0);
        if (cap_map_[0] == NO_VERDICT && cap_map_[1] == NO_VERDICT)
            throw std::runtime_error("programming run wrote no verdict");
        holds_[q.fabric] = int(p);
        result.programming_runs++;
        result.programming_ns += ns_since(t0, Clock::now());
    }

    // The stimulus of pass p for samples s0 .. s0 + nb - 1, worded straight into the mapped stimulus buffer: each
    // sample's CLEAR prefix and cycles back to back (sample b's tags number from 1 + b x cycles, the bundle's own
    // tag rule), one END. Returns its words.
    uint32_t build(uint32_t p, uint32_t s0, Census* census, uint32_t nb = 1) {
        const Pass& q = plan_.passes[p];
        uint32_t* w = stim_map_;
        size_t cap = stim_bytes_ / 4, n = 0;
        auto put = [&](uint32_t v) {
            if (n >= cap) throw std::runtime_error("stimulus over its buffer");
            w[n++] = v;
        };
        uint32_t spikes = 0, trefs = 0;
        for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t s = s0 + b;
        const Sample& x = plan_.samples[s];
        const uint32_t* out = out_ + size_t(s) * plan_.sample_stride;
        const size_t begun = n;
        for (uint32_t v : q.clear) put(v);
        for (uint32_t c = 0; c < plan_.C; ++c) {
            put(OP_TAG);
            put(1 + b * plan_.C + c);
            if (c >= q.latency) {
                const uint32_t* raster = x.raster.data() + size_t(c) * plan_.NIN;
                for (uint32_t slot = 0; slot < q.n_slots; ++slot) {
                    int32_t kind = q.kind[slot];
                    uint32_t count;
                    if (kind == -1) continue;
                    if (kind == -2) count = raster[q.index[slot]];
                    else if (kind == -3) count = 1;
                    else {
                        if (c == 0) continue;
                        const Pass& producer = plan_.passes[kind];
                        count = out[producer.out_offset + size_t(c - 1) * producer.neurons + q.index[slot]];
                    }
                    if (count == 0) continue;
                    for (uint32_t r = q.offsets[slot]; r < q.offsets[slot + 1]; ++r) {
                        uint32_t word = q.rowwords[r];
                        for (uint32_t k = 0; k < count; ++k) { put(OP_AER); put(q.fabric); put(word); }
                        spikes += count;
                    }
                }
            }
            if (plan_.emits_tref) { put(OP_AER); put(q.fabric); put(plan_.tref); ++trefs; }
            put(OP_WAIT);
            put(q.barrier);
        }
        if (ceiling_ && n - begun + 1 > q.max_words)
            throw std::runtime_error("stimulus of " + std::to_string(n - begun + 1) + " words over the bundle's ceiling " +
                                     std::to_string(q.max_words) + " (pass " + std::to_string(p) + ")");
        }
        put(OP_END);
        if (census) {
            *census = Census{uint32_t(q.clear.size()) * nb, plan_.C * nb, spikes, trefs, plan_.C * nb,
                             plan_.C * q.barrier * nb, uint32_t(n)};
        }
        return uint32_t(n);
    }

    // Capture back into per-cycle counts of (sample s, pass p). Returns events; device cycles via *cycles.
    uint32_t decode(uint32_t p, uint32_t s0, uint32_t* cycles, uint32_t* anomalies, uint32_t nb = 1) {
        const Pass& q = plan_.passes[p];
        uint32_t written = cap_map_[0];
        *cycles = cap_map_[1];
        for (uint32_t b = 0; b < nb; ++b)
            std::memset(out_ + size_t(s0 + b) * plan_.sample_stride + q.out_offset, 0, size_t(plan_.C) * q.neurons * 4);
        uint32_t odd = 0;
        const uint32_t* rec = cap_map_ + CAPTURE_HEADER_WORDS;
        for (uint32_t e = 0; e < written; ++e, rec += CAPTURE_RECORD_WORDS) {
            uint32_t tag = rec[0], core = rec[2], neuron = rec[3];
            if (core != q.fabric)
                throw std::runtime_error("capture record from fabric core " + std::to_string(core) +
                                         ", pass placed on " + std::to_string(q.fabric));
            // The certified executor folds by tag into (sample, cycle) and reads sample 0's rows of the pass's
            // neurons only; anything else is counted here, never folded.
            if (tag >= 1 && tag - 1 < plan_.C * nb && neuron < q.neurons) {
                uint32_t b = (tag - 1) / plan_.C, c = (tag - 1) % plan_.C;
                out_[size_t(s0 + b) * plan_.sample_stride + q.out_offset + size_t(c) * q.neurons + neuron]++;
            } else {
                ++odd;
            }
        }
        *anomalies = odd;
        return written;
    }

    // One pass of one sample: build, sync in, sentinel, launch, sync out, decode. Times every stage.
    void one_pass(uint32_t p, uint32_t s, PassRecord& rec, Census* census, uint32_t nb = 1) {
        auto t0 = Clock::now();
        uint32_t words = build(p, s, census, nb);
        auto t1 = Clock::now();
        stim_.sync(XCL_BO_SYNC_BO_TO_DEVICE, size_t(words) * 4, 0);
        auto t2 = Clock::now();
        cap_map_[0] = cap_map_[1] = NO_VERDICT;
        cap_.sync(XCL_BO_SYNC_BO_TO_DEVICE, 8, 0);
        auto t3 = Clock::now();
        launch(p, 1, words);
        auto t4 = Clock::now();
        if (o_.capture_sync == "full") {
            cap_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, cap_bytes_, 0);
        } else {
            cap_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 8, 0);
            uint32_t written = cap_map_[0];
            if (written != NO_VERDICT && written > 0 && written < o_.capture_events)
                cap_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, size_t(written) * CAPTURE_RECORD_WORDS * 4,
                          CAPTURE_HEADER_WORDS * 4);
        }
        auto t5 = Clock::now();
        if (cap_map_[0] == NO_VERDICT && cap_map_[1] == NO_VERDICT)
            throw std::runtime_error("the capture header still carries the no-verdict sentinel");
        if (cap_map_[0] >= o_.capture_events)
            throw std::runtime_error("capture truncated: " + std::to_string(cap_map_[0]) + " events");
        uint32_t cycles = 0, anomalies = 0;
        uint32_t events = decode(p, s, &cycles, &anomalies, nb);
        auto t6 = Clock::now();
        rec.batch = nb;
        rec.words = words; rec.events = events; rec.device_cycles = cycles; rec.anomalies = anomalies;
        rec.t_build = ns_since(t0, t1); rec.t_sync_in = ns_since(t1, t2); rec.t_poison = ns_since(t2, t3);
        rec.t_run = ns_since(t3, t4); rec.t_sync_out = ns_since(t4, t5); rec.t_decode = ns_since(t5, t6);
        rec.t_total = ns_since(t0, t6);
    }

    // The readout of sample s: the readout pass's window at the readout neurons, argmax with the first max.
    void readout(uint32_t s, uint32_t* scores, uint32_t* predicted) {
        const Pass& q = plan_.passes[plan_.readout_pos];
        const uint32_t* rows = out_ + size_t(s) * plan_.sample_stride + q.out_offset;
        uint32_t best = 0;
        for (uint32_t i = 0; i < plan_.R; ++i) {
            uint32_t n = plan_.readout_neurons[i], sum = 0;
            for (uint32_t c = q.latency; c < plan_.C && c < q.latency + plan_.L; ++c) sum += rows[size_t(c) * q.neurons + n];
            scores[i] = sum;
            if (i == 0 || sum > scores[best]) best = i;
        }
        *predicted = best;
    }

    // What a finished launch of pass p (samples s .. s + nb - 1) adds to the unit's records and checks.
    void account(uint32_t p, uint32_t s, uint32_t nb, const PassRecord& rec, const Census& census, bool checking,
                 bool keep_records) {
        const uint32_t P = plan_.P;
        if (checking) {
            result.check_cycles[size_t(s) * P + p] = rec.device_cycles;
            result.check_events[size_t(s) * P + p] = rec.events;
            result.check_census[size_t(s) * P + p] = census;
            if (p == 0 && plan_.with_frozen && nb == 1) {
                const auto& frozen = plan_.samples[s].frozen;
                result.frozen_first_checked++;
                if (frozen.size() != rec.words || std::memcmp(frozen.data(), stim_map_, size_t(rec.words) * 4) != 0)
                    result.frozen_first_mismatch++;
            }
        } else if (!expected_cycles_.empty() && expected_cycles_[size_t(s) * P + p] != rec.device_cycles) {
            result.cycle_mismatch++;
        }
        result.passes++;
        result.device_cycles += rec.device_cycles;
        if (keep_records && result.records.size() < o_.record_cap) result.records.push_back(rec);
    }

    // Pipeline mode: the launches of one pass over the samples on two buffer sets. Launch i + 1 is built, synced
    // and queued on the unit while launch i runs; launch i is then waited for, read back and decoded. Within a pass
    // the launches read only earlier passes' counts, so nothing a queued launch needs is still being written.
    void pass_pipelined(uint32_t p, uint64_t number, bool checking, bool keep_records) {
        const uint32_t S = plan_.S, B = o_.batch_of(p);
        std::vector<std::pair<uint32_t, uint32_t>> chunks;
        for (uint32_t s = 0; s < S; s += B) chunks.push_back({s, std::min(B, S - s)});
        PassRecord recs[2];
        Census cens[2];
        Clock::time_point began[2], queued[2];
        auto prep = [&](size_t i) {
            const int k = int(i % 2);
            use(k);
            PassRecord& rec = recs[k];
            rec = PassRecord{};
            rec.unit = slot_; rec.campaign = uint32_t(number); rec.sample = chunks[i].first; rec.pass = p;
            rec.batch = chunks[i].second;
            auto t0 = Clock::now();
            uint32_t words = build(p, chunks[i].first, checking ? &cens[k] : nullptr, chunks[i].second);
            auto t1 = Clock::now();
            stim_.sync(XCL_BO_SYNC_BO_TO_DEVICE, size_t(words) * 4, 0);
            auto t2 = Clock::now();
            cap_map_[0] = cap_map_[1] = NO_VERDICT;
            cap_.sync(XCL_BO_SYNC_BO_TO_DEVICE, 8, 0);
            auto t3 = Clock::now();
            start_run(p, 1, words);
            rec.words = words;
            rec.t_build = ns_since(t0, t1); rec.t_sync_in = ns_since(t1, t2); rec.t_poison = ns_since(t2, t3);
            began[k] = t0; queued[k] = t3;
        };
        auto finish = [&](size_t i) {
            const int k = int(i % 2);
            use(k);
            PassRecord& rec = recs[k];
            finish_run("wait");  // a queued run is waited for by blocking: see the queue benchmark
            auto t4 = Clock::now();
            cap_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 8, 0);
            uint32_t written = cap_map_[0];
            if (written != NO_VERDICT && written > 0 && written < o_.capture_events)
                cap_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, size_t(written) * CAPTURE_RECORD_WORDS * 4, CAPTURE_HEADER_WORDS * 4);
            auto t5 = Clock::now();
            if (cap_map_[0] == NO_VERDICT && cap_map_[1] == NO_VERDICT)
                throw std::runtime_error("the capture header still carries the no-verdict sentinel");
            if (cap_map_[0] >= o_.capture_events)
                throw std::runtime_error("capture truncated: " + std::to_string(cap_map_[0]) + " events");
            uint32_t cycles = 0, anomalies = 0;
            uint32_t events = decode(p, chunks[i].first, &cycles, &anomalies, chunks[i].second);
            auto t6 = Clock::now();
            rec.events = events; rec.device_cycles = cycles; rec.anomalies = anomalies;
            rec.t_run = ns_since(queued[k], t4); rec.t_sync_out = ns_since(t4, t5); rec.t_decode = ns_since(t5, t6);
            rec.t_total = ns_since(began[k], t6);
            account(p, chunks[i].first, chunks[i].second, rec, cens[k], checking, keep_records);
        };
        prep(0);
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i + 1 < chunks.size()) prep(i + 1);
            finish(i);
        }
        use(0);
    }

    // One campaign: every pass over every sample, passes in order (a core is programmed when it does not hold
    // its pass), then the readouts. ``checking`` keeps every pass's counts, cycles, events and census.
    void campaign(uint64_t number, bool checking, bool keep_records, Barrier* levels = nullptr) {
        const uint32_t S = plan_.S, P = plan_.P;
        const uint32_t L = plan_.spread ? plan_.levels : 1;
        for (uint32_t level = 0; level < L; ++level) {
        if (plan_.spread && level > 0) levels->arrive();
        for (uint32_t p = 0; p < P; ++p) {
            if (plan_.spread && (plan_.passes[p].slot != uint32_t(slot_) || plan_.passes[p].level != level)) continue;
            program(p);
            if (o_.pipeline) { pass_pipelined(p, number, checking, keep_records); continue; }
            const uint32_t B = o_.batch_of(p);
            for (uint32_t s = 0; s < S; s += B) {
                const uint32_t nb = std::min(B, S - s);
                PassRecord rec{};
                rec.unit = slot_; rec.campaign = uint32_t(number); rec.sample = s; rec.pass = p;
                Census census{};
                one_pass(p, s, rec, checking ? &census : nullptr, nb);
                account(p, s, nb, rec, census, checking, keep_records);
            }
        }
        }
        if (plan_.spread) {
            levels->arrive();  // every level done: the readout pass's counts are in the shared table
            if (slot_ != 0) { result.campaigns++; return; }
        }
        std::vector<uint32_t> scores(plan_.R);
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t predicted = 0;
            readout(s, scores.data(), &predicted);
            const Sample& x = plan_.samples[s];
            bool same = predicted == x.expected_predicted &&
                        std::equal(scores.begin(), scores.end(), x.expected_scores.begin());
            if (!same) result.readout_mismatch++;
            if (predicted == x.label) result.correct++;
            if (checking) {
                std::copy(scores.begin(), scores.end(), result.check_scores.begin() + size_t(s) * plan_.R);
                result.check_predicted[s] = predicted;
            }
        }
        if (checking) result.check_counts.assign(out_, out_ + size_t(S) * plan_.sample_stride);
        result.campaigns++;
        result.inferences += S;
    }

    void prepare_check() {
        size_t sp = size_t(plan_.S) * plan_.P;
        result.check_cycles.assign(sp, 0);
        result.check_events.assign(sp, 0);
        result.check_census.assign(sp, Census{});
        result.check_scores.assign(size_t(plan_.S) * plan_.R, 0);
        result.check_predicted.assign(plan_.S, 0);
    }

    void expect_cycles(const std::vector<uint32_t>& cycles) { expected_cycles_ = cycles; }

    UnitResult result;

private:
    const Plan& plan_;
    const Options& o_;
    int slot_;
    xrt::kernel kernel_;
    std::vector<xrt::bo> prog_;
    xrt::bo stim_, cap_;
    xrt::bo st_[2], ca_[2];
    xrt::run ru_[2];
    uint32_t* sm_[2] = {nullptr, nullptr};
    uint32_t* cm_[2] = {nullptr, nullptr};
    uint32_t* stim_map_ = nullptr;
    uint32_t* cap_map_ = nullptr;
    size_t stim_bytes_ = 0, cap_bytes_ = 0;
    xrt::run run_;
    std::vector<int> holds_;
    std::vector<uint32_t> outputs_;
    uint32_t* out_ = nullptr;
    std::vector<uint32_t> expected_cycles_;
    std::vector<uint32_t> host_stim_, host_cap_;
    bool ceiling_ = true;
};

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    size_t at = 0;
    while (at < s.size()) {
        size_t comma = s.find(',', at);
        if (comma == std::string::npos) comma = s.size();
        if (comma > at) v.push_back(std::stoi(s.substr(at, comma - at)));
        at = comma + 1;
    }
    return v;
}

void pin(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

template <typename T>
void write_vec(std::ofstream& f, const std::vector<T>& v) {
    uint64_t n = v.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    if (n) f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(T));
}


// ---------------------------------------------------------------------------------------------------------------
// Micro-benchmarks: each host term of a pass in isolation, for the lean executor's host description.
// ---------------------------------------------------------------------------------------------------------------

// The operators alone (no card): the transcode and the decode on synthetic activity at several spike rates.
int bench_ops(const Options& o) {
    Plan plan = load_plan(o.plan);
    Unit u(plan, o);
    std::FILE* f = std::fopen((o.out_prefix + ".ops.tsv").c_str(), "w");
    std::fprintf(f, "rate\tpass\tsample\tslots\tactive_slots\tcycles\tlatency\twords\tevents\tneurons\tbuild_ns\tdecode_ns\n");
    uint64_t x = o.seed * 0x9E3779B97F4A7C15ULL + 1;
    auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    const double rates[] = {0.0, 0.02, 0.05, 0.1, 0.2, 0.4};
    uint32_t S = std::min<uint32_t>(plan.S, 16);
    for (double rate : rates) {
        uint64_t threshold = uint64_t(rate * 18446744073709551615.0);
        auto& out = u.outputs();
        for (auto& v : out) v = (rate > 0 && rnd() < threshold) ? 1u : 0u;
        for (int rep = 0; rep < 3; ++rep) {
            for (uint32_t p = 0; p < plan.P; ++p) {
                const Pass& q = plan.passes[p];
                uint32_t active = 0;
                for (uint32_t k = 0; k < q.n_slots; ++k) active += q.kind[k] != -1;
                for (uint32_t s = 0; s < S; ++s) {
                    auto t0 = Clock::now();
                    uint32_t words = u.build(p, s, nullptr);
                    auto t1 = Clock::now();
                    // a synthetic capture of this pass at the same rate, in tag order
                    uint32_t* cap = u.capture_map();
                    uint32_t events = 0;
                    for (uint32_t c = 0; c < plan.C; ++c)
                        for (uint32_t n = 0; n < q.neurons; ++n)
                            if (rate > 0 && rnd() < threshold && events + 1 < o.capture_events) {
                                uint32_t* r = cap + CAPTURE_HEADER_WORDS + size_t(events) * CAPTURE_RECORD_WORDS;
                                r[0] = 1 + c; r[1] = c; r[2] = q.fabric; r[3] = n;
                                ++events;
                            }
                    cap[0] = events;
                    cap[1] = 0;
                    std::vector<uint32_t> keep(out.begin() + size_t(s) * plan.sample_stride + q.out_offset,
                                               out.begin() + size_t(s) * plan.sample_stride + q.out_offset + size_t(plan.C) * q.neurons);
                    uint32_t cycles = 0, odd = 0;
                    auto t2 = Clock::now();
                    u.decode(p, s, &cycles, &odd);
                    auto t3 = Clock::now();
                    std::copy(keep.begin(), keep.end(), out.begin() + size_t(s) * plan.sample_stride + q.out_offset);
                    if (rep > 0)
                        std::fprintf(f, "%.3f\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%lld\t%lld\n", rate, p, s, q.n_slots,
                                     active, plan.C, q.latency, words, events, q.neurons, (long long)ns_since(t0, t1),
                                     (long long)ns_since(t2, t3));
                }
            }
        }
    }
    std::fclose(f);
    std::printf("[bench] ops written to %s.ops.tsv\n", o.out_prefix.c_str());
    return 0;
}

// The card's terms: the launch of a pass of k WAIT cycles inside the pass skeleton (sentinel, launch, header back),
// by wait mode; and the transfers alone by size and direction.
int bench_device(const Options& o) {
    Plan plan = load_plan(o.plan);
    xrt::device dev(o.device);
    auto uuid = dev.load_xclbin(o.xclbin);
    Options opt = o;
    opt.named_units = true;
    opt.pipeline = (o.bench == "queue");
    if (opt.unit_indices.empty()) opt.unit_indices = {0};
    pin(o.cpus.empty() ? -1 : o.cpus[0]);
    Unit u(plan, opt, dev, uuid, 0);
    uint32_t* stim = u.stimulus_map();
    uint32_t* cap = u.capture_map();
    if (o.bench == "queue") {
        // Two runs of k WAIT cycles kept in flight on one unit: the period per run, against the device's k cycles,
        // is what a pipelined pass pays per launch on the card side.
        std::FILE* f = std::fopen((o.out_prefix + ".queue.tsv").c_str(), "w");
        std::fprintf(f, "mode\twait_cycles\truns\twall_ns\tdevice_cycles_per_run\n");
        const uint32_t waits[] = {0, 1000, 10000, 30000, 100000, 300000};
        // Only the blocking wait: a spin on a run's state while a second run is queued behind it never saw the
        // first complete on the card (session 73034 hung there and was cancelled).
        for (const char* mode : {"wait"}) {
            for (uint32_t k : waits) {
                uint32_t words;
                for (int set = 0; set < 2; ++set) {
                    u.use(set);
                    uint32_t* st = u.stimulus_map();
                    if (k == 0) { st[0] = OP_END; words = 1; }
                    else { st[0] = OP_TAG; st[1] = 1; st[2] = OP_WAIT; st[3] = k; st[4] = OP_END; words = 5; }
                    u.stimulus_bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, words * 4, 0);
                }
                int runs = k >= 100000 ? 100 : 400;
                uint32_t cycles = 0;
                auto t0 = Clock::now();
                u.use(0);
                u.start_run(0, 1, words);
                for (int r = 0; r < runs; ++r) {
                    int cur = r % 2;
                    if (r + 1 < runs) {
                        u.use(1 - cur);
                        uint32_t* cp = u.capture_map();
                        cp[0] = cp[1] = NO_VERDICT;
                        u.capture_bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, 8, 0);
                        u.start_run(0, 1, words);
                    }
                    u.use(cur);
                    u.finish_run(mode);
                    u.capture_bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, 8, 0);
                    cycles = u.capture_map()[1];
                }
                auto t1 = Clock::now();
                std::fprintf(f, "%s\t%u\t%d\t%lld\t%u\n", mode, k, runs, (long long)ns_since(t0, t1), cycles);
            }
        }
        std::fclose(f);
        std::printf("[bench] queue written to %s.queue.tsv\n", o.out_prefix.c_str());
    } else if (o.bench == "launch") {
        std::FILE* f = std::fopen((o.out_prefix + ".launch.tsv").c_str(), "w");
        std::fprintf(f, "mode\twait_cycles\trep\trun_ns\tdevice_cycles\tsentinel_ns\theader_ns\n");
        const uint32_t waits[] = {0, 100, 1000, 10000, 30000, 100000, 300000, 1000000, 3000000};
        for (const char* mode : {"poll", "wait"}) {
            opt.wait_mode = mode;
            for (uint32_t k : waits) {
                uint32_t words;
                if (k == 0) { stim[0] = OP_END; words = 1; }
                else { stim[0] = OP_TAG; stim[1] = 1; stim[2] = OP_WAIT; stim[3] = k; stim[4] = OP_END; words = 5; }
                u.stimulus_bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, words * 4, 0);
                int reps = k >= 1000000 ? 40 : (k >= 100000 ? 120 : 400);
                for (int r = 0; r < reps; ++r) {
                    auto t0 = Clock::now();
                    cap[0] = cap[1] = NO_VERDICT;
                    u.capture_bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, 8, 0);
                    auto t1 = Clock::now();
                    u.launch_mode(0, 1, words, mode);
                    auto t2 = Clock::now();
                    u.capture_bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, 8, 0);
                    auto t3 = Clock::now();
                    std::fprintf(f, "%s\t%u\t%d\t%lld\t%u\t%lld\t%lld\n", mode, k, r, (long long)ns_since(t1, t2), cap[1],
                                 (long long)ns_since(t0, t1), (long long)ns_since(t2, t3));
                }
            }
        }
        std::fclose(f);
        std::printf("[bench] launch written to %s.launch.tsv\n", o.out_prefix.c_str());
    } else {
        std::FILE* f = std::fopen((o.out_prefix + ".sync.tsv").c_str(), "w");
        std::fprintf(f, "direction\tbytes\trep\tns\n");
        size_t big = 4u << 20;
        xrt::bo bo(dev, big, xrt::bo::flags::normal, u.group(1));
        uint32_t* m = bo.map<uint32_t*>();
        std::memset(m, 0x5A, big);
        const size_t sizes[] = {8, 64, 512, 4096, 16384, 65536, 262144, 1048576, 4194304};
        for (int dir = 0; dir < 2; ++dir)
            for (size_t b : sizes) {
                int reps = b >= 1048576 ? 50 : 300;
                for (int r = 0; r < reps; ++r) {
                    auto t0 = Clock::now();
                    bo.sync(dir == 0 ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE, b, 0);
                    auto t1 = Clock::now();
                    std::fprintf(f, "%s\t%zu\t%d\t%lld\n", dir == 0 ? "to_device" : "from_device", b, r,
                                 (long long)ns_since(t0, t1));
                }
            }
        std::fclose(f);
        std::printf("[bench] sync written to %s.sync.tsv\n", o.out_prefix.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--xclbin") o.xclbin = val();
        else if (a == "--plan") o.plan = val();
        else if (a == "--out") o.out_prefix = val();
        else if (a == "--device") o.device = std::stoi(val());
        else if (a == "--units") { o.unit_indices = parse_list(val()); o.named_units = true; }
        else if (a == "--loop-s") o.loop_s = std::stod(val());
        else if (a == "--check") o.check = true;
        else if (a == "--wait") o.wait_mode = val();
        else if (a == "--capture-sync") o.capture_sync = val();
        else if (a == "--cpus") o.cpus = parse_list(val());
        else if (a == "--capture-events") o.capture_events = uint32_t(std::stoul(val()));
        else if (a == "--bench") o.bench = val();
        else if (a == "--batch") o.batch = uint32_t(std::stoul(val()));
        else if (a == "--batches") o.batches = parse_list(val());
        else if (a == "--pipeline") {
            // Two runs in flight on one unit hung on the card twice (sessions 73034 and 73035, XRT 2.18, this
            // kernel): the second run's start while the first runs is not served. Kept for the fake card only.
            if (!std::getenv("ODIN_LEAN_ALLOW_PIPELINE")) {
                std::fprintf(stderr, "REFUSING --pipeline: two runs in flight on one unit hung on the card "
                                     "(sessions 73034, 73035); set ODIN_LEAN_ALLOW_PIPELINE=1 on a fake card only\n");
                return 2;
            }
            o.pipeline = true;
        }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (o.bench == "ops") return bench_ops(o);
    if (o.bench == "queue" && !std::getenv("ODIN_LEAN_ALLOW_PIPELINE")) {
        std::fprintf(stderr, "REFUSING --bench queue: it hung on the card (sessions 73034, 73035)\n");
        return 2;
    }
    if (o.bench == "launch" || o.bench == "sync" || o.bench == "queue") return bench_device(o);
    if (o.xclbin.empty() || o.plan.empty() || o.out_prefix.empty()) {
        std::fprintf(stderr, "usage: --xclbin X --plan P --out PREFIX [--units 0,1,..] [--check] [--loop-s T] "
                             "[--wait wait|poll] [--capture-sync exact|full] [--cpus a,b,..]\n");
        return 2;
    }
    if (o.wait_mode != "wait" && o.wait_mode != "poll") { std::fprintf(stderr, "bad --wait\n"); return 2; }
    o.units = o.named_units ? int(o.unit_indices.size()) : 1;
    if (!o.named_units) o.unit_indices = {0};
    try {
        auto t_load0 = Clock::now();
        Plan plan = load_plan(o.plan);
        auto t_load1 = Clock::now();
        xrt::device dev(o.device);
        auto uuid = dev.load_xclbin(o.xclbin);
        auto t_xclbin = Clock::now();
        std::vector<std::unique_ptr<Unit>> units;
        for (int k = 0; k < o.units; ++k) units.emplace_back(new Unit(plan, o, dev, uuid, k));
        auto t_units = Clock::now();
        std::printf("[lean] plan %s: %u passes, %u cycles/sample, %u samples; %d unit(s); wait %s; capture %s; "
                    "plan load %.1f ms, xclbin %.1f ms, units %.1f ms\n",
                    o.plan.c_str(), plan.P, plan.C, plan.S, o.units, o.wait_mode.c_str(), o.capture_sync.c_str(),
                    ns_since(t_load0, t_load1) / 1e6, ns_since(t_load1, t_xclbin) / 1e6,
                    ns_since(t_xclbin, t_units) / 1e6);
        Barrier ready(o.units), levels(o.units);
        std::vector<uint32_t> shared;
        if (plan.spread) {
            if (int(plan.spread) != o.units)
                throw std::runtime_error("the plan spreads over " + std::to_string(plan.spread) + " units, --units names " +
                                         std::to_string(o.units));
            shared.assign(size_t(plan.S) * plan.sample_stride, 0);
            for (auto& u : units) u->share_outputs(shared.data());
        }
        std::atomic<bool> stop{false};
        std::vector<std::thread> threads;
        auto epoch = Clock::now();
        for (int k = 0; k < o.units; ++k) {
            threads.emplace_back([&, k]() {
                Unit& u = *units[k];
                bool arrived = false;
                try {
                    pin(k < int(o.cpus.size()) ? o.cpus[k] : -1);
                    if (o.check) {
                        u.prepare_check();
                        arrived = true;
                        ready.arrive();
                        u.result.t_start_ns = ns_since(epoch, Clock::now());
                        u.campaign(0, true, true, &levels);
                        u.result.t_end_ns = ns_since(epoch, Clock::now());
                    } else {
                        // One warm campaign fixes every pass's device cycles; the loop then counts any change.
                        u.prepare_check();
                        u.campaign(0, true, false, &levels);
                        u.expect_cycles(u.result.check_cycles);
                        u.result.campaigns = u.result.inferences = u.result.passes = 0;
                        u.result.readout_mismatch = u.result.correct = u.result.device_cycles = 0;
                        arrived = true;
                        ready.arrive();
                        auto start = Clock::now();
                        u.result.t_start_ns = ns_since(epoch, start);
                        uint64_t n = 1;
                        if (plan.spread) {
                            // One campaign is all units together: unit 0 decides when the loop ends.
                            while (true) {
                                u.campaign(n++, false, true, &levels);
                                if (k == 0 && ns_since(start, Clock::now()) >= int64_t(o.loop_s * 1e9)) stop = true;
                                levels.arrive();
                                if (stop.load()) break;
                            }
                        } else {
                            do {
                                u.campaign(n++, false, true);
                            } while (ns_since(start, Clock::now()) < int64_t(o.loop_s * 1e9));
                        }
                        auto end = Clock::now();
                        u.result.loop_ns = ns_since(start, end);
                        u.result.t_end_ns = ns_since(epoch, end);
                    }
                } catch (const std::exception& e) {
                    u.result.error = e.what();
                    g_abort = true;
                    if (!arrived) { try { ready.arrive(); } catch (...) {} }
                }
            });
        }
        for (auto& t : threads) t.join();
        int rc = 0;
        int64_t first_start = INT64_MAX, last_end = 0;
        uint64_t inferences = 0;
        for (int k = 0; k < o.units; ++k) {
            auto& r = units[k]->result;
            if (!r.error.empty()) { std::fprintf(stderr, "[lean] unit %d ERROR: %s\n", k, r.error.c_str()); rc = 1; continue; }
            first_start = std::min(first_start, r.t_start_ns);
            last_end = std::max(last_end, r.t_end_ns);
            inferences += r.inferences;
            std::printf("[lean] unit %d (odin_%d): %llu campaign(s), %llu inference(s), %llu pass(es), "
                        "readouts off frozen %llu, correct %llu, device-cycle changes %llu, programming runs %llu "
                        "(%.2f ms), frozen first-pass stimuli %u of %u differ, wall %.3f s\n",
                        k, o.unit_indices[k], (unsigned long long)r.campaigns, (unsigned long long)r.inferences,
                        (unsigned long long)r.passes, (unsigned long long)r.readout_mismatch,
                        (unsigned long long)r.correct, (unsigned long long)r.cycle_mismatch,
                        (unsigned long long)r.programming_runs, r.programming_ns / 1e6, r.frozen_first_mismatch,
                        r.frozen_first_checked, (r.t_end_ns - r.t_start_ns) / 1e9);
            if (r.readout_mismatch || r.cycle_mismatch || r.frozen_first_mismatch) rc = 1;
            std::string path = o.out_prefix + ".unit" + std::to_string(k) + ".bin";
            std::ofstream f(path, std::ios::binary);
            uint32_t head[8] = {0x4E41454C, 1, uint32_t(o.check), plan.S, plan.P, plan.R, uint32_t(plan.sample_stride),
                                uint32_t(sizeof(PassRecord))};
            f.write(reinterpret_cast<const char*>(head), sizeof(head));
            uint64_t stats[12] = {r.campaigns, r.inferences, r.passes, r.readout_mismatch, r.correct, r.cycle_mismatch,
                                  r.device_cycles, r.programming_runs, uint64_t(r.programming_ns), uint64_t(r.loop_ns),
                                  uint64_t(r.t_start_ns), uint64_t(r.t_end_ns)};
            f.write(reinterpret_cast<const char*>(stats), sizeof(stats));
            write_vec(f, r.records);
            write_vec(f, r.check_counts);
            write_vec(f, r.check_cycles);
            write_vec(f, r.check_events);
            write_vec(f, r.check_census);
            write_vec(f, r.check_scores);
            write_vec(f, r.check_predicted);
        }
        double window = (last_end - first_start) / 1e9;
        std::printf("[lean] window %.3f s, %llu inference(s) over %d unit(s): %.2f inferences/s; %s\n", window,
                    (unsigned long long)inferences, o.units, window > 0 ? inferences / window : 0.0,
                    rc == 0 ? "PASS" : "FAIL");
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[lean] REFUSED: %s\n", e.what());
        return 3;
    }
}
