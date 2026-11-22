// bench.cu -- benchmark harness and correctness test driver.
//
// Every sort is run on the same generated input, checked against std::sort,
// and timed. Results go to the console and, with --out, to a CSV file.
//
// Timing method
//   GPU kernel_ms : CUDA events around run() only. Input is already on the
//                   device (copied from a pristine device buffer before each
//                   run, outside the timed region).
//   GPU e2e_ms    : CUDA events around H2D copy + run() + D2H copy, using
//                   pinned host memory.
//   CPU           : std::chrono::steady_clock around run(); there is no
//                   transfer, so kernel_ms == e2e_ms.
//   Each case runs `warmup` untimed times, then `reps` timed times. The
//   console shows the median; the CSV keeps every timed run.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "checker.h"
#include "cuda_check.cuh"
#include "data_gen.h"
#include "sort_api.h"

namespace {

// ------------------------------------------------------------------ options
struct Options {
    std::vector<const SortAlgo*> algos;
    std::vector<size_t> sizes;
    std::vector<Dist> dists;
    int reps = 5;
    int cpu_reps = 3;
    int warmup = 1;
    int cpu_max_log2 = 64;  // skip CPU sorts above 2^this
    uint64_t seed = 42;
    std::string out;
    bool check = true;
    bool test = false;
};

void usage() {
    std::printf(
        "Usage: bench [options]\n"
        "  --algo LIST       comma-separated sort ids or 'all' (default: all implemented)\n"
        "  --sizes LIST      10:27 = powers of two 2^10..2^27, 2^24 = one power of two,\n"
        "                    a plain number = exactly that many keys (e.g. 1000003);\n"
        "                    mix with commas (default: 10:20)\n"
        "  --dist LIST       uniform,sorted,reverse,dup or 'all' (default: uniform)\n"
        "  --reps N          timed runs per GPU case (default 5)\n"
        "  --cpu-reps N      timed runs per CPU case (default 3)\n"
        "  --warmup N        untimed runs before timing (default 1)\n"
        "  --cpu-max-log2 K  skip CPU sorts for n > 2^K\n"
        "  --seed S          input seed (default 42)\n"
        "  --out FILE        append results to FILE (CSV); also writes FILE.env.txt\n"
        "  --no-check        skip the correctness check (profiling runs)\n"
        "  --test            correctness suite on edge-case sizes, 1 run each;\n"
        "                    exits with code 1 if anything fails\n"
        "  --list            list all sorts and whether they are implemented\n"
        "  --info            print GPU and CUDA information\n");
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> parts;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
        if (!item.empty()) parts.push_back(item);
    return parts;
}

bool parse_sizes(const std::string& s, std::vector<size_t>* out) {
    for (const std::string& tok : split(s, ',')) {
        size_t colon = tok.find(':');
        if (tok.rfind("2^", 0) == 0) {  // "2^22" -> one power of two
            int k = std::atoi(tok.c_str() + 2);
            if (k < 0 || k > 40) return false;
            out->push_back(size_t(1) << k);
        } else if (colon != std::string::npos) {
            int a = std::atoi(tok.substr(0, colon).c_str());
            int b = std::atoi(tok.substr(colon + 1).c_str());
            if (a < 0 || b > 40 || a > b) return false;
            for (int k = a; k <= b; ++k) out->push_back(size_t(1) << k);
        } else {
            long long v = std::atoll(tok.c_str());
            if (v <= 0) return false;
            out->push_back(static_cast<size_t>(v));
        }
    }
    return !out->empty();
}

const std::vector<size_t>& test_sizes() {
    static const std::vector<size_t> s = {1,    2,    3,    7,     31,    32,      33,
                                          255,  256,  257,  1000,  1023,  1024,    1025,
                                          4097, 65537, 1000003, size_t(1) << 20};
    return s;
}

bool parse_args(int argc, char** argv, Options* o) {
    std::string algo_arg = "", sizes_arg = "10:20", dist_arg = "uniform";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--algo") algo_arg = next("--algo");
        else if (a == "--sizes") sizes_arg = next("--sizes");
        else if (a == "--dist") dist_arg = next("--dist");
        else if (a == "--reps") o->reps = std::atoi(next("--reps").c_str());
        else if (a == "--cpu-reps") o->cpu_reps = std::atoi(next("--cpu-reps").c_str());
        else if (a == "--warmup") o->warmup = std::atoi(next("--warmup").c_str());
        else if (a == "--cpu-max-log2") o->cpu_max_log2 = std::atoi(next("--cpu-max-log2").c_str());
        else if (a == "--seed") o->seed = std::strtoull(next("--seed").c_str(), nullptr, 10);
        else if (a == "--out") o->out = next("--out");
        else if (a == "--no-check") o->check = false;
        else if (a == "--test") o->test = true;
        else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return false; }
    }
    if (o->reps < 1 || o->cpu_reps < 1 || o->warmup < 0) {
        std::fprintf(stderr, "--reps and --cpu-reps must be >= 1, --warmup >= 0\n");
        return false;
    }

    // sorts
    size_t count = 0;
    const SortAlgo* const* list = all_algos(&count);
    if (algo_arg.empty() || algo_arg == "all") {
        for (size_t i = 0; i < count; ++i)
            if (list[i]->implemented) o->algos.push_back(list[i]);
    } else {
        for (const std::string& id : split(algo_arg, ',')) {
            const SortAlgo* s = find_algo(id.c_str());
            if (!s) { std::fprintf(stderr, "unknown sort '%s' (see --list)\n", id.c_str()); return false; }
            if (!s->implemented) {
                std::fprintf(stderr,
                             "sort '%s' is not implemented yet: set implemented=true in its .cu "
                             "file when it is ready\n", id.c_str());
                return false;
            }
            o->algos.push_back(s);
        }
    }

    // distributions
    if (o->test || dist_arg == "all") {
        o->dists = {Dist::Uniform, Dist::Sorted, Dist::Reverse, Dist::Dup};
    } else {
        for (const std::string& d : split(dist_arg, ',')) {
            Dist v;
            if (!parse_dist(d, &v)) { std::fprintf(stderr, "unknown distribution '%s'\n", d.c_str()); return false; }
            o->dists.push_back(v);
        }
    }

    // sizes
    if (o->test) {
        o->sizes = test_sizes();
        o->reps = o->cpu_reps = 1;
        o->warmup = 0;
        o->check = true;
    } else if (!parse_sizes(sizes_arg, &o->sizes)) {
        std::fprintf(stderr, "bad --sizes '%s'\n", sizes_arg.c_str());
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ helpers
std::string size_label(size_t n) {
    char buf[64];
    if ((n & (n - 1)) == 0) {
        int k = 0;
        while ((size_t(1) << k) < n) ++k;
        std::snprintf(buf, sizeof buf, "2^%d", k);
    } else {
        std::snprintf(buf, sizeof buf, "%zu", n);
    }
    return buf;
}

int log2_ceil(size_t n) {
    int k = 0;
    while ((size_t(1) << k) < n) ++k;
    return k;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

std::string device_info() {
    std::ostringstream s;
    int dev = 0, driver = 0, runtime = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    s << "GPU            : " << p.name << "\n"
      << "Compute cap.   : " << p.major << "." << p.minor << "\n"
      << "SMs            : " << p.multiProcessorCount << "\n"
      << "VRAM total     : " << total_b / (1024 * 1024) << " MiB\n"
      << "VRAM free      : " << free_b / (1024 * 1024) << " MiB\n"
      << "Shared mem/blk : " << p.sharedMemPerBlock / 1024 << " KiB\n"
      << "CUDA driver    : " << driver / 1000 << "." << (driver % 1000) / 10 << "\n"
      << "CUDA runtime   : " << runtime / 1000 << "." << (runtime % 1000) / 10 << "\n";
    return s.str();
}

// One row of the CSV.
struct Row {
    const SortAlgo* algo;
    size_t n;
    Dist dist;
    int run_id;
    double kernel_ms, e2e_ms;
    bool correct;
};

class CsvWriter {
   public:
    explicit CsvWriter(const std::string& path) {
        if (path.empty()) return;
        bool exists = std::ifstream(path).good();
        f_.open(path, std::ios::app);
        if (!f_) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
        if (!exists) f_ << "algo,version,n,distribution,run_id,kernel_ms,e2e_ms,correct\n";
    }
    void write(const Row& r) {
        if (!f_.is_open()) return;
        char buf[256];
        std::snprintf(buf, sizeof buf, "%s,%s,%zu,%s,%d,%.6f,%.6f,%d\n", r.algo->algo,
                      r.algo->version, r.n, dist_name(r.dist), r.run_id, r.kernel_ms,
                      r.e2e_ms, r.correct ? 1 : 0);
        f_ << buf;
        f_.flush();
    }

   private:
    std::ofstream f_;
};

// ------------------------------------------------------------------ runners
// Buffers shared by every sort for one (n, distribution) case.
struct CaseBuffers {
    size_t n = 0;
    uint32_t* h_in = nullptr;   // pinned, generated input (never modified)
    uint32_t* h_out = nullptr;  // pinned, result copied back / CPU work buffer
    std::vector<uint32_t> ref;  // std::sort of h_in
    uint32_t* d_in = nullptr;   // pristine copy of the input on the device
    uint32_t* d_keys = nullptr; // the buffer GPU sorts work on
};

bool check_or_report(const Options& o, const SortAlgo* a, const CaseBuffers& b, Dist d,
                     const char* phase, int run) {
    if (!o.check) return true;
    CheckResult r = check_against_reference(b.h_out, b.ref.data(), b.n);
    if (!r.ok)
        std::printf("    FAIL %s n=%zu %s (%s run %d): %s\n", a->id, b.n, dist_name(d), phase,
                    run, describe_failure(r).c_str());
    return r.ok;
}

// Returns false if any run produced a wrong result.
bool run_cpu(const Options& o, const SortAlgo* a, CaseBuffers& b, Dist d, CsvWriter& csv,
             std::vector<double>* times) {
    std::vector<unsigned char> ws(a->workspace_bytes(b.n));
    bool all_ok = true;
    for (int i = 0; i < o.warmup + o.cpu_reps; ++i) {
        std::memcpy(b.h_out, b.h_in, b.n * sizeof(uint32_t));
        auto t0 = std::chrono::steady_clock::now();
        a->run(b.h_out, b.n, ws.empty() ? nullptr : ws.data());
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        bool ok = check_or_report(o, a, b, d, i < o.warmup ? "warmup" : "timed", i);
        all_ok = all_ok && ok;
        if (i >= o.warmup) {
            int run = i - o.warmup;
            times->push_back(ms);
            csv.write(Row{a, b.n, d, run, ms, ms, ok});
        }
    }
    return all_ok;
}

bool run_gpu(const Options& o, const SortAlgo* a, CaseBuffers& b, Dist d, CsvWriter& csv,
             std::vector<double>* kernel_times, std::vector<double>* e2e_times) {
    const size_t bytes = b.n * sizeof(uint32_t);
    void* d_ws = nullptr;
    size_t ws_bytes = a->workspace_bytes(b.n);
    if (ws_bytes) CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    bool all_ok = true;

    // Warm-up: untimed kernel-only runs (also checked).
    for (int i = 0; i < o.warmup; ++i) {
        CUDA_CHECK(cudaMemcpy(b.d_keys, b.d_in, bytes, cudaMemcpyDeviceToDevice));
        a->run(b.d_keys, b.n, d_ws);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(b.h_out, b.d_keys, bytes, cudaMemcpyDeviceToHost));
        all_ok = check_or_report(o, a, b, d, "warmup", i) && all_ok;
    }

    for (int r = 0; r < o.reps; ++r) {
        // Kernel-only: data already on the device.
        CUDA_CHECK(cudaMemcpy(b.d_keys, b.d_in, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        a->run(b.d_keys, b.n, d_ws);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());
        float kernel_ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));
        CUDA_CHECK(cudaMemcpy(b.h_out, b.d_keys, bytes, cudaMemcpyDeviceToHost));
        bool ok_k = check_or_report(o, a, b, d, "kernel", r);

        // End-to-end: host -> device, sort, device -> host.
        std::memset(b.h_out, 0, bytes);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        CUDA_CHECK(cudaMemcpyAsync(b.d_keys, b.h_in, bytes, cudaMemcpyHostToDevice));
        a->run(b.d_keys, b.n, d_ws);
        CUDA_CHECK(cudaMemcpyAsync(b.h_out, b.d_keys, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());
        float e2e_ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&e2e_ms, start, stop));
        bool ok_e = check_or_report(o, a, b, d, "e2e", r);

        kernel_times->push_back(kernel_ms);
        e2e_times->push_back(e2e_ms);
        csv.write(Row{a, b.n, d, r, kernel_ms, e2e_ms, ok_k && ok_e});
        all_ok = all_ok && ok_k && ok_e;
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (d_ws) CUDA_CHECK(cudaFree(d_ws));
    return all_ok;
}

size_t max_gpu_workspace(const Options& o, size_t n) {
    size_t m = 0;
    for (const SortAlgo* a : o.algos)
        if (a->backend == Backend::GPU) m = std::max(m, a->workspace_bytes(n));
    return m;
}

bool any_gpu(const Options& o) {
    for (const SortAlgo* a : o.algos)
        if (a->backend == Backend::GPU) return true;
    return false;
}

}  // namespace

// ------------------------------------------------------------------ main
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list") == 0) {
            size_t count = 0;
            const SortAlgo* const* list = all_algos(&count);
            std::printf("%-12s %-8s %-6s %-4s %s\n", "id", "algo", "ver", "dev", "status");
            for (size_t k = 0; k < count; ++k)
                std::printf("%-12s %-8s %-6s %-4s %s\n", list[k]->id, list[k]->algo,
                            list[k]->version, list[k]->backend == Backend::GPU ? "GPU" : "CPU",
                            list[k]->implemented ? "ready" : "not implemented yet");
            return 0;
        }
        if (std::strcmp(argv[i], "--info") == 0) {
            std::printf("%s", device_info().c_str());
            return 0;
        }
    }

    Options o;
    if (!parse_args(argc, argv, &o)) return 2;
    if (o.algos.empty()) { std::fprintf(stderr, "no sorts selected\n"); return 2; }

    const bool gpu = any_gpu(o);
    if (gpu) std::printf("%s\n", device_info().c_str());
    if (!o.out.empty()) {
        std::ofstream env(o.out + ".env.txt", std::ios::app);
        env << "# bench run\n";
        for (int i = 0; i < argc; ++i) env << argv[i] << (i + 1 < argc ? " " : "\n");
        if (gpu) env << device_info();
        env << "reps=" << o.reps << " cpu_reps=" << o.cpu_reps << " warmup=" << o.warmup
            << " seed=" << o.seed << "\n\n";
    }
    CsvWriter csv(o.out);

    int failures = 0, cases = 0, skipped = 0;
    std::printf("%-12s %-10s %-8s %12s %12s  %s\n", "sort", "n", "dist", "kernel_ms",
                "e2e_ms", "result");

    for (size_t n : o.sizes) {
        CaseBuffers b;
        b.n = n;
        const size_t bytes = n * sizeof(uint32_t);
        bool gpu_fits = true;

        if (gpu) {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            size_t need = 2 * bytes + max_gpu_workspace(o, n) + (size_t(64) << 20);
            if (need > free_b) {
                std::printf("  skip GPU sorts at n=%s: need %zu MiB, only %zu MiB free\n",
                            size_label(n).c_str(), need >> 20, free_b >> 20);
                gpu_fits = false;
            } else {
                CUDA_CHECK(cudaMalloc(&b.d_in, bytes));
                CUDA_CHECK(cudaMalloc(&b.d_keys, bytes));
            }
            CUDA_CHECK(cudaMallocHost(&b.h_in, bytes));
            CUDA_CHECK(cudaMallocHost(&b.h_out, bytes));
        } else {
            b.h_in = static_cast<uint32_t*>(std::malloc(bytes));
            b.h_out = static_cast<uint32_t*>(std::malloc(bytes));
        }

        for (Dist d : o.dists) {
            generate_keys(b.h_in, n, d, o.seed);
            if (o.check) {
                b.ref.assign(b.h_in, b.h_in + n);
                std::sort(b.ref.begin(), b.ref.end());
            }
            if (b.d_in) CUDA_CHECK(cudaMemcpy(b.d_in, b.h_in, bytes, cudaMemcpyHostToDevice));

            for (const SortAlgo* a : o.algos) {
                bool ok;
                std::vector<double> kt, et;
                if (a->backend == Backend::CPU) {
                    if (log2_ceil(n) > o.cpu_max_log2) { ++skipped; continue; }
                    ok = run_cpu(o, a, b, d, csv, &kt);
                    et = kt;
                } else {
                    if (!gpu_fits) { ++skipped; continue; }
                    ok = run_gpu(o, a, b, d, csv, &kt, &et);
                }
                ++cases;
                if (!ok) ++failures;
                const char* status = !o.check ? "(not checked)" : ok ? "PASS" : "FAIL";
                std::printf("%-12s %-10s %-8s %12.4f %12.4f  %s\n", a->id, size_label(n).c_str(),
                            dist_name(d), median(kt), median(et), status);
                std::fflush(stdout);
            }
        }

        if (gpu) {
            CUDA_CHECK(cudaFreeHost(b.h_in));
            CUDA_CHECK(cudaFreeHost(b.h_out));
            if (b.d_in) CUDA_CHECK(cudaFree(b.d_in));
            if (b.d_keys) CUDA_CHECK(cudaFree(b.d_keys));
        } else {
            std::free(b.h_in);
            std::free(b.h_out);
        }
    }

    std::printf("\n%d case(s) run, %d failed, %d skipped. Times are medians.\n", cases,
                failures, skipped);
    if (!o.out.empty()) std::printf("Results appended to %s\n", o.out.c_str());
    return failures ? 1 : 0;
}
