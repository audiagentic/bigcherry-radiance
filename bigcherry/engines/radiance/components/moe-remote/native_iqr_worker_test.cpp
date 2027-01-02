// The helper's IQR expert GEMMs against a host decode of the same real expert (RUM38). One expert of an IQR container is
// selected, relaid and uploaded by the helper's own loader (Runner), and the row it selects is launched on its gate/up and
// down shapes; the card's own library's row, uploaded from its own layout hooks, runs the same inputs beside it. The
// reference takes the codes' values from libquant's decoder of the container (host C++, no kernel code) and the two scale
// planes as stored, and forms every output element in double.
// --requests replaces that with whole requests (ENG29): one runner for each DEVICE=PLUGIN[,PLUGIN...], all at once in this
// process, each answering synthetic requests through its own lanes; owners, rows, scales and weighted sums are checked
// against the host reference. Trellis-coded experts have no whole-request reference: rounding before the int8 step alone
// moves a request by more than the 0.5 % limit, and the GEMM check above is the tight one.
//   usage: native_iqr_worker_test RADIANCE_HOME - MODEL.rad [--layer L] [--format w4nl64|iq8r] --requests DEVICE=PLUGIN[,PLUGIN...] ...
//   usage: native_iqr_worker_test RADIANCE_HOME PLUGIN[,PLUGIN...] MODEL.rad [--layer L] [--expert E] [--host] [--like LIB.so] [--time] [--dump FILE]
// PLUGINs are the card type's archs.yaml list (the last one is the card's own library). --host stops before the first
// device call: the decode is checked against the container's stored trellis table and against the codes' own
// definition, on any machine.
#include <hip/hip_runtime.h>
#define main worker_program_main
#include "r3_moe_worker.cpp"
#undef main
#include "rad_quant.h"

#include <cmath>
#include <dlfcn.h>
#include <stdexcept>
#include <thread>

namespace iqr_check {
using r3_moe_gpu::Runner;

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
void hipok(hipError_t e) {
    require(e == hipSuccess, std::string("HIP: ") + hipGetErrorString(e));
}

/* One stored matrix: the container's planes, the codes' values, and its two scales. */
struct Matrix {
    const RadFileEntry* entry = nullptr;
    RadEncoding enc{};
    int64_t rows = 0, cols = 0;
    std::vector<std::vector<uint8_t>> planes;   /* by the encoding's plane index */
    std::vector<int8_t> value;                  /* [rows, cols], in the stored (transformed) basis */
    const float* row_scale() const { return reinterpret_cast<const float*>(planes[find("scale")].data()); }
    const float* column_scale() const { return reinterpret_cast<const float*>(planes[find("scale.col")].data()); }
    int find(const char* role) const {
        const int ix = rad_enc_find(&enc, role);
        require(ix >= 0, std::string("the container has no ") + role + " plane: not an IQR-V4 expert");
        return ix;
    }
    RadTensor tensor_of(const char* role) {
        const int ix = find(role);
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&enc.plane[ix], rows, cols, &pr, &pc);
        return r3_moe_gpu::tensor(planes[ix].data(), enc.plane[ix].dtype, {pr, pc});
    }
};

using DecodeAll = std::vector<const RadQuantizerInfo*>;
DecodeAll load_decoders(const std::string& path) {
    void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    require(lib != nullptr, "cannot load the quantiser plugin " + path + ": " + (lib ? "" : dlerror()));
    auto count = reinterpret_cast<int (*)()>(dlsym(lib, "rad_quant_count"));
    auto at = reinterpret_cast<const RadQuantizerInfo* (*)(int)>(dlsym(lib, "rad_quant_at"));
    require(count && at, "not a quantiser plugin: " + path);
    DecodeAll out;
    for (int i = 0; i < count(); ++i)
        if (at(i) && at(i)->decode) out.push_back(at(i));
    require(!out.empty(), "no decoder in " + path);
    return out;
}

Matrix read_matrix(const Container& model, uint32_t layer, uint32_t expert, int down, const DecodeAll& decoders) {
    Matrix m;
    m.entry = model.weight(layer, expert, down);
    require(m.entry != nullptr, "the container has no such expert");
    require(model.encoding(m.entry) != nullptr, "expert without an encoding");
    m.enc = *model.encoding(m.entry);
    require(rad_enc_is(&m.enc, "trellis"), "not a trellis-coded expert");
    rad_enc_view(m.entry->rank, m.entry->shape, &m.rows, &m.cols);
    m.planes.resize(m.enc.n_planes);
    for (int i = 0; i < int(m.enc.n_planes); ++i) {
        const RadFilePlane* plane = model.plane(m.entry, i);
        require(plane != nullptr, "missing plane");
        m.planes[i].resize(size_t(plane->bytes));
        require(model.pread_full(plane->offset, m.planes[i].data(), m.planes[i].size()), "plane read");
    }
    const int row_ix = m.find("scale"), col_ix = m.find("scale.col");
    require(m.enc.plane[row_ix].dtype == RAD_F32 && m.enc.plane[col_ix].dtype == RAD_F32 &&
                m.planes[row_ix].size() == size_t(m.rows) * sizeof(float) &&
                m.planes[col_ix].size() == size_t(m.cols / 128) * sizeof(float),
            "expected one f32 scale a row and one a 128 columns");
    /* The codes' values alone: the decoder multiplies the two scales in and undoes the transform, so it is given unit
     * scales and no transform; every output is then the table entry, an integer the float holds exactly. */
    RadEncoding bare = m.enc;
    bare.transform[0] = 0;
    std::vector<float> ones_row(size_t(m.rows), 1.0f), ones_col(size_t(m.cols / 128), 1.0f);
    std::vector<const void*> planes;
    for (const auto& p : m.planes) planes.push_back(p.data());
    planes[row_ix] = ones_row.data();
    planes[col_ix] = ones_col.data();
    RadQuantWeight w{};
    w.rows = m.rows; w.cols = m.cols;
    std::vector<float> out(size_t(m.rows) * size_t(m.cols));
    int rc = RAD_E_UNSUPPORTED;
    for (size_t i = 0; i < decoders.size() && rc == RAD_E_UNSUPPORTED; ++i)
        rc = decoders[i]->decode(&bare, &w, planes.data(), 0, m.rows, out.data());
    require(rc == RAD_OK, "libquant did not decode the expert (" + std::to_string(rc) + ")");
    m.value.resize(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        require(out[i] >= -127 && out[i] <= 127 && out[i] == std::floor(out[i]), "a decoded value is not an int8");
        m.value[i] = int8_t(out[i]);
    }
    return m;
}

/* The decode's own check, host only: the kernels compute a value from the two constants of trellis.mad, the decoder reads
 * the stored 65536-entry table; both must name the same integers, and a second reading of the codes (one tail-biting run of
 * `run` rows a column, the state the last 16 bits of codes) must give the decoder's output. */
void check_decode(const Matrix& m) {
    const uint32_t* mad = reinterpret_cast<const uint32_t*>(m.planes[m.find("trellis.mad")].data());
    const int8_t* table = reinterpret_cast<const int8_t*>(m.planes[m.find("trellis")].data());
    const int table_ix = m.find("trellis");
    require(m.planes[table_ix].size() == 65536 && m.enc.plane[m.find("codes")].dtype == RAD_U4, "expected four-bit codes and 65536 states");
    std::vector<int8_t> book(65536);
    for (uint32_t st = 0; st < 65536; ++st) {
        const uint32_t h = (((st & 0xFFFFFFu) * (mad[0] & 0xFFFFFFu)) + mad[1]) & 0x3F3F3F3Fu;
        book[st] = int8_t(int((h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)) - 126);
        require(book[st] == table[st], "the stored trellis table is not the one trellis.mad computes, at state " + std::to_string(st));
    }
    const int64_t run = m.enc.plane[table_ix].block[0];
    require(run > 0 && m.rows % run == 0, "the matrix is not whole trellis runs");
    const uint8_t* codes = m.planes[m.find("codes")].data();
    const size_t row_bytes = size_t(m.cols) / 2;
    for (int64_t j = 0; j < m.cols; ++j) {
        auto code = [&](int64_t r) { return uint32_t(codes[size_t(r) * row_bytes + size_t(j) / 2] >> (4 * (j & 1))) & 15u; };
        for (int64_t r0 = 0; r0 < m.rows; r0 += run) {
            uint32_t state = 0;
            for (int64_t r = r0 + run - 4; r < r0 + run; ++r) state = ((state << 4) | code(r)) & 0xFFFFu;
            for (int64_t r = r0; r < r0 + run; ++r) {
                state = ((state << 4) | code(r)) & 0xFFFFu;
                require(m.value[size_t(r) * size_t(m.cols) + size_t(j)] == book[state],
                        "libquant's decode differs from the codes at row " + std::to_string(r) + " column " + std::to_string(j));
            }
        }
    }
}

/* The reference and its bound, one element at a time.
 *
 * value: y[r][n] = row_scale[n] * sum_kb column_scale[kb] * a_scale[r][kb] * D, D = sum_{k in kb} a[r][k] * W[n][k], an
 * integer below 2^21, exact; the rest is in double.
 *
 * bound: what the kernels' f32 arithmetic can do to it (r4d_moe_iqr.hip and r3dh_moe_gemm_iqr.hip fold alike). Write
 * s_kb = column_scale[kb] * a_scale[r][kb], B = 12582912 (the bias 0x4B400000 an int32 accumulator starts from so that it
 * reads as an f32), u = 2^-24.
 *   - The bias: each unit is folded as acc = fma(B + d, s_kb, acc) and a factor sum fsum += s_kb, and B * fsum is taken out
 *     again every 8 units (kRbFlush). Both running values hold s_kb of up to min(8, units) steps, so each |s_kb| enters the
 *     magnitude of at most that many roundings of each, at magnitude (B + 128*127*126) |s_kb|. An element is the sum of at
 *     most 32 such partial accumulators (the dot path: a lane holds four columns). Error at most
 *     u * 2 * w * 32 * (B + 128*127*126) * S, w = min(8, units), S = sum_kb |s_kb|.
 *   - Ordinary f32 rounding (s_kb itself, the partials' additions, the row scale), at most 64 steps on any path:
 *     gamma_64 * sum_kb |s_kb * D|.
 *   - The bf16 store, round to nearest, 8 significant bits: 2^-8 of the value stored.
 * Unrouted rows (past the live count) are zero exactly. The bias term dominates and is a worst case: the bound catches a
 * wrong expert, unit or scale, and the printed errors say how close the row runs to plain bf16 rounding. */
struct Reference {
    std::vector<double> y, bound;
};
Reference reference(const Matrix& m, uint32_t live, const std::vector<int8_t>& act, const std::vector<float>& act_scale) {
    const int64_t K = m.cols, N = m.rows, units = K / 128;
    const double u = std::ldexp(1.0, -24), B = 12582912.0 + 128.0 * 127.0 * 126.0;
    const double gamma = 64 * u / (1 - 64 * u), w = double(std::min<int64_t>(8, units));
    Reference out;
    out.y.assign(size_t(live) * size_t(N), 0);
    out.bound.assign(out.y.size(), 0);
    for (uint32_t r = 0; r < live; ++r) {
        for (int64_t n = 0; n < N; ++n) {
            const int8_t* wr = m.value.data() + size_t(n) * size_t(K);
            double sum = 0, magnitude = 0, S = 0;
            for (int64_t kb = 0; kb < units; ++kb) {
                int64_t dot = 0;
                for (int64_t k = kb * 128; k < (kb + 1) * 128; ++k) dot += int(act[size_t(r) * size_t(K) + size_t(k)]) * int(wr[k]);
                const double s = double(m.column_scale()[kb]) * double(act_scale[size_t(r) * size_t(units) + size_t(kb)]);
                sum += s * double(dot);
                magnitude += std::fabs(s * double(dot));
                S += std::fabs(s);
            }
            const double rs = m.row_scale()[n], y = rs * sum;
            const double f32 = std::fabs(rs) * (u * 2 * w * 32 * B * S + gamma * magnitude);
            out.y[size_t(r) * size_t(N) + size_t(n)] = y;
            out.bound[size_t(r) * size_t(N) + size_t(n)] = f32 + std::ldexp(std::fabs(y) + f32, -8);
        }
    }
    return out;
}

double bf16_value(uint16_t v) {
    const uint32_t bits = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

/* Device memory the checks allocate, freed with the object. */
struct Device {
    std::vector<void*> owned;
    ~Device() { for (void* p : owned) (void)hipFree(p); }
    void* alloc(size_t bytes) {
        void* p = nullptr;
        hipok(hipMalloc(&p, std::max<size_t>(bytes, 1)));
        owned.push_back(p);
        return p;
    }
    template <class T> void* upload(const std::vector<T>& v) {
        void* p = alloc(v.size() * sizeof(T));
        hipok(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
};

/* A matrix as one row reads it: its device buffers and their dtypes. */
struct Stored {
    void* code = nullptr;
    void* scale = nullptr;
    uint32_t code_dtype = 0, scale_dtype = 0;
};
struct Column {
    std::string name;
    const RadKernelInfo* row = nullptr;
    Stored gu, dn;
};

struct Shapes {
    uint32_t hidden, mid, experts, top_k;
    r3_moe_gpu::RowShape row() const {
        return {{hidden, top_k, experts, r3::moe_shm::kMaxRows, r3::moe_shm::kActGroup, mid}, 128, "i8a8h", true};
    }
};

/* --dump FILE: the helper row's outputs, every case in order, to compare one card's bytes with another's.
 * --time: the helper row's kernel time, with a buffer larger than any card's cache written before each launch. */
FILE* g_dump = nullptr;
bool g_time = false;

/* One case: `tokens` routed rows, all to `expert`, launched as the helper launches the gate/up ("token" order) or the down
 * ("sorted" order) GEMM. Returns whether every element is inside its bound. */
bool run_case(const Column& column, const Shapes& shape, const Matrix& m, int down, uint32_t expert, uint32_t tokens,
              hipStream_t stream, std::vector<uint16_t>* result) {
    const int64_t N = m.rows, K = m.cols;
    const uint32_t routes = tokens * shape.top_k;
    Device dev;
    /* The inputs: int8 activations over the whole range, a positive scale a 128 columns. Token order reads row t of a
     * [tokens, K] matrix for sorted row t * top_k's token; sorted order reads row i for sorted row i. */
    const uint32_t input_rows = down ? routes : tokens;
    std::vector<int8_t> act(size_t(input_rows) * size_t(K));
    std::vector<float> scale(size_t(input_rows) * size_t(K / 128));
    uint64_t rng = 0x9e3779b97f4a7c15ull ^ (uint64_t(tokens) << 32) ^ uint64_t(down);
    auto next = [&] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return uint32_t(rng >> 16); };
    for (auto& v : act) v = int8_t(int(next() % 255u) - 127);
    for (auto& v : scale) v = float(1 + next() % 4096u) * 0x1p-18f;
    std::vector<int32_t> sorted(routes, -1), offsets(size_t(shape.experts) + 1, 0);
    for (uint32_t i = 0; i < tokens; ++i) sorted[i] = int32_t(i * shape.top_k);
    for (size_t e = size_t(expert) + 1; e < offsets.size(); ++e) offsets[e] = int32_t(tokens);
    std::vector<uint16_t> out(size_t(routes) * size_t(N), 0x7f95);

    const size_t classes = shape.experts / 2;
    const Stored& w = down ? column.dn : column.gu;
    const std::vector<void*> codes(classes, w.code), scales(classes, w.scale);
    void* code_table = dev.upload(codes);
    void* scale_table = dev.upload(scales);
    auto table = [&](void* data, uint32_t dtype, int64_t k) {
        RadTensor t = r3_moe_gpu::tensor(data, dtype, {int64_t(classes), N, k});
        t.stride[0] = 0; /* table form: data is a device array of per-entry pointers */
        return t;
    };
    std::vector<RadTensor> ts = {
        r3_moe_gpu::tensor(dev.upload(act), RAD_I8, {input_rows, K}),
        r3_moe_gpu::tensor(dev.upload(scale), RAD_F32, {input_rows, K / 128}),
        table(code_table, w.code_dtype, K),
        table(scale_table, w.scale_dtype, K / 128),
        r3_moe_gpu::tensor(dev.upload(sorted), RAD_I32, {routes}),
        r3_moe_gpu::tensor(dev.upload(offsets), RAD_I32, {int64_t(shape.experts) + 1}),
        table(code_table, w.code_dtype, K),
        table(scale_table, w.scale_dtype, K / 128),
        r3_moe_gpu::tensor(dev.upload(out), RAD_BF16, {routes, N}),
    };
    auto params = r3_moe_gpu::gemm_row_params(shape.row(), tokens, N, K, down ? 1 : 2, down ? "sorted" : "token", -1, -1);
    RadArgs a{};
    a.t = ts.data(); a.n_t = int(ts.size());
    a.p = params.data(); a.n_p = int(params.size());
    a.world_size = 1;
    if (column.row->scratch) {
        const int64_t need = column.row->scratch(&a);
        require(need >= 0, "the row refused the scratch query");
        a.scratch = dev.alloc(size_t(need));
        a.scratch_bytes = need;
    }
    hipEvent_t begin{}, end{};
    const bool timed = g_time && column.name == "helper";
    if (timed) {
        constexpr size_t kEvict = 256u << 20;
        void* cold = dev.alloc(kEvict);
        hipok(hipEventCreate(&begin));
        hipok(hipEventCreate(&end));
        hipok(hipMemsetAsync(cold, 1, kEvict, stream));
        hipok(hipEventRecord(begin, stream));
    }
    require(column.row->launch(&a, reinterpret_cast<RadStream>(stream)) == RAD_OK, column.name + ": launch refused");
    if (timed) hipok(hipEventRecord(end, stream));
    hipok(hipStreamSynchronize(stream));
    if (timed) {
        float ms = 0;
        hipok(hipEventElapsedTime(&ms, begin, end));
        std::printf("time    %-7s M=%-3u %.1f us\n", down ? "down" : "gate/up", tokens, 1000.0 * ms);
        hipok(hipEventDestroy(begin));
        hipok(hipEventDestroy(end));
    }
    hipok(hipMemcpy(out.data(), ts.back().data, out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    const Reference ref = reference(m, tokens, act, scale);
    double max_abs = 0, max_ratio = 0, err2 = 0, ref2 = 0;
    size_t worst = 0, rounded = 0, dirty = 0;
    for (size_t i = 0; i < ref.y.size(); ++i) {
        const double got = bf16_value(out[i]), err = std::fabs(got - ref.y[i]);
        const double ratio = err == 0 ? 0 : err / ref.bound[i];
        max_abs = std::max(max_abs, err);
        if (!(ratio <= max_ratio)) { max_ratio = ratio; worst = i; }   /* a NaN is the worst */
        err2 += err * err;
        ref2 += ref.y[i] * ref.y[i];
        rounded += out[i] == ::to_bf16(float(ref.y[i])) ? 1 : 0;
    }
    for (size_t i = ref.y.size(); i < out.size(); ++i) dirty += out[i] != 0 ? 1 : 0;
    const bool ok = max_ratio <= 1 && dirty == 0;
    std::printf("%-7s %-28s %-7s M=%-3u max_abs=%.6g rel_l2=%.3e max_err/bound=%.4f bf16(ref)=%.2f%% unrouted_nonzero=%zu %s\n",
                column.name.c_str(), column.row->name, down ? "down" : "gate/up", tokens, max_abs,
                ref2 > 0 ? std::sqrt(err2 / ref2) : 0.0, max_ratio, 100.0 * double(rounded) / double(ref.y.size()), dirty,
                ok ? "ok" : "FAIL");
    if (!ok)
        std::printf("        worst: sorted row %zu column %zu got %.9g reference %.17g bound %.6g\n", worst / size_t(N),
                    worst % size_t(N), bf16_value(out[worst]), ref.y[worst], ref.bound[worst]);
    out.resize(ref.y.size());
    *result = std::move(out);
    return ok;
}

double relative_difference(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double diff = 0, base = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_value(a[i]), y = bf16_value(b[i]);
        diff += (x - y) * (x - y);
        base += y * y;
    }
    return base > 0 ? std::sqrt(diff / base) : 0;
}

/* No card: the stored form each row asks for, built from one real expert's planes by its own layout hooks. `mine` is the
 * row `plugins` select, `like` the row of another library (KSR12: RDNA2 against RDNA3); they must be byte-equal, and the
 * int8-pair row, if the list has one, must not take these planes. */
void check_same_layout(const std::string& home, const std::string& plugins, const std::string& like, const Shapes& shape,
                       Matrix& gu, Matrix& dn) {
    rad::Registry registry;
    registry.set_code_device(-1);
    std::vector<std::string> names;
    for (size_t at = 0; at <= plugins.size();) {
        const size_t comma = std::min(plugins.find(',', at), plugins.size());
        names.push_back(plugins.substr(at, comma - at));
        at = comma + 1;
    }
    names.push_back(like);
    require(registry.load_dirs({home + "/kernels"}, names) == RAD_OK, "the kernel libraries load");
    auto built = [&](const RadKernelInfo* row, Matrix& m, int down, int operand) {
        const auto params = r3_moe_gpu::layout_row_params(shape.row(), m.rows, m.cols, down == 0);
        const bool codes = operand == 2;
        const int ix[3] = {m.find(codes ? "codes" : "scale"), m.find(codes ? "trellis" : "scale.col"), codes ? m.find("trellis.mad") : -1};
        std::vector<RadTensor> planes = {m.tensor_of(codes ? "codes" : "scale"), m.tensor_of(codes ? "trellis" : "scale.col")};
        if (codes) planes.push_back(m.tensor_of("trellis.mad"));
        const int count = int(planes.size());
        RadLayout layout{};
        std::vector<uint8_t> bytes;
        if (row->layout(params.data(), int(params.size()), operand, &m.enc, ix, planes.data(), count, &layout) != RAD_OK) return bytes;
        bytes.resize(size_t(layout.bytes));
        if (row->relayout(params.data(), int(params.size()), operand, &m.enc, ix, planes.data(), count, bytes.data(), layout.bytes) != RAD_OK)
            bytes.clear();
        return bytes;
    };
    for (int down = 0; down < 2; ++down) {
        Matrix& m = down ? dn : gu;
        rad::Geometry geometry;
        for (const auto& p : r3_moe_gpu::gemm_row_params(shape.row(), r3::moe_shm::kMaxRows, m.rows, m.cols, down ? 1 : 2,
                                                         down ? "sorted" : "token", -1, -1)) {
            if (p.kind == RAD_P_INT) geometry.set_i(p.key, p.ival);
            else geometry.set_s(p.key, p.sval);
        }
        auto first = [&](const std::vector<std::string>& libraries) -> const rad::KernelRow* {
            for (std::string library : libraries) {
                if (library.size() > 3 && library.compare(library.size() - 3, 3, ".so") == 0) library.resize(library.size() - 3);
                const rad::Registry::RowFilter reads = [&](const rad::KernelRow& row, const rad::Geometry&) {
                    return row.info->layout && row.info->relayout && !built(row.info, m, down, 2).empty() ? std::string()
                                                                                                        : std::string("refuses the planes");
                };
                rad::SelectionTrace why;
                const rad::KernelRow* row = registry.select_in(library, "moe_gemm_q", geometry, RAD_DOMAIN_DEVICE, &reads, &why);
                if (row && row->info) return row;
            }
            return nullptr;
        };
        std::vector<std::string> own_list(names.begin(), names.end() - 1);
        const rad::KernelRow* mine = first(own_list);
        const rad::KernelRow* other = first({like});
        const char* shape_name = down ? "down" : "gate/up";
        require(mine && other, std::string(shape_name) + ": a row takes the planes in both lists");
        require(std::string(mine->info->name) != "moe_gemm_i8a8_bc", std::string(shape_name) + ": the int8-pair row took trellis planes");
        for (int operand : {2, 3}) {
            const auto a = built(mine->info, m, down, operand), b = built(other->info, m, down, operand);
            require(!a.empty() && a == b, std::string(shape_name) + ": operand " + std::to_string(operand) + " of " + mine->info->name +
                                              " differs from " + other->info->name);
            std::printf("layout  %-7s operand %d: %s == %s, %zu bytes\n", shape_name, operand, mine->info->name, other->info->name, a.size());
        }
    }
}

/* The card's own library's row for the stored form, uploaded from the container's planes through that row's hooks. */
Stored upload_from_hooks(const RadKernelInfo* row, const Shapes& shape, Matrix& m, int down, Device& dev) {
    const auto params = r3_moe_gpu::layout_row_params(shape.row(), m.rows, m.cols, down == 0);
    const int code_ix[3] = {m.find("codes"), m.find("trellis"), m.find("trellis.mad")};
    const int scale_ix[2] = {m.find("scale"), m.find("scale.col")};
    const RadTensor code_planes[3] = {m.tensor_of("codes"), m.tensor_of("trellis"), m.tensor_of("trellis.mad")};
    const RadTensor scale_planes[2] = {m.tensor_of("scale"), m.tensor_of("scale.col")};
    Stored out;
    auto one = [&](int operand, const int* ix, const RadTensor* planes, int count, void** data, uint32_t* dtype) {
        RadLayout layout{};
        require(row->layout(params.data(), int(params.size()), operand, &m.enc, ix, planes, count, &layout) == RAD_OK &&
                    layout.bytes > 0, "the row's layout hook refused the expert");
        std::vector<uint8_t> bytes(size_t(layout.bytes));
        require(row->relayout(params.data(), int(params.size()), operand, &m.enc, ix, planes, count, bytes.data(),
                              layout.bytes) == RAD_OK, "the row's relayout hook refused the expert");
        *data = dev.upload(bytes);
        *dtype = layout.dtype;
    };
    one(2, code_ix, code_planes, 3, &out.code, &out.code_dtype);
    one(3, scale_ix, scale_planes, 2, &out.scale, &out.scale_dtype);
    return out;
}

struct Card { int device; std::string plugins; };

bc::serving::HelperSettings card_settings(const std::string& home, const std::string& plugins, const std::string& format = "iqr") {
    bc::serving::HelperSettings settings;
    settings.plugins = plugins;
    settings.radiance_home = home;
    settings.formats = format;
    settings.helper.count = settings.helper.engine_ranks = 1;
    settings.handoff.max_rows = 512;
    settings.small_lanes = {1, 8};
    return settings;
}

/* One runner on one card: experts of one layer, and requests of a small lane's, an odd and a large lane's rows. */
void answer_requests(const std::string& home, const std::string& path, uint32_t layer, const std::string& format, const Card& card) {
    r3_serving::RunnerContext context(card_settings(home, card.plugins, format), card.device);
    r3_serving::RunnerBinding bound(context);
    Container model;
    require(model.open(path.c_str()), "cannot open the container " + path);
    MoeWeightDesc weight{};
    require(bc::experts::backend_accepts(model, "fixture", format.c_str(), false, &weight), format + " admission");
    Runner runner(model);
    require(runner.open() && runner.set_weight_format(weight.format) && runner.prime_weight_layout(), "the helper's loader");
    require(runner.set_engine_world(1, 1), "world");
    SmallClasses classes{}; classes.rows[0] = 1; classes.rows[1] = 8; classes.count = 2;
    r3::replay::LanePlan plan{};
    require(r3::replay::lane_plan(classes.rows, classes.count, 512, 512 * model.top_k, model.top_k, &plan), "lane plan");
    require(runner.prepare_lanes(classes.rows, classes.count, 512, plan.open, 512 * model.top_k), "prepare lanes");
    Owned owned;
    for (uint32_t e = 0; e < model.experts && owned.expert.size() < 8; e += 3)
        if (model.weight(layer, e, 0) && model.weight(layer, e, 1)) owned.expert.push_back({layer, e});
    require(runner.allocate(owned.expert, 1024ull * 1024 * 1024, true), "the helper's expert arena");
    for (uint32_t rows : {1u, 5u, 128u})
        require(compare_mode(model, runner, owned, layer, rows, classes, 512, false, 0) == 0,
                "a request of " + std::to_string(rows) + " rows");
}

int answer_on_cards(const std::string& home, const std::string& path, uint32_t layer, const std::string& format, const std::vector<Card>& cards) {
    std::vector<std::string> errors(cards.size());
    std::vector<std::thread> threads;
    for (size_t i = 0; i < cards.size(); ++i)
        threads.emplace_back([&, i] {
            try { answer_requests(home, path, layer, format, cards[i]); }
            catch (const std::exception& error) { errors[i] = error.what(); }
        });
    for (auto& t : threads) t.join();
    for (size_t i = 0; i < cards.size(); ++i) {
        require(errors[i].empty(), "device " + std::to_string(cards[i].device) + ": " + errors[i]);
        std::printf("requests: device %d ok\n", cards[i].device);
    }
    return 0;
}

int run(int argc, char** argv) {
    require(argc >= 4, "usage: native_iqr_worker_test RADIANCE_HOME PLUGIN[,PLUGIN...] MODEL.rad [--layer L] [--expert E] [--host [--like LIB.so]] [--time] [--dump FILE]");
    const std::string home = argv[1], plugins = argv[2], path = argv[3];
    uint32_t layer = 0, expert = 0;
    bool host_only = false;
    std::string like, format = "w4nl64";
    std::vector<Card> cards;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--host") host_only = true;
        else if (a == "--like" && i + 1 < argc) like = argv[++i];
        else if (a == "--time") g_time = true;
        else if (a == "--format" && i + 1 < argc) format = argv[++i];
        else if (a == "--requests")
            for (; i + 1 < argc && std::strchr(argv[i + 1], '='); ++i) {
                const std::string card = argv[i + 1];
                const size_t at = card.find('=');
                cards.push_back({std::stoi(card.substr(0, at)), card.substr(at + 1)});
            }
        else if (a == "--dump" && i + 1 < argc) require((g_dump = std::fopen(argv[++i], "wb")) != nullptr, "cannot write the dump");
        else if (a == "--layer" && i + 1 < argc) layer = uint32_t(std::stoul(argv[++i]));
        else if (a == "--expert" && i + 1 < argc) expert = uint32_t(std::stoul(argv[++i]));
        else require(false, "unknown argument " + a);
    }
    if (!cards.empty()) return answer_on_cards(home, path, layer, format, cards);
    Container model;
    require(model.open(path.c_str()), "cannot open the container " + path);
    const DecodeAll decoders = load_decoders(home + "/quantizers/libquant.so");
    Matrix gu = read_matrix(model, layer, expert, 0, decoders), dn = read_matrix(model, layer, expert, 1, decoders);
    check_decode(gu);
    check_decode(dn);
    require(gu.cols == model.hidden && dn.rows == model.hidden && gu.rows == 2 * dn.cols, "unexpected expert shape");
    const Shapes shape{model.hidden, uint32_t(dn.cols), model.experts, model.top_k};
    std::printf("layer %u expert %u: gate/up %lldx%lld, down %lldx%lld, decode agrees with the stored table and the codes\n",
                layer, expert, (long long)gu.rows, (long long)gu.cols, (long long)dn.rows, (long long)dn.cols);
    if (!like.empty()) check_same_layout(home, plugins, like, shape, gu, dn);
    if (host_only) return 0;

    r3_serving::RunnerContext context(card_settings(home, plugins));
    r3_serving::RunnerBinding bound(context);
    MoeWeightDesc weight{};
    require(bc::experts::backend_accepts(model, "fixture", "iqr", false, &weight), "IQR admission");
    Runner runner(model);
    require(runner.open() && runner.set_weight_format(weight.format) && runner.prime_weight_layout(), "the helper's loader");
    require(runner.set_engine_world(1, 1), "world");
    SmallClasses classes{}; classes.rows[0] = 1; classes.rows[1] = 8; classes.count = 2;
    r3::replay::LanePlan plan{};
    require(r3::replay::lane_plan(classes.rows, classes.count, 512, 512 * shape.top_k, shape.top_k, &plan), "lane plan");
    require(runner.prepare_lanes(classes.rows, classes.count, 512, plan.open, 512 * shape.top_k), "prepare lanes");
    Owned owned;
    owned.expert = {{layer, expert}};
    require(runner.allocate(owned.expert, 256ull * 1024 * 1024, true), "the helper's expert arena");
    std::vector<int32_t> slots(model.experts);
    for (uint32_t e = 0; e < model.experts; ++e) slots[e] = int32_t(e);
    require(runner.load_layer(layer, owned.expert, slots.data()), "the helper's upload of the expert");
    const auto* held = runner.resident(layer, expert);
    require(held != nullptr, "the expert is not resident");

    Device dev;
    hipDeviceProp_t props{};
    hipok(hipGetDeviceProperties(&props, 0));
    Column helper{"helper", runner.gemm_row(), {}, {}};
    helper.gu = {held->gu.code, held->gu.scale, held->gu.code_dtype, held->gu.scale_dtype};
    helper.dn = {held->dn.code, held->dn.scale, held->dn.code_dtype, held->dn.scale_dtype};

    std::string own = plugins.substr(plugins.find_last_of(',') + 1);
    if (own.size() > 3 && own.compare(own.size() - 3, 3, ".so") == 0) own.resize(own.size() - 3);
    rad::Geometry geometry;
    for (const auto& p : r3_moe_gpu::gemm_row_params(shape.row(), r3::moe_shm::kMaxRows, gu.rows, gu.cols, 2, "token", -1, -1)) {
        if (p.kind == RAD_P_INT) geometry.set_i(p.key, p.ival);
        else geometry.set_s(p.key, p.sval);
    }
    const rad::Registry::RowFilter reads_it = [&](const rad::KernelRow& row, const rad::Geometry&) {
        if (!row.info->layout || !row.info->relayout) return std::string("no layout hooks");
        const auto params = r3_moe_gpu::layout_row_params(shape.row(), gu.rows, gu.cols, true);
        const int ix[3] = {gu.find("codes"), gu.find("trellis"), gu.find("trellis.mad")};
        const RadTensor planes[3] = {gu.tensor_of("codes"), gu.tensor_of("trellis"), gu.tensor_of("trellis.mad")};
        RadLayout out{};
        const int rc = row.info->layout(params.data(), int(params.size()), 2, &gu.enc, ix, planes, 3, &out);
        return rc == RAD_OK ? std::string() : "layout hook refused the encoding (" + std::to_string(rc) + ")";
    };
    rad::SelectionTrace why;
    const rad::KernelRow* stock = runner.kernel_registry().select_in(own, "moe_gemm_q", geometry, RAD_DOMAIN_DEVICE, &reads_it, &why);
    require(stock && stock->info, "the card's own library " + own + " has no row for the stored form: " + why.reason);
    Column other{"own-lib", stock->info, {}, {}};
    other.gu = upload_from_hooks(stock->info, shape, gu, 0, dev);
    other.dn = upload_from_hooks(stock->info, shape, dn, 1, dev);

    std::printf("card %s; helper row %s, %s's row %s%s\n", props.gcnArchName, helper.row->name, own.c_str(), other.row->name,
                helper.row == other.row ? " (the same row: the columns differ only in who uploaded the expert)" : "");
    hipStream_t stream{};
    hipok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    bool ok = true;
    for (int down = 0; down < 2; ++down)
        for (uint32_t tokens : {1u, 2u, 3u, 8u, 17u, 64u, 300u, 512u}) {
            std::vector<uint16_t> mine, theirs;
            const Matrix& m = down ? dn : gu;
            ok = run_case(helper, shape, m, down, expert, tokens, stream, &mine) && ok;
            if (g_dump) require(std::fwrite(mine.data(), sizeof(uint16_t), mine.size(), g_dump) == mine.size(), "the dump is short");
            ok = run_case(other, shape, m, down, expert, tokens, stream, &theirs) && ok;
            std::printf("        helper vs %s: rel_l2=%.3e\n", own.c_str(), relative_difference(mine, theirs));
        }
    hipok(hipStreamDestroy(stream));
    if (g_dump) require(std::fclose(g_dump) == 0, "the dump did not close");
    std::printf("native_iqr_worker_test: %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
}  // namespace iqr_check

int main(int argc, char** argv) {
    try {
        return iqr_check::run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
