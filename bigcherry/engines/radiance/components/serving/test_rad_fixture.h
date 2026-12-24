#pragma once
// Test only: writes a small, valid .rad container of routed W4NL64 experts (the format every helper card type runs),
// directory, planes and encoding real and payload zero, so the expert ownership planner can be tested without a model.
#include "rad_encoding.h"
#include "rad_format.h"

#include <set>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace bc::test {

/* A calibration profile in the container (RadFileProfile[]): distinct shares, expert (0,0) the coldest, every expert once. */
inline std::vector<RadFileProfile> embedded_profile(uint32_t layers, uint32_t experts) {
    std::vector<RadFileProfile> out;
    const uint32_t n = layers * experts;
    for (uint32_t i = 0; i < n; ++i)
        out.push_back(RadFileProfile{int32_t(i / experts), int32_t(i % experts), float((i * 37u) % n + 1u) / 100.0f, 0.0f});
    return out;
}

/* profile may be empty (a container converted without calibration). */
inline void write_rad(const std::filesystem::path& path, uint32_t layers, uint32_t experts, uint32_t hidden,
                      uint32_t intermediate, const std::vector<RadFileProfile>& profile,
                      uint32_t text_layers = 0, uint32_t draft_intermediate = 0, bool mx_up = false,
                      const std::set<std::pair<uint32_t, uint32_t>>& absent = {}, uint32_t top_k = 1) {
    /* text_layers: written as the n_layers metadata; later layers are draft layers, `draft_intermediate` wide
     * (0: like the trunk). */
    RadEncoding enc;
    rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, "w4nl");
    rad_enc_add_plane(&enc, "codes", RAD_U4, 1, 1);
    rad_enc_add_table(&enc, "table", RAD_F16, 1, 16);
    rad_enc_add_plane(&enc, "scale", RAD_F8E4M3, 1, 64);
    if (mx_up) enc = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    if (!rad_enc_valid(&enc)) throw std::logic_error("test .rad: invalid encoding");

    std::vector<RadFileEntry> dir;
    std::vector<RadFilePlane> planes;
    const uint64_t header = sizeof(RadFileHeader);
    const uint64_t n_entries = uint64_t(layers) * experts * 2;
    const uint64_t dir_off = header, plane_off = dir_off + n_entries * sizeof(RadFileEntry);
    const uint64_t enc_off = plane_off + n_entries * enc.n_planes * sizeof(RadFilePlane);
    const uint64_t prof_off = enc_off + sizeof(RadEncoding);
    const char key[] = "weight\0n_layers\0n_expert_used";
    const uint64_t str_off = prof_off + profile.size() * sizeof(RadFileProfile);
    const uint64_t meta_off = str_off + 32;
    uint64_t data = (meta_off + 2 * sizeof(RadFileKV) + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
    const uint64_t data_off = data;
    for (uint32_t l = 0; l < layers; ++l)
        for (uint32_t e = 0; e < experts; ++e)
            for (uint32_t slot = 0; slot < 2; ++slot) {
                if (absent.count({l, e})) continue;   // a protected expert: no unit in the table
                // gate+up [2 x intermediate, hidden]; down [hidden, intermediate]
                const uint32_t width = text_layers && l >= text_layers && draft_intermediate ? draft_intermediate
                                                                                              : intermediate;
                const int64_t rows = slot == 0 ? (mx_up ? 1 : 2) * int64_t(width) : hidden;
                const int64_t cols = slot == 0 ? int64_t(hidden) : width;
                RadFileEntry d{};
                d.enc = 0;
                d.rank = 2;
                d.shape[0] = rows;
                d.shape[1] = cols;
                d.layer = int32_t(l);
                d.expert = int32_t(e);
                d.slot = int32_t(slot);
                d.n_planes = enc.n_planes;
                d.plane_first = planes.size();
                d.offset = data;
                const uint64_t sizes[3] = {uint64_t(rows * cols / 2), mx_up ? uint64_t(rows * cols / 32) : 32, uint64_t(rows * cols / 64)};
                for (int i = 0; i < enc.n_planes; ++i) {
                    const uint64_t b = sizes[i];
                    planes.push_back({data, b});
                    data += (b + RAD_ALIGN_SUB - 1) / RAD_ALIGN_SUB * RAD_ALIGN_SUB;
                }
                d.bytes = data - d.offset;
                data = (data + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT * RAD_ALIGN_UNIT;
                dir.push_back(d);
            }
    RadFileHeader h{};
    h.magic = RAD_MAGIC;
    h.version = RAD_FORMAT_VER;
    h.file_bytes = data;
    h.dir_off = dir_off;
    h.dir_count = dir.size();
    h.plane_off = plane_off;
    h.plane_count = planes.size();
    h.enc_off = enc_off;
    h.enc_count = 1;
    h.prof_off = profile.empty() ? 0 : prof_off;
    h.prof_count = profile.size();
    h.data_off = data_off;
    h.data_bytes = data - data_off;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    auto put = [&](uint64_t at, const void* p, size_t n) {
        out.seekp(std::streamoff(at));
        out.write(static_cast<const char*>(p), std::streamsize(n));
    };
    put(0, &h, sizeof h);
    put(dir_off, dir.data(), dir.size() * sizeof(RadFileEntry));
    put(plane_off, planes.data(), planes.size() * sizeof(RadFilePlane));
    put(enc_off, &enc, sizeof enc);
    if (!profile.empty()) put(prof_off, profile.data(), profile.size() * sizeof(RadFileProfile));
    if (text_layers || top_k) {
        RadFileKV kv[2]{};
        auto add = [&](uint64_t offset, uint32_t value) {
            auto& entry = kv[h.meta_count++];
            entry.key = offset;
            entry.type = RAD_P_INT;
            entry.v.i = value;
        };
        if (text_layers) add(sizeof("weight"), text_layers);
        if (top_k) add(sizeof("weight\0n_layers"), top_k);
        h.str_off = str_off;
        h.str_bytes = sizeof key;
        h.meta_off = meta_off;
        put(str_off, key, sizeof key);
        put(meta_off, &kv, sizeof kv);
        put(0, &h, sizeof h);
    }
    const char zero = 0;
    put(data - 1, &zero, 1);
    if (!out) throw std::runtime_error("test .rad: cannot write " + path.string());
}

}  // namespace bc::test
