#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: $0 --rocm DIR --out DIR [--targets LIST]   (a semicolon list; default: all, see below)" >&2
    echo "Default targets: gfx1201;gfx12-generic;gfx11-generic;gfx1100;gfx1150;gfx1151;gfx1152;gfx10-3-generic;gfx1030;gfx906;gfx908" >&2
    exit 2
}
bc=$(cd -- "$(dirname -- "$0")" && pwd -P)
src=$(dirname -- "$bc")
rocm=
out=
targets='gfx1201;gfx12-generic;gfx11-generic;gfx1100;gfx1150;gfx1151;gfx1152;gfx10-3-generic;gfx1030;gfx906;gfx908'
while (($#)); do
    [[ -n ${2:-} ]] || usage
    case "$1" in
        --rocm) rocm=$2 ;;
        --out) out=$2 ;;
        --targets) targets=$2 ;;
        *) usage ;;
    esac
    shift 2
done
[[ -n "$out" && -x "$rocm/bin/hipcc" && -n "$rocm" ]] || usage
rocm=$(cd -- "$rocm" && pwd -P)
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd -P)
export ROCM_PATH="$rocm"
export PATH="$rocm/bin:$PATH"
prefix="$out/prefix"

stage() {
    local dir=$1 rel=$2 keep=${3:-} file
    local -a found=()
    if [[ -n $keep && -f "$out/$home/$rel" ]]; then
        echo "Keeping the engine build's $rel"
        return
    fi
    for file in "$dir/$home/$rel" "$dir/$rel"; do
        if [[ -f "$file" ]]; then found+=("$file"); fi
    done
    if ((${#found[@]} != 1)); then
        echo "Expected one $rel in $dir" >&2
        exit 1
    fi
    mkdir -p -- "$(dirname -- "$out/$home/$rel")"
    cp -- "${found[0]}" "$out/$home/$rel"
}

home=radiance_home
common=(-G Ninja -DBUILD_TESTING=OFF
    -DCMAKE_HIP_COMPILER="$rocm/"lib/llvm/bin/clang++
    -DRAD_HIPCC="$rocm/"bin/hipcc
    -DRAD_HIP_RUNTIME="$rocm/"lib/libamdhip64.so
    -DRAD_HSA_RUNTIME="$rocm/"lib/libhsa-runtime64.so
)
engine=(-DRAD_GPU_TARGETS="$targets" -DCMAKE_BUILD_TYPE=Release -DRAD_BUILD_TESTS=OFF -DRAD_WITH_FFMPEG=ON
    -DBC_KV_CACHE_CMAKE="$bc/"engines/radiance/components/kv-cache/CMakeLists.txt
    -DBC_RECORDER_CMAKE="$bc/"engines/radiance/components/recorder/CMakeLists.txt
    -DBC_SCHEDULING_CMAKE="$bc/"engines/radiance/components/scheduling/CMakeLists.txt
    -DBC_SERVING_V2_CMAKE="$bc/"engines/radiance/components/serving/bc_serving_v2.cmake
    -DCMAKE_PROJECT_radiance_INCLUDE="$bc/"engines/radiance/components/moe-remote/native_build.cmake
)
rm -f -- "$out/$home/"kernels/libr3d.so "$out/$home/"kernels/libr2d.so "$out/$home/"kernels/libgeneric_gfx1030.so
cmake -S "$src" -B "$out" "${common[@]}" "${engine[@]}"
cmake --build "$out" --target all
cmake --install "$out" --prefix "$prefix"
dir="$out/components/"libgeneric-gfx11
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DR3_TARGETS=gfx1100
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/libgeneric-gfx11 -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" kernels/libgeneric_gfx11.so
stage "$dir" kernels/spechub_gfx11.so
cmake --build "$out" --target libr3moe libr3moe_gfx11
test -f "$out/$home/"kernels/libr3moe.so
test -f "$out/$home/"kernels/libr3moe_gfx11.so
cmake --build "$out" --target r3_moe_worker bc_expert_runners bc_moe_host
test -f "$out/$home/"helpers/libbc_moe_host.so
test -f "$out/$home/"helpers/libbc_expert_runners.so
test -f "$out/$home/"helpers/r3_moe_worker
dir="$out/components/"libr4d-bc
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/libr4d-bc -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" kernels/libr4d-bc.so
dir="$out/components/"libr2d-bc
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/libr2d-bc -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" kernels/libr2d-bc.so
dir="$out/components/"libr2d
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/libr2d -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" kernels/libr2d.so keep
stage "$dir" kernels/libgeneric_gfx1030.so keep
dir="$out/components/"libr3d-bc
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/libr3d-bc -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" kernels/libr3d-bc.so
dir="$out/components/"libexchange
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/libexchange -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" kernels/libexchange.so
stage "$dir" kernels/libexchange_gfx11.so
dir="$out/components/"libr3d
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/libr3d -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" kernels/libr3d.so keep
dir="$out/components/"serving
options=("-DCMAKE_PREFIX_PATH=$prefix"
    -DRADIANCE_SRC="$src"
)
cmake -S "$bc/"engines/radiance/components/serving -B "$dir" "${common[@]}" "${options[@]}"
cmake --build "$dir"
stage "$dir" bin/bc-serve
stage "$dir" bin/bc-release
stage "$dir" data/archs.yaml
stage "$dir" data/calibration.yaml
stage "$dir" data/helper_profile.yaml
test -x "$out/"bin/radiance
