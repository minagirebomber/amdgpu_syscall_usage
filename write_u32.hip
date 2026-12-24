// write_u32.hip
// 指定した (GPU) 仮想アドレスに 32bit 値を 1 回だけ書き込むカーネル。
//
// build (RX6600 = gfx1032):
//   hipcc --genco --offload-arch=gfx1032 -O2 write_u32.hip -o write_u32.bundle
//
//   !! hipcc --genco / clang --cuda-device-only の出力は素の ELF ではなく
//   !! "clang offload bundle" (__CLANG_OFFLOAD_BUNDLE__、新しい ROCm では圧縮された CCOB) のことが多い。
//   !! readelf / llvm-readelf / aql_dispatch.h のローダは ELF しか読めないので、必ず取り出すこと:
//
//   clang-offload-bundler --list    --type=o --input=write_u32.bundle
//   clang-offload-bundler --unbundle --type=o --input=write_u32.bundle \
//       --targets=hipv4-amdgcn-amd-amdhsa--gfx1032 --output=write_u32.co
//       (--list に出たエントリ名をそのまま --targets に使う。hip- か hipv4- かは環境による)
//
//   バンドルを作らせない方法 (clang のバージョンによる):
//   /opt/rocm/llvm/bin/clang++ -x hip --cuda-device-only --no-gpu-bundle-output \
//       --offload-arch=gfx1032 -O2 write_u32.hip -o write_u32.co
//
// 確認:
//   head -c 4 write_u32.co | xxd                    # 7f45 4c46 (ELF) であること
//   llvm-readelf -h write_u32.co                    # Machine: AMD GPU / OS/ABI: AMDGPU_HSA
//   llvm-readelf -s write_u32.co | grep write_u32   # write_u32 (FUNC) と write_u32.kd (OBJECT)
//   llvm-readelf -r write_u32.co                    # 再配置が空であること (ローダは再配置未対応)
//   llvm-objdump -d write_u32.co                    # global_store_dword / flat_store_dword が見える
//
// 引数 (kernarg レイアウト):
//   offset 0 : uint64_t va     書き込み先の仮想アドレス
//   offset 8 : uint32_t value  書き込む値
#include <hip/hip_runtime.h>
#include <stdint.h>

// extern "C" にするのはシンボル名を "write_u32" / "write_u32.kd" に固定するため
// (C++ のままだと _Z9write_u32mj.kd のようにマングルされる)
extern "C" __global__ void write_u32(uint64_t va, uint32_t value)
{
    uint32_t *p = reinterpret_cast<uint32_t *>(va);

    // system scope + release: CPU/他デバイスから見える形で書く。
    // (AQL パケット側の release fence = SYSTEM と合わせて、完了シグナルより前に可視化される)
    __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// 参考: アドレス固定版にしたい場合
//   extern "C" __global__ void write_fixed(uint32_t value)
//   { *(volatile uint32_t *)0x7f0000001000ull = value; }
