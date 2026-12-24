// aql_dispatch.h  (single header, C11, gcc/clang)
//
// 1. write_u32.co (HIP でビルドした code object) を GPU 実行可能メモリにロード
// 2. AQL kernel dispatch packet を組み立てて AQL キューに投入
// 3. GPU がカーネルで書き込んだ値を CPU が確認するテスト (aql_write_u32_test)
//
// 前提 (呼び出し側が用意するもの):
//   - KFD_IOC_QUEUE_TYPE_COMPUTE_AQL で作成済みのキュー
//       ring : GPU マップ済み。64B * nslots (nslots は 2 の冪) ※ ring_size == nslots*64
//       desc : amd_queue_t 用の GPU マップ済み 1 ページ BO (rptr/wptr はこの中: write@0x38, read@0x80)
//       doorbell : mmap 済みの 64bit ドアベル
//   - gpu_alloc: 「CPU から読み書きでき、CPU VA == GPU VA」になる GPU マップ済みメモリを返す関数
//       (kfdq.c の userptr 方式なら ALLOC_MEMORY_OF_GPU + MAP_MEMORY_TO_GPU)
//       executable=1 のときは KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE を付けること
#ifndef AQL_DISPATCH_H
#define AQL_DISPATCH_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <elf.h>

#ifndef EM_AMDGPU
#define EM_AMDGPU 224
#endif

#define AQL_PAGE 4096u
#define AQL_ALIGN_UP(x, a) (((x) + (a) - 1) / (a) * (a))

/* ===================== AQL パケット ===================== */

enum {
    AQL_PKT_VENDOR_SPECIFIC = 0,   /* ゼロ初期化したキューは「有効なベンダパケット」の山になる! */
    AQL_PKT_INVALID         = 1,
    AQL_PKT_KERNEL_DISPATCH = 2,
    AQL_PKT_BARRIER_AND     = 3,
    AQL_PKT_AGENT_DISPATCH  = 4,
    AQL_PKT_BARRIER_OR      = 5,
};
enum { AQL_FENCE_NONE = 0, AQL_FENCE_AGENT = 1, AQL_FENCE_SYSTEM = 2 };

#define AQL_HDR_TYPE_SHIFT     0
#define AQL_HDR_BARRIER_SHIFT  8
#define AQL_HDR_ACQUIRE_SHIFT  9
#define AQL_HDR_RELEASE_SHIFT  11

static inline uint16_t aql_make_header(int type, int barrier, int acquire, int release)
{
    return (uint16_t)((type    << AQL_HDR_TYPE_SHIFT)    |
                      (barrier << AQL_HDR_BARRIER_SHIFT) |
                      (acquire << AQL_HDR_ACQUIRE_SHIFT) |
                      (release << AQL_HDR_RELEASE_SHIFT));
}

struct aql_dispatch_packet {            /* hsa_kernel_dispatch_packet_t, 64 bytes */
    uint16_t header;                    /*  0 */
    uint16_t setup;                     /*  2  bits[1:0] = dimensions */
    uint16_t workgroup_size_x;          /*  4 */
    uint16_t workgroup_size_y;          /*  6 */
    uint16_t workgroup_size_z;          /*  8 */
    uint16_t reserved0;                 /* 10 */
    uint32_t grid_size_x;               /* 12  ワークアイテム数 (ワークグループ数ではない) */
    uint32_t grid_size_y;               /* 16 */
    uint32_t grid_size_z;               /* 20 */
    uint32_t private_segment_size;      /* 24 */
    uint32_t group_segment_size;        /* 28 */
    uint64_t kernel_object;             /* 32  カーネルディスクリプタ (.kd) の GPU VA */
    uint64_t kernarg_address;           /* 40  16B アライン */
    uint64_t reserved2;                 /* 48 */
    uint64_t completion_signal;         /* 56  amd_signal_t の GPU VA (0 なら無し) */
};
_Static_assert(sizeof(struct aql_dispatch_packet) == 64, "AQL packet must be 64 bytes");

/* ROCr / CP が理解する signal 構造体 (amd_signal_t)。completion_signal にはこの GPU VA を入れる */
struct aql_amd_signal {
    int64_t  kind;                      /*  0  1 = AMD_SIGNAL_KIND_USER */
    volatile int64_t value;             /*  8  完了時に CP が 1 減らす */
    uint64_t event_mailbox_ptr;         /* 16  0 なら割り込み/イベント通知なし */
    uint32_t event_id;                  /* 24 */
    uint32_t reserved1;                 /* 28 */
    uint64_t start_ts;                  /* 32 */
    uint64_t end_ts;                    /* 40 */
    uint64_t queue_ptr;                 /* 48 */
    uint32_t reserved3[2];              /* 56 */
};
_Static_assert(sizeof(struct aql_amd_signal) == 64, "amd_signal_t must be 64 bytes");

/* ===================== AQL キュー ===================== */

/* amd_queue_t (ROCR amd_hsa_queue.h)。AQL キューでは rptr/wptr は単独のメモリではなく、この構造体の
 * write_dispatch_id (0x38) / read_dispatch_id (0x80) を KFD に渡す。
 * CP マイクロコードは「RPTR_REPORT_ADDR - read_dispatch_id_field_base_byte_offset」から amd_queue_t の
 * 先頭を割り出し、scratch_resource_descriptor / compute_tmpring_size / queue_properties 等を読む。
 * (ROCm AMDGPU-ABI: "The CP microcode uses this and CP_HQD_PQ_RPTR_REPORT_ADDR to calculate the base address")
 * これが 0 埋めのままだと IS_PTR64 も立たず、パケットが正しく処理されない。 */
struct aql_hsa_queue {                       /* hsa_queue_t, 40 bytes */
    uint32_t type;                           /* 0x00 HSA_QUEUE_TYPE_MULTI=0 / SINGLE=1 */
    uint32_t features;                       /* 0x04 HSA_QUEUE_FEATURE_KERNEL_DISPATCH=1 */
    uint64_t base_address;                   /* 0x08 ring の GPU VA */
    uint64_t doorbell_signal;                /* 0x10 hsa_signal_t (ここでは未使用) */
    uint32_t size;                           /* 0x18 パケット数 */
    uint32_t reserved1;                      /* 0x1C */
    uint64_t id;                             /* 0x20 */
};

struct aql_amd_queue {                       /* 256 bytes。KFD に渡す BO の先頭に置く (1 ページ BO) */
    struct aql_hsa_queue hsa_queue;          /* 0x00 */
    uint32_t caps;                           /* 0x28 */
    uint32_t reserved1[3];                   /* 0x2C */
    volatile uint64_t write_dispatch_id;     /* 0x38 ★ write_pointer_address */
    uint32_t group_segment_aperture_base_hi; /* 0x40 */
    uint32_t private_segment_aperture_base_hi; /* 0x44 */
    uint32_t max_cu_id;                      /* 0x48 */
    uint32_t max_wave_id;                    /* 0x4C */
    volatile uint64_t max_legacy_doorbell_dispatch_id_plus_1; /* 0x50 */
    volatile uint32_t legacy_doorbell_lock;  /* 0x58 */
    uint32_t reserved2[9];                   /* 0x5C */
    volatile uint64_t read_dispatch_id;      /* 0x80 ★ read_pointer_address */
    uint32_t read_dispatch_id_field_base_byte_offset; /* 0x88 ★ = 0x80 (read_dispatch_id の直後に置く決まり) */
    uint32_t compute_tmpring_size;           /* 0x8C */
    uint32_t scratch_resource_descriptor[4]; /* 0x90 private segment buffer SGPR の元 */
    uint64_t scratch_backing_memory_location;/* 0xA0 */
    uint64_t scratch_backing_memory_byte_size; /* 0xA8 */
    uint32_t scratch_wave64_lane_byte_size;  /* 0xB0 */
    uint32_t queue_properties;               /* 0xB4 ★ bit1 = IS_PTR64 */
    uint32_t reserved3[2];                   /* 0xB8 */
    uint64_t queue_inactive_signal;          /* 0xC0 */
    uint32_t reserved4[14];                  /* 0xC8 */
};
_Static_assert(sizeof(struct aql_hsa_queue) == 40, "hsa_queue_t");
_Static_assert(sizeof(struct aql_amd_queue) == 0x100, "amd_queue_t size");
_Static_assert(offsetof(struct aql_amd_queue, write_dispatch_id) == 0x38, "write_dispatch_id offset");
_Static_assert(offsetof(struct aql_amd_queue, read_dispatch_id) == 0x80, "read_dispatch_id offset");
_Static_assert(offsetof(struct aql_amd_queue, read_dispatch_id_field_base_byte_offset) == 0x88, "rd_id_field_off");
_Static_assert(offsetof(struct aql_amd_queue, compute_tmpring_size) == 0x8C, "tmpring");
_Static_assert(offsetof(struct aql_amd_queue, scratch_resource_descriptor) == 0x90, "scratch srd");
_Static_assert(offsetof(struct aql_amd_queue, queue_properties) == 0xB4, "queue_properties");
_Static_assert(offsetof(struct aql_amd_queue, queue_inactive_signal) == 0xC0, "inactive signal");

#define AQL_QUEUE_TYPE_MULTI              0u
#define AQL_QUEUE_FEATURE_KERNEL_DISPATCH 1u
#define AQL_QUEUE_PROPERTIES_IS_PTR64     (1u << 1)   /* AMD_QUEUE_PROPERTIES_IS_PTR64 (shift 1, width 1) */

struct aql_queue {
    struct aql_amd_queue *desc;                 /* KFD に渡す BO (ちょうど 1 ページ) の先頭。呼び出し側が確保 */
    volatile struct aql_dispatch_packet *ring;  /* nslots * 64B */
    uint32_t nslots;                            /* 2 の冪 */
    volatile uint64_t *write_dispatch_id;       /* = &desc->write_dispatch_id (aql_queue_init が設定) */
    volatile uint64_t *read_dispatch_id;        /* = &desc->read_dispatch_id  (aql_queue_init が設定) */
    volatile uint64_t *doorbell;
};

/* CREATE_QUEUE の「前に」呼ぶ:
 *   - amd_queue_t を初期化 (type/features/base_address/size/IS_PTR64/read_dispatch_id_field_base_byte_offset)
 *   - 全スロットを INVALID にする (0 埋めのままだと type=0 が有効なベンダパケット扱いになる)
 * 呼んだ後に &desc->write_dispatch_id / &desc->read_dispatch_id を KFD に渡す */
static inline void aql_queue_init(struct aql_queue *q)
{
    struct aql_amd_queue *d = q->desc;
    memset((void *)d, 0, sizeof *d);
    d->hsa_queue.type = AQL_QUEUE_TYPE_MULTI;
    d->hsa_queue.features = AQL_QUEUE_FEATURE_KERNEL_DISPATCH;
    d->hsa_queue.base_address = (uint64_t)(uintptr_t)q->ring;
    d->hsa_queue.size = q->nslots;
    d->read_dispatch_id_field_base_byte_offset = (uint32_t)offsetof(struct aql_amd_queue, read_dispatch_id);
    d->queue_properties = AQL_QUEUE_PROPERTIES_IS_PTR64;
    q->write_dispatch_id = &d->write_dispatch_id;
    q->read_dispatch_id  = &d->read_dispatch_id;

    for (uint32_t i = 0; i < q->nslots; i++)
        ((volatile uint16_t *)&q->ring[i])[0] = AQL_PKT_INVALID;
    __atomic_store_n(q->write_dispatch_id, 0, __ATOMIC_RELEASE);
}

/* ===================== code object ローダ ===================== */

/* AMDHSA kernel descriptor (64B)。先頭のフィールドだけ使う */
struct aql_kernel_descriptor {
    uint32_t group_segment_fixed_size;      /*  0 */
    uint32_t private_segment_fixed_size;    /*  4 */
    uint32_t kernarg_size;                  /*  8  (COV5 以降。0 のこともある) */
    uint8_t  reserved0[4];                  /* 12 */
    int64_t  kernel_code_entry_byte_offset; /* 16  .kd からの相対 */
    uint8_t  reserved1[20];                 /* 24 */
    uint32_t compute_pgm_rsrc3;             /* 44 */
    uint32_t compute_pgm_rsrc1;             /* 48 */
    uint32_t compute_pgm_rsrc2;             /* 52 */
    uint16_t kernel_code_properties;        /* 56 */
    uint16_t kernarg_preload;               /* 58 */
    uint8_t  reserved3[4];                  /* 60 */
};
_Static_assert(sizeof(struct aql_kernel_descriptor) == 64, "kernel descriptor must be 64 bytes");

typedef void *(*gpu_alloc_fn)(size_t size, int executable, void *ctx);

struct aql_code_object {
    void *base;                                   /* ロード先 (CPU VA == GPU VA) */
    size_t size;
    uint64_t kernel_object;                       /* パケットの kernel_object に入れる値 */
    const struct aql_kernel_descriptor *kd;
};

/* PT_LOAD をそのまま (p_vaddr の相対配置を保って) 1 つの実行可能 BO にコピーする最小ローダ。
 * 再配置 (.rela.*) があるものは非対応。単純な単一カーネルなら不要 (llvm-readelf -r で確認)。 */
static int aql_load_code_object(const char *path, const char *kernel_name,
                                gpu_alloc_fn alloc, void *ctx, struct aql_code_object *out)
{
    int rc = -1;
    uint8_t *img = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < (long)sizeof(Elf64_Ehdr)) { fprintf(stderr, "%s: too small\n", path); fclose(f); return -1; }
    img = malloc((size_t)n);
    if (!img || fread(img, 1, (size_t)n, f) != (size_t)n) { perror("read"); fclose(f); free(img); return -1; }
    fclose(f);

    if ((n >= 24 && !memcmp(img, "__CLANG_OFFLOAD_BUNDLE__", 24)) || (n >= 4 && !memcmp(img, "CCOB", 4))) {
        fprintf(stderr,
            "%s is a clang offload bundle (%s), not an ELF.\n"
            "  clang-offload-bundler --list --type=o --input=%s\n"
            "  clang-offload-bundler --unbundle --type=o --input=%s --targets=<listed amdgcn entry> --output=out.co\n",
            path, img[0] == 'C' ? "compressed CCOB" : "uncompressed", path, path);
        goto out;
    }
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)img;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) || eh->e_ident[EI_CLASS] != ELFCLASS64 || eh->e_type != ET_DYN) {
        fprintf(stderr, "%s: not an ELF64 shared object\n", path); goto out;
    }
#ifndef AQL_ALLOW_ANY_MACHINE
    if (eh->e_machine != EM_AMDGPU) { fprintf(stderr, "%s: e_machine=%u (not AMDGPU)\n", path, eh->e_machine); goto out; }
#endif
    if (eh->e_phoff + (uint64_t)eh->e_phnum * sizeof(Elf64_Phdr) > (uint64_t)n ||
        eh->e_shoff + (uint64_t)eh->e_shnum * sizeof(Elf64_Shdr) > (uint64_t)n) {
        fprintf(stderr, "%s: corrupt header table\n", path); goto out;
    }
    const Elf64_Phdr *ph = (const Elf64_Phdr *)(img + eh->e_phoff);
    const Elf64_Shdr *sh = (const Elf64_Shdr *)(img + eh->e_shoff);

    /* 再配置が必要なオブジェクトは扱えない */
    for (int i = 0; i < eh->e_shnum; i++)
        if ((sh[i].sh_type == SHT_RELA || sh[i].sh_type == SHT_REL) && sh[i].sh_size) {
            fprintf(stderr, "%s has relocations (section %d); this minimal loader does not apply them\n", path, i);
            goto out;
        }

    /* ロードイメージの範囲 */
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD) continue;
        if (ph[i].p_vaddr < lo) lo = ph[i].p_vaddr;
        if (ph[i].p_vaddr + ph[i].p_memsz > hi) hi = ph[i].p_vaddr + ph[i].p_memsz;
    }
    if (lo == UINT64_MAX) { fprintf(stderr, "%s: no PT_LOAD\n", path); goto out; }
    lo &= ~(uint64_t)(AQL_PAGE - 1);
    size_t size = AQL_ALIGN_UP((size_t)(hi - lo), AQL_PAGE);

    /* シンボル "<kernel_name>.kd" を探す (.dynsym か .symtab) */
    char want[256];
    snprintf(want, sizeof want, "%s.kd", kernel_name);
    uint64_t kd_vaddr = 0;
    int found = 0;
    for (int i = 0; i < eh->e_shnum && !found; i++) {
        if (sh[i].sh_type != SHT_DYNSYM && sh[i].sh_type != SHT_SYMTAB) continue;
        if (sh[i].sh_link >= eh->e_shnum) continue;
        const Elf64_Shdr *str = &sh[sh[i].sh_link];
        if (sh[i].sh_offset + sh[i].sh_size > (uint64_t)n || str->sh_offset + str->sh_size > (uint64_t)n) continue;
        const Elf64_Sym *sym = (const Elf64_Sym *)(img + sh[i].sh_offset);
        size_t nsym = sh[i].sh_size / sizeof(Elf64_Sym);
        for (size_t s = 0; s < nsym; s++) {
            if (sym[s].st_name >= str->sh_size) continue;
            if (!strcmp((const char *)(img + str->sh_offset + sym[s].st_name), want)) {
                kd_vaddr = sym[s].st_value; found = 1; break;
            }
        }
    }
    if (!found) { fprintf(stderr, "symbol '%s' not found in %s\n", want, path); goto out; }

    uint8_t *base = alloc(size, /*executable=*/1, ctx);
    if (!base) { fprintf(stderr, "gpu_alloc(exec) failed\n"); goto out; }
    memset(base, 0, size);
    for (int i = 0; i < eh->e_phnum; i++) {
        if (ph[i].p_type != PT_LOAD) continue;
        if (ph[i].p_offset + ph[i].p_filesz > (uint64_t)n) { fprintf(stderr, "corrupt PT_LOAD\n"); goto out; }
        memcpy(base + (ph[i].p_vaddr - lo), img + ph[i].p_offset, ph[i].p_filesz);
    }

    out->base = base;
    out->size = size;
    out->kernel_object = (uint64_t)(uintptr_t)(base + (kd_vaddr - lo));
    out->kd = (const struct aql_kernel_descriptor *)(uintptr_t)out->kernel_object;
    rc = 0;
out:
    free(img);
    return rc;
}

/* ===================== パケット投入 ===================== */

/* 1 パケット投入 (シングルプロデューサ)。戻り値: 使ったパケット index、失敗時は UINT64_MAX。
 * 手順は HSA の AQL 投入 ABI どおり:
 *   (1) パケット本体を書く (header/setup 以外)
 *   (2) header|setup<<16 を 32bit の release store で最後に書く  <- この時点で CP が処理を始め得る
 *   (3) write_dispatch_id を index+1 にする
 *   (4) ドアベルに「最後のパケットの index」を書く (index+1 ではない)                              */
static uint64_t aql_submit_kernel(struct aql_queue *q,
                                  const struct aql_code_object *co,
                                  void *kernarg, uint32_t grid_x, uint16_t wg_x,
                                  struct aql_amd_signal *completion /* NULL 可 */)
{
    const uint64_t idx = __atomic_load_n(q->write_dispatch_id, __ATOMIC_ACQUIRE);

    for (int i = 0; ; i++) {                                         /* キューの空き待ち */
        uint64_t rd = __atomic_load_n(q->read_dispatch_id, __ATOMIC_ACQUIRE);
        if (idx - rd < q->nslots) break;
        if (i > 1000) { fprintf(stderr, "queue full (wr=%llu rd=%llu)\n", (unsigned long long)idx, (unsigned long long)rd); return UINT64_MAX; }
        usleep(1000);
    }

    volatile struct aql_dispatch_packet *p = &q->ring[idx & (q->nslots - 1)];

    p->workgroup_size_x = wg_x;
    p->workgroup_size_y = 1;
    p->workgroup_size_z = 1;
    p->reserved0 = 0;
    p->grid_size_x = grid_x;                                         /* ワークアイテム数 */
    p->grid_size_y = 1;
    p->grid_size_z = 1;
    p->private_segment_size = co->kd->private_segment_fixed_size;    /* 0 であること (scratch 未設定) */
    p->group_segment_size   = co->kd->group_segment_fixed_size;      /* 静的 LDS */
    p->kernel_object        = co->kernel_object;
    p->kernarg_address      = (uint64_t)(uintptr_t)kernarg;
    p->reserved2            = 0;
    p->completion_signal    = (uint64_t)(uintptr_t)completion;

    /* acquire/release とも SYSTEM: ホスト書き込みを GPU から見えるように、GPU 書き込みを CPU から見えるように */
    uint16_t header = aql_make_header(AQL_PKT_KERNEL_DISPATCH, /*barrier=*/1, AQL_FENCE_SYSTEM, AQL_FENCE_SYSTEM);
    uint16_t setup  = 1;                                             /* dimensions = 1 */
    __atomic_store_n((volatile uint32_t *)p, (uint32_t)header | ((uint32_t)setup << 16), __ATOMIC_RELEASE);

    __atomic_store_n(q->write_dispatch_id, idx + 1, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#ifdef AQL_DOORBELL_PLUS1
    *q->doorbell = idx + 1;                                          /* 実験用: -DAQL_DOORBELL_PLUS1 */
#else
    *q->doorbell = idx;                                              /* 64bit store。値は最後のパケットの index */
#endif
    return idx;
}

/* ===================== テスト: GPU が書いた値を CPU が確認 ===================== */

struct write_u32_kernarg {            /* write_u32.hip の引数と一致 */
    uint64_t va;                      /* offset 0 */
    uint32_t value;                   /* offset 8 */
};

static int aql_write_u32_test(struct aql_queue *q, gpu_alloc_fn alloc, void *ctx, const char *co_path)
{
    struct aql_code_object co;
    if (aql_load_code_object(co_path, "write_u32", alloc, ctx, &co) < 0) return -1;
    printf("  code object @%p (%zu B), kernel_object=0x%llx\n", co.base, co.size, (unsigned long long)co.kernel_object);
    printf("  kd: group=%u private=%u kernarg_size=%u rsrc1=0x%08x rsrc2=0x%08x props=0x%04x\n",
           co.kd->group_segment_fixed_size, co.kd->private_segment_fixed_size, co.kd->kernarg_size,
           co.kd->compute_pgm_rsrc1, co.kd->compute_pgm_rsrc2, co.kd->kernel_code_properties);
    if (co.kd->private_segment_fixed_size) { fprintf(stderr, "kernel uses scratch; not supported here\n"); return -1; }
    if (co.kd->kernarg_size > AQL_PAGE)    { fprintf(stderr, "kernarg too large\n"); return -1; }

    volatile uint32_t *data = alloc(AQL_PAGE, 0, ctx);               /* GPU の書き込み先 */
    struct aql_amd_signal *sig = alloc(AQL_PAGE, 0, ctx);            /* 完了シグナル */
    struct write_u32_kernarg *ka = alloc(AQL_PAGE, 0, ctx);          /* kernarg (ページ丸ごと 0 埋め) */
    if (!data || !sig || !ka) { fprintf(stderr, "gpu_alloc failed\n"); return -1; }

    const uint32_t magic = 0xC0FFEE42u;
    *data = 0;
    memset(sig, 0, AQL_PAGE);
    sig->kind = 1;                                                   /* AMD_SIGNAL_KIND_USER */
    sig->value = 1;                                                  /* 完了で CP が 0 にする */
    memset(ka, 0, AQL_PAGE);                                         /* 未使用の hidden args は 0 */
    ka->va = (uint64_t)(uintptr_t)data;                              /* ★ 書き込み先の GPU VA */
    ka->value = magic;

    uint64_t idx = aql_submit_kernel(q, &co, ka, /*grid_x=*/1, /*wg_x=*/1, sig);
    if (idx == UINT64_MAX) return -1;
    printf("  dispatched at packet index %llu\n", (unsigned long long)idx);

    for (int i = 0; i < 2000; i++) {                                 /* 最大 ~2 秒 */
        if (__atomic_load_n(&sig->value, __ATOMIC_ACQUIRE) == 0) {
            uint32_t got = *data;
            printf("  completed: *data = 0x%08x (expected 0x%08x) -> %s\n", got, magic, got == magic ? "OK" : "MISMATCH");
            return got == magic ? 0 : -1;
        }
        usleep(1000);
    }
    fprintf(stderr, "  timeout: signal=%lld *data=0x%08x rptr=%llu wptr=%llu\n",
            (long long)sig->value, *data,
            (unsigned long long)*q->read_dispatch_id, (unsigned long long)*q->write_dispatch_id);
    return -1;
}

#endif /* AQL_DISPATCH_H */
