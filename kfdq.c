// kfdq.c - raw KFD ioctl で AQL compute キューを作り、HIP カーネルを dispatch する最小例
//   build : gcc -O2 -Wall -o kfdq kfdq.c          (aql_dispatch.h と同じディレクトリで)
//   kernel: write_u32.hip を ELF (unbundle 済み) の write_u32.co にしておく
//   run   : ./kfdq write_u32.co [topology_node_index]
//           sudo で実行すると debugfs(hqds) から「キューが HW に載ったか」を自動表示
//           KFDQ_USERPTR=1 : 従来の userptr 方式 / KFDQ_HOLD=1 : 終了前に停止
//
// 流れ
//   sysfs で gpu_id / render node を決定 -> ACQUIRE_VM
//   -> ring / amd_queue_t(rptr,wptr を内包) / EOP / CWSR を GPU マップ済み BO (既定: GTT BO) で確保
//   -> ring を INVALID パケットで初期化 -> CREATE_QUEUE (COMPUTE_AQL) -> ドアベル mmap
//   -> aql_dispatch.h の aql_write_u32_test() でカーネル実行、GPU が書いた値を CPU が確認
//
// カーネルのキュー BO 検査 (6.12 前後以降): 先頭アドレスとサイズの完全一致が必要
//        amd_queue_t(rptr/wptr) : ちょうど 1 ページ   /  ring : ちょうど ring_size
//        COMPUTE は EOP / CWSR / ctl_stack のサイズもトポロジ値と一致
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <stdint.h>
#include <inttypes.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/kfd_ioctl.h>
#include "aql_dispatch.h"

#define TOPO "/sys/class/kfd/kfd/topology/nodes"
#define ALIGN_UP(x, a) (((x) + (a) - 1) / (a) * (a))

static size_t PAGE;

/* ---------- sysfs topology ---------- */
struct gpu_node {
    int idx;
    uint32_t gpu_id;
    uint32_t render_minor;
    uint64_t gfxv, simd_count, simd_per_cu, array_count, simd_arrays_per_engine, num_xcc;
};

static int read_u64_file(const char *path, uint64_t *v)
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int ok = (fscanf(f, "%" SCNu64, v) == 1);
    fclose(f);
    return ok ? 0 : -1;
}

static int read_prop(int idx, const char *key, uint64_t *v)
{
    char path[256], k[128];
    uint64_t val;
    int found = -1;
    snprintf(path, sizeof path, TOPO "/%d/properties", idx);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    while (fscanf(f, "%127s %" SCNu64, k, &val) == 2) {
        if (!strcmp(k, key)) { *v = val; found = 0; break; }
    }
    fclose(f);
    return found;
}

/* want_idx < 0 なら gpu_id != 0 の最初のノード */
static int find_gpu_node(int want_idx, struct gpu_node *g)
{
    for (int idx = 0; idx < 64; idx++) {
        char path[256];
        uint64_t gid = 0, v;
        snprintf(path, sizeof path, TOPO "/%d/gpu_id", idx);
        if (read_u64_file(path, &gid) < 0) break;          /* ノード終端 */
        if (gid == 0) continue;                             /* CPU ノード */
        if (want_idx >= 0 && idx != want_idx) continue;

        memset(g, 0, sizeof *g);
        g->idx = idx;
        g->gpu_id = (uint32_t)gid;
        if (read_prop(idx, "drm_render_minor", &v) < 0) return -1;
        g->render_minor = (uint32_t)v;
        read_prop(idx, "gfx_target_version", &g->gfxv);
        read_prop(idx, "simd_count", &g->simd_count);
        read_prop(idx, "simd_per_cu", &g->simd_per_cu);
        read_prop(idx, "array_count", &g->array_count);
        read_prop(idx, "simd_arrays_per_engine", &g->simd_arrays_per_engine);
        if (read_prop(idx, "num_xcc", &g->num_xcc) < 0 || g->num_xcc == 0) g->num_xcc = 1;
        return 0;
    }
    return -1;
}

/* ---------- GPU メモリ ----------
 * 既定: GTT BO (ROCr/libhsakmt/tinygrad と同じ方式)
 *       VA を PROT_NONE の mmap で予約 -> ALLOC_MEMORY_OF_GPU(GTT, va_addr=予約VA)
 *       -> render node fd で同じ VA に MAP_FIXED でCPUマップ -> MAP_MEMORY_TO_GPU
 *       => CPU VA == GPU VA。BO は本物の GEM BO で、HMM/userptr の無効化に巻き込まれない
 * KFDQ_USERPTR=1: 従来の userptr 方式 (匿名メモリを GPU に載せる) に切り替え (原因切り分け用) */
struct gbuf { void *ptr; size_t size; uint64_t handle; };
static int g_use_userptr;

static int gbuf_alloc(int kfd, int drm, uint32_t gpu_id, size_t size, int exec, struct gbuf *b)
{
    size = ALIGN_UP(size, PAGE);
    uint32_t flags = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                     KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                     //(exec ? KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE : 0);
                     KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
    uint64_t mmap_arg = 0;
    void *p;

    if (g_use_userptr) {
        p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { perror("mmap"); return -1; }
        memset(p, 0, size);                                 /* ページを先にフォルトさせておく */
        flags |= KFD_IOC_ALLOC_MEM_FLAGS_USERPTR;
        mmap_arg = (uint64_t)(uintptr_t)p;                  /* userptr では CPU アドレスを渡す */
    } else {
        p = mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);   /* VA 予約 */
        if (p == MAP_FAILED) { perror("mmap(reserve)"); return -1; }
        flags |= KFD_IOC_ALLOC_MEM_FLAGS_GTT |
                 KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                 KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;          /* CPU/GPU 共有: GPU 側は UC (キャッシュ残りなし) */
    }

    struct kfd_ioctl_alloc_memory_of_gpu_args a = {
        .va_addr = (uint64_t)(uintptr_t)p,                  /* GPU VA = CPU VA */
        .size = size,
        .mmap_offset = mmap_arg,
        .gpu_id = gpu_id,
        .flags = flags,
    };
    if (ioctl(kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) < 0) {
        perror("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU"); munmap(p, size); return -1;
    }

    if (!g_use_userptr) {                                   /* 予約した VA に BO を CPU マップ */
        void *q = mmap(p, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, drm, (off_t)a.mmap_offset);
        if (q == MAP_FAILED || q != p) {
            perror("mmap(BO via render node)");
            struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = a.handle };
            ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
            munmap(p, size);
            return -1;
        }
        memset(p, 0, size);
    }

    uint32_t dev = gpu_id;
    struct kfd_ioctl_map_memory_to_gpu_args m = {
        .handle = a.handle,
        .device_ids_array_ptr = (uint64_t)(uintptr_t)&dev,
        .n_devices = 1,
    };
    if (ioctl(kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m) < 0 || m.n_success != 1) {
        perror("AMDKFD_IOC_MAP_MEMORY_TO_GPU");
        struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = a.handle };
        ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
        munmap(p, size);
        return -1;
    }
    b->ptr = p; b->size = size; b->handle = a.handle;
    return 0;
}

static void gbuf_free(int kfd, uint32_t gpu_id, struct gbuf *b)
{
    if (!b->ptr) return;
    uint32_t dev = gpu_id;
    struct kfd_ioctl_unmap_memory_from_gpu_args u = {
        .handle = b->handle,
        .device_ids_array_ptr = (uint64_t)(uintptr_t)&dev,
        .n_devices = 1,
    };
    ioctl(kfd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u);
    struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = b->handle };
    ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
    munmap(b->ptr, b->size);
    memset(b, 0, sizeof *b);
}

/* ---------- COMPUTE キュー用サイズ (カーネル kfd_queue_ctx_save_restore_size() と同じ式) ----------
 * これらはカーネル内部のノード属性で sysfs には出ないため、同じ計算を再現する。
 * gfx9.4.x / gfx9.5 / gfx11 / gfx12 の例外係数は省略 (gfx10.x 向け)。 */
struct cwsr_sizes { uint32_t eop, ctl_stack, cwsr, total_cwsr_bytes; };

static void calc_cwsr_sizes(const struct gpu_node *g, struct cwsr_sizes *s)
{
    uint64_t gfxv = g->gfxv;
    uint64_t cu_num = g->simd_count / g->simd_per_cu / g->num_xcc;
    uint64_t wave_num = (gfxv < 100100) ?
        (cu_num * 40 < g->array_count / g->simd_arrays_per_engine * 512 ?
         cu_num * 40 : g->array_count / g->simd_arrays_per_engine * 512)
        : cu_num * 32;
    uint64_t vgpr = 0x40000, sgpr = 0x4000, lds = 0x10000, hwreg = 0x1000;
    uint64_t wg_data = ALIGN_UP(cu_num * (vgpr + sgpr + lds + hwreg), PAGE);
    uint64_t ctl = wave_num * (gfxv >= 100100 ? 12 : 8) + 8;
    ctl = ALIGN_UP(40 + ctl, PAGE);
    if (gfxv / 10000 * 10000 == 100000 && ctl > 0x7000) ctl = 0x7000;
    uint64_t dbg = ALIGN_UP(wave_num * 32, 64);
    s->ctl_stack = (uint32_t)ctl;
    s->cwsr = (uint32_t)(ctl + wg_data);
    s->eop = 4096;
    s->total_cwsr_bytes = (uint32_t)ALIGN_UP((s->cwsr + dbg) * g->num_xcc, PAGE);
}


/* ---------- HW 状態の自動確認 (root + debugfs が必要) ----------
 * /sys/kernel/debug/kfd/hqds は KFD の全 HQD スロットのレジスタを出す。
 * 各エントリの 1 行目の 3 つ目の値が CP_HQD_ACTIVE (= HW にキューが載っているか)。
 * 戻り値: ACTIVE=1 のスロット数 (読めなければ -1) */
static int hqd_report(const char *tag, int verbose)
{
    const char *path = getenv("KFDQ_HQDS_PATH");           /* テスト用の差し替え */
    FILE *f = fopen(path ? path : "/sys/kernel/debug/kfd/hqds", "r");
    if (!f) {
        printf("[hqd:%s] n/a (%s) -- sudo で実行すると HW 状態を自動確認します\n", tag, strerror(errno));
        return -1;
    }
    char line[512], hdr[512] = "";
    int active = 0, want_first = 0, echo_rest = 0;
    while (fgets(line, sizeof line, f)) {
        if (strstr(line, "CP Pipe")) { snprintf(hdr, sizeof hdr, "%s", line); want_first = 1; echo_rest = 0; continue; }
        if (echo_rest > 0) { if (verbose) printf("      %s", line); echo_rest--; continue; }
        if (want_first) {
            want_first = 0;
            unsigned long addr; unsigned v[8] = {0};
            int n = sscanf(line, " %lx: %x %x %x %x %x %x %x %x", &addr, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]);
            if (n >= 4 && (v[2] & 1)) {                    /* v[2] = CP_HQD_ACTIVE */
                active++;
                if (verbose) { printf("    ACTIVE:%s", hdr); printf("      %s", line); }
                echo_rest = 6;
            }
        }
    }
    fclose(f);
    printf("[hqd:%s] ACTIVE=1 slots: %d\n", tag, active);
    return active;
}

/* ---------- aql_dispatch.h 向けの GPU メモリ確保コールバック ---------- */
#define MAX_TRACKED 32
struct alloc_ctx {
    int kfd;
    int drm;
    uint32_t gpu_id;
    struct gbuf bufs[MAX_TRACKED];      /* 後始末用に記録しておく */
    int n;
};

static void *gpu_alloc_cb(size_t size, int executable, void *vctx)
{
    struct alloc_ctx *c = vctx;
    if (c->n >= MAX_TRACKED) { fprintf(stderr, "too many GPU buffers\n"); return NULL; }
    struct gbuf *b = &c->bufs[c->n];
    if (gbuf_alloc(c->kfd, c->drm, c->gpu_id, size, executable, b) < 0) return NULL;
    c->n++;
    return b->ptr;                       /* CPU VA == GPU VA */
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <write_u32.co (ELF)> [topology_node_index]\n", argv[0]); return 2; }
    const char *co_path = argv[1];
    int want_node = (argc > 2) ? atoi(argv[2]) : -1;
    int ret = 1;
    PAGE = (size_t)sysconf(_SC_PAGESIZE);

    struct gpu_node g;
    if (find_gpu_node(want_node, &g) < 0) { fprintf(stderr, "no GPU node in KFD topology\n"); return 1; }
    printf("[0] node=%d gpu_id=%u render_minor=%u gfx_target_version=%" PRIu64 "\n",
           g.idx, g.gpu_id, g.render_minor, g.gfxv);

    int kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd < 0) { perror("open /dev/kfd"); return 1; }

    char rpath[64];
    snprintf(rpath, sizeof rpath, "/dev/dri/renderD%u", g.render_minor);
    int drm = open(rpath, O_RDWR | O_CLOEXEC);
    if (drm < 0) { perror(rpath); close(kfd); return 1; }
    printf("[1] opened /dev/kfd (%d) and %s (%d)\n", kfd, rpath, drm);

    struct kfd_ioctl_get_version_args ver = {0};
    if (ioctl(kfd, AMDKFD_IOC_GET_VERSION, &ver) < 0) { perror("GET_VERSION"); goto out_fds; }
    printf("[2] KFD version %u.%u\n", ver.major_version, ver.minor_version);

    struct kfd_ioctl_acquire_vm_args vm = { .gpu_id = g.gpu_id, .drm_fd = (uint32_t)drm };
    if (ioctl(kfd, AMDKFD_IOC_ACQUIRE_VM, &vm) < 0) { perror("ACQUIRE_VM"); goto out_fds; }
    printf("[3] ACQUIRE_VM ok\n");
    g_use_userptr = getenv("KFDQ_USERPTR") != NULL;
    printf("    GPU memory mode: %s\n", g_use_userptr ? "userptr (KFDQ_USERPTR)" : "GTT BO (default)");

    struct alloc_ctx ac = { .kfd = kfd, .drm = drm, .gpu_id = g.gpu_id };      /* queue 用 BO も含め全 BO をここで追跡 */
    int queue_id = -1;
    void *db_base = MAP_FAILED;
    const size_t db_slice = 8 * 1024;                              /* gfx9+: 8B * 1024 */

    /* ---- キュー用バッファ ---- */
    const uint32_t nslots = 64;                                    /* 2 の冪 */
    const size_t ring_size = (size_t)nslots * 64;                  /* AQL パケット 64B。BO サイズと完全一致 (=4096) */
    struct gbuf ring = {0}, qdesc = {0}, eop = {0}, cwsr = {0};
    struct cwsr_sizes cs;
    calc_cwsr_sizes(&g, &cs);
    printf("[4] eop=%u ctl_stack=%u cwsr=%u cwsr_bo=%u\n", cs.eop, cs.ctl_stack, cs.cwsr, cs.total_cwsr_bytes);

    /* キュー BO は ac に入れず個別管理 (カーネルが BO を参照している間は確実に先に解放したい) */
    if (gbuf_alloc(kfd, drm, g.gpu_id, ring_size, 0, &ring))           goto out_bufs;
    if (gbuf_alloc(kfd, drm, g.gpu_id, PAGE, 0, &qdesc))               goto out_bufs;   /* amd_queue_t: ちょうど 1 ページ */
    if (gbuf_alloc(kfd, drm, g.gpu_id, cs.eop, 0, &eop))               goto out_bufs;
    if (gbuf_alloc(kfd, drm, g.gpu_id, cs.total_cwsr_bytes, 0, &cwsr)) goto out_bufs;

    /* ★ AQL キューの rptr/wptr は amd_queue_t の中 (write@0x38, read@0x80)。
     *   CREATE_QUEUE の前に amd_queue_t を初期化し、全スロットを INVALID にする */
    struct aql_queue aq = {
        .desc = (struct aql_amd_queue *)qdesc.ptr,
        .ring = (volatile struct aql_dispatch_packet *)ring.ptr,
        .nslots = nslots,
        .doorbell = NULL,
    };
    aql_queue_init(&aq);

    struct kfd_ioctl_create_queue_args q = {0};
    q.gpu_id                  = g.gpu_id;
    q.queue_type              = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    q.ring_base_address       = (uint64_t)(uintptr_t)ring.ptr;
    q.ring_size               = (uint32_t)ring_size;
    q.read_pointer_address    = (uint64_t)(uintptr_t)aq.read_dispatch_id;    /* qdesc + 0x80 */
    q.write_pointer_address   = (uint64_t)(uintptr_t)aq.write_dispatch_id;   /* qdesc + 0x38 */
    q.queue_percentage        = 100;
    q.queue_priority          = 7;                                 /* 0..15 */
    q.eop_buffer_address      = (uint64_t)(uintptr_t)eop.ptr;
    q.eop_buffer_size         = cs.eop;
    q.ctx_save_restore_address= (uint64_t)(uintptr_t)cwsr.ptr;
    q.ctx_save_restore_size   = cs.cwsr;
    q.ctl_stack_size          = cs.ctl_stack;

    int hqd_base = hqd_report("before-create", 0);
    if (ioctl(kfd, AMDKFD_IOC_CREATE_QUEUE, &q) < 0) {
        perror("AMDKFD_IOC_CREATE_QUEUE");
        fprintf(stderr, "  -> 詳細: dynamic debug で kfd_queue.c / kfd_chardev.c の pr_debug を有効化して dmesg を確認\n");
        goto out_bufs;
    }
    queue_id = (int)q.queue_id;
    aq.desc->hsa_queue.id = q.queue_id;
    usleep(100 * 1000);                                    /* HWS が runlist を流して HQD に載せるのを少し待つ */
    int hqd_after = hqd_report("after-create", 1);
    if (hqd_base >= 0 && hqd_after >= 0 && hqd_after <= hqd_base)
        printf("    !! ACTIVE スロットが増えていない = キューが HW にマップされていない。\n"
               "       -> dmesg | grep -iE 'evict|restor|runlist|queue' と、KFDQ_USERPTR=1 での再実行 (A/B) を確認\n");
    printf("[5] AQL queue created: id=%u doorbell_offset=0x%" PRIx64 "\n", q.queue_id, (uint64_t)q.doorbell_offset);

    /* ---- ドアベル mmap (gfx9+: doorbell_offset にページ内オフセットが含まれる) ---- */
    uint64_t db_map_off = q.doorbell_offset & ~(uint64_t)(db_slice - 1);
    uint64_t db_in_off  = q.doorbell_offset &  (uint64_t)(db_slice - 1);
    db_base = mmap(NULL, db_slice, PROT_READ | PROT_WRITE, MAP_SHARED, kfd, (off_t)db_map_off);
    if (db_base == MAP_FAILED) { perror("mmap doorbell"); goto out_queue; }
    aq.doorbell = (volatile uint64_t *)((char *)db_base + db_in_off);
    printf("[6] doorbell mapped at %p (in-page offset 0x%" PRIx64 ")\n", (void *)aq.doorbell, db_in_off);

    /* ---- カーネル dispatch: aql_dispatch.h の関数でコード読込み → AQL パケット投入 → 結果確認 ---- */
    printf("[7] dispatching write_u32 from %s\n", co_path);
    if (aql_write_u32_test(&aq, gpu_alloc_cb, &ac, co_path) == 0) {
        printf("[8] PASS: GPU wrote the value, CPU verified it\n");
        ret = 0;
    } else {
        printf("[8] FAIL\n");
    }

    hqd_report("after-dispatch", 1);

    if (getenv("KFDQ_HOLD")) {      /* 失敗時の調査用: HW 状態を debugfs で見る */
        fprintf(stderr, "[hold] 別端末で: sudo cat /sys/kernel/debug/kfd/hqds ; sudo cat /sys/kernel/debug/kfd/mqds\n[hold] Enter で続行\n");
        getchar();
    }

out_queue: ;
    if (queue_id >= 0) {
        struct kfd_ioctl_destroy_queue_args dq = { .queue_id = (uint32_t)queue_id };
        ioctl(kfd, AMDKFD_IOC_DESTROY_QUEUE, &dq);
    }
    if (db_base != MAP_FAILED) munmap(db_base, db_slice);

out_bufs:
    for (int i = ac.n - 1; i >= 0; i--) gbuf_free(kfd, g.gpu_id, &ac.bufs[i]);   /* dispatch 用 BO */
    gbuf_free(kfd, g.gpu_id, &cwsr);
    gbuf_free(kfd, g.gpu_id, &eop);
    gbuf_free(kfd, g.gpu_id, &qdesc);
    gbuf_free(kfd, g.gpu_id, &ring);
out_fds:
    close(drm);
    close(kfd);
    printf("[9] done (ret=%d)\n", ret);
    return ret;
}
