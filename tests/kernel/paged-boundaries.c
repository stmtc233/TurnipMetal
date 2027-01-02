/* SPDX-License-Identifier: MIT */
#include "ArmSmmu4KPaged.h"
#include <stdio.h>
#include <stdlib.h>

#define PAGE 4096u
#define CONT_64K (UINT64_C(1) << 16)
#define BLOCK_2M (UINT64_C(1) << 21)
#define CONT_BIT (UINT64_C(1) << 52)
#define PA_MASK UINT64_C(0x0000fffffffff000)
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static _Alignas(PAGE) uint64_t tables[4][PAGE / sizeof(uint64_t)];
static const uint64_t addresses[] = {0, PAGE, UINT32_MAX - PAGE + 1u, UINT64_C(1) << 32};
static unsigned allocated, released, publishes, fail_publish, lookups, runs;

static int allocate(void *cookie, uint64_t *pa, volatile uint64_t **cpu)
{
    (void)cookie;
    CHECK(allocated < sizeof(addresses) / sizeof(*addresses));
    *pa = addresses[allocated];
    *cpu = tables[allocated++];
    return 0;
}

static volatile uint64_t *lookup(void *cookie, uint64_t pa)
{
    (void)cookie;
    ++lookups;
    for (unsigned i = 0; i < allocated; ++i)
        if (addresses[i] == pa && !(released & (1u << i))) return tables[i];
    return NULL;
}

static void release(void *cookie, uint64_t pa, volatile uint64_t *cpu)
{
    CHECK(cpu && cpu == lookup(cookie, pa));
    for (unsigned i = 0; i < allocated; ++i)
        if (addresses[i] == pa) released |= 1u << i;
}

static int publish(void *cookie, volatile uint64_t *cpu, size_t bytes)
{
    (void)cookie;
    CHECK(cpu && bytes == PAGE);
    return ++publishes == fail_publish;
}

static const ArmSmmu4KPagedPages pages = {NULL, allocate, release, lookup, publish, NULL};
static const ArmSmmu4KPagedConfig narrow = {32, 32, 0, 0};

static void shared_output_width(void)
{
    const ArmSmmu4KPagedConfig wide = {32, 36, 0, 0};
    ArmSmmu4KPagedSpace owner = {0}, borrower = {0};
    uint64_t fit, high;
    CHECK(ArmSmmu4KPagedInit(&owner, &wide, &pages) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedInit(&borrower, &narrow, &pages) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedShare(&owner, 0, &fit) == ArmSmmu4KSuccess && fit == UINT32_MAX - PAGE + 1u);
    CHECK(ArmSmmu4KPagedShare(&owner, 1, &high) == ArmSmmu4KSuccess && high == (UINT64_C(1) << 32));
    CHECK(ArmSmmu4KPagedLinkShared(&borrower, 1, high) == ArmSmmu4KBadRange);
    CHECK(!borrower.root[1] && !borrower.generation && !borrower.foreign[0]);
    CHECK(ArmSmmu4KPagedLinkShared(&borrower, 0, fit) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedTeardown(&borrower) == ArmSmmu4KSuccess && released == 2u);
    CHECK(ArmSmmu4KPagedTeardown(&owner) == ArmSmmu4KSuccess && released == 15u);
}

static void shared_publish_failure(void)
{
    ArmSmmu4KPagedSpace owner = {0}, borrower = {0};
    uint64_t shared;
    CHECK(ArmSmmu4KPagedInit(&owner, &narrow, &pages) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedInit(&borrower, &narrow, &pages) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedShare(&owner, 0, &shared) == ArmSmmu4KSuccess);
    fail_publish = publishes + 1;
    CHECK(ArmSmmu4KPagedLinkShared(&borrower, 0, shared) == ArmSmmu4KIoError && borrower.poisoned);
    CHECK(ArmSmmu4KPagedTeardown(&borrower) == ArmSmmu4KSuccess && released == 2u);
    CHECK(!borrower.counters.table_pages && !borrower.counters.level_pages[borrower.start_level + 1]);
    CHECK(ArmSmmu4KPagedTeardown(&owner) == ArmSmmu4KSuccess && released == 7u);
}

static int one_run(void *cookie, uint64_t offset, uint64_t *physical, uint64_t *bytes)
{
    (void)cookie;
    if (offset) return 1;
    ++runs;
    *physical = 2 * PAGE;
    *bytes = PAGE;
    return 0;
}

static void map_from_pool(void)
{
    ArmSmmu4KPagedSpace s = {0};
    const ArmSmmu4KPagedRuns source = {NULL, one_run};
    const ArmSmmu4KPagedAttrs attrs = {ArmSmmu4KRead, 1, 3};
    ArmSmmu4KPagedPlan plan;
    size_t free_pages = 1;
    CHECK(ArmSmmu4KPagedInit(&s, &narrow, &pages) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 0, PAGE, &source, &attrs, &plan) == ArmSmmu4KCapacity);
    CHECK(free_pages == 2 && allocated == 1 && !runs && !s.generation && !s.root[0]);
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 0, PAGE, &source, &attrs, &plan) == ArmSmmu4KSuccess);
    CHECK(plan.tables_new == 2 && allocated == 3 && runs == 1);
    free_pages = 0;
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 0, PAGE, &source, &attrs, &plan) == ArmSmmu4KOverlap);
    CHECK(runs == 1 && s.generation == 1);
    CHECK(ArmSmmu4KPagedUnmap(&s, 0, PAGE, &attrs, NULL, 0, &plan) == ArmSmmu4KSuccess);

    /* Both tables remain linked. Visit each once to check for overlap and once to write the mapping. */
    lookups = 0;
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 0, PAGE, &source, &attrs, &plan) == ArmSmmu4KSuccess);
    CHECK(lookups == 4 && !plan.tables_new && allocated == 3 && runs == 2);
    CHECK(ArmSmmu4KPagedTeardown(&s) == ArmSmmu4KSuccess && released == 7u);
}

static void failed_run(void)
{
    ArmSmmu4KPagedSpace s = {0};
    const ArmSmmu4KPagedRuns source = {NULL, one_run};
    const ArmSmmu4KPagedAttrs attrs = {ArmSmmu4KRead, 1, 3};
    ArmSmmu4KPagedPlan plan;
    size_t free_pages = 2;
    CHECK(ArmSmmu4KPagedInit(&s, &narrow, &pages) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 0, 2 * PAGE, &source, &attrs, &plan) == ArmSmmu4KBadRange);
    CHECK(plan.rolled_back && plan.kind == ArmSmmu4KPagedTlbAsid && !s.root[0]);
    CHECK(allocated == 3 && released == 6u && s.counters.table_pages == 1);
    CHECK(ArmSmmu4KPagedTeardown(&s) == ArmSmmu4KSuccess && released == 7u);
}

struct RunItem { uint64_t pa, bytes; };
struct RunSpec {
    const struct RunItem *list;
    size_t count;
    int fail_after;
};
static int seq_runs(void *cookie, uint64_t offset, uint64_t *physical, uint64_t *bytes)
{
    const struct RunSpec *spec = (const struct RunSpec *)cookie;
    uint64_t at = 0;
    for (size_t i = 0; i < spec->count; ++i) {
        if (spec->fail_after >= 0 && (int)i >= spec->fail_after) return 1;
        if (offset < at + spec->list[i].bytes) {
            *physical = spec->list[i].pa + (offset - at);
            *bytes = spec->list[i].bytes - (offset - at);
            return 0;
        }
        at += spec->list[i].bytes;
    }
    return 1;
}
static _Alignas(PAGE) uint64_t l2_tables[16][PAGE / sizeof(uint64_t)];
static uint64_t l2_addrs[16];
static unsigned l2_alloc, l2_rel;
static int l2_allocate(void *cookie, uint64_t *pa, volatile uint64_t **cpu)
{
    (void)cookie;
    CHECK(l2_alloc < 16);
    *pa = l2_addrs[l2_alloc] = UINT64_C(0x100000) + (uint64_t)l2_alloc * PAGE;
    *cpu = l2_tables[l2_alloc++];
    return 0;
}
static volatile uint64_t *l2_lookup(void *cookie, uint64_t pa)
{
    (void)cookie;
    for (unsigned i = 0; i < l2_alloc; ++i)
        if (l2_addrs[i] == pa && !(l2_rel & (1u << i))) return l2_tables[i];
    return NULL;
}
static void l2_release(void *cookie, uint64_t pa, volatile uint64_t *cpu)
{
    CHECK(cpu && cpu == l2_lookup(cookie, pa));
    for (unsigned i = 0; i < l2_alloc; ++i)
        if (l2_addrs[i] == pa) l2_rel |= 1u << i;
}
static int l2_publish(void *cookie, volatile uint64_t *cpu, size_t bytes)
{
    (void)cookie;
    CHECK(cpu && bytes == PAGE);
    return 0;
}
static const ArmSmmu4KPagedPages l2_pages = {NULL, l2_allocate, l2_release, l2_lookup, l2_publish, NULL};

static void mixed_2m_and_64k(void)
{
    const ArmSmmu4KPagedConfig cfg = {39, 36, 0, 0};
    const ArmSmmu4KPagedAttrs attrs = {ArmSmmu4KRead | ArmSmmu4KWrite, 1, 3};
    ArmSmmu4KPagedSpace s = {0};
    ArmSmmu4KPagedPlan plan;
    ArmSmmu4KPagedAuditResult ar;
    uint64_t desc = 0;
    size_t free_pages = 16;

    l2_alloc = l2_rel = 0;
    CHECK(ArmSmmu4KPagedInit(&s, &cfg, &l2_pages) == ArmSmmu4KSuccess);

    /* 1) Pure 2 MiB L2 block: zero L3 tables allocated, lookup returns block descriptor, audit passes. */
    const struct RunItem r2m[] = {{UINT64_C(0x4000000), BLOCK_2M}};
    const struct RunSpec spec2m = {r2m, 1, -1};
    const ArmSmmu4KPagedRuns runs2m = {(void *)&spec2m, seq_runs};
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, BLOCK_2M, BLOCK_2M, &runs2m, &attrs, &plan) == ArmSmmu4KSuccess);
    CHECK(plan.tables_new == 1 && s.counters.blocks_2m == 1 && s.counters.cont_64k == 0 && s.counters.pages_4k == 0);
    CHECK(s.counters.leaves == 512 && s.counters.level_pages[3] == 0);
    CHECK(ArmSmmu4KPagedLookup(&s, BLOCK_2M, &desc) == ArmSmmu4KSuccess && desc == ArmSmmu4KPagedBlock(&attrs, r2m[0].pa));
    CHECK(ArmSmmu4KPagedLookup(&s, BLOCK_2M + 123 * PAGE, &desc) == ArmSmmu4KSuccess && desc == ArmSmmu4KPagedBlock(&attrs, r2m[0].pa));
    const ArmSmmu4KPagedRecord rec2m[] = {{BLOCK_2M, BLOCK_2M, attrs, &runs2m}};
    CHECK(ArmSmmu4KPagedAudit(&s, rec2m, 1, &ar) == ArmSmmu4KSuccess && ar.leaves == 512 && ar.why == ArmSmmu4KPagedAuditOk);
    /* Partial unmap inside 2 MiB block must be refused before any write. */
    CHECK(ArmSmmu4KPagedUnmap(&s, BLOCK_2M, PAGE, &attrs, NULL, 0, &plan) == ArmSmmu4KStateMismatch);
    CHECK(ArmSmmu4KPagedUnmap(&s, BLOCK_2M + PAGE, 511 * PAGE, &attrs, NULL, 0, &plan) == ArmSmmu4KStateMismatch);
    CHECK(s.counters.blocks_2m == 1);
    /* Full unmap of 2 MiB block must request ASID invalidation with logical leaves == 512. */
    CHECK(ArmSmmu4KPagedUnmap(&s, BLOCK_2M, BLOCK_2M, &attrs, NULL, 0, &plan) == ArmSmmu4KSuccess);
    CHECK(plan.kind == ArmSmmu4KPagedTlbAsid && plan.leaves == 512 && s.counters.blocks_2m == 0 && s.counters.leaves == 0);

    /* 2) Mixed 513-page range: one 2 MiB L2 block + one 4 KiB page. */
    const struct RunItem r513[] = {{UINT64_C(0x4200000), BLOCK_2M + PAGE}};
    const struct RunSpec spec513 = {r513, 1, -1};
    const ArmSmmu4KPagedRuns runs513 = {(void *)&spec513, seq_runs};
    free_pages = 16;
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 2 * BLOCK_2M, BLOCK_2M + PAGE, &runs513, &attrs, &plan) == ArmSmmu4KSuccess);
    CHECK(s.counters.blocks_2m == 1 && s.counters.pages_4k == 1 && s.counters.leaves == 513);
    const ArmSmmu4KPagedRecord rec513[] = {{2 * BLOCK_2M, BLOCK_2M + PAGE, attrs, &runs513}};
    CHECK(ArmSmmu4KPagedAudit(&s, rec513, 1, &ar) == ArmSmmu4KSuccess && ar.leaves == 513);
    CHECK(ArmSmmu4KPagedUnmap(&s, 2 * BLOCK_2M, BLOCK_2M + PAGE, &attrs, NULL, 0, &plan) == ArmSmmu4KSuccess);
    CHECK(plan.kind == ArmSmmu4KPagedTlbAsid && plan.leaves == 513 && s.counters.leaves == 0);

    /* 3) 64 KiB contiguous PTEs: 17-page range = one 16-page contiguous group + one 4 KiB page. */
    const struct RunItem r17[] = {{UINT64_C(0x4600000), CONT_64K + PAGE}};
    const struct RunSpec spec17 = {r17, 1, -1};
    const ArmSmmu4KPagedRuns runs17 = {(void *)&spec17, seq_runs};
    free_pages = 16;
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 4 * BLOCK_2M, CONT_64K + PAGE, &runs17, &attrs, &plan) == ArmSmmu4KSuccess);
    CHECK(s.counters.blocks_2m == 0 && s.counters.cont_64k == 1 && s.counters.pages_4k == 1 && s.counters.leaves == 17);
    CHECK(ArmSmmu4KPagedLookup(&s, 4 * BLOCK_2M, &desc) == ArmSmmu4KSuccess && (desc & CONT_BIT));
    CHECK(ArmSmmu4KPagedLookup(&s, 4 * BLOCK_2M + 15 * PAGE, &desc) == ArmSmmu4KSuccess && (desc & CONT_BIT));
    CHECK(ArmSmmu4KPagedLookup(&s, 4 * BLOCK_2M + 16 * PAGE, &desc) == ArmSmmu4KSuccess && !(desc & CONT_BIT));
    const ArmSmmu4KPagedRecord rec17[] = {{4 * BLOCK_2M, CONT_64K + PAGE, attrs, &runs17}};
    CHECK(ArmSmmu4KPagedAudit(&s, rec17, 1, &ar) == ArmSmmu4KSuccess && ar.leaves == 17);
    /* Partial unmap inside 64 KiB contiguous group must be refused before any write. */
    CHECK(ArmSmmu4KPagedUnmap(&s, 4 * BLOCK_2M, PAGE, &attrs, NULL, 0, &plan) == ArmSmmu4KStateMismatch);
    CHECK(ArmSmmu4KPagedUnmap(&s, 4 * BLOCK_2M + PAGE, 15 * PAGE, &attrs, NULL, 0, &plan) == ArmSmmu4KStateMismatch);
    CHECK(ArmSmmu4KPagedUnmap(&s, 4 * BLOCK_2M, CONT_64K + PAGE, &attrs, NULL, 0, &plan) == ArmSmmu4KSuccess);
    CHECK(plan.kind == ArmSmmu4KPagedTlbPages && plan.leaves == 17);
    CHECK(s.counters.cont_64k == 0 && s.counters.pages_4k == 0 && s.counters.leaves == 0);

    /* 4) Existing empty L3 table blocks 2 MiB block placement and increments blocked_l3, falling back to 64 KiB contiguous PTEs. */
    free_pages = 16;
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, 4 * BLOCK_2M, BLOCK_2M, &runs2m, &attrs, &plan) == ArmSmmu4KSuccess);
    CHECK(s.counters.blocked_l3 == 1 && s.counters.blocks_2m == 0 && s.counters.cont_64k == 32 && s.counters.leaves == 512);
    CHECK(ArmSmmu4KPagedAudit(&s, (const ArmSmmu4KPagedRecord[]){{4 * BLOCK_2M, BLOCK_2M, attrs, &runs2m}}, 1, &ar) == ArmSmmu4KSuccess);
    CHECK(ArmSmmu4KPagedUnmap(&s, 4 * BLOCK_2M, BLOCK_2M, &attrs, NULL, 0, &plan) == ArmSmmu4KSuccess);
    CHECK(plan.kind == ArmSmmu4KPagedTlbPages && plan.leaves == 512);

    /* 5) allow_large == 0 (sparse/hollow) forces pure 4 KiB L3 leaves even for a 2 MiB aligned contiguous run. */
    free_pages = 16;
    CHECK(ArmSmmu4KPagedMapFromPoolFlags(&s, &free_pages, 5 * BLOCK_2M, BLOCK_2M, &runs2m, &attrs, 0, &plan) == ArmSmmu4KSuccess);
    CHECK(s.counters.blocks_2m == 0 && s.counters.cont_64k == 0 && s.counters.pages_4k == 512 && s.counters.leaves == 512);
    CHECK(ArmSmmu4KPagedUnmap(&s, 5 * BLOCK_2M, BLOCK_2M, &attrs, NULL, 0, &plan) == ArmSmmu4KSuccess);
    CHECK(plan.kind == ArmSmmu4KPagedTlbPages && plan.leaves == 512);

    /* 6) Rollback after writing a 2 MiB block in a brand-new L2 table cleanly clears counters via give_back(). */
    const struct RunItem rfail[] = {{UINT64_C(0x4800000), BLOCK_2M}, {UINT64_C(0x4a00000), PAGE}};
    const struct RunSpec specfail = {rfail, 2, 1};
    const ArmSmmu4KPagedRuns runsfail = {(void *)&specfail, seq_runs};
    free_pages = 16;
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, UINT64_C(1) << 30, BLOCK_2M + PAGE, &runsfail, &attrs, &plan) == ArmSmmu4KBadRange);
    CHECK(plan.rolled_back && plan.kind == ArmSmmu4KPagedTlbAsid);
    CHECK(s.counters.blocks_2m == 0 && s.counters.cont_64k == 0 && s.counters.pages_4k == 0 && s.counters.leaves == 0);
    CHECK(ArmSmmu4KPagedLookup(&s, UINT64_C(1) << 30, &desc) == ArmSmmu4KSuccess && !desc);

    /* 7) Rollback after writing a 64 KiB contiguous group in a brand-new L3 table cleanly clears counters via give_back(). */
    const struct RunItem rfail64[] = {{UINT64_C(0x4c00000), CONT_64K}, {UINT64_C(0x4c10000), PAGE}};
    const struct RunSpec specfail64 = {rfail64, 2, 1};
    const ArmSmmu4KPagedRuns runsfail64 = {(void *)&specfail64, seq_runs};
    free_pages = 16;
    CHECK(ArmSmmu4KPagedMapFromPool(&s, &free_pages, (UINT64_C(2) << 30), CONT_64K + PAGE, &runsfail64, &attrs, &plan) == ArmSmmu4KBadRange);
    CHECK(plan.rolled_back && plan.kind == ArmSmmu4KPagedTlbAsid);
    CHECK(s.counters.blocks_2m == 0 && s.counters.cont_64k == 0 && s.counters.pages_4k == 0 && s.counters.leaves == 0);
    CHECK(ArmSmmu4KPagedLookup(&s, UINT64_C(2) << 30, &desc) == ArmSmmu4KSuccess && !desc);

    CHECK(ArmSmmu4KPagedTeardown(&s) == ArmSmmu4KSuccess);
    CHECK(l2_rel == ((1u << l2_alloc) - 1u));
}

int main(void)
{
    map_from_pool();
    allocated = released = publishes = fail_publish = 0;
    failed_run();
    allocated = released = publishes = fail_publish = 0;
    shared_publish_failure();
    allocated = released = publishes = fail_publish = 0;
    shared_output_width();
    mixed_2m_and_64k();
    puts("PASS: mapping from a pool, shared table ownership on publish failure, output width, and mixed 2M/64K/4K mappings");
}
