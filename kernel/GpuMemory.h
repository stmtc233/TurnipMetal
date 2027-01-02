/* SPDX-License-Identifier: MIT */
#ifndef GPU_MEMORY_H
#define GPU_MEMORY_H
#include <IOKit/IOTypes.h>
#include <stddef.h>
#include <stdint.h>
#include "GpuPlatform.h"
class IOBufferMemoryDescriptor;
class IOMemoryDescriptor;

enum : size_t {GpuPageSize=4096};                      /* the SMMU's granule and this kernel's page */
/* The most one object holds: a page below the 4 GiB line no object crosses (GpuSpace::reserve). */
enum : uint64_t {GpuMemoryMaxBytes=0xFFFFF000};

struct GpuSpan {uint64_t offset,physical,bytes;};      /* a physically contiguous run of an object */

enum GpuCacheOperation {GpuCacheClean,GpuCacheCleanInvalidate,GpuCacheInvalidate};
/* Whole pages of a kernel mapping, to the point of coherency. */
IOReturn GpuCacheMaintain(void *mapping,size_t bytes,GpuCacheOperation);
/* Every CPU mapping of the pages becomes write-combined, or cacheable again. */
IOReturn GpuCacheSetWriteCombined(const GpuSpan *,size_t count,bool write_combined);
/* The kernel runs on 4 KiB pages. */
bool GpuCpuPagesFit();

enum class GpuPurge {Keep,Volatile,Empty};

struct GpuHugeChunk {
    IOBufferMemoryDescriptor *buffer=nullptr;
    void *mapping=nullptr;
    uint64_t physical=0;
    GpuHugeChunk *next=nullptr;
};

struct GpuSubChunk {
    void *mapping=nullptr;
    uint64_t physical=0;
    GpuSubChunk *next=nullptr;
};

struct GpuHugePoolStats {
    size_t total_2m=0,clean_2m=0,dirty_2m=0,lent_2m=0,quarantined_2m=0;
    uint64_t hits_2m=0,misses_2m=0;
    size_t total_64k=0,clean_64k=0,dirty_64k=0,lent_64k=0,quarantined_64k=0;
    uint64_t hits_64k=0,misses_64k=0;
};

/* Asynchronous, non-blocking dual 2 MiB + 64 KiB contiguous chunk pool for GPU-only (GpuBoNoCpu) allocations.
 * Chunks are reserved from the device budget and allocated outside all core locks with watchdog-safe pacing,
 * zeroed and cache-cleaned before entering clean queues, and recycled asynchronously through dirty queues so
 * neither allocate nor free stalls the desktop. */
class GpuHugePool final {
public:
    enum : size_t {
        SubBytes=size_t(64)<<10,
        ChunkBytes=size_t(2)<<20,
        SubsPerSlab=ChunkBytes/SubBytes,
        MaxChunks2M=256,   /* up to 512 MiB */
        MaxSlabs64K=192    /* up to 384 MiB = 6144 x 64 KiB */
    };
    GpuHugePool()=default;
    GpuHugePool(const GpuHugePool &)=delete;
    GpuHugePool &operator=(const GpuHugePool &)=delete;
    IOReturn start(unsigned output_bits,uint64_t budget_bytes,void *budget_ctx=nullptr,
        bool (*reserve_budget)(void *,uint64_t)=nullptr,void (*release_budget)(void *,uint64_t)=nullptr);
    bool take(size_t need_2m,GpuHugeChunk **out_2m,size_t need_64k,GpuSubChunk **out_64k);
    void giveDirty(GpuHugeChunk **chunks_2m,size_t count_2m,GpuSubChunk **chunks_64k,size_t count_64k);
    GpuHugePoolStats stats() const;
private:
    mutable GpuSpin lock_;
    GpuCall *filler_=nullptr,*cleaner_=nullptr;
    void *budget_ctx_=nullptr;
    bool (*reserve_budget_)(void *,uint64_t)=nullptr;
    void (*release_budget_)(void *,uint64_t)=nullptr;
    IOBufferMemoryDescriptor *slabs_64k_[MaxSlabs64K]={};
    GpuHugeChunk *clean_2m_=nullptr,*dirty_2m_=nullptr;
    GpuSubChunk *clean_64k_=nullptr,*dirty_64k_=nullptr;
    unsigned output_bits_=36;
    size_t target_2m_=0,total_2m_=0,clean_2m_count_=0,dirty_2m_count_=0,cleaning_2m_count_=0,lent_2m_count_=0,quarantined_2m_=0;
    size_t target_slabs_64k_=0,slab_64k_count_=0,total_64k_=0,clean_64k_count_=0,dirty_64k_count_=0,cleaning_64k_count_=0,lent_64k_count_=0,quarantined_64k_=0;
    uint64_t hits_2m_=0,misses_2m_=0,hits_64k_=0,misses_64k_=0;
    void fill();
    void clean();
    static void fillCall(void *self,void *);
    static void cleanCall(void *self,void *);
};

/* Pages the GPU reaches: the driver's own (kernel mapped), a client's (a named entry, pageable while the GPU does not need it),
 * a GPU-only pooled backing (2 MiB / 64 KiB contiguous chunks), or somebody else's (a task's range, an IOSurface's memory). */
class GpuMemory final {
    IOBufferMemoryDescriptor *buffer_=nullptr;         /* the driver's own */
    IOMemoryDescriptor *shared_=nullptr;               /* a client's or somebody else's */
    GpuHugePool *pool_=nullptr;                        /* non-null while pooled_ backing is active */
    GpuHugeChunk **chunks_2m_=nullptr;
    GpuSubChunk **chunks_64k_=nullptr;
    size_t chunk_2m_count_=0,chunk_64k_count_=0;
    void *mapping_=nullptr;
    GpuSpan *spans_=nullptr;
    size_t bytes_=0,first_=0,span_count_=0,span_capacity_=0;
    unsigned bits_=0;
    GpuPurge pool_state_=GpuPurge::Keep;
    bool wired_=false,read_only_=false,write_combined_=false,pooled_=false,cached_=true;
    IOReturn lookUp(IOMemoryDescriptor *,bool contiguous);
    void returnChunks();
    void forgetSpans();
public:
    GpuMemory()=default;
    GpuMemory(const GpuMemory &)=delete;
    GpuMemory &operator=(const GpuMemory &)=delete;
    /* Zeroed pages below 2^bits with a kernel mapping, cleaned to the point of coherency. */
    IOReturn allocate(size_t bytes,unsigned bits,bool contiguous);
    IOReturn makeWriteCombined();
    /* A client's memory, not wired yet: it takes no page before wire(). */
    IOReturn create(size_t bytes,unsigned bits,bool cached,GpuHugePool *pool=nullptr);
    /* The very pages a task has at an address now. */
    IOReturn importTask(void *task,uint64_t address,size_t bytes,unsigned bits);
    /* Pages [offset, offset + bytes) of a descriptor; takes a reference. */
    IOReturn import(IOMemoryDescriptor *,size_t offset,size_t bytes,unsigned bits);
    bool wireFromPool();
    IOReturn wire();
    void unwire();
    /* The state the pages were in. Volatile and Empty need them unwired. */
    GpuPurge purge(GpuPurge);
    /* Once unwired: pages the owner emptied while they were wired were kept until now. */
    void settlePurge();
    void release();
    bool wired() const {return wired_;}
    bool hasPooledBacking() const {return chunks_2m_ || chunks_64k_;}
    bool readOnly() const {return read_only_;}         /* the owner's pages could only be wired for reading */
    size_t bytes() const {return bytes_;}
    size_t spanCount() const {return span_count_;}
    const GpuSpan *spans() const {return spans_;}
    void *mapping() const {return mapping_;}
    IOMemoryDescriptor *descriptor() const {return shared_;}
};
#endif
