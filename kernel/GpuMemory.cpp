/* SPDX-License-Identifier: MIT */
#include "GpuMemory.h"
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLib.h>
#include <string.h>

/* The span lists come from the shared data range, where the buffers themselves are: the private one also holds RAM disk chunks and
 * can run out. */
#ifndef GPU_HOST_TEST
#define NEW_SPANS(count) IONewDataShareable(GpuSpan,count)
#define DELETE_SPANS(spans,count) IODeleteDataShareable(spans,GpuSpan,count)
#else
#define NEW_SPANS(count) IONewData(GpuSpan,count)
#define DELETE_SPANS(spans,count) IODeleteData(spans,GpuSpan,count)
#endif

static bool sizeFits(size_t bytes,unsigned bits)
{
    return bytes && !(bytes%GpuPageSize) && bytes<=GpuMemoryMaxBytes && bits>=32 && bits<=48;
}

/* ---- dual 2 MiB + 64 KiB contiguous pool for GpuBoNoCpu allocations */

IOReturn GpuHugePool::start(unsigned output_bits,uint64_t budget_bytes,void *budget_ctx,
    bool (*reserve_budget)(void *,uint64_t),void (*release_budget)(void *,uint64_t))
{
    if(output_bits<32 || output_bits>48)return kIOReturnBadArgument;
    if(!lock_.init() || !(filler_=GpuCallAllocate(fillCall,this)) || !(cleaner_=GpuCallAllocate(cleanCall,this)))
        return kIOReturnNoMemory;
    output_bits_=output_bits;
    budget_ctx_=budget_ctx;
    reserve_budget_=reserve_budget;
    release_budget_=release_budget;
    /* Leave tiny host-test budgets (64..256 MiB) unpopulated so existing tests run unchanged. */
    const uint64_t cap=budget_bytes<(UINT64_C(512)<<20)?0:budget_bytes/12;
    const size_t total_slabs=size_t(cap/ChunkBytes);
    const size_t half=total_slabs/2;
    target_slabs_64k_=half<MaxSlabs64K?half:MaxSlabs64K;
    const size_t rem_2m=total_slabs-target_slabs_64k_;
    target_2m_=rem_2m<MaxChunks2M?rem_2m:MaxChunks2M;
#ifndef GPU_HOST_TEST
    if(target_slabs_64k_ || target_2m_)GpuCallEnter(filler_);
#endif
    return kIOReturnSuccess;
}

void GpuHugePool::fillCall(void *self,void *) {static_cast<GpuHugePool *>(self)->fill();}
void GpuHugePool::cleanCall(void *self,void *) {static_cast<GpuHugePool *>(self)->clean();}

void GpuHugePool::fill()
{
    const uint64_t limit=UINT64_C(1)<<output_bits_;
    const uint64_t mask=(limit-1)&~uint64_t(ChunkBytes-1);
    const IOOptionBits options=IOOptionBits(kIODirectionInOut)|IOOptionBits(kIOMemoryMapperNone)|kIOMemoryPhysicallyContiguous;
    unsigned made=0;
    for(;;) {
        bool want_64k=false,want_2m=false;
        {
            GpuHeld held(lock_);
            want_64k=slab_64k_count_<target_slabs_64k_;
            want_2m=total_2m_<target_2m_;
        }
        if(!want_64k && !want_2m)break;
        const bool for_64k=want_64k && (!want_2m || (made&1u)==0);
        if(GpuMemoryShort())break;
        if(reserve_budget_ && !reserve_budget_(budget_ctx_,ChunkBytes))break;
        auto releaseBudget=[&]() {if(release_budget_)release_budget_(budget_ctx_,ChunkBytes);};
        IOBufferMemoryDescriptor *buffer=IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task,options,ChunkBytes,mask);
        if(!buffer) {releaseBudget();break;}
        if(buffer->prepare()) {buffer->release();releaseBudget();break;}
        IOByteCount run=0;
        const uint64_t pa=buffer->getPhysicalSegment(0,&run,kIOMemoryMapperNone);
        void *mapping=buffer->getBytesNoCopy();
        if(!pa || (pa&(ChunkBytes-1)) || run<ChunkBytes || pa>limit-ChunkBytes || !mapping || uintptr_t(mapping)%GpuPageSize) {
            buffer->complete();buffer->release();releaseBudget();
            break;
        }
        memset(mapping,0,ChunkBytes);
        if(GpuCacheMaintain(mapping,ChunkBytes,GpuCacheCleanInvalidate)!=kIOReturnSuccess) {
            buffer->complete();buffer->release();releaseBudget();
            break;
        }
        if(for_64k) {
            GpuSubChunk *subs=new GpuSubChunk[SubsPerSlab];
            if(!subs) {buffer->complete();buffer->release();releaseBudget();break;}
            auto *base=static_cast<unsigned char *>(mapping);
            GpuHeld held(lock_);
            slabs_64k_[slab_64k_count_++]=buffer;
            for(size_t i=0;i<SubsPerSlab;++i) {
                subs[i]={base+i*SubBytes,pa+uint64_t(i)*SubBytes,clean_64k_};
                clean_64k_=&subs[i];
            }
            clean_64k_count_+=SubsPerSlab;
            total_64k_+=SubsPerSlab;
        } else {
            auto *chunk=new GpuHugeChunk{buffer,mapping,pa,nullptr};
            if(!chunk) {buffer->complete();buffer->release();releaseBudget();break;}
            GpuHeld held(lock_);
            chunk->next=clean_2m_;clean_2m_=chunk;
            ++clean_2m_count_;++total_2m_;
        }
        if((++made&1u)==0)GpuSleepUs(4000);
    }
}

void GpuHugePool::clean()
{
    unsigned cleaned_2m=0,cleaned_64k=0;
    for(;;) {
        GpuHugeChunk *c2m=nullptr;
        GpuSubChunk *c64k=nullptr;
        {
            GpuHeld held(lock_);
            if(dirty_2m_) {
                c2m=dirty_2m_;dirty_2m_=c2m->next;c2m->next=nullptr;
                --dirty_2m_count_;++cleaning_2m_count_;
            } else if(dirty_64k_) {
                c64k=dirty_64k_;dirty_64k_=c64k->next;c64k->next=nullptr;
                --dirty_64k_count_;++cleaning_64k_count_;
            } else break;
        }
        if(c2m) {
            memset(c2m->mapping,0,ChunkBytes);
            const bool ok=GpuCacheMaintain(c2m->mapping,ChunkBytes,GpuCacheCleanInvalidate)==kIOReturnSuccess;
            {
                GpuHeld held(lock_);
                --cleaning_2m_count_;
                if(ok) {c2m->next=clean_2m_;clean_2m_=c2m;++clean_2m_count_;}
                else ++quarantined_2m_;
            }
            if((++cleaned_2m&1u)==0)GpuSleepUs(1000);
        } else {
            memset(c64k->mapping,0,SubBytes);
            const bool ok=GpuCacheMaintain(c64k->mapping,SubBytes,GpuCacheCleanInvalidate)==kIOReturnSuccess;
            {
                GpuHeld held(lock_);
                --cleaning_64k_count_;
                if(ok) {c64k->next=clean_64k_;clean_64k_=c64k;++clean_64k_count_;}
                else ++quarantined_64k_;
            }
            if((++cleaned_64k&31u)==0)GpuSleepUs(1000);
        }
    }
}

bool GpuHugePool::take(size_t need_2m,GpuHugeChunk **out_2m,size_t need_64k,GpuSubChunk **out_64k)
{
    if((!need_2m && !need_64k) || (need_2m && !out_2m) || (need_64k && !out_64k))return false;
    GpuHeld held(lock_);
    if(clean_2m_count_<need_2m) {++misses_2m_;return false;}
    if(clean_64k_count_<need_64k) {++misses_64k_;return false;}
    for(size_t i=0;i<need_2m;++i) {
        GpuHugeChunk *chunk=clean_2m_;
        clean_2m_=chunk->next;chunk->next=nullptr;
        out_2m[i]=chunk;
    }
    for(size_t i=0;i<need_64k;++i) {
        GpuSubChunk *sub=clean_64k_;
        clean_64k_=sub->next;sub->next=nullptr;
        out_64k[i]=sub;
    }
    clean_2m_count_-=need_2m;lent_2m_count_+=need_2m;
    if(need_2m)++hits_2m_;
    clean_64k_count_-=need_64k;lent_64k_count_+=need_64k;
    if(need_64k)++hits_64k_;
    return true;
}

void GpuHugePool::giveDirty(GpuHugeChunk **chunks_2m,size_t count_2m,GpuSubChunk **chunks_64k,size_t count_64k)
{
    if(!count_2m && !count_64k)return;
    {
        GpuHeld held(lock_);
        for(size_t i=0;i<count_2m;++i) {
            GpuHugeChunk *chunk=chunks_2m[i];
            chunk->next=dirty_2m_;dirty_2m_=chunk;
        }
        lent_2m_count_-=count_2m;dirty_2m_count_+=count_2m;
        for(size_t i=0;i<count_64k;++i) {
            GpuSubChunk *sub=chunks_64k[i];
            sub->next=dirty_64k_;dirty_64k_=sub;
        }
        lent_64k_count_-=count_64k;dirty_64k_count_+=count_64k;
    }
    if(cleaner_)GpuCallEnter(cleaner_);
}

GpuHugePoolStats GpuHugePool::stats() const
{
    GpuHeld held(lock_);
    return {
        total_2m_,clean_2m_count_,dirty_2m_count_+cleaning_2m_count_,lent_2m_count_,quarantined_2m_,hits_2m_,misses_2m_,
        total_64k_,clean_64k_count_,dirty_64k_count_+cleaning_64k_count_,lent_64k_count_,quarantined_64k_,hits_64k_,misses_64k_,
    };
}

/* ---- GpuMemory */

void GpuMemory::forgetSpans()
{
    if(spans_)DELETE_SPANS(spans_,span_capacity_);
    spans_=nullptr;span_count_=span_capacity_=0;
}

IOReturn GpuMemory::lookUp(IOMemoryDescriptor *descriptor,bool contiguous)
{
    const uint64_t limit=UINT64_C(1)<<bits_;
    span_capacity_=bytes_/GpuPageSize;
    spans_=NEW_SPANS(span_capacity_);
    if(!spans_) {span_capacity_=0;return kIOReturnNoMemory;}
    for(size_t offset=0,bytes;offset<bytes_;offset+=bytes) {
        IOByteCount run=0;
        const uint64_t physical=descriptor->getPhysicalSegment(first_+offset,&run,kIOMemoryMapperNone);
        bytes=size_t(run<bytes_-offset?run:bytes_-offset)&~size_t(GpuPageSize-1);
        if(!physical || physical%GpuPageSize || !bytes || physical>limit-bytes) {forgetSpans();return kIOReturnUnsupported;}
        GpuSpan *last=span_count_?&spans_[span_count_-1]:nullptr;
        if(last && physical==last->physical+last->bytes)last->bytes+=bytes;
        else if(last && contiguous) {forgetSpans();return kIOReturnUnsupported;}
        else spans_[span_count_++]={offset,physical,bytes};
    }
    return kIOReturnSuccess;
}

IOReturn GpuMemory::allocate(size_t bytes,unsigned bits,bool contiguous)
{
    if(bytes_)return kIOReturnBusy;
    if(!sizeFits(bytes,bits) || !GpuCpuPagesFit())return kIOReturnBadArgument;
    IOOptionBits options=IOOptionBits(kIODirectionInOut)|IOOptionBits(kIOMemoryMapperNone);
    if(contiguous)options|=kIOMemoryPhysicallyContiguous;
    buffer_=IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task,options,bytes,((UINT64_C(1)<<bits)-1)&~uint64_t(GpuPageSize-1));
    if(!buffer_)return kIOReturnNoMemory;
    bytes_=bytes;bits_=bits;
    IOReturn status=buffer_->prepare();
    if(status) {release();return status;}
    wired_=true;
    mapping_=buffer_->getBytesNoCopy();
    if(!mapping_ || uintptr_t(mapping_)%GpuPageSize) {release();return kIOReturnUnsupported;}
    status=lookUp(buffer_,contiguous);
    if(!status) {
        memset(mapping_,0,bytes);
        status=GpuCacheMaintain(mapping_,bytes,GpuCacheClean);
    }
    if(status)release();
    return status;
}

IOReturn GpuMemory::makeWriteCombined()
{
    if(!buffer_ || !wired_ || write_combined_)return kIOReturnNotReady;
    IOReturn status=GpuCacheMaintain(mapping_,bytes_,GpuCacheCleanInvalidate);
    if(!status)status=GpuCacheSetWriteCombined(spans_,span_count_,true);
    if(!status)write_combined_=true;
    return status;
}

IOReturn GpuMemory::create(size_t bytes,unsigned bits,bool cached,GpuHugePool *pool)
{
    if(bytes_)return kIOReturnBusy;
    if(!sizeFits(bytes,bits) || !GpuCpuPagesFit())return kIOReturnBadArgument;
    cached_=cached;
    if(pool && bytes>=GpuHugePool::SubBytes) {
        pool_=pool;pooled_=true;pool_state_=GpuPurge::Keep;
        bytes_=bytes;bits_=bits;
        return kIOReturnSuccess;
    }
    const IOOptionBits options=IOOptionBits(kIODirectionInOut)|IOOptionBits(kIOMemoryMapperNone)|kIOMemoryPageable|kIOMemoryPurgeable|
        (cached?0:kIOMapWriteCombineCache);
    shared_=IOBufferMemoryDescriptor::inTaskWithOptions(nullptr,options,bytes,GpuPageSize);
    if(!shared_)return kIOReturnNoMemory;
    bytes_=bytes;bits_=bits;
    return kIOReturnSuccess;
}

void GpuMemory::returnChunks()
{
    if(chunks_2m_ || chunks_64k_) {
        pool_->giveDirty(chunks_2m_,chunk_2m_count_,chunks_64k_,chunk_64k_count_);
        if(chunks_2m_)IODelete(chunks_2m_,GpuHugeChunk *,chunk_2m_count_);
        if(chunks_64k_)IODelete(chunks_64k_,GpuSubChunk *,chunk_64k_count_);
        chunks_2m_=nullptr;chunks_64k_=nullptr;
        chunk_2m_count_=chunk_64k_count_=0;
    }
    forgetSpans();
}

IOReturn GpuMemory::importTask(void *task,uint64_t address,size_t bytes,unsigned bits)
{
    if(bytes_)return kIOReturnBusy;
    if(!task || !address || address%GpuPageSize || !sizeFits(bytes,bits) || address>UINT64_MAX-bytes)return kIOReturnBadArgument;
    /* Memory the owner may only read (a mapped file, constant data) cannot be wired for writing. */
    static constexpr IODirection directions[]={kIODirectionInOut,kIODirectionOut};
    IOReturn status=kIOReturnNoMemory;
    for(const IODirection direction:directions) {
        /* Persistent: the descriptor holds the memory object itself, so the owner may unmap or replace the range. */
        IOMemoryDescriptor *pages=IOMemoryDescriptor::withAddressRange(address,bytes,
            IOOptionBits(direction)|IOOptionBits(kIOMemoryMapperNone)|kIOMemoryPersistent,static_cast<task_t>(task));
        if(!pages)continue;
        status=import(pages,0,bytes,bits);
        pages->release();
        if(!status)status=wire();
        if(!status) {read_only_=read_only_ || direction==kIODirectionOut;return kIOReturnSuccess;}
        release();
    }
    return status;
}

IOReturn GpuMemory::import(IOMemoryDescriptor *descriptor,size_t offset,size_t bytes,unsigned bits)
{
    if(bytes_)return kIOReturnBusy;
    if(!descriptor || offset%GpuPageSize || !sizeFits(bytes,bits) || offset>descriptor->getLength() ||
        bytes>descriptor->getLength()-offset)return kIOReturnBadArgument;
    descriptor->retain();
    shared_=descriptor;first_=offset;bytes_=bytes;bits_=bits;
    return kIOReturnSuccess;
}

bool GpuMemory::wireFromPool()
{
    if(!pooled_ || shared_)return false;
    if(chunks_2m_ || chunks_64k_) {wired_=true;return true;}
    const auto tryTake=[&](size_t n2m,size_t n64k) -> bool {
        const size_t max_spans=n2m+n64k;
        GpuHugeChunk **c2m=n2m?IONew(GpuHugeChunk *,n2m):nullptr;
        GpuSubChunk **c64k=n64k?IONew(GpuSubChunk *,n64k):nullptr;
        GpuSpan *sp=NEW_SPANS(max_spans);
        if((!n2m || c2m) && (!n64k || c64k) && sp && pool_->take(n2m,c2m,n64k,c64k)) {
            chunks_2m_=c2m;chunks_64k_=c64k;
            chunk_2m_count_=n2m;chunk_64k_count_=n64k;
            spans_=sp;span_capacity_=max_spans;span_count_=0;
            uint64_t offset=0;
            for(size_t i=0;i<n2m;++i) {
                const uint64_t rem=bytes_-offset;
                const uint64_t len=rem<GpuHugePool::ChunkBytes?rem:GpuHugePool::ChunkBytes;
                const uint64_t pa=chunks_2m_[i]->physical;
                GpuSpan *last=span_count_?&spans_[span_count_-1]:nullptr;
                if(last && pa==last->physical+last->bytes)last->bytes+=len;
                else spans_[span_count_++]={offset,pa,len};
                offset+=len;
            }
            for(size_t i=0;i<n64k;++i) {
                const uint64_t rem=bytes_-offset;
                const uint64_t len=rem<GpuHugePool::SubBytes?rem:GpuHugePool::SubBytes;
                const uint64_t pa=chunks_64k_[i]->physical;
                GpuSpan *last=span_count_?&spans_[span_count_-1]:nullptr;
                if(last && pa==last->physical+last->bytes)last->bytes+=len;
                else spans_[span_count_++]={offset,pa,len};
                offset+=len;
            }
            wired_=true;
            return true;
        }
        if(c2m)IODelete(c2m,GpuHugeChunk *,n2m);
        if(c64k)IODelete(c64k,GpuSubChunk *,n64k);
        if(sp)DELETE_SPANS(sp,max_spans);
        return false;
    };
    const size_t base_2m=bytes_/GpuHugePool::ChunkBytes;
    const size_t tail=bytes_%GpuHugePool::ChunkBytes;
    const size_t base_64k=(tail+GpuHugePool::SubBytes-1)/GpuHugePool::SubBytes;
    const bool try_promote=base_2m && tail>=GpuHugePool::ChunkBytes/2;
    return (try_promote && tryTake(base_2m+1,0)) || tryTake(base_2m,base_64k);
}

IOReturn GpuMemory::wire()
{
    if(wired_)return kIOReturnNotReady;
    if(pooled_ && !shared_) {
        if(wireFromPool()) {pool_state_=GpuPurge::Keep;return kIOReturnSuccess;}
        const IOOptionBits options=IOOptionBits(kIODirectionInOut)|IOOptionBits(kIOMemoryMapperNone)|kIOMemoryPageable|kIOMemoryPurgeable|
            (cached_?0:kIOMapWriteCombineCache);
        shared_=IOBufferMemoryDescriptor::inTaskWithOptions(nullptr,options,bytes_,GpuPageSize);
        if(!shared_)return kIOReturnNoMemory;
        pooled_=false;
    }
    if(!shared_)return kIOReturnNotReady;
    /* Direction None is the descriptor's own. Memory another holder prepared for reading only refuses a prepare that may write. */
    IOReturn status=read_only_?kIOReturnNotWritable:shared_->prepare(kIODirectionNone);
    if(status && shared_->prepare(kIODirectionOut)==kIOReturnSuccess) {read_only_=true;status=kIOReturnSuccess;}
    if(status)return status;
    status=lookUp(shared_,false);
    if(status) {shared_->complete(kIODirectionNone);return status;}
    wired_=true;
    return kIOReturnSuccess;
}

void GpuMemory::unwire()
{
    if(!wired_)return;
    wired_=false;
    if(shared_) {forgetSpans();shared_->complete(kIODirectionNone);}
    else if(buffer_) {forgetSpans();buffer_->complete(kIODirectionNone);}
}

GpuPurge GpuMemory::purge(GpuPurge state)
{
    if(!shared_) {
        if(!pooled_)return GpuPurge::Empty;
        const GpuPurge before=pool_state_;
        if(state==GpuPurge::Keep)pool_state_=GpuPurge::Keep;
        else {returnChunks();pool_state_=GpuPurge::Empty;}
        return before;
    }
    IOOptionBits before=kIOMemoryPurgeableNonVolatile;
    shared_->setPurgeable(state==GpuPurge::Keep?kIOMemoryPurgeableNonVolatile:state==GpuPurge::Volatile?kIOMemoryPurgeableVolatile:
        kIOMemoryPurgeableEmpty,&before);
    return before==kIOMemoryPurgeableEmpty?GpuPurge::Empty:before==kIOMemoryPurgeableVolatile?GpuPurge::Volatile:GpuPurge::Keep;
}

void GpuMemory::settlePurge()
{
    if(!shared_)return;
    IOOptionBits state=0;
    if(shared_->setPurgeable(kIOMemoryPurgeableKeepCurrent,&state)==kIOReturnSuccess && state==kIOMemoryPurgeableEmpty)
        shared_->setPurgeable(kIOMemoryPurgeableEmpty,&state);
}

void GpuMemory::release()
{
    if(write_combined_)GpuCacheSetWriteCombined(spans_,span_count_,false);
    unwire();
    returnChunks();
    if(buffer_)buffer_->release();
    if(shared_)shared_->release();
    buffer_=nullptr;shared_=nullptr;pool_=nullptr;mapping_=nullptr;
    bytes_=first_=0;bits_=0;read_only_=write_combined_=pooled_=false;cached_=true;pool_state_=GpuPurge::Keep;
}
