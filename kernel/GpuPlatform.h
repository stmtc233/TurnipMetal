/* SPDX-License-Identifier: MIT */
#ifndef GPU_PLATFORM_H
#define GPU_PLATFORM_H
#include <IOKit/IOTypes.h>
#include <stddef.h>
#include <stdint.h>

/* The kernel's threads, clocks and locks, as the core and a hardware driver use them: XNU's own calls, inline. With GPU_HOST_TEST they are
 * declared here and tests/kernel/HostSched.cpp implements them on the host's threads. */

/* wait_result_t (kern/kern_types.h). */
enum : int {GpuWaitWaiting=-1,GpuWaitAwakened=0,GpuWaitTimedOut=1,GpuWaitInterrupted=2,GpuWaitRestart=3};
typedef void (*GpuCallFn)(void *param0,void *param1);

#ifndef GPU_HOST_TEST
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <kern/clock.h>
#include <kern/sched_prim.h>
#include <kern/thread.h>
#include <kern/thread_call.h>
#include <libkern/libkern.h>
#include <machine/machine_routines.h>
static_assert(GpuWaitWaiting==THREAD_WAITING && GpuWaitAwakened==THREAD_AWAKENED && GpuWaitTimedOut==THREAD_TIMED_OUT &&
              GpuWaitInterrupted==THREAD_INTERRUPTED && GpuWaitRestart==THREAD_RESTART,"wait results are XNU's");
typedef struct thread_call GpuCall;
static inline uint64_t GpuNow(void) {return mach_absolute_time();}
static inline uint64_t GpuNsToAbs(uint64_t ns) {uint64_t abs=0;nanoseconds_to_absolutetime(ns,&abs);return abs;}
static inline uint64_t GpuAbsToNs(uint64_t abs) {uint64_t ns=0;absolutetime_to_nanoseconds(abs,&ns);return ns;}
/* The thread waits for the event from here on, and sleeps in GpuBlock(). signals: any signal ends the wait, else only the thread's end.
 * exact: the deadline is the caller's, which the kernel may not put off to join other timers. */
static inline int GpuAssertWait(void *event,uint64_t deadline,bool signals=true,bool exact=false)
{
    const wait_interrupt_t interrupt=signals?THREAD_ABORTSAFE:THREAD_INTERRUPTIBLE;
    return exact?assert_wait_deadline_with_leeway(static_cast<event_t>(event),interrupt,TIMEOUT_URGENCY_SYS_CRITICAL,deadline,0):
                 assert_wait_deadline(static_cast<event_t>(event),interrupt,deadline);
}
static inline int GpuBlock(void) {return thread_block(THREAD_CONTINUE_NULL);}
static inline void GpuClearWait(void) {clear_wait(current_thread(),THREAD_AWAKENED);}
static inline void GpuWakeup(void *event) {thread_wakeup(static_cast<event_t>(event));}
/* An entry while the call runs has it run once more afterwards, never beside itself. Entered from any context, the interrupt's included. */
static inline GpuCall *GpuCallAllocate(GpuCallFn function,void *param0)
{
    return thread_call_allocate_with_options(function,param0,THREAD_CALL_PRIORITY_KERNEL_HIGH,THREAD_CALL_OPTIONS_ONCE);
}
static inline bool GpuCallEnter(GpuCall *call) {return thread_call_enter(call);}
static inline bool GpuCallEnterDelayed(GpuCall *call,uint64_t deadline) {return thread_call_enter_delayed(call,deadline);}
static inline bool GpuCallCancel(GpuCall *call) {return thread_call_cancel(call);}
static inline void GpuCallFree(GpuCall *call)
{
    if(!call)return;
    thread_call_cancel_wait(call);
    thread_call_free(call);
}
static inline void GpuSleepUs(uint32_t microseconds)
{
    if(microseconds>=1000)IOSleep(microseconds/1000);
    if(microseconds%1000)IODelay(microseconds%1000);
}
static inline void GpuDelayUs(uint32_t microseconds) {IODelay(microseconds);}

/* Dedicated kernel worker thread: unlike THREAD_CALL_PRIORITY_KERNEL (target_thread_count=1, ADD_RATIO=4), each GpuWorker runs on its own
 * kernel thread so surface wiring and teardown truly parallelize across cores and never starve each other in a shared thread_call group. */
class GpuWorker {
    GpuCallFn function_=nullptr;
    void *param_=nullptr;
    uint32_t pending_=0,stop_=0,exited_=0;
    bool started_=false;
    static void entry(void *self,wait_result_t)
    {
        auto *w=static_cast<GpuWorker *>(self);
        for(;;) {
            if(__atomic_exchange_n(&w->pending_,0u,__ATOMIC_SEQ_CST)) {
                w->function_(w->param_,nullptr);
                continue;
            }
            if(__atomic_load_n(&w->stop_,__ATOMIC_SEQ_CST))break;
            const int wait=assert_wait(static_cast<event_t>(&w->pending_),THREAD_UNINT);
            if(__atomic_load_n(&w->pending_,__ATOMIC_SEQ_CST) || __atomic_load_n(&w->stop_,__ATOMIC_SEQ_CST)) {
                if(wait==THREAD_WAITING)clear_wait(current_thread(),THREAD_AWAKENED);
                continue;
            }
            if(wait==THREAD_WAITING)thread_block(THREAD_CONTINUE_NULL);
        }
        __atomic_store_n(&w->exited_,1u,__ATOMIC_SEQ_CST);
        thread_wakeup(static_cast<event_t>(&w->exited_));
        thread_terminate(current_thread());
    }
public:
    bool start(const char *name,GpuCallFn function,void *param)
    {
        function_=function;param_=param;
        __atomic_store_n(&pending_,0u,__ATOMIC_SEQ_CST);
        __atomic_store_n(&stop_,0u,__ATOMIC_SEQ_CST);
        __atomic_store_n(&exited_,0u,__ATOMIC_SEQ_CST);
        thread_t thread=THREAD_NULL;
        if(kernel_thread_start(entry,this,&thread)!=KERN_SUCCESS) {function_=nullptr;param_=nullptr;return false;}
        if(name)thread_set_thread_name(thread,name);
        thread_deallocate(thread);
        started_=true;
        return true;
    }
    void wake()
    {
        if(!__atomic_exchange_n(&pending_,1u,__ATOMIC_SEQ_CST))
            thread_wakeup(static_cast<event_t>(&pending_));
    }
    void stop()
    {
        if(!started_)return;
        __atomic_store_n(&stop_,1u,__ATOMIC_SEQ_CST);
        thread_wakeup(static_cast<event_t>(&pending_));
        while(!__atomic_load_n(&exited_,__ATOMIC_SEQ_CST)) {
            const int wait=assert_wait(static_cast<event_t>(&exited_),THREAD_UNINT);
            if(__atomic_load_n(&exited_,__ATOMIC_SEQ_CST)) {
                if(wait==THREAD_WAITING)clear_wait(current_thread(),THREAD_AWAKENED);
                break;
            }
            if(wait==THREAD_WAITING)thread_block(THREAD_CONTINUE_NULL);
        }
        started_=false;function_=nullptr;param_=nullptr;
    }
};
/* Whether the system is short of memory: at any level above kVMPressureNormal, 0, at which it asks programs, too, to give some back
 * (osfmk/vm/vm_pageout.c, exported by Mach.exports; the SDK has no header for it). */
extern "C" kern_return_t mach_vm_pressure_level_monitor(boolean_t wait_for_pressure,unsigned int *pressure_level);
static inline bool GpuMemoryShort(void)
{
    unsigned int level=0;
    return mach_vm_pressure_level_monitor(false,&level)==KERN_SUCCESS && level;
}

/* GpuMutex may be held across a sleep; GpuSpin is what an interrupt takes. init() allocates them: the driver's objects are static and the
 * kernel has no allocator when their constructors run. */
class GpuMutex {
    IOLock *lock_=nullptr;
public:
    bool init() {return lock_ || (lock_=IOLockAlloc());}
    void lock() {IOLockLock(lock_);}
    void unlock() {IOLockUnlock(lock_);}
};
class GpuSpin {
    IOSimpleLock *lock_=nullptr;
    IOInterruptState interrupts_=0;                    /* the holder's */
public:
    bool init() {return lock_ || (lock_=IOSimpleLockAlloc());}
    void lock() {const IOInterruptState before=IOSimpleLockLockDisableInterrupt(lock_);interrupts_=before;}
    void unlock() {IOSimpleLockUnlockEnableInterrupt(lock_,interrupts_);}
};
#else
#include <functional>
#include <mutex>
struct GpuCall;
uint64_t GpuNow(void);
uint64_t GpuNsToAbs(uint64_t ns);
uint64_t GpuAbsToNs(uint64_t abs);
int GpuAssertWait(void *event,uint64_t deadline,bool signals=true,bool exact=false);
int GpuBlock(void);
void GpuClearWait(void);
void GpuWakeup(void *event);
GpuCall *GpuCallAllocate(GpuCallFn function,void *param0);
bool GpuCallEnter(GpuCall *call);
bool GpuCallEnterDelayed(GpuCall *call,uint64_t deadline);
bool GpuCallCancel(GpuCall *call);
void GpuCallFree(GpuCall *call);
void GpuSleepUs(uint32_t microseconds);
void GpuDelayUs(uint32_t microseconds);
bool GpuMemoryShort(void);
/* A test's, called whenever a mutex was let go of. Set while no other thread runs. */
inline std::function<void(const void *mutex)> HostUnlocked;
/* As with XNU's (lck_mtx_lock_fastpath in osfmk/kern/lock_mtx.c), an owner that takes it again is behind those who wait for it. */
class GpuMutex {
    std::mutex next_,m_;
public:
    bool init() {return true;}
    void lock() {const std::lock_guard<std::mutex> turn(next_);m_.lock();}
    void unlock() {m_.unlock();if(HostUnlocked)HostUnlocked(this);}
};
using GpuSpin=GpuMutex;

class GpuWorker {
    GpuCall *call_=nullptr;
public:
    bool start(const char *,GpuCallFn function,void *param) {return (call_=GpuCallAllocate(function,param))!=nullptr;}
    void wake() {if(call_)GpuCallEnter(call_);}
    void stop()
    {
        if(!call_)return;
        GpuCallFree(call_);
        call_=nullptr;
    }
};
#endif

/* A deadline timeout_ns from now; UINT64_MAX stays "never". */
static inline uint64_t GpuDeadlineAfterNs(uint64_t timeout_ns)
{
    if(timeout_ns==UINT64_MAX)return UINT64_MAX;
    const uint64_t now=GpuNow(),delta=GpuNsToAbs(timeout_ns);
    return delta>UINT64_MAX-now?UINT64_MAX:now+delta;
}

template<class Lock> class GpuHeld {
    Lock &lock_;
public:
    explicit GpuHeld(Lock &lock):lock_(lock) {lock_.lock();}
    ~GpuHeld() {lock_.unlock();}
    GpuHeld(const GpuHeld &)=delete;
    GpuHeld &operator=(const GpuHeld &)=delete;
};

/* How long something took, for describe(). */
struct GpuTimes {
    static constexpr uint32_t Below[]={50,200,1000,5000,UINT32_MAX};   /* us */
    uint32_t counts[5]={};                             /* since the start */
    uint32_t longest=0;                                /* us, since the last describe() */
    /* True when it is the longest yet. */
    bool add(uint32_t us)
    {
        unsigned i=0;
        while(us>=Below[i] && i<4)++i;
        __atomic_fetch_add(&counts[i],1u,__ATOMIC_RELAXED);
        return us>__atomic_load_n(&longest,__ATOMIC_RELAXED);
    }
};
#endif
