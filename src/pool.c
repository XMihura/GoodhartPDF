#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
/* Keep sysconf(_SC_NPROCESSORS_ONLN) visible in strict POSIX builds. */
#define _DARWIN_C_SOURCE
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "goodhart.h"

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

struct gh_pool {
    pthread_t workers[63];
    pthread_mutex_t submit, lock;
    pthread_cond_t work, done;
    int target, count, sleepers;
    _Atomic int n;
    _Atomic unsigned long generation;
    char pad[128];  /* Separate the read-mostly generation from work counters. */
    _Atomic unsigned pending;
    bool stop;
    gh_task_fn fn;
    void *ctx;
    _Atomic int next_idx;
    uintptr_t mapped;
    size_t mapped_len, page_size;
};

static _Thread_local bool in_task;

/* Tickets start at -count. Only a negative ticket permits reading the
 * task descriptor. A late worker may skip one or more generations or
 * join the next one: its first fetch acquires the publishing store via
 * the ticket counter's RMW release sequence. Its unreported tickets
 * keep the descriptor alive until it finishes the entire batch. */
#define PARKED (UINT_MAX - INT_MAX)
static void participate(gh_pool *p)
{
    int ticket = atomic_fetch_add_explicit(&p->next_idx, 1, memory_order_acquire);
    if (ticket >= 0) return;
    in_task = true;
    unsigned completed = 0;
    do {
        p->fn(p->count + ticket, p->ctx);
        ++completed;
        ticket = atomic_fetch_add_explicit(&p->next_idx, 1, memory_order_relaxed);
    } while (ticket < 0);
    in_task = false;
    /* Only the last finisher needs to signal, and only if the submitter
     * armed the wait bit before that final decrement. */
    unsigned prev = atomic_fetch_sub_explicit(&p->pending, completed, memory_order_acq_rel);
    if (prev == (PARKED | completed)) {
        pthread_mutex_lock(&p->lock);
        pthread_cond_signal(&p->done);
        pthread_mutex_unlock(&p->lock);
    }
}

/* Pause/yield costs vary widely across cores. Check the time only once
 * per group of probes, and skip the clock entirely on immediate handoffs. */
#if defined(__x86_64__) || defined(__i386__)
enum { SPIN_NS = 12000 };
#else
enum { SPIN_NS = 50000 };
#endif
enum { PROBES = 128 };
static inline bool spin_expired(uint64_t *deadline)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return true;
    uint64_t now = (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
    if (!*deadline) *deadline = now + SPIN_NS;
    return now >= *deadline;
}

static inline void relax_cpu(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static void *worker(void *arg)
{
    gh_pool *p = arg;
    unsigned long seen = 0;
    for (;;) {
        uint64_t deadline = 0;
        for (unsigned i = 1; atomic_load_explicit(&p->generation, memory_order_relaxed) == seen; ++i) {
            if (i % PROBES == 0 && spin_expired(&deadline)) break;
            relax_cpu();
        }
        unsigned long gen = atomic_load_explicit(&p->generation, memory_order_acquire);
        if (gen == seen) {
            pthread_mutex_lock(&p->lock);
            ++p->sleepers;
            while (!p->stop) {
                gen = atomic_load_explicit(&p->generation, memory_order_acquire);
                if (gen != seen) break;
                pthread_cond_wait(&p->work, &p->lock);
            }
            --p->sleepers;
            bool stop = p->stop;
            pthread_mutex_unlock(&p->lock);
            if (stop) break;
        }
        seen = gen;
        participate(p);
    }
    return NULL;
}

gh_pool *gh_pool_create(int nthreads)
{
    long n = nthreads > 0 ? nthreads : sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 64) n = 64;
    if (n < 1) n = 1;
    gh_pool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    atomic_init(&p->next_idx, 0);
    atomic_init(&p->generation, 0);
    atomic_init(&p->pending, 0);
    if (pthread_mutex_init(&p->submit, NULL)) goto fail;
    if (pthread_mutex_init(&p->lock, NULL)) goto fail_submit;
    if (pthread_cond_init(&p->work, NULL)) goto fail_lock;
    if (pthread_cond_init(&p->done, NULL)) goto fail_work;
    p->target = (int)n;
    atomic_init(&p->n, n == 1 ? 1 : 0);
    return p;

fail_work:
    pthread_cond_destroy(&p->work);
fail_lock:
    pthread_mutex_destroy(&p->lock);
fail_submit:
    pthread_mutex_destroy(&p->submit);
fail:
    free(p);
    return NULL;
}

/* Serial-only documents need no worker threads. Start on the first
 * parallel request or capacity query, reporting actual creation failures. */
static int start_workers(gh_pool *p)
{
    pthread_mutex_lock(&p->submit);
    int n = atomic_load_explicit(&p->n, memory_order_relaxed);
    if (!n) {
        n = 1;
        while (n < p->target && !pthread_create(&p->workers[n - 1], NULL, worker, p))
            ++n;
        atomic_store_explicit(&p->n, n, memory_order_release);
    }
    pthread_mutex_unlock(&p->submit);
    return n;
}

int gh_pool_threads(const gh_pool *p)
{
    if (!p) return 1;
    int n = atomic_load_explicit(&p->n, memory_order_acquire);
    return n ? n : start_workers((gh_pool *)p);
}

void gh_pool_run(gh_pool *p, gh_task_fn fn, void *ctx, int count)
{
    if (!fn || count <= 0) return;
    if (in_task || count == 1 || gh_pool_threads(p) == 1) {
        bool prev = in_task;
        in_task = true;
        for (int i = 0; i < count; ++i) fn(i, ctx);
        in_task = prev;
        return;
    }
    /* Serialize concurrent submitters. Pair publication with the worker's
     * under-lock generation recheck so it cannot sleep through a wakeup. */
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    p->fn = fn;
    p->ctx = ctx;
    p->count = count;
    atomic_store_explicit(&p->pending, (unsigned)count, memory_order_relaxed);
    atomic_store_explicit(&p->next_idx, -count, memory_order_release);
    atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);
    if (p->sleepers) {
        if (count == 2) pthread_cond_signal(&p->work);
        else pthread_cond_broadcast(&p->work);
    }
    pthread_mutex_unlock(&p->lock);
    participate(p);
    uint64_t deadline = 0;
    for (unsigned i = 1; atomic_load_explicit(&p->pending, memory_order_relaxed); ++i) {
        if (i % PROBES == 0 && spin_expired(&deadline)) break;
        relax_cpu();
    }
    if (atomic_load_explicit(&p->pending, memory_order_acquire)) {
        /* Arm and test in one RMW under the condition mutex. A concurrent
         * final completion either precedes this test or signals after we
         * release the mutex in cond_wait. The next batch clears PARKED. */
        pthread_mutex_lock(&p->lock);
        unsigned pending = atomic_fetch_or_explicit(&p->pending, PARKED, memory_order_acquire);
        while (pending & ~PARKED) {
            pthread_cond_wait(&p->done, &p->lock);
            pending = atomic_load_explicit(&p->pending, memory_order_acquire);
        }
        pthread_mutex_unlock(&p->lock);
    }
    pthread_mutex_unlock(&p->submit);
}

void gh_pool_destroy(gh_pool *p)
{
    if (!p) return;
    pthread_mutex_lock(&p->submit);
    pthread_mutex_lock(&p->lock);
    p->stop = true;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->lock);
    int n = atomic_load_explicit(&p->n, memory_order_relaxed);
    for (int i = 0; i < n - 1; ++i) pthread_join(p->workers[i], NULL);
    pthread_mutex_unlock(&p->submit);
    pthread_cond_destroy(&p->work);
    pthread_cond_destroy(&p->done);
    pthread_mutex_destroy(&p->lock);
    pthread_mutex_destroy(&p->submit);
    free(p);
}

/* Private bridge for huge sequential reads from a document's own read-only
 * mapping. General callers can supply heap buffers, which must never be
 * discarded. The mapping is immutable and installed before pool publication. */
void gh_pool_map_input(gh_pool *p, const uint8_t *data, size_t n)
{
    if (!p) return;
    p->mapped = (uintptr_t)data;
    p->mapped_len = n;
    long size = sysconf(_SC_PAGESIZE);
    p->page_size = size > 0 ? (size_t)size : 0;
}

void gh_pool_release_input(const gh_pool *p, const uint8_t *start, size_t n)
{
#ifdef MADV_DONTNEED
    if (!p || !p->page_size) return;
    size_t off = (uintptr_t)start - p->mapped;
    if (off >= p->mapped_len || n > p->mapped_len-off) return;
    size_t a = off - off%p->page_size;
    size_t end = off+n;
    end -= end%p->page_size;
    if (a < end) (void)madvise((void *)(p->mapped+a), end-a, MADV_DONTNEED);
#else
    (void)p; (void)start; (void)n;
#endif
}
