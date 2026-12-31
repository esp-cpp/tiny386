/*
 * The recompiler beside the CPU it works for (JIT_ASYNC), in fast_jit.h.
 *
 * A block that is due goes into a queue, as a copy (jit_compile). Another thread, the platform's, makes its code
 * (jit_worker(), called again and again); meanwhile the block runs in the handlers. The CPU's thread puts the code into the
 * block when it comes by (jit_look, at a block's start), if the block is still the same then.
 *
 * Who writes what, so that no locks are needed:
 *  - the blocks, their jit[] and jlink[], pd_* and jit_order: only the CPU's thread. The worker reads a copy;
 *  - a job: the CPU's thread until it counts in jit_asked, then the worker until it counts in jit_made, then the CPU's
 *    again. (Its bk alone is the CPU's all the time: NULL when the block is gone or has other uops now);
 *  - the code's ring: the worker writes from jit_at on, only what the CPU's thread has cleared (up to jit_clear_at: no
 *    block has code there any more, and none of it runs, for that is done between blocks).
 */

#ifndef JIT_JOBS
#define JIT_JOBS 32                /* blocks that may wait (a power of 2) */
#endif
#define JIT_ORDER 8192             /* blocks with code at most (a power of 2; 1 MB has some 3000) */
#ifndef JIT_EVICT
#define JIT_EVICT (64 << 10)       /* code cleared at a time */
#endif
#define JIT_LEAST (5 * JIT_EVICT)  /* memory for code at least: what is clear ahead of the worker, twice, and more (code that
				    * was made but isn't taken yet must not be cleared) */
_Static_assert(JIT_EVICT >= 2 * JIT_BLOCK_MOST, "the ring's end may not have room for a block, and what's after it must");

struct jit_job {
	struct pd_block *bk;       /* the block, NULL: nobody wants the code any more */
	const struct pd_block *at; /* where it is (its link slots) */
	CPUI386 *cpu;
	unsigned gen;              /* jit_gen then */
	uintptr_t ipd;
	uword sp_mask;
	bool flat;
	struct jit_out out;        /* the worker's: the code */
	size_t bytes;              /* 0: not worth it */
	u32 pos;                   /* its place in the ring (out.head's) */
};
static struct jit_job jit_jobs[JIT_JOBS];
#define JIT_COPY (offsetof(struct pd_block, u) + PD_MAX * sizeof(struct pd_uop))
static u8 *jit_copies;             /* the jobs' blocks, JIT_COPY bytes each */
static u32 jit_asked, jit_taken;   /* jobs so far (the CPU's thread): asked for; looked at when made */
static u32 jit_made;               /* (the worker's) */
#define JIT_JOB(n) (&jit_jobs[(n) & (JIT_JOBS - 1)])

/* Places in the ring: the round << 20 | the offset from jit_first (less than JIT_CODE_MOST). They only go up. */
#define JIT_ROUND ((u32) JIT_CODE_MOST)
static u32 jit_ring;               /* its bytes */
static u32 jit_at;                 /* the worker's: free from here on */
static u32 jit_clear_at;           /* the CPU's: to here */
/* the blocks with code, by their code's place (the oldest first): bit 0 of the block's address the stack's size */
static struct { uintptr_t bk; u32 pos; } *jit_order;
static u32 jit_order_in, jit_order_out;

static bool jit_async_start(void)
{
	jit_ring = (u32) ((jit_code + jit_code_bytes / sizeof(jcode) - jit_first) * sizeof(jcode)) & ~127u;
	if (jit_ring >= JIT_LEAST) {
		jit_copies = malloc(JIT_JOBS * JIT_COPY);
		jit_order = malloc(JIT_ORDER * sizeof(*jit_order));
		if (jit_copies && jit_order) return true;
	}
	fprintf(stderr, "no recompiler: too little memory (%u KB for its code)\n", (unsigned) (jit_code_bytes >> 10));
	return false;
}

/* bytes free from place a to b */
static inline u32 jit_between(u32 a, u32 b)
{
	const u32 ao = a & (JIT_ROUND - 1), bo = b & (JIT_ROUND - 1);
	return (a ^ b) & ~(JIT_ROUND - 1) ? jit_ring - ao + bo : bo - ao;
}

/* Code for the next block that waits, by the platform's thread: false: none does (or there's no room for its code until the
 * CPU's thread comes by) */
bool jit_worker(void)
{
	const u32 n = jit_made;
	if (jit_failed || n == __atomic_load_n(&jit_asked, __ATOMIC_ACQUIRE)) return false;
	struct jit_job *const j = JIT_JOB(n);
	u32 at = jit_at;
	if ((at & (JIT_ROUND - 1)) + JIT_BLOCK_MOST > jit_ring) at = (at | (JIT_ROUND - 1)) + 1;   /* (from its start again) */
	const u32 clear = __atomic_load_n(&jit_clear_at, __ATOMIC_ACQUIRE);
	if ((s32) (clear - at) <= 0 || jit_between(at, clear) < JIT_BLOCK_MOST) return false;
	jit_free = jit_first + (at & (JIT_ROUND - 1)) / sizeof(jcode);
	j->bytes = jit_translate(j->cpu, (struct pd_block *) (jit_copies + (n & (JIT_JOBS - 1)) * JIT_COPY), j->at, j->sp_mask,
				 j->ipd, j->flat, &j->out);
	if (j->bytes) {
		j->pos = at + (u32) ((j->out.head - jit_free) * sizeof(jcode));
		jit_code_sync(jit_free, j->bytes);
	}
	__atomic_store_n(&jit_at, at + (u32) j->bytes, __ATOMIC_RELEASE);
	__atomic_store_n(&jit_made, n + 1, __ATOMIC_RELEASE);
	return true;
}

/* The code before place to goes: taken from its blocks, which are compiled again when they have run JIT_HOT times more */
static void jit_evict(u32 to)
{
	for (; jit_order_out != jit_order_in; jit_order_out++) {
		const u32 i = jit_order_out & (JIT_ORDER - 1);
		if ((s32) (to - jit_order[i].pos) <= 0) break;
		struct pd_block *const bk = (struct pd_block *) (jit_order[i].bk & ~(uintptr_t) 1);
		const int s = jit_order[i].bk & 1;
		/* (the block may have other code by now, or none) */
		if (bk && bk->jit[s] && bk->jlink[s] == (void *) (jit_first + (jit_order[i].pos & (JIT_ROUND - 1)) / sizeof(jcode))) {
			bk->jit[s] = NULL;
			bk->jlink[s] = jit_linkfail[s];
			bk->jit_done &= ~(1 << s);
			bk->jit_hits = 0;
		}
	}
}

/* room for the worker, JIT_EVICT bytes ahead of it at least */
static void jit_room(void)
{
	const u32 at = __atomic_load_n(&jit_at, __ATOMIC_ACQUIRE);
	u32 clear = jit_clear_at;
	while (jit_between(at, clear) < JIT_EVICT) {
		u32 to = clear + JIT_EVICT;
		if ((to & (JIT_ROUND - 1)) + JIT_BLOCK_MOST > jit_ring || ((to ^ clear) & ~(JIT_ROUND - 1))) {
			to = (clear | (JIT_ROUND - 1)) + 1;   /* (the ring's end with it) */
			jit_st.flushes++;
		}
		jit_evict(to - JIT_ROUND);
		__atomic_store_n(&jit_clear_at, to, __ATOMIC_RELEASE);
		clear = to;
	}
}

/* the code that was made since: into its blocks */
static noinline void jit_take(void)
{
	const u32 made = __atomic_load_n(&jit_made, __ATOMIC_ACQUIRE);
	__asm__ volatile("fence.i" ::: "memory");   /* (this CPU's fetches: from the new code on) */
	for (; jit_taken != made; jit_taken++) {
		const struct jit_job *const j = JIT_JOB(jit_taken);
		struct pd_block *const bk = j->bk;
		if (!bk || !j->bytes || j->gen != jit_gen) continue;
		const int s = j->sp_mask != 0xffffffffu;
		if (jit_order_in - jit_order_out == JIT_ORDER) {   /* (no room to note it: once more later) */
			bk->jit_done &= ~(1 << s);
			bk->jit_hits = 0;
			continue;
		}
		jit_install(bk, s, &j->out, j->bytes);
		const u32 i = jit_order_in++ & (JIT_ORDER - 1);
		jit_order[i].bk = (uintptr_t) bk | s;
		jit_order[i].pos = j->pos;
	}
	jit_room();
}
static inline void jit_look(void)
{
	if (unlikely(__atomic_load_n(&jit_made, __ATOMIC_RELAXED) != jit_taken)) jit_take();
}
/* may another block wait? */
static inline bool jit_asks(void) { return jit_asked - jit_taken < JIT_JOBS; }

/* bk is due: its code is asked for (jit_asks) */
static void jit_compile(CPUI386 *cpu, struct pd_block *bk, uword sp_mask, uintptr_t ipd, bool flat)
{
	bk->jit_done |= 1 << (sp_mask != 0xffffffffu);
	if (jit_failed) return;
	struct jit_job *const j = JIT_JOB(jit_asked);
	j->bk = bk;
	j->at = bk;
	j->cpu = cpu;
	j->gen = jit_gen;
	j->ipd = ipd;
	j->sp_mask = sp_mask;
	j->flat = flat;
	memcpy(jit_copies + (jit_asked & (JIT_JOBS - 1)) * JIT_COPY, bk, offsetof(struct pd_block, u) + bk->n * sizeof(struct pd_uop));
	if (unlikely(jit_clear_at == 0)) jit_room();   /* (the first) */
	__atomic_store_n(&jit_asked, jit_asked + 1, __ATOMIC_RELEASE);
}

/* The blocks in [lo, hi) go, or have other uops now (changed): code that is being made for them isn't theirs */
static void jit_forget(const void *lo, const void *hi, bool changed)
{
	for (u32 n = jit_taken; n != jit_asked; n++) {
		struct jit_job *const j = JIT_JOB(n);
		if ((const void *) j->bk >= lo && (const void *) j->bk < hi) j->bk = NULL;
	}
	if (changed) return;
	for (u32 n = jit_order_out; n != jit_order_in; n++) {
		const uintptr_t b = jit_order[n & (JIT_ORDER - 1)].bk;
		if (b >= (uintptr_t) lo && b < (uintptr_t) hi) jit_order[n & (JIT_ORDER - 1)].bk = 0;
	}
}
