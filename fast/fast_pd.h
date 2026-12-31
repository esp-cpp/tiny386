/*
 * Pre-decoding (FAST_PD) for the fast path in fast.h.
 *
 * Runs of instructions, up to a backward or unconditional jump, are decoded once into blocks of uops
 * (a handler and its operands; a memory operand as base, index, scale, displacement), which fast_exec runs
 * one after another (fast_pd_ops.h). Blocks link to the block they jumped to last.
 *
 * An instruction the decoder doesn't know runs in fast_ops.h's handler (pd_classic); the block goes on after
 * it, or ends there if it may write memory.
 *
 * A block keeps a copy of its code and compares it before it runs if something may have written it: a
 * store to a 128-byte line with blocks' code marks the blocks it overlaps, a uop's (they decode the written
 * instructions again: self-modifying code) or anything else's (fast_ops.h handlers, tiny386, devices:
 * fast_ram_written). pd_ep advances when all blocks must be compared (the recompiler's flush, a reset).
 */

#include <stddef.h>

#ifndef FAST_PD_SIZE
#define FAST_PD_SIZE (2 << 20)   /* memory for blocks (or fast_pd_set_size()'s) */
#endif
#ifdef FAST_JIT
#ifndef PD_TENURED
#define PD_TENURED (FAST_PD_SIZE / 2)   /* of it, for blocks the recompiler took (pd_tenure); the rest new ones */
#endif
#else
#undef PD_TENURED
#define PD_TENURED 0
#endif
#define PD_HASH 8192
#define PD_MAX 48                /* uops in a block, the end included */
#define PD_MAXB 256              /* code bytes in a block at most (pd_wrote looks this far back; a uop's ip is a byte) */
#ifndef PD_SEEN
#define PD_SEEN 32768            /* places counted by pd_again (a power of 2) */
#endif

/* A uop (16 bytes: the blocks of code that runs often should fit the memory for them, Windows 95's in
 * particular). op: its handler (PD_x below, an index in fast_exec's pd_tab). Memory operand:
 * (R(b) + (R(x) << scale) + d) & (16-bit: 0xffff) in segment sa & 7, b and x the registers' offsets in the
 * CPU (R: PD_REG), PD_NOREG none; sa: the segment, PD_A16, the scale (PD_SG, PD_SCL). r, rm: registers.
 * i: immediate or shift count. A jump's displacement (and RET's count) is in d, its link in i's place: the
 * block it, or the block's end, went to last (pd_linked). */
struct pd_block;
struct pd_uop {
	u16 op;
	u8 ip;                     /* offset of the instruction in the block's code (end: the code's length) */
	u8 r, rm;
	u8 b, x;
	u8 sa;
	u32 d;
	union {
		u32 i;
		struct pd_block *link;
	};
};
#define PD_A16 16                  /* sa: 16-bit addresses */
#define PD_SG(u) ((u)->sa & 7)
#define PD_SCL(u) ((u)->sa >> 5)
#define PD_NOREG (8 * 4)           /* b, x: none (the CPU's gprx_zero, after the 8 registers) */
#define PD_REG(cpu, o) (*(const u32 *) ((const u8 *) (cpu) + (o)))

struct pd_block {
	const u8 *host;            /* the code (host address in guest RAM) */
	struct pd_block *hnext;    /* hash chain */
	struct pd_block *lnext;    /* next block starting in the same 128-byte line */
	u32 ep;                    /* pd_ep when the code was last found unchanged */
	u32 dep;
	u8 n;                      /* uops, the end included */
	u8 nbytes;                 /* code bytes (copied after the uops) */
	u8 span;                   /* offset of the last instruction: the code window must reach it */
	u8 code16;
	u8 dlo, dhi;               /* code bytes [dlo, dhi) stored to by uops since, when pd_ep was dep */
	u16 cap;                   /* room for uops and code (pd_redo) */
#ifdef FAST_JIT
	void *jit[2];              /* the recompiler's code for the uops (fast_jit.h), for a 32-bit, a 16-bit stack */
	void *jlink[2];            /* where other blocks' code jumps to it: its checks before that code (or, with
				    * none, jit_linkfail: never NULL once there is code) */
	unsigned jit_gen;          /* jit_gen when compiled (else none: jit_enter) */
	u16 jit_hits;              /* runs before it was compiled */
	u8 jit_segs;               /* segments it reads through (a null one: not run) */
	u8 jit_done;               /* compiled already or not worth it (a bit per stack size) */
#endif
	struct pd_uop u[];
};
#define PD_CODE(bk) ((const u8 *) ((bk)->u + (bk)->n))
#if UINTPTR_MAX == 0xffffffffu
_Static_assert(sizeof(struct pd_uop) == 16, "a uop in 16 bytes");
#endif
_Static_assert(PD_MAX < 256 && PD_MAXB <= 256, "a block's counts and offsets in bytes");
_Static_assert(offsetof(CPUI386, gprx_zero) == PD_NOREG, "PD_NOREG: a zero after the registers");
#ifdef FAST_JIT
/* a link slot's block when it has none: no code, matches no place (the recompiler's jumps load its fields
 * without checking for NULL) */
static struct pd_block pd_nolink_block;
#define PD_NOLINK (&pd_nolink_block)
static void *jit_linkfail[2];
static void jit_start(void);
#ifdef JIT_ASYNC
static void jit_forget(const void *lo, const void *hi, bool changed);
#else
#define jit_forget(lo, hi, changed) do { } while (0)
#endif
static inline void pd_nocode(struct pd_block *bk)
{
	for (int i = 0; i < 2; i++) {
		bk->jit[i] = NULL;
		bk->jlink[i] = jit_linkfail[i];
	}
}
#else
#define PD_NOLINK NULL
#endif
/* New blocks go in the nursery (pd_arena to pd_nend); when it's full, they all go. A block that ran often enough
 * for the recompiler moves to the tenured ones (pd_tenure), in PD_TSEGS parts taken in turn: when the one being
 * filled is full, the next one's blocks (the oldest) go. (Windows 95 filled 2 MB of blocks some five times in
 * 10 s loading Golf: its hot loops were decoded and recompiled again each time.) */
#ifndef PD_TSEGS
#define PD_TSEGS 4
#endif
static u8 *pd_arena, *pd_free, *pd_nend;
static u8 *pd_tarena, *pd_tfree, *pd_tend;
static u8 *pd_tseg_end[PD_TSEGS];  /* where each part's blocks end (the one filled: pd_tfree) */
static int pd_tseg;                /* the part being filled */
#define PD_TSEG_BYTES (((size_t) (pd_tend - pd_tarena) / PD_TSEGS) & ~(size_t) 15)
#define PD_TSEG(i) (pd_tarena + (size_t) (i) * PD_TSEG_BYTES)
static struct pd_block **pd_hash;
static unsigned pd_gen;            /* +1 when all blocks go (link slots in them must not be written then) */
static u32 pd_ep;                  /* advanced when anything but a uop may have written code */
static u32 *pd_codeln;             /* per RAM page: a bit per 128-byte line with blocks' code */
static const u8 *pd_phys;          /* the RAM the blocks are in (pd_init) */
static u8 pd_seen[PD_SEEN];        /* places run once (pd_again): since all blocks went, or the half of them set */
static unsigned pd_seen_n;         /* places set */
static struct pd_block **pd_lnblk; /* per 128-byte line of RAM: blocks starting there */
static uword pd_ram;
static struct pd_block *pd_cur;    /* the block running (a global: no register for it in the uops) */

/* Handlers, in families indexed by the decoder: sizes b w d; forms r register, m memory, i immediate,
 * c CL (ALU and MOV: rr rm <- r, rm G,E, mr E,G, ri E,I, mi E,I). */
#define PD_S3(X, n) X(n##b) X(n##w) X(n##d)
#define PD_F5(X, n) PD_S3(X, n##_rr) PD_S3(X, n##_rm) PD_S3(X, n##_mr) PD_S3(X, n##_ri) PD_S3(X, n##_mi)
#define PD_SH(X, n) PD_S3(X, n##_ri) PD_S3(X, n##_rc) PD_S3(X, n##_mi) PD_S3(X, n##_mc)
#define PD_BT(X, n) X(n##_rrw) X(n##_rrd) X(n##_mrw) X(n##_mrd) X(n##_riw) X(n##_rid) X(n##_miw) X(n##_mid)
#define PD_J16(X, p) X(p##0) X(p##1) X(p##2) X(p##3) X(p##4) X(p##5) X(p##6) X(p##7) \
	X(p##8) X(p##9) X(p##a) X(p##b) X(p##c) X(p##d) X(p##e) X(p##f)
#ifdef PD_X87_ENABLED
#define PD_X87(X) X(x87_reg) X(x87_mem) X(x87_memg)
#else
#define PD_X87(X)
#endif
#define PD_LIST(X) \
	X(end) X(leave) X(classic) X(nop) X(known) \
	PD_F5(X, mov) \
	PD_F5(X, add) PD_F5(X, or) PD_F5(X, adc) PD_F5(X, sbb) PD_F5(X, and) PD_F5(X, sub) PD_F5(X, xor) \
	PD_F5(X, cmp) PD_F5(X, test) \
	PD_S3(X, inc_r) PD_S3(X, inc_m) PD_S3(X, dec_r) PD_S3(X, dec_m) \
	X(push_rw) X(push_rd) X(pop_rw) X(pop_rd) X(push_iw) X(push_id) X(push_mw) X(push_md) \
	X(leaw) X(lead) \
	X(zbw_r) X(zbw_m) X(zbd_r) X(zbd_m) X(zwd_r) X(zwd_m) \
	X(sbw_r) X(sbw_m) X(sbd_r) X(sbd_m) X(swd_r) X(swd_m) \
	PD_SH(X, shl) PD_SH(X, shr) PD_SH(X, sar) PD_SH(X, rol) PD_SH(X, ror) PD_SH(X, rcl) PD_SH(X, rcr) \
	PD_S3(X, not_r) PD_S3(X, not_m) PD_S3(X, neg_r) PD_S3(X, neg_m) PD_S3(X, mul_r) PD_S3(X, mul_m) \
	PD_S3(X, imul_r) PD_S3(X, imul_m) PD_S3(X, div_r) PD_S3(X, div_m) PD_S3(X, idiv_r) PD_S3(X, idiv_m) \
	PD_S3(X, xchg_rr) PD_S3(X, xchg_mr) X(setcc_r) X(setcc_m) \
	X(clc) X(stc) X(cmc) X(cld) X(std) X(leavew) X(leaved) \
	X(loop16) X(loop32) X(loope16) X(loope32) X(loopne16) X(loopne32) X(jcxz16) X(jcxz32) \
	PD_S3(X, lods16) PD_S3(X, lods32) PD_S3(X, stos16) PD_S3(X, stos32) PD_S3(X, movs16) PD_S3(X, movs32) \
	PD_S3(X, rstos16) PD_S3(X, rstos32) PD_S3(X, rmovs16) PD_S3(X, rmovs32) \
	PD_S3(X, in_i) PD_S3(X, in_dx) PD_S3(X, out_i) PD_S3(X, out_dx) \
	X(push_sw) X(push_sd) X(pop_sw) X(pop_sd) X(mov_sr) X(mov_sm) X(mov_rs) X(mov_ms) \
	X(lesw) X(lesd) X(enterw) X(enterd) X(pushaw) X(pushad) X(popaw) X(popad) X(pop_mw) X(pop_md) \
	X(cli) X(pushfw) X(pushfd) X(sti) X(popfw) X(popfd) \
	X(imul2_rw) X(imul2_rd) X(imul2_mw) X(imul2_md) X(imul3_rw) X(imul3_rd) X(imul3_mw) X(imul3_md) \
	X(shld_rw) X(shld_rd) X(shld_mw) X(shld_md) X(shrd_rw) X(shrd_rd) X(shrd_mw) X(shrd_md) \
	X(cbw) X(cwde) X(cwd) X(cdq) \
	PD_BT(X, bt) PD_BT(X, bts) PD_BT(X, btr) PD_BT(X, btc) \
	PD_J16(X, j16_) PD_J16(X, j32_) X(jmp16) X(jmp32) X(call16) X(call32) \
	X(ret16) X(ret32) X(reti16) X(reti32) \
	X(jmpi_rw) X(jmpi_rd) X(jmpi_mw) X(jmpi_md) X(calli_rw) X(calli_rd) X(calli_mw) X(calli_md) \
	X(callf16) X(callf32) X(jmpf16) X(jmpf32) X(callfm16) X(callfm32) X(jmpfm16) X(jmpfm32) X(retf16) X(retf32) PD_X87(X)
#define PD_ENUM(n) PD_##n,
enum { PD_LIST(PD_ENUM) PD_N };
#undef PD_ENUM
_Static_assert(PD_N <= 65536, "a uop's op in 16 bits");

/* uops with a link slot (in i's place): those that may go on to another block */
#ifndef PD_REP
#define PD_REP 1   /* REP STOS, REP MOVS as uops (0: pd_classic's, fast_ops.h's: the difftests' reference for them) */
#endif
#ifndef PD_FAR
#define PD_FAR 1   /* far CALL, JMP, RETF as uops (0: as PD_REP's) */
#endif
#ifndef PD_STI_POPF
#define PD_STI_POPF 1   /* STI, POPF as uops (0: as PD_REP's) */
#endif

static inline bool pd_linked(unsigned op)
{
	return op == PD_end || op == PD_classic || (op >= PD_loop16 && op <= PD_jcxz32) ||
	       (op >= PD_rstos16b && op <= PD_rmovs32d) ||   /* (as pd_classic when fast_rep can't) */
	       op == PD_sti || op == PD_popfw || op == PD_popfd ||   /* (as pd_classic when an interrupt waits) */
	       (op >= PD_j16_0 && op <= PD_retf32);   /* (the far ones: as pd_classic when they do more than a jump) */
}

#ifdef FAST_JIT
static unsigned jit_gen;
#endif
static void pd_flush(void)
{
#ifdef FAST_JIT
	jit_gen++;   /* (the blocks' code goes with them) */
	jit_forget(NULL, (const void *) UINTPTR_MAX, false);
#endif
	memset(pd_hash, 0, sizeof(*pd_hash) * PD_HASH);
	memset(pd_codeln, 0, (pd_ram >> 12) * sizeof(*pd_codeln));
	memset(pd_lnblk, 0, (pd_ram >> 7) * sizeof(*pd_lnblk));
	memset(pd_seen, 0, sizeof(pd_seen));
	pd_seen_n = 0;
	pd_free = pd_arena;
	for (int i = 0; i < PD_TSEGS; i++) pd_tseg_end[i] = PD_TSEG(i);
	pd_tseg = 0;
	pd_tfree = pd_tarena;
	pd_gen++;
}

/* the memory for blocks, if not FAST_PD_SIZE: before the first CPU runs (a host's, from what it has left) */
static size_t pd_size = FAST_PD_SIZE;
void fast_pd_set_size(size_t bytes)
{
	if (!pd_arena && bytes >= FAST_PD_SIZE) pd_size = bytes & ~(size_t) 4095;
}

void *bigmalloc(size_t size);   /* pc.h */
static void *pd_alloc(size_t n)
{
	void *p = bigmalloc(n);
	return p == (void *) -1 ? NULL : p;   /* (mmap's failure) */
}

/* blocks are for one CPU and its RAM at a time: another empties them (the tables are sized by the first RAM;
 * a larger one runs without blocks) */
static bool pd_init(CPUI386 *cpu)
{
	static bool failed;
	static CPUI386 *owner;
	static const void *mem;
	static uword cap;
	const uword ram = FAST_RAM_SIZE(cpu) & ~0xfff;
	if (!pd_arena) {
		if (failed) return false;
		cap = ram;
		pd_hash = pd_alloc(sizeof(*pd_hash) * PD_HASH);
		pd_codeln = pd_alloc((cap >> 12) * sizeof(*pd_codeln));
		pd_lnblk = pd_alloc((cap >> 7) * sizeof(*pd_lnblk));
		pd_arena = pd_alloc(pd_size);
		if (!pd_hash || !pd_codeln || !pd_lnblk || !pd_arena) {
			failed = true;
			pd_arena = NULL;
			return false;
		}
		/* (the tenured part as PD_TENURED is of FAST_PD_SIZE) */
		const size_t ten = PD_TENURED ? (size_t) ((uint64_t) pd_size * PD_TENURED / FAST_PD_SIZE) & ~(size_t) 15 : 0;
		pd_nend = pd_tarena = pd_arena + pd_size - ten;
		pd_tend = pd_arena + pd_size;
#ifdef FAST_JIT
		jit_start();   /* (before any block: their jlink) */
#endif
	} else if (cpu == owner && cpu->phys_mem == mem) {
		return true;
	}
	if (ram > cap)
		return false;
	owner = cpu;
	mem = cpu->phys_mem;
	pd_phys = cpu->phys_mem;
	pd_ram = ram;
	pd_flush();
	return true;
}


static noinline void pd_wrote(uword a, int n, struct pd_block *cur, const struct pd_uop *u, const u8 *phys);

/* RAM written outside the uops (tiny386, fast_ops.h, DMA): the blocks with code in a line written are compared
 * before they run again, as a uop's store marks them (pd_wrote; not all blocks, by pd_ep: Windows 95 had all
 * compared and their recompiled jumps unlinked some 250 times a second). None of them is running: a handler
 * that may write memory ends its block. */
static void fast_ram_written(uint32_t addr, uint32_t n)
{
	if (!pd_codeln || !n || addr >= pd_ram)
		return;
	if (n > pd_ram - addr)
		n = pd_ram - addr;
	const uint32_t end = addr + n;
	for (uint32_t a = addr >> 7, e = (end - 1) >> 7; a <= e; a++)
		if (pd_codeln[a >> 5] >> (a & 31) & 1) {
			const uint32_t lo = a << 7 > addr ? a << 7 : addr, hi = (a + 1) << 7 < end ? (a + 1) << 7 : end;
			pd_wrote(lo, hi - lo, NULL, NULL, pd_phys);
		}
}
void cpu_ram_written(uint32_t addr, uint32_t n) { fast_ram_written(addr, n); }

static inline u8 *fast_rep_ptr(CPUI386 *cpu, uword lin, int n, int wr)
{
	struct ftlb_entry *e = &ftlb[(lin >> 12) & (FTLB_N - 1)];
	if ((wr ? e->wtag : e->rtag) == (lin + n - 1) >> 12)
		return (u8 *) (uintptr_t) (lin + e->delta);
	return ftlb_miss(cpu, lin, n, wr);
}

/* elements of n bytes wholly in lin's page from lin on, in direction dir (0: lin's own straddles its end) */
static inline uword fast_rep_fit(uword lin, int n, int dir)
{
	const uword o = lin & 0xfff;
	if (o + n > 0x1000)
		return 0;
	return dir > 0 ? (0x1000 - o) / n : o / n + 1;
}

/* a REP's store of len bytes at host d0 (in one page): the blocks whose code is in its lines marked, cur's own
 * leaving it after u (pd_wrote); false (nothing marked or stored) if the lines have code and cur is NULL */
static inline bool fast_rep_mark(CPUI386 *cpu, const u8 *d0, uword len, struct pd_block *cur, const struct pd_uop *u)
{
	const uword a = (uword) (d0 - cpu->phys_mem);
	if (a >= pd_ram)
		return true;
	/* (the part is in one page: its lines with code are bits of one word) */
	const unsigned l0 = (a >> 7) & 31, l1 = ((a + len - 1) >> 7) & 31;
	const u32 lines = pd_codeln[a >> 12] >> l0 & (u32) (((uint64_t) 2 << (l1 - l0)) - 1);
	if (!lines)
		return true;
	if (!cur)
		return false;
	for (unsigned l = l0; l <= l1; l++)
		if (lines >> (l - l0) & 1) {
			const uword b0 = (a & ~0xfffu) + (l << 7), e0 = b0 + 128;
			const uword wlo = b0 > a ? b0 : a, whi = e0 < a + len ? e0 : a + len;
			pd_wrote(wlo, whi - wlo, cur, u, pd_phys);
		}
	return true;
}

/* REP STOS, REP MOVS (op PD_rstos16b ... PD_rmovs32d; sg MOVS's source) in RAM, as fast_ops.h's: a page's part
 * at a time, and an element across two pages (misaligned) byte by byte. 1: done; 0: not all (a null segment, a
 * page not in the TLB or not RAM, a 16-bit offset wrapping; and for the recompiler, cur NULL, a line with blocks'
 * code), the registers as far as it got: fast_ops.h's then (the uop as pd_classic), which takes any of those. A
 * uop's store to a line with blocks' code marks them, cur's own leaving it after u (pd_wrote). */
static int fast_rep(CPUI386 *cpu, int op, int sg, unsigned nullsegs, struct pd_block *cur, const struct pd_uop *u)
{
	const int k = op - PD_rstos16b, movs = k >= 6, a16 = k % 6 < 3, n = 1 << (k % 3);
	const int dir = (cpu->flags & DF) ? -n : n;
	const uword amask = a16 ? 0xffff : 0xffffffff;
	if (nullsegs & ((1u << SEG_ES) | (movs ? 1u << sg : 0)))
		return 0;
	const u32 v = cpu->gprx[0].r32;
	for (;;) {
		const uword cx = cpu->gprx[1].r32 & amask;
		if (!cx)
			return 1;
		const uword si = cpu->gprx[6].r32 & amask, di = cpu->gprx[7].r32 & amask;
		const uword ld = cpu->seg[SEG_ES].base + di, ls = movs ? cpu->seg[sg].base + si : 0;
		/* elements in both pages from there, in the direction */
		uword cnt = cx, c = fast_rep_fit(ld, n, dir);
		if (c < cnt) cnt = c;
		if (movs) {
			c = fast_rep_fit(ls, n, dir);
			if (c < cnt) cnt = c;
		}
		if (!cnt) {   /* the next element is in two pages: byte by byte, all of it read first */
			if (a16 && (di > 0x10000 - n || (movs && si > 0x10000 - n)))
				return 0;
			u8 b[4];
			for (int i = 0; i < n; i++) {
				if (movs) {
					const u8 *const p = fast_rep_ptr(cpu, ls + i, 1, 0);
					if (!p)
						return 0;
					b[i] = *p;
				} else {
					b[i] = (u8) (v >> (8 * i));
				}
			}
			/* (nothing stored unless all of it can be: the handler reads the element again, and the
			 * bytes stored may be its source's) */
			u8 *q[4];
			for (int i = 0; i < n; i++)
				if (!(q[i] = fast_rep_ptr(cpu, ld + i, 1, 1)))
					return 0;
			for (int i = 0; i < n; i++)
				if (!fast_rep_mark(cpu, q[i], 1, cur, u))
					return 0;
			for (int i = 0; i < n; i++)
				*q[i] = b[i];
			cnt = 1;
		} else {
			const uword hi = movs && si > di ? si : di, lo = movs && si < di ? si : di;
			if (a16 && (dir > 0 ? hi + cnt * n > 0x10000 : lo < (cnt - 1) * n))
				return 0;
			u8 *const s = movs ? fast_rep_ptr(cpu, ls, n, 0) : NULL;
			if (movs && !s)
				return 0;
			u8 *const d = fast_rep_ptr(cpu, ld, n, 1);
			if (!d)
				return 0;
			const uword len = cnt * n;
			u8 *const d0 = dir > 0 ? d : d - (len - n);
			if (!fast_rep_mark(cpu, d0, len, cur, u))
				return 0;
			if (movs) {
				const u8 *const s0 = dir > 0 ? s : s - (len - n);
				if (dir > 0 && (d0 + len <= s0 || d0 >= s0 + len)) {
					FMEMCPY(d0, s0, len);
				} else {
					const u8 *p = s;
					u8 *q = d;
					for (uword i = 0; i < cnt; i++, p += dir, q += dir) {
						if (n == 1) *q = *p;
						else if (n == 2) *(u16a *) q = *(const u16a *) p;
						else *(u32a *) q = *(const u32a *) p;
					}
				}
			} else if (n == 1 && dir > 0) {
				FMEMSET(d0, v, len);
			} else {
				u8 *q = d;
				for (uword i = 0; i < cnt; i++, q += dir) {
					if (n == 1) *q = v;
					else if (n == 2) *(u16a *) q = v;
					else *(u32a *) q = v;
				}
			}
		}
		const uword step = (uword) ((sword) dir * (sword) cnt);
		if (a16) {
			if (movs) cpu->gprx[6].r16 = si + step;
			cpu->gprx[7].r16 = di + step;
			cpu->gprx[1].r16 = cx - cnt;
		} else {
			if (movs) cpu->gprx[6].r32 = si + step;
			cpu->gprx[7].r32 = di + step;
			cpu->gprx[1].r32 = cx - cnt;
		}
	}
}

/* the flags POPF (n: 2, 4) of v makes, as fast_ops.h's (V86_IOPL3 checked first) */
static inline uword fast_popf(CPUI386 *cpu, u32 v, int n)
{
	uword mask = VM;
	if (cpu->cr0 & 1) {
		if (cpu->cpl > 0) mask |= IOPL;
		if (get_IOPL(cpu) < cpu->cpl) mask |= IF;
	}
	const uword f = n == 2 ? (cpu->flags & (0xffff0000 | mask)) | ((v & 0xffff) & ~mask) : (cpu->flags & mask) | (v & ~mask);
	return (f & cpu->flags_mask) | 0x2;
}

static inline unsigned pd_hash_of(const u8 *host) { return ((uintptr_t) host ^ ((uintptr_t) host >> 13)) & (PD_HASH - 1); }

/* is the block's code unchanged? */
static inline bool pd_same(const struct pd_block *bk)
{
	const u8 *h = bk->host, *c = PD_CODE(bk);
	int n = bk->nbytes, k;
	if (n < 4) {
		for (k = 0; k < n; k++)
			if (h[k] != c[k]) return false;
		return true;
	}
	for (k = 0; k < n - 4; k += 4)
		if (*(u32a *) (h + k) != *(u32a *) (c + k)) return false;
	return *(u32a *) (h + n - 4) == *(u32a *) (c + n - 4);
}

/* ---- decoder */

/* a memory operand (mod != 3) into u; returns p past it */
static const u8 *pd_ea(const u8 *p, u8 m, bool a16, int sgo, struct pd_uop *u)
{
	int mod = m >> 6, rm = m & 7, sg = SEG_DS, scl = 0;
	u->b = u->x = PD_NOREG;
	u->d = 0;
	if (a16) {
		if (mod == 0 && rm == 6) {
			u->d = *(u16a *) p;
			p += 2;
		} else {
			u->b = 4 * fast_ea16_base[rm];
			if (rm < 4) u->x = 4 * fast_ea16_index[rm];
			if (mod == 1) u->d = (s8) *p++;
			else if (mod == 2) { u->d = *(u16a *) p; p += 2; }
			if (rm == 2 || rm == 3 || rm == 6) sg = SEG_SS;
		}
	} else {
		if (rm == 4) {
			u8 sib = *p++;
			int b = sib & 7, i = (sib >> 3) & 7;
			if (b == 5 && mod == 0) {
				u->d = *(u32a *) p;
				p += 4;
			} else {
				u->b = 4 * b;
				if (b == 4 || b == 5) sg = SEG_SS;
			}
			if (i != 4) {
				u->x = 4 * i;
				scl = sib >> 6;
			}
		} else if (rm == 5 && mod == 0) {
			u->d = *(u32a *) p;
			p += 4;
		} else {
			u->b = 4 * rm;
			if (rm == 5) sg = SEG_SS;
		}
		if (mod == 1) u->d += (s8) *p++;
		else if (mod == 2) { u->d += *(u32a *) p; p += 4; }
	}
	u->sa = (sgo >= 0 ? sgo : sg) | (a16 ? PD_A16 : 0) | scl << 5;
	return p;
}

/* One instruction at p into u (*hi: handler index); returns its end, or NULL if unknown.
 * *stop: the block ends after it. */
static const u8 *pd_one(const u8 *p, bool code16, struct pd_uop *u, int *hi, bool *stop)
{
	bool o16 = code16, a16 = code16, rep = false;
	int sgo = -1, npfx = 0;
	for (;; p++, npfx++) {
		if (npfx > 3) return NULL;
		switch (*p) {
		case 0xf3: if (!PD_REP) return NULL; rep = true; continue;   /* (MOVS STOS only) */
		case 0x66: o16 = !code16; continue;
		case 0x67: a16 = !code16; continue;
		case 0x26: sgo = SEG_ES; continue;
		case 0x2e: sgo = SEG_CS; continue;
		case 0x36: sgo = SEG_SS; continue;
		case 0x3e: sgo = SEG_DS; continue;
		case 0x64: sgo = SEG_FS; continue;
		case 0x65: sgo = SEG_GS; continue;
		}
		break;
	}
	const int sv = o16 ? 1 : 2;   // operand size index: b w d
	u8 op = *p++;
	if (rep && (op & 0xfe) != 0xa4 && (op & 0xfe) != 0xaa) return NULL;
	u8 m;
	*stop = false;
	u->link = PD_NOLINK;   /* (an immediate's place but in jumps: pd_linked) */
#define MODRM() (m = *p++, u->r = (m >> 3) & 7, u->rm = m & 7)
#define EA() (p = pd_ea(p, m, a16, sgo, u))
#define IMM(sz) ((sz) == 0 ? (u32) *p++ : (sz) == 1 ? (p += 2, (u32) *(u16a *) (p - 2)) : (p += 4, *(u32a *) (p - 4)))
	if (op < 0x40 && (op & 7) < 6) {   // ALU: ADD OR ADC SBB AND SUB XOR CMP
		const int base = PD_add_rrb + (op >> 3) * 15, f = op & 7, sz = f & 1 ? sv : 0;
		if (f < 4) {
			MODRM();
			if (m >= 0xc0) {
				if (f >= 2) { u8 t = u->r; u->r = u->rm; u->rm = t; }   // rr: rm op= r
				*hi = base + sz;
			} else {
				EA();
				*hi = base + (f < 2 ? 6 : 3) + sz;
			}
		} else {
			u->rm = 0;
			u->i = IMM(sz);
			*hi = base + 9 + sz;
		}
		return p;
	}
	switch (op) {
#ifdef PD_X87_ENABLED
	case 0xd8 ... 0xdf:
		MODRM();
		if (m >= 0xc0) {
			u->i = op - 0xd8;
			*hi = PD_x87_reg;
			return p;
		}
		/* DD /0, /2 and /3 move a double to or from the x87 stack. */
		if (op == 0xdd && (u->r == 0 || u->r == 2 || u->r == 3)) {
			EA();
			*hi = PD_x87_mem;
			return p;
		}
		/* the others with memory: fpu_exec2 (its accesses tiny386's: the block ends after it, as its stores
		 * may be to its code) */
		EA();
		u->i = op - 0xd8;
		u->rm = o16;
		*hi = PD_x87_memg;
		*stop = true;
		return p;
#endif
	case 0x0f:
		op = *p++;
		if (op >= 0x80 && op <= 0x8f) {   // Jcc rel16/32
			if (o16 != code16) return NULL;
			u->d = o16 ? (u32) (s32) (s16) *(u16a *) p : *(u32a *) p;
			p += o16 ? 2 : 4;
			*hi = (code16 ? PD_j16_0 : PD_j32_0) + (op & 15);
			*stop = (s32) u->d < 0;   // backward: a loop, the block ends
			return p;
		}
		switch (op) {
		case 0xa0: case 0xa8: u->r = op == 0xa0 ? SEG_FS : SEG_GS; *hi = o16 ? PD_push_sw : PD_push_sd; return p;
		case 0xa1: case 0xa9: u->r = op == 0xa1 ? SEG_FS : SEG_GS; *hi = o16 ? PD_pop_sw : PD_pop_sd; return p;
		case 0x90 ... 0x9f:   // SETcc
			MODRM();
			u->i = op & 15;
			if (m >= 0xc0) *hi = PD_setcc_r;
			else { EA(); *hi = PD_setcc_m; }
			return p;
		case 0xaf:   // IMUL Gv,Ev
			MODRM();
			if (o16) *hi = m >= 0xc0 ? PD_imul2_rw : (EA(), PD_imul2_mw);
			else *hi = m >= 0xc0 ? PD_imul2_rd : (EA(), PD_imul2_md);
			return p;
		case 0xb6: case 0xb7: case 0xbe: case 0xbf: {   // MOVZX, MOVSX
			if (op & 1 && o16) return NULL;   // Gw,Ew
			MODRM();
			bool mem = m < 0xc0;
			if (mem) EA();
			static const u8 k[2][2][2] = { { { PD_zbw_r, PD_zbd_r }, { 0, PD_zwd_r } },
						       { { PD_sbw_r, PD_sbd_r }, { 0, PD_swd_r } } };
			*hi = k[op >= 0xbe][op & 1][!o16] + mem;
			return p;
		}
		case 0xa3: case 0xab: case 0xb3: case 0xbb:   // BT BTS BTR BTC Ev,Gv
			MODRM();
			if (m < 0xc0) EA();
			*hi = PD_bt_rrw + ((op >> 3) & 3) * 8 + (m < 0xc0) * 2 + !o16;
			return p;
		case 0xba:   // BT BTS BTR BTC Ev,Ib
			MODRM();
			if (u->r < 4) return NULL;
			*hi = PD_bt_rrw + (u->r - 4) * 8 + 4 + (m < 0xc0) * 2 + !o16;
			if (m < 0xc0) EA();
			u->i = *p++;
			return p;
		case 0xa4: case 0xac:   // SHLD, SHRD Ev,Gv,Ib
			MODRM();
			if (m < 0xc0) EA();
			u->i = *p++;
			*hi = (op == 0xa4 ? PD_shld_rw : PD_shrd_rw) + !o16 + (m < 0xc0) * 2;
			return p;
		}
		return NULL;
	case 0x40 ... 0x47: u->rm = op & 7; *hi = PD_inc_rb + sv; return p;
	case 0x48 ... 0x4f: u->rm = op & 7; *hi = PD_dec_rb + sv; return p;
	case 0x50 ... 0x57: u->r = op & 7; *hi = o16 ? PD_push_rw : PD_push_rd; return p;
	case 0x58 ... 0x5f: u->r = op & 7; *hi = o16 ? PD_pop_rw : PD_pop_rd; return p;
	case 0x68: u->i = IMM(sv); *hi = o16 ? PD_push_iw : PD_push_id; return p;
	case 0x6a: u->i = (u32) (s32) (s8) *p++; *hi = o16 ? PD_push_iw : PD_push_id; return p;
	case 0x69: case 0x6b:   // IMUL Gv,Ev,I
		MODRM();
		if (m < 0xc0) EA();
		u->i = op == 0x6b ? (u32) (s32) (s8) *p++ : o16 ? (u32) (s32) (s16) *(u16a *) p : *(u32a *) p;
		if (op == 0x69) p += o16 ? 2 : 4;
		*hi = (o16 ? PD_imul3_rw : PD_imul3_rd) + (m < 0xc0) * 2;
		return p;
	case 0x70 ... 0x7f:
		u->d = (u32) (s32) (s8) *p++;
		*hi = (code16 ? PD_j16_0 : PD_j32_0) + (op & 15);
		*stop = (s32) u->d < 0;
		return p;
	case 0x80: case 0x81: case 0x82: case 0x83: {   // ALU E,I
		const int sz = op & 1 ? sv : 0;
		MODRM();
		const int base = PD_add_rrb + u->r * 15;
		if (m >= 0xc0) *hi = base + 9 + sz;
		else { EA(); *hi = base + 12 + sz; }
		u->i = op == 0x83 ? (u32) (s32) (s8) *p++ : IMM(sz);
		return p;
	}
	case 0x84: case 0x85:   // TEST E,G
		MODRM();
		if (m >= 0xc0) *hi = PD_test_rrb + (op & 1 ? sv : 0);
		else { EA(); *hi = PD_test_mrb + (op & 1 ? sv : 0); }
		return p;
	case 0x88 ... 0x8b: {   // MOV
		const int sz = op & 1 ? sv : 0;
		MODRM();
		if (m >= 0xc0) {
			if (op & 2) { u8 t = u->r; u->r = u->rm; u->rm = t; }
			*hi = PD_mov_rrb + sz;
		} else {
			EA();
			*hi = (op & 2 ? PD_mov_rmb : PD_mov_mrb) + sz;
		}
		return p;
	}
	case 0x8d:   // LEA
		MODRM();
		if (m >= 0xc0) return NULL;
		EA();
		*hi = o16 ? PD_leaw : PD_lead;
		return p;
	case 0x90: *hi = PD_nop; return p;
	case 0x98: *hi = o16 ? PD_cbw : PD_cwde; return p;
	case 0x99: *hi = o16 ? PD_cwd : PD_cdq; return p;
	case 0xa0 ... 0xa3: {   // MOV with a direct offset
		const int sz = op & 1 ? sv : 0;
		u->b = u->x = PD_NOREG;
		u->sa = (sgo >= 0 ? sgo : SEG_DS) | (a16 ? PD_A16 : 0);
		u->d = IMM(a16 ? 1 : 2);
		u->r = 0;
		*hi = (op & 2 ? PD_mov_mrb : PD_mov_rmb) + sz;
		return p;
	}
	case 0xa4: case 0xa5: case 0xaa: case 0xab: case 0xac: case 0xad: {   // MOVS STOS LODS, REP MOVS STOS
		const int sz = op & 1 ? sv : 0;
		u->sa = sgo >= 0 ? sgo : SEG_DS;
		u->r = 0;   /* (REP's: pd_classic's when fast_rep can't) */
		if (rep) *hi = (op >= 0xaa ? PD_rstos16b : PD_rmovs16b) + (a16 ? 0 : 3) + sz;
		else *hi = (op >= 0xac ? PD_lods16b : op >= 0xaa ? PD_stos16b : PD_movs16b) + (a16 ? 0 : 3) + sz;
		return p;
	}
	case 0xe4 ... 0xe7: case 0xec ... 0xef: {   // IN, OUT
		const int sz = op & 1 ? sv : 0;
		if (op < 0xe8) u->i = *p++;
		*hi = (op & 2 ? PD_out_ib : PD_in_ib) + (op >= 0xec ? 3 : 0) + sz;
		return p;
	}
	case 0x06: case 0x0e: case 0x16: case 0x1e:   // PUSH Sreg
		u->r = op >> 3;
		*hi = o16 ? PD_push_sw : PD_push_sd;
		return p;
	case 0x07: case 0x1f:   // POP ES, DS
		u->r = op >> 3;
		*hi = o16 ? PD_pop_sw : PD_pop_sd;
		return p;
	case 0x8e:   // MOV Sreg,Ew (not CS, SS)
		MODRM();
		if (u->r == SEG_CS || u->r == SEG_SS || u->r > 5) return NULL;
		if (m >= 0xc0) *hi = PD_mov_sr;
		else { EA(); *hi = PD_mov_sm; }
		return p;
	case 0x8c:   // MOV Ew,Sreg
		MODRM();
		if (u->r > 5) return NULL;
		u->i = o16;
		if (m >= 0xc0) *hi = PD_mov_rs;
		else { EA(); *hi = PD_mov_ms; }
		return p;
	case 0xc4: case 0xc5:   // LES, LDS
		MODRM();
		if (m >= 0xc0) return NULL;
		EA();
		u->i = op == 0xc4 ? SEG_ES : SEG_DS;
		*hi = o16 ? PD_lesw : PD_lesd;
		return p;
	case 0xc8:   // ENTER (nesting level 0)
		if (p[2] & 31) return NULL;
		u->i = *(u16a *) p;
		p += 3;
		*hi = o16 ? PD_enterw : PD_enterd;
		return p;
	case 0xfa: *hi = PD_cli; return p;
	case 0xfb: if (!PD_STI_POPF) return NULL;
		*hi = PD_sti; u->r = 1; return p;   /* (r: pd_classic's STI, fast_ops.h's up to its next jump) */
	case 0x9d: if (!PD_STI_POPF) return NULL;
		*hi = o16 ? PD_popfw : PD_popfd; u->r = 0; return p;
	case 0x9c: *hi = o16 ? PD_pushfw : PD_pushfd; return p;
	case 0x60: *hi = o16 ? PD_pushaw : PD_pushad; return p;
	case 0x61: *hi = o16 ? PD_popaw : PD_popad; return p;
	case 0x8f:   // POP Ev
		MODRM();
		if (u->r != 0) return NULL;
		if (m >= 0xc0) { u->r = u->rm; *hi = o16 ? PD_pop_rw : PD_pop_rd; return p; }
		EA();
		*hi = o16 ? PD_pop_mw : PD_pop_md;
		return p;
	case 0xa8: case 0xa9: u->rm = 0; u->i = IMM(op & 1 ? sv : 0); *hi = PD_test_rib + (op & 1 ? sv : 0); return p;
	case 0xb0 ... 0xb7: u->rm = op & 7; u->i = *p++; *hi = PD_mov_rib; return p;
	case 0xb8 ... 0xbf: u->rm = op & 7; u->i = IMM(sv); *hi = PD_mov_rib + sv; return p;
	case 0xc0: case 0xc1: case 0xd0: case 0xd1: case 0xd2: case 0xd3: {   // shifts and rotates
		const int sz = op & 1 ? sv : 0;
		MODRM();
		static const u8 k[8] = { 3, 4, 5, 6, 0, 1, 0, 2 };   // reg field -> family (PD_SH order)
		const bool mem = m < 0xc0, cl = op >= 0xd2;
		if (mem) EA();
		u->i = op <= 0xc1 ? *p++ : 1;
		*hi = PD_shl_rib + k[u->r] * 12 + (mem ? 6 : 0) + (cl ? 3 : 0) + sz;
		return p;
	}
	case 0xc2: case 0xc3:   // RET (imm16)
		if (o16 != code16) return NULL;
		u->d = op == 0xc2 ? (p += 2, *(u16a *) (p - 2)) : 0;
		*hi = op == 0xc2 ? (o16 ? PD_reti16 : PD_reti32) : (o16 ? PD_ret16 : PD_ret32);
		*stop = true;
		return p;
	case 0xc6: case 0xc7: {   // MOV E,I
		const int sz = op & 1 ? sv : 0;
		MODRM();
		if (u->r != 0) return NULL;
		if (m >= 0xc0) *hi = PD_mov_rib + sz;
		else { EA(); *hi = PD_mov_mib + sz; }
		u->i = IMM(sz);
		return p;
	}
	case 0x9a: case 0xea:   // CALL, JMP far: the selector in b and x (r and rm are pd_classic's)
		if (!PD_FAR) return NULL;
		u->d = o16 ? *(u16a *) p : *(u32a *) p;
		p += o16 ? 2 : 4;
		u->r = u->rm = 0;
		u->b = p[0];
		u->x = p[1];
		p += 2;
		*hi = (op == 0x9a ? PD_callf16 : PD_jmpf16) + !o16;
		*stop = true;
		return p;
	case 0xca: case 0xcb:   // RETF (imm16)
		if (!PD_FAR) return NULL;
		u->r = u->rm = 0;
		u->d = op == 0xca ? (p += 2, *(u16a *) (p - 2)) : 0;
		*hi = o16 ? PD_retf16 : PD_retf32;
		*stop = true;
		return p;
	case 0xe8: case 0xe9: case 0xeb:   // CALL, JMP rel
		if (o16 != code16) return NULL;
		u->d = op == 0xeb ? (u32) (s32) (s8) *p++ : o16 ? (u32) (s32) (s16) *(u16a *) p : *(u32a *) p;
		if (op != 0xeb) p += o16 ? 2 : 4;
		*hi = op == 0xe8 ? (code16 ? PD_call16 : PD_call32) : (code16 ? PD_jmp16 : PD_jmp32);
		*stop = true;
		return p;
	case 0xf6: case 0xf7: {   // TEST E,I; NOT NEG MUL IMUL DIV IDIV
		const int sz = op & 1 ? sv : 0;
		MODRM();
		const bool mem = m < 0xc0;
		if (mem) EA();
		if (u->r > 1) {
			*hi = PD_not_rb + (u->r - 2) * 6 + (mem ? 3 : 0) + sz;
			return p;
		}
		*hi = (mem ? PD_test_mib : PD_test_rib) + sz;
		u->i = IMM(sz);
		return p;
	}
	case 0x86: case 0x87: {   // XCHG E,G
		const int sz = op & 1 ? sv : 0;
		MODRM();
		if (m >= 0xc0) *hi = PD_xchg_rrb + sz;
		else { EA(); *hi = PD_xchg_mrb + sz; }
		return p;
	}
	case 0x91 ... 0x97: u->rm = 0; u->r = op & 7; *hi = PD_xchg_rrb + sv; return p;
	case 0xf5: *hi = PD_cmc; return p;
	case 0xf8: *hi = PD_clc; return p;
	case 0xf9: *hi = PD_stc; return p;
	case 0xfc: *hi = PD_cld; return p;
	case 0xfd: *hi = PD_std; return p;
	case 0xc9: *hi = o16 ? PD_leavew : PD_leaved; return p;
	case 0xe0 ... 0xe3:   // LOOPNE LOOPE LOOP JCXZ, without 67
		if (a16 != code16) return NULL;
		u->d = (u32) (s32) (s8) *p++;
		*hi = (op == 0xe2 ? PD_loop16 : op == 0xe1 ? PD_loope16 : op == 0xe0 ? PD_loopne16 : PD_jcxz16) + !code16;
		*stop = true;
		return p;
	case 0xfe: case 0xff: {   // INC DEC; FF: near CALL JMP, PUSH
		const int sz = op & 1 ? sv : 0;
		MODRM();
		const bool mem = m < 0xc0;
		if (mem) EA();
		switch (u->r) {
		case 0: *hi = (mem ? PD_inc_mb : PD_inc_rb) + sz; return p;
		case 1: *hi = (mem ? PD_dec_mb : PD_dec_rb) + sz; return p;
		}
		if (op == 0xff && (u->r == 3 || u->r == 5) && mem && PD_FAR) {   /* far, through memory */
			*hi = (u->r == 3 ? PD_callfm16 : PD_jmpfm16) + !o16;
			u->r = u->rm = 0;
			*stop = true;
			return p;
		}
		if (op == 0xfe || o16 != code16) { p = NULL; break; }
		switch (u->r) {
		case 2: *hi = (mem ? PD_calli_mw : PD_calli_rw) + !o16; *stop = true; return p;
		case 4: *hi = (mem ? PD_jmpi_mw : PD_jmpi_rw) + !o16; *stop = true; return p;
		case 6: if (!mem) { p = NULL; break; } *hi = o16 ? PD_push_mw : PD_push_md; return p;
		}
		p = NULL;
		break;
	}
	default:
		p = NULL;
	}
	return NULL;
#undef MODRM
#undef EA
#undef IMM
}

/* length of the instruction at p, or 0 if unknown; *xfer: it may not go on to the next one */
static int pd_len(const u8 *p0, bool code16, bool *xfer)
{
	static const u8 one[32] = {   // one-byte opcodes with ModRM, a bit each
		0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,   // 00-3f: x0-x3, x8-xb
		0x00, 0x00, 0x00, 0x00, 0x0c, 0x0a, 0x00, 0x00,   // 40-7f: 62 63, 69 6b
		0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,   // 80-bf: 80-8f
		0xf3, 0x00, 0x0f, 0xff, 0x00, 0x00, 0xc0, 0xc0,   // c0-ff: c0 c1 c4-c7, d0-d3, d8-df, f6 f7, fe ff
	};
	const u8 *p = p0;
	bool o16 = code16, a16 = code16;
	for (;; p++) {
		if (p - p0 > 8) return 0;
		u8 b = *p;
		if (b == 0x66) o16 = !code16;
		else if (b == 0x67) a16 = !code16;
		else if (!((b & 0xe7) == 0x26 || b == 0x64 || b == 0x65 || b == 0xf0 || b == 0xf2 || b == 0xf3)) break;
	}
	const int iz = o16 ? 2 : 4;
	u8 op = *p++;
	bool modrm;
	int imm = 0;
	*xfer = false;
	if (op == 0x0f) {
		op = *p++;
		if (op >= 0x80 && op <= 0x8f) { *xfer = true; return p - p0 + iz; }
		if ((op >= 0x90 && op <= 0x9f) || op == 0xa3 || op == 0xa4 || op == 0xa5 || op == 0xab || op == 0xac ||
		    op == 0xad || op == 0xaf || (op >= 0xb0 && op <= 0xb7) || (op >= 0xba && op <= 0xbf) || op == 0xc0 ||
		    op == 0xc1 || op <= 0x03)
			modrm = true;
		else if ((op >= 0xa0 && op <= 0xa2) || (op >= 0xa8 && op <= 0xaa) || (op >= 0xc8 && op <= 0xcf) || op == 0x06 ||
			 op == 0x08 || op == 0x09 || op == 0x31)
			modrm = false;
		else
			return 0;
		if (op == 0xa4 || op == 0xac || op == 0xba) imm = 1;
		if (op <= 0x01 || op == 0xa2 || op == 0xaa) *xfer = true;   // system instructions
	} else {
		modrm = one[op >> 3] >> (op & 7) & 1;
		switch (op) {
		case 0x04: case 0x0c: case 0x14: case 0x1c: case 0x24: case 0x2c: case 0x34: case 0x3c: case 0x6a: case 0x6b:
		case 0x80: case 0x82: case 0x83: case 0xa8: case 0xb0 ... 0xb7: case 0xc0: case 0xc1: case 0xc6: case 0xd4:
		case 0xd5: case 0xe4 ... 0xe7:
			imm = 1; break;
		case 0x05: case 0x0d: case 0x15: case 0x1d: case 0x25: case 0x2d: case 0x35: case 0x3d: case 0x68: case 0x69:
		case 0x81: case 0xa9: case 0xb8 ... 0xbf: case 0xc7:
			imm = iz; break;
		case 0xa0 ... 0xa3: imm = a16 ? 2 : 4; break;
		case 0x70 ... 0x7f: case 0xe0 ... 0xe3: case 0xeb: imm = 1; *xfer = true; break;
		case 0xe8: case 0xe9: imm = iz; *xfer = true; break;
		case 0xc2: case 0xca: imm = 2; *xfer = true; break;
		case 0xc8: imm = 3; break;
		case 0xcd: imm = 1; *xfer = true; break;
		case 0x9a: case 0xea: imm = iz + 2; *xfer = true; break;
		case 0xc3: case 0xcb: case 0xcc: case 0xce: case 0xcf: case 0xf4: *xfer = true; break;
		case 0x9d: *xfer = true; break;   // POPF: IF, TF
		}
	}
	if (modrm) {
		u8 m = *p++;
		int mod = m >> 6, rm = m & 7;
		if (op == 0xf6 && ((m >> 3) & 7) < 2) imm = 1;
		if (op == 0xf7 && ((m >> 3) & 7) < 2) imm = iz;
		if (op == 0xff && ((m >> 3) & 7) >= 2 && ((m >> 3) & 7) <= 5) *xfer = true;
		if (mod != 3) {
			if (a16) {
				if (mod == 0 && rm == 6) p += 2;
				else p += mod == 1 ? 1 : mod == 2 ? 2 : 0;
			} else {
				if (rm == 4) {
					u8 sib = *p++;
					if (mod == 0 && (sib & 7) == 5) p += 4;
				}
				if (mod == 0 && rm == 5) p += 4;
				else p += mod == 1 ? 1 : mod == 2 ? 4 : 0;
			}
		}
	}
	return p - p0 + imm;
}

/* may the instruction at p write memory? (pd_classic ends the block after it then) */
static bool pd_may_write(const u8 *p)
{
	while ((*p & 0xe7) == 0x26 || (*p & 0xfc) == 0x64 || *p == 0xf0) p++;   // prefixes but REP
	u8 op = *p, m = p[1];
	switch (op) {
	case 0x8c: return m < 0xc0;   // MOV Ew,Sw to memory
	case 0x8e: case 0xc4: case 0xc5: case 0x07: case 0x17: case 0x1f: case 0xfa: case 0xfb: case 0x9e: case 0x9f:
	case 0xd7: case 0x9b: case 0xa6: case 0xa7: case 0xae: case 0xaf: case 0xac: case 0xad: case 0x27: case 0x2f:
	case 0x37: case 0x3f: case 0xd4: case 0xd5: case 0x98: case 0x99:
		return false;
	case 0xd8 ... 0xdf: return m < 0xc0;   // FPU
	case 0x0f:
		switch (m) {
		case 0xa1: case 0xa9: case 0xa2: case 0x31: case 0xb2: case 0xb4: case 0xb5: case 0x06: case 0x08:
		case 0x09: return false;
		}
		return true;
	}
	return true;
}

#include "fast_known.h"

/* decodes the code at host into bk (instructions start before lim); returns bk's size */
static size_t pd_decode(CPUI386 *cpu, struct pd_block *bk, const u8 *host, const u8 *lim, bool code16)
{
	const u8 *p = host;
	int n = 0;
	bool stop = false;
#ifdef FAST_JIT
	pd_nocode(bk);
	bk->jit_gen = 0;   /* (pd_flush made jit_gen 1 or more: jit_enter starts its count) */
	bk->jit_segs = 0;
	bk->jit_hits = 0;
	bk->jit_done = 0;
#endif
	while (n < PD_MAX - 1 && !stop && (uintptr_t) p < (uintptr_t) lim && p - host < PD_MAXB - 15) {
		struct pd_uop *u = &bk->u[n];
		int hi;
		const u8 *q = pd_one(p, code16, u, &hi, &stop);
		u->ip = p - host;
		bk->span = u->ip;
		n++;
		if (!q) {   // unknown: pd_classic runs it in fast_ops.h
			u->op = PD_classic;
			u->link = PD_NOLINK;
			// r = 1: STI, MOV SS, POP SS (they delay interrupts: leave blocks)
			const u8 *q2 = p;
			while (q2 < p + 4 && (*q2 == 0x66 || *q2 == 0x67 || (*q2 & 0xe7) == 0x26 || (*q2 & 0xfe) == 0x64)) q2++;
			u->r = *q2 == 0xfb || *q2 == 0x17 || (*q2 == 0x8e && ((q2[1] >> 3) & 7) == SEG_SS);
			bool xfer;
			const int len = u->r ? 0 : pd_len(p, code16, &xfer);
			u->rm = !len || pd_may_write(p);
			if (!len || len > 15 || xfer || u->rm) break;   /* (longer: not an instruction; ip a byte) */
			p += len;
			continue;
		}
		u->op = hi;
		p = q;
	}
	bk->host = host;
	bk->code16 = code16;
	bk->dlo = bk->dhi = 0;
	if (!n) {
		bk->n = bk->nbytes = bk->span = 0;
	} else {
		/* STI last: fast_ops.h's, which runs the next instruction whatever steps are left (an interrupt
		 * between STI and HLT would leave HLT waiting for another) */
		struct pd_uop *const l = &bk->u[n - 1];
		if (l->op == PD_sti) {
			l->op = PD_classic;
			l->link = PD_NOLINK;
			l->r = l->rm = 1;
		}
		struct pd_uop *e = &bk->u[n++];
		e->op = PD_end;
		e->link = PD_NOLINK;
		e->ip = p - host;
#if FAST_KNOWN
		int known;
		if (unlikely(n < PD_MAX && (known = fk_find(host, code16)) >= 0)) {   /* its uop before the others */
			memmove(&bk->u[1], &bk->u[0], n++ * sizeof(struct pd_uop));
			bk->u[0] = (struct pd_uop) { .op = PD_known, .i = known };
			if (known == FK_AM_TIMER)
				for (int k = 1; k < n; k++)
					if (bk->u[k].ip == FK_AM_PERIOD_AT && bk->u[k].op == PD_mov_rid) bk->u[k].i = FK_AM_PERIOD;
		}
#endif
		bk->n = n;
		bk->nbytes = p - host;
		memcpy((u8 *) PD_CODE(bk), host, bk->nbytes);
	}

	const uintptr_t al = __alignof__(struct pd_block) - 1;
	return (((uintptr_t) PD_CODE(bk) + bk->nbytes + al) & ~al) - (uintptr_t) bk;
}

/* a RAM page gets blocks' code: the TLB's entries for the recompiler's stores there go (jtag) */
static void pd_code_page(const u8 *phys, uword page)
{
	for (int k = 0; k < 2; k++)
		for (int i = 0; i < FTLB_N; i++) {
			struct ftlb_entry *e = &ftlb_both[k][i];
			if (e->jtag != (uword) -1 && (((e->jtag << 12) + e->delta - (uintptr_t) phys) >> 12) == page)
				e->jtag = -1;
		}
}

/* mark bk's lines in pd_codeln (from 3 bytes before: a 4-byte store there reaches the code) */
static void pd_lines(CPUI386 *cpu, const struct pd_block *bk)
{
	const uword s = bk->host - cpu->phys_mem;
	if (bk->nbytes)
		for (uword a = s > 3 ? s - 3 : 0, e = s + bk->nbytes; a < e; a = (a | 127) + 1)
			if (a < pd_ram) {
				if (!pd_codeln[a >> 12]) pd_code_page(cpu->phys_mem, a >> 12);
				pd_codeln[a >> 12] |= 1u << ((a >> 7) & 31);
			}
}

#define PD_MOST (sizeof(struct pd_block) + PD_MAX * sizeof(struct pd_uop) + PD_MAX * 15 + 16)
#define PD_SIZE(bk) (sizeof(struct pd_block) + (bk)->cap)
#ifdef FAST_JIT
_Static_assert(PD_TENURED / PD_TSEGS >= PD_MOST + 16 && FAST_PD_SIZE - PD_TENURED >= PD_MOST,
	       "room for a block in a tenured part and in the nursery");
#endif
#define PD_NURSED(bk) ((const u8 *) (bk) >= pd_arena && (const u8 *) (bk) < pd_nend)

/* bk into the hash and its line's blocks, its lines marked (pd_lines: but the pages had them already) */
static void pd_insert(struct pd_block *bk)
{
	const unsigned hh = pd_hash_of(bk->host);
	bk->hnext = pd_hash[hh];
	pd_hash[hh] = bk;
	const uword s = bk->host - pd_phys;
	if (s >> 7 < pd_ram >> 7) {
		bk->lnext = pd_lnblk[s >> 7];
		pd_lnblk[s >> 7] = bk;
	}
	if (bk->nbytes)
		for (uword a = s > 3 ? s - 3 : 0, e = s + bk->nbytes; a < e; a = (a | 127) + 1)
			if (a < pd_ram) pd_codeln[a >> 12] |= 1u << ((a >> 7) & 31);
}

/* the blocks in [lo, hi) go: the tables again from the others (the tenured ones, the nursery's too if nursery),
 * oldest first (a place's newest block first in its hash chain), their link slots to [lo, hi) emptied */
static void pd_link_drop(struct pd_block *bk, const u8 *lo, const u8 *hi)
{
	for (int k = 0; k < bk->n; k++)
		if (pd_linked(bk->u[k].op) && (const u8 *) bk->u[k].link >= lo && (const u8 *) bk->u[k].link < hi)
			bk->u[k].link = PD_NOLINK;
}
static void pd_rebuild(const u8 *lo, const u8 *hi, bool nursery)
{
#ifdef FAST_JIT
	if (nursery) jit_forget(lo, hi, false);   /* (tenured ones: the nursery's have no code) */
#endif
	memset(pd_hash, 0, sizeof(*pd_hash) * PD_HASH);
	memset(pd_codeln, 0, (pd_ram >> 12) * sizeof(*pd_codeln));
	memset(pd_lnblk, 0, (pd_ram >> 7) * sizeof(*pd_lnblk));
	for (int s = 1; s <= PD_TSEGS; s++) {
		const int i = (pd_tseg + s) % PD_TSEGS;
		for (u8 *p = PD_TSEG(i); p < pd_tseg_end[i];) {
			struct pd_block *bk = (struct pd_block *) p;
			p += PD_SIZE(bk);
			pd_link_drop(bk, lo, hi);
			pd_insert(bk);
		}
	}
	if (nursery)
		for (u8 *p = pd_arena; p < pd_free;) {
			struct pd_block *bk = (struct pd_block *) p;
			p += PD_SIZE(bk);
			if (!bk->host) continue;   /* (one tenured) */
			pd_link_drop(bk, lo, hi);
			pd_insert(bk);
		}
	pd_gen++;
}

/* the nursery's blocks go */
static void pd_flush_nursery(void)
{
	if (pd_seen_n > PD_SEEN / 2) {   /* (else code seen before gets its block again at once: its second time) */
		memset(pd_seen, 0, sizeof(pd_seen));
		pd_seen_n = 0;
	}
	pd_rebuild(pd_arena, pd_nend, false);
	pd_free = pd_arena;
}

#ifdef FAST_JIT
/* a block in the nursery that ran JIT_HOT times: a copy in the tenured ones, in its place in the tables; the
 * nursery's matches no place (the links to it lead to pd_get). The part being filled full: the next one's
 * blocks go (their code with them: nothing leads to it then) */
static struct pd_block *pd_tenure(struct pd_block *bk)
{
	const size_t size = PD_SIZE(bk);
	if (pd_tfree + size > PD_TSEG(pd_tseg) + PD_TSEG_BYTES) {
		pd_tseg = (pd_tseg + 1) % PD_TSEGS;
		u8 *const a = PD_TSEG(pd_tseg), *const used = pd_tseg_end[pd_tseg];
		pd_tseg_end[pd_tseg] = pd_tfree = a;
		if (used > a) pd_rebuild(a, a + PD_TSEG_BYTES, true);
	}
	struct pd_block *t = (struct pd_block *) pd_tfree;
	pd_tfree += size;
	pd_tseg_end[pd_tseg] = pd_tfree;
	memcpy(t, bk, size);
	for (struct pd_block **pp = &pd_hash[pd_hash_of(bk->host)]; *pp; pp = &(*pp)->hnext)
		if (*pp == bk) {
			*pp = t;
			break;
		}
	const uword ln = (uword) (bk->host - pd_phys) >> 7;
	if (ln < pd_ram >> 7)
		for (struct pd_block **pp = &pd_lnblk[ln]; *pp; pp = &(*pp)->lnext)
			if (*pp == bk) {
				*pp = t;
				break;
			}
	bk->host = NULL;
	bk->ep = pd_ep - 1;
	pd_nocode(bk);
	return t;
}
#endif

/* a new block for the code at host */
static struct pd_block *pd_build(CPUI386 *cpu, const u8 *host, const u8 *lim, bool code16)
{
	if (pd_free + PD_MOST > pd_nend) pd_flush_nursery();
	struct pd_block *bk = (struct pd_block *) pd_free;
	const size_t size = pd_decode(cpu, bk, host, lim, code16);
	bk->cap = size - sizeof(struct pd_block);
	pd_free += size;
	unsigned hh = pd_hash_of(host);
	bk->hnext = pd_hash[hh];
	pd_hash[hh] = bk;
	const uword ln = (uword) (host - cpu->phys_mem) >> 7;
	if (ln < pd_ram >> 7) {
		bk->lnext = pd_lnblk[ln];
		pd_lnblk[ln] = bk;
	}
	pd_lines(cpu, bk);
	return bk;
}

/* decode bk again in place, if the new code fits */
static bool pd_redo(CPUI386 *cpu, struct pd_block *bk, const u8 *lim)
{
	static union { struct pd_block b; u8 room[PD_MOST]; } t;
	const size_t size = pd_decode(cpu, &t.b, bk->host, lim, bk->code16);
	if (size - sizeof(struct pd_block) > bk->cap) return false;
	struct pd_block *next = bk->hnext, *ln = bk->lnext;
	const u16 cap = bk->cap;
#ifdef FAST_JIT
	jit_forget(bk, bk + 1, true);
#endif
	memcpy(bk, &t.b, size);
	bk->hnext = next;
	bk->lnext = ln;
	bk->cap = cap;
	pd_lines(cpu, bk);
	return true;
}

/* has code at host run before (since all blocks went, or pd_seen was half full when the nursery's went)? The
 * first time it runs as it is, not decoded into a block: code that runs once (as much of Windows 95's) would
 * fill the blocks' memory, and decoding it costs more than running it. (A count per hashed place: two places
 * sharing one have blocks sooner, never later. Kept when the nursery goes: code seen before gets its block
 * at once.) */
static inline bool pd_again(const u8 *host)
{
	u8 *const n = &pd_seen[((uintptr_t) host ^ ((uintptr_t) host >> 14)) & (PD_SEEN - 1)];
	if (*n) return true;
	*n = 1;
	pd_seen_n++;
	return false;
}

/* the block for the code at host as it is now, made if needed (the second time it runs: pd_again; NULL the
 * first). Blocks of older code stay (programs and overlays take turns at the same addresses). */
static struct pd_block *pd_get(CPUI386 *cpu, const u8 *host, const u8 *lim, bool code16)
{
	struct pd_block *old = NULL;
	for (struct pd_block *bk = pd_hash[pd_hash_of(host)]; bk; bk = bk->hnext)
		if (bk->host == host && bk->code16 == code16 && (uintptr_t) (host + bk->span) < (uintptr_t) lim) {
			/* (unchanged while its ep is pd_ep: a store to its code marks it, fast_ram_written and pd_wrote) */
			if (bk->ep == pd_ep || pd_same(bk)) return bk;
			if (!old) old = bk;
		}
	if (old && pd_redo(cpu, old, lim)) return old;
	if (!old && !pd_again(host)) {
#if FAST_KNOWN
		if (fk_find(host, code16) != FK_AM_TIMER)
#endif
		return NULL;
	}
	return pd_build(cpu, host, lim, code16);
}


/* A uop stored n bytes at RAM address a, in a line with blocks' code: mark the blocks it overlaps.
 * If one is the block running (cur, at uop u), it ends after u and is decoded again next time. */
static noinline void pd_wrote(uword a, int n, struct pd_block *cur, const struct pd_uop *u, const u8 *phys)
{
	const uword l1 = (a + n - 1) >> 7;
	for (uword l = a > PD_MAXB ? (a - PD_MAXB) >> 7 : 0; l <= l1 && l < pd_ram >> 7; l++)
		for (struct pd_block *bk = pd_lnblk[l]; bk; bk = bk->lnext) {
			const uword b = bk->host - phys;
			if (a + n <= b || a >= b + bk->nbytes) continue;
			if (bk == cur) {
				((struct pd_uop *) u + 1)->op = PD_leave;
				((u8 *) PD_CODE(bk))[0] ^= 0xff;
				bk->dep = pd_ep - 1;
			} else {   // the bytes written, for pd_patch
				const uword lo = a > b ? a - b : 0, hi = a + n - b < bk->nbytes ? a + n - b : bk->nbytes;
				if (bk->ep == pd_ep) {
					bk->dep = pd_ep;
					bk->dlo = lo;
					bk->dhi = hi;
				} else if (bk->dep == pd_ep && bk->dhi) {
					if (lo < bk->dlo) bk->dlo = lo;
					if (hi > bk->dhi) bk->dhi = hi;
				}
			}
			bk->ep = pd_ep - 1;
		}
}

/* Only uops wrote bk's code, at [dlo, dhi): decode those instructions again in place.
 * False if they no longer fit (other length, now a jump): compare the block in full. Then none of its uops may have
 * changed: it stays, with the copy of the code it was made of, and runs again when that code comes back. (One of the
 * new code's was left in it: Windows 95, which loads code over other code, ran a few wrong instructions that way) */
static bool pd_patch(CPUI386 *cpu, struct pd_block *bk)
{
	static struct { struct pd_uop u; int k; } is[PD_MAX];
	int n = 0;
	if (bk->u[0].op == PD_known) return false;   /* (maybe not known any more) */
	for (int k = 0; k < bk->n - 1; k++) {
		const struct pd_uop *u = &bk->u[k];
		const uword s = u->ip, e = bk->u[k + 1].ip;
		if (e <= bk->dlo || s >= bk->dhi) continue;
		if (u->op == PD_classic || u->op == PD_leave || u->op == PD_end) return false;
		struct pd_uop t;
		int hi;
		bool stop;
		const u8 *q = pd_one(bk->host + s, bk->code16, &t, &hi, &stop);
		if (!q || (uword) (q - bk->host) != e || (stop && k < bk->n - 2)) return false;
		t.op = hi;
		t.ip = s;
		is[n].u = t;
		is[n++].k = k;
	}
	while (n--) bk->u[is[n].k] = is[n].u;
	memcpy((u8 *) PD_CODE(bk) + bk->dlo, bk->host + bk->dlo, bk->dhi - bk->dlo);
	bk->dhi = 0;
#ifdef FAST_JIT
	pd_nocode(bk);   /* (other uops now) */
	bk->jit_gen = 0;
	jit_forget(bk, bk + 1, true);
#endif
	return true;
}

