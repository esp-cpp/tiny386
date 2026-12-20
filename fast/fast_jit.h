/*
 * A recompiler for pre-decoded blocks (fast_pd.h) on RV32 hosts (FAST_JIT, with FAST_PD).
 *
 * A block that has run JIT_HOT times gets its uops compiled into RISC-V code, as far as the uops it knows go.
 * fast_exec calls the code at a block's start (pd_start, jit_enter). The code runs the block's uops, and at
 * its jumps (a Jcc taken, JMP, CALL, RET, the block's end) it goes on into the next block's code itself when
 * fast_exec would run that block next and it has code: the block the jump's link slot has, in the code
 * window, unchanged since checked (ep), with steps left. It returns to fast_exec:
 *  - before an uop it doesn't do (k >= 0: the handlers run the block on from uop k): one it doesn't know,
 *    an access the TLB doesn't have, an access to MMIO or a store to a line with blocks' code (the handler
 *    does it, and what tiny386 does about it);
 *  - after a jump it doesn't follow (k < 0: fast_exec goes to pd_go with the jump's target and link slot).
 *
 * The code keeps the guest's state where tiny386 keeps it (the registers, the lazy flags in CPUI386): an
 * uop's accesses are all checked before it changes anything.
 *
 * Registers: s0 cpu, s1 the TLB (ftlb), s2 RAM (phys_mem), s3 pd_codeln, s4 pd_ram, s5 the run (struct
 * jit_run: its bk the block running), s6 steps left at the block's start, s7 pd_ep, s8 ipd, s9 the null
 * segments, s10 the window's start, s11 its length; t0-t6, a1-a5 scratch; a0 the result. Helpers (C) get
 * a0 = cpu.
 *
 * The platform provides the memory: jit_code_alloc(bytes) (writable and executable at the same address, or
 * NULL: no recompiler) and jit_code_sync(code, bytes) after writing code there.
 */

#include <stddef.h>

void *jit_code_alloc(size_t bytes);
void jit_code_sync(void *code, size_t bytes);

#ifndef JIT_HOT
#define JIT_HOT 8                  /* runs of a block before it is compiled */
#endif
#ifndef JIT_CODE_SIZE
#define JIT_CODE_SIZE (512 << 10)  /* memory for code; when full, all goes */
#endif
#define JIT_BLOCK_MOST (16 << 10)  /* code for one block at most */

/* fast_exec's state for the code, and what the code leaves */
struct jit_run {
	struct pd_block *bk;       /* in: the block; out: the block the code stopped in */
	int steps;                 /* in: steps left; out: at the last block's start (k >= 0), after the jump (k < 0) */
	uintptr_t ipd;             /* eip = host address - ipd */
	const u8 *win_lo;          /* the code window */
	uintptr_t win_len;
	unsigned nullsegs;
	const u8 *pc;              /* out, k < 0: the jump's target */
	struct pd_block **lk;      /* and its link slot */
	uword sp_mask0;            /* in: the stack's mask (jit_enter's, not the code's) */
	u32 ep;                    /* in: pd_ep (s7: no code changes it) */
};
#define RUN(f) ((int) offsetof(struct jit_run, f))

static u32 *jit_code, *jit_free, *jit_exit;   /* the code, its free part, the shared exit */
static u32 *jit_slow[2][2];   /* the shared jumps (jit_slow_stub), by code16 and a 16-bit stack */
static u32 *jit_first;        /* the first block's code (after the shared parts) */
static u32 *jit_entry;        /* the shared entry (jit_enter's call: the frame, the registers, the block's code) */
/* jit_gen (fast_pd.h): +1 when all code goes (pd_flush too); a block's code is valid while its jit_gen is it */
static bool jit_failed;

/* counts, for measuring (jit_stats()) */
struct jit_stats {
	unsigned long blocks, uops, bytes;   /* compiled */
	unsigned long calls, ran;            /* the code run from fast_exec, the uops it ran */
	unsigned long flushes;
};
static struct jit_stats jit_st;
const struct jit_stats *jit_stats(void) { return &jit_st; }
u32 *jit_dump_end(void) { return jit_free; }

/* ---- RV32 encoding */
enum { R_ZERO = 0, R_RA = 1, R_SP = 2, R_T0 = 5, R_T1 = 6, R_T2 = 7, R_S0 = 8, R_S1 = 9, R_A0 = 10, R_A1 = 11,
       R_A2 = 12, R_A3 = 13, R_A4 = 14, R_A5 = 15, R_S2 = 18, R_S3 = 19, R_S4 = 20, R_S5 = 21, R_S6 = 22,
       R_S7 = 23, R_S8 = 24, R_S9 = 25, R_S10 = 26, R_S11 = 27, R_T3 = 28, R_T4 = 29, R_T5 = 30, R_T6 = 31 };

struct jit_buf {
	u32 *p, *end;
	bool full;
};

static inline void je(struct jit_buf *b, u32 ins)
{
	if (b->p < b->end) *b->p++ = ins;
	else b->full = true;
}

#define RV_R(f7, rs2, rs1, f3, rd, op) ((u32) (f7) << 25 | (u32) (rs2) << 20 | (u32) (rs1) << 15 | (u32) (f3) << 12 | \
					 (u32) (rd) << 7 | (op))
#define RV_I(imm, rs1, f3, rd, op) (((u32) (imm) & 0xfff) << 20 | (u32) (rs1) << 15 | (u32) (f3) << 12 | \
				    (u32) (rd) << 7 | (op))
#define RV_S(imm, rs2, rs1, f3, op) ((((u32) (imm) >> 5) & 0x7f) << 25 | (u32) (rs2) << 20 | (u32) (rs1) << 15 | \
				     (u32) (f3) << 12 | ((u32) (imm) & 0x1f) << 7 | (op))

#define ADD(d, a, b)  je(jb, RV_R(0x00, b, a, 0, d, 0x33))
#define SUB(d, a, b)  je(jb, RV_R(0x20, b, a, 0, d, 0x33))
#define SLL(d, a, b)  je(jb, RV_R(0x00, b, a, 1, d, 0x33))
#define SLT(d, a, b)  je(jb, RV_R(0x00, b, a, 2, d, 0x33))
#define SLTU(d, a, b) je(jb, RV_R(0x00, b, a, 3, d, 0x33))
#define XOR(d, a, b)  je(jb, RV_R(0x00, b, a, 4, d, 0x33))
#define SRL(d, a, b)  je(jb, RV_R(0x00, b, a, 5, d, 0x33))
#define SRA(d, a, b)  je(jb, RV_R(0x20, b, a, 5, d, 0x33))
#define OR(d, a, b)   je(jb, RV_R(0x00, b, a, 6, d, 0x33))
#define AND(d, a, b)  je(jb, RV_R(0x00, b, a, 7, d, 0x33))
#define ADDI(d, a, i) je(jb, RV_I(i, a, 0, d, 0x13))
#define SLTI(d, a, i) je(jb, RV_I(i, a, 2, d, 0x13))
#define SLTIU(d, a, i) je(jb, RV_I(i, a, 3, d, 0x13))
#define XORI(d, a, i) je(jb, RV_I(i, a, 4, d, 0x13))
#define ORI(d, a, i)  je(jb, RV_I(i, a, 6, d, 0x13))
#define ANDI(d, a, i) je(jb, RV_I(i, a, 7, d, 0x13))
#define SLLI(d, a, s) je(jb, RV_I((s) & 31, a, 1, d, 0x13))
#define SRLI(d, a, s) je(jb, RV_I((s) & 31, a, 5, d, 0x13))
#define SRAI(d, a, s) je(jb, RV_I(0x400 | ((s) & 31), a, 5, d, 0x13))
#define LB(d, a, o)   je(jb, RV_I(o, a, 0, d, 0x03))
#define LH(d, a, o)   je(jb, RV_I(o, a, 1, d, 0x03))
#define LW(d, a, o)   je(jb, RV_I(o, a, 2, d, 0x03))
#define LBU(d, a, o)  je(jb, RV_I(o, a, 4, d, 0x03))
#define LHU(d, a, o)  je(jb, RV_I(o, a, 5, d, 0x03))
#define SB(v, a, o)   je(jb, RV_S(o, v, a, 0, 0x23))
#define SH(v, a, o)   je(jb, RV_S(o, v, a, 1, 0x23))
#define SW(v, a, o)   je(jb, RV_S(o, v, a, 2, 0x23))
#define MUL(d, a, b)  je(jb, RV_R(0x01, b, a, 0, d, 0x33))
#define MULH(d, a, b) je(jb, RV_R(0x01, b, a, 1, d, 0x33))
#define MULHU(d, a, b) je(jb, RV_R(0x01, b, a, 3, d, 0x33))
#define LUI(d, i)     je(jb, ((u32) (i) & 0xfffff000u) | (u32) (d) << 7 | 0x37)
#define JALR(d, a, o) je(jb, RV_I(o, a, 0, d, 0x67))
#define MV(d, a)      ADDI(d, a, 0)

/* B-type and J-type, offsets in bytes */
static inline u32 rv_b(int f3, int a, int b, int off)
{
	return ((u32) ((off >> 12) & 1) << 31) | ((u32) ((off >> 5) & 0x3f) << 25) | (u32) b << 20 | (u32) a << 15 |
	       (u32) f3 << 12 | ((u32) ((off >> 1) & 0xf) << 8) | ((u32) ((off >> 11) & 1) << 7) | 0x63;
}
static inline u32 rv_jal(int d, int off)
{
	return ((u32) ((off >> 20) & 1) << 31) | ((u32) ((off >> 1) & 0x3ff) << 21) | ((u32) ((off >> 11) & 1) << 20) |
	       ((u32) ((off >> 12) & 0xff) << 12) | (u32) d << 7 | 0x6f;
}
enum { BEQ = 0, BNE = 1, BLT = 4, BGE = 5, BLTU = 6, BGEU = 7 };

static void jit_li(struct jit_buf *jb, int d, u32 v)
{
	const s32 s = (s32) v;
	if (s >= -2048 && s < 2048) {
		ADDI(d, R_ZERO, s);
		return;
	}
	const u32 lo = v & 0xfff, hi = (v + 0x800) & 0xfffff000u;
	LUI(d, hi);
	if (lo) ADDI(d, d, (s32) (lo << 20) >> 20);
}

/* an address's upper part and its sign-extended low 12 bits (lui d, hi; lw/addi d, lo(d)): two instructions */
#define ADDR_HI(a) (((u32) (uintptr_t) (a) + 0x800) & 0xfffff000u)
#define ADDR_LO(a) ((s32) ((u32) (uintptr_t) (a) - ADDR_HI(a)))
static void jit_lw_abs(struct jit_buf *jb, int d, const void *a) { LUI(d, ADDR_HI(a)); LW(d, d, ADDR_LO(a)); }
static void jit_la(struct jit_buf *jb, int d, const void *a) { LUI(d, ADDR_HI(a)); ADDI(d, d, ADDR_LO(a)); }

/* forward branches to a label bound later */
#define JIT_FIX_MOST 24
struct jit_fixes {
	u32 *at[JIT_FIX_MOST];
	u8 f3[JIT_FIX_MOST], a[JIT_FIX_MOST], b[JIT_FIX_MOST];
	int n;
};
static void jfix_branch(struct jit_buf *jb, struct jit_fixes *f, int f3, int a, int b)
{
	if (f->n < JIT_FIX_MOST && jb->p < jb->end) {
		f->at[f->n] = jb->p;
		f->f3[f->n] = f3;
		f->a[f->n] = a;
		f->b[f->n] = b;
		f->n++;
		je(jb, 0);
	} else {
		jb->full = true;   /* (can't happen: the most a sequence has) */
	}
}
static void jfix_bind(struct jit_buf *jb, struct jit_fixes *f)
{
	for (int i = 0; i < f->n; i++) {
		const int off = (int) ((uintptr_t) jb->p - (uintptr_t) f->at[i]);
		if (off >= 4096) jb->full = true;
		else *f->at[i] = rv_b(f->f3[i], f->a[i], f->b[i], off);
	}
	f->n = 0;
}

/* ---- what is compiled: the block, the uop, the state the code has left */
struct jit_ctx {
	struct jit_buf b;
	CPUI386 *cpu;
	struct pd_block *bk;
	u32 *start;            /* the block's code */
	uintptr_t ipd;         /* ipd when compiled (16-bit code's jumps: their targets for it) */
	bool flat;             /* ES SS DS based at 0 when compiled: their accesses without the base (JIT_FLAT) */
	int sp16;              /* compiled for a 16-bit stack */
	int k;                 /* the uop's index: an exit before it returns k */
	uword sp_mask;
	unsigned segs;         /* segments the code reads through */
	bool dead;             /* after a JMP, CALL, RET: nothing more */
	/* the lazy flags as the code left them in CPUI386 */
	enum { KS_NONE, KS_SUB, KS_ADD, KS_LOGIC, KS_INCDEC, KS_ZS } ks;   /* KS_ZS: only ZF, SF known (dst) */
	int cc_op;             /* cc.op and cc.mask the code stored last (-1: unknown) */
	int cc_mask;
	/* out of the way, after the block's code (jit_cold_flush): the checks of stores the TLB's jtag didn't have,
	 * the exits (by uop: a branch to one), the jumps' shared part (li, la, jal) */
#define JIT_COLD_MOST 96
	struct { u32 *br, *back; u8 k, d; } cold[JIT_COLD_MOST];
	int ncold;
	struct { u32 *br; u8 f3, a, b, k; } xbr[JIT_COLD_MOST];
	int nx;
	struct { u32 *br; u8 f3, a, b, item; } jbr[JIT_COLD_MOST];
	int nj;
	struct { const u8 *t; struct pd_block *const *lk; } jitem[PD_MAX];
	int nji;
};

/* to the shared exit, a0 = k */
static void jit_exit_k(struct jit_ctx *c, int k)
{
	struct jit_buf *jb = &c->b;
	ADDI(R_A0, R_ZERO, k);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_exit - (uintptr_t) jb->p)));
}

/* an exit before the uop if the branch (f3, a, b) is taken: a branch to its exit after the block's code */
static void jit_exit_if(struct jit_ctx *c, int f3, int a, int b)
{
	struct jit_buf *jb = &c->b;
	if (c->nx < JIT_COLD_MOST && jb->p < jb->end) {
		c->xbr[c->nx].br = jb->p;
		c->xbr[c->nx].f3 = f3;
		c->xbr[c->nx].a = a;
		c->xbr[c->nx].b = b;
		c->xbr[c->nx].k = c->k;
		c->nx++;
		je(jb, 0);
	} else {
		jb->full = true;
	}
}

/* a branch (f3, a, b) to a jump's shared part (jitem i) after the block's code */
static void jit_jump_if(struct jit_ctx *c, int i, int f3, int a, int b)
{
	struct jit_buf *jb = &c->b;
	if (c->nj < JIT_COLD_MOST && jb->p < jb->end) {
		c->jbr[c->nj].br = jb->p;
		c->jbr[c->nj].f3 = f3;
		c->jbr[c->nj].a = a;
		c->jbr[c->nj].b = b;
		c->jbr[c->nj].item = i;
		c->nj++;
		je(jb, 0);
	} else {
		jb->full = true;
	}
}

/* call a C helper with a0 = cpu (it may change any caller-saved register; a1 is the caller's) */
static void jit_call(struct jit_ctx *c, const void *fn)
{
	struct jit_buf *jb = &c->b;
	MV(R_A0, R_S0);
	jit_li(jb, R_T0, (u32) (uintptr_t) fn);
	JALR(R_RA, R_T0, 0);
}

/* the block at host with code (for a stack of the size sp16), for a jump its link slot lk didn't have (a RET or
 * an indirect jump to another place than last time): the slot then has it, as pd_go would do; NULL: none
 * (pd_go decodes or checks it) */
static struct pd_block *jit_h_find(const u8 *host, struct pd_block **lk, int code16, int sp16)
{
	for (struct pd_block *b = pd_hash[pd_hash_of(host)]; b; b = b->hnext)
		if (b->host == host && b->code16 == code16 && b->jit[sp16] && b->jit_gen == jit_gen) {
			*lk = b;
			return b;
		}
	return NULL;
}

/* The shared jump (one per code16 and stack size): to host a3 by the link slot at a1, s6 the steps left after
 * it. On into the next block's code when fast_exec would run that block next (pd_go, pd_run, jit_enter): the
 * slot's block, or the hash's (jit_h_find), in the window, checked this epoch (ep: s7), no null segment it
 * reads through, with code; else back to fast_exec with the jump. (A block's code is current while its ep is:
 * a flush of all code advances pd_ep too.) */
static u32 *jit_slow_stub(struct jit_buf *jb, int code16, int sp16)
{
	u32 *const stub = jb->p;
	struct jit_fixes f = { .n = 0 }, nf = { .n = 0 };   /* f: to fast_exec; nf: to the lookup */
	jfix_branch(jb, &f, BLT, R_S6, R_ZERO);              /* no steps left: pd_go stops there */
	SUB(R_T1, R_A3, R_S10);
	jfix_branch(jb, &f, BGEU, R_T1, R_S11);              /* outside the window */
	LW(R_T0, R_A1, 0);                                   /* t0: the block the jump went to last */
	jfix_branch(jb, &nf, BEQ, R_T0, R_ZERO);
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, host));
	jfix_branch(jb, &nf, BNE, R_T2, R_A3);
	u32 *const found = jb->p;                            /* (the lookup comes back here with t0, t1) */
	LBU(R_T2, R_T0, (int) offsetof(struct pd_block, code16));
	if (code16) ADDI(R_T2, R_T2, -1);
	jfix_branch(jb, &f, BNE, R_T2, R_ZERO);
	LHU(R_T2, R_T0, (int) offsetof(struct pd_block, span));
	ADD(R_T2, R_T2, R_T1);
	jfix_branch(jb, &f, BGEU, R_T2, R_S11);              /* its last instruction past the window */
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, ep));
	jfix_branch(jb, &f, BNE, R_T2, R_S7);                /* to be checked (pd_run) */
	LBU(R_T2, R_T0, (int) offsetof(struct pd_block, jit_segs));
	AND(R_T2, R_T2, R_S9);
	jfix_branch(jb, &f, BNE, R_T2, R_ZERO);              /* a null segment it reads through */
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, jit) + 4 * sp16);
	jfix_branch(jb, &f, BEQ, R_T2, R_ZERO);              /* no code (yet) */
	SW(R_T0, R_S5, RUN(bk));
	JALR(R_ZERO, R_T2, 0);
	/* the lookup (the jump's target and slot kept over the call) */
	jfix_bind(jb, &nf);
	SW(R_A3, R_SP, 0);
	SW(R_A1, R_SP, 4);
	MV(R_A0, R_A3);
	ADDI(R_A2, R_ZERO, code16);
	ADDI(R_A3, R_ZERO, sp16);
	jit_li(jb, R_T0, (u32) (uintptr_t) jit_h_find);
	JALR(R_RA, R_T0, 0);
	LW(R_A3, R_SP, 0);
	LW(R_A1, R_SP, 4);
	MV(R_T0, R_A0);
	SUB(R_T1, R_A3, R_S10);
	jfix_branch(jb, &f, BEQ, R_T0, R_ZERO);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) found - (uintptr_t) jb->p)));
	jfix_bind(jb, &f);
	/* the jump to fast_exec */
	SW(R_A3, R_S5, RUN(pc));
	SW(R_A1, R_S5, RUN(lk));
	ADDI(R_A0, R_ZERO, -1);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_exit - (uintptr_t) jb->p)));
	return stub;
}

/* A jump to the host address in a3 (computed: a RET, an indirect jump, 16-bit code's), after m uops of this
 * block, by the uop whose link slot is lk: the shared jump */
static void jit_jump(struct jit_ctx *c, int m, struct pd_block *const *lk)
{
	struct jit_buf *jb = &c->b;
	if (m) ADDI(R_S6, R_S6, -m);
	jit_la(jb, R_A1, lk);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[c->bk->code16][c->sp16] - (uintptr_t) jb->p)));
}

/* A jump to host address t (a relative jump's, the block's end), after m uops, by the uop whose link slot is
 * lk. To a place in this block's page, not near its end, the slot's block is t's (pd_go, jit_h_find only put
 * one for the place there; for this code16), in the window (the page's, or one with all of it), all its code
 * too: what's left to check is steps, its epoch, its segments, its code. To the block itself (a loop): only
 * the steps. Else, or when they fail, the shared jump. */
static void jit_jump_to(struct jit_ctx *c, int m, struct pd_block *const *lk, const u8 *t)
{
	struct jit_buf *jb = &c->b;
	const uintptr_t pg = (uintptr_t) c->bk->host & ~(uintptr_t) 0xfff;
	const bool near = ((uintptr_t) t & ~(uintptr_t) 0xfff) == pg && ((uintptr_t) t & 0xfff) < 0x1000 - 15 - PD_MAXB;
	if (m) ADDI(R_S6, R_S6, -m);
	if (!near || c->nji >= PD_MAX) {
		jit_li(jb, R_A3, (u32) (uintptr_t) t);
		jit_la(jb, R_A1, lk);
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[c->bk->code16][c->sp16] - (uintptr_t) jb->p)));
		return;
	}
	/* (the shared part after the block's code) */
	const int i = c->nji++;
	c->jitem[i].t = t;
	c->jitem[i].lk = lk;
	if (t == c->bk->host) {
		const int back = (int) ((uintptr_t) c->start - (uintptr_t) jb->p);
		if (back >= -4096) {
			je(jb, rv_b(BGE, R_S6, R_ZERO, back));
			jit_jump_if(c, i, BEQ, R_ZERO, R_ZERO);
		} else {
			jit_jump_if(c, i, BLT, R_S6, R_ZERO);
			je(jb, rv_jal(R_ZERO, back));
		}
		return;
	}
	jit_jump_if(c, i, BLT, R_S6, R_ZERO);
	jit_lw_abs(jb, R_T0, lk);
	jit_jump_if(c, i, BEQ, R_T0, R_ZERO);
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, ep));
	jit_jump_if(c, i, BNE, R_T2, R_S7);
	LBU(R_T2, R_T0, (int) offsetof(struct pd_block, jit_segs));
	AND(R_T2, R_T2, R_S9);
	jit_jump_if(c, i, BNE, R_T2, R_ZERO);
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, jit) + 4 * c->sp16);
	jit_jump_if(c, i, BEQ, R_T2, R_ZERO);
	SW(R_T0, R_S5, RUN(bk));
	JALR(R_ZERO, R_T2, 0);
}

static void jit_rel_target(struct jit_ctx *c, const u8 *nx, s32 d);

/* a relative jump (PD_REL16, PD_REL32) from the next instruction (at host nx) by d. 16-bit code's wraps at 64K:
 * its target for the ipd it was compiled with, when ipd is that (else computed) */
static void jit_jump_rel(struct jit_ctx *c, int m, struct pd_block *const *lk, const u8 *nx, s32 d)
{
	struct jit_buf *jb = &c->b;
	if (!c->bk->code16) {
		jit_jump_to(c, m, lk, nx + d);
		return;
	}
	struct jit_fixes f = { .n = 0 };
	jit_li(jb, R_T3, (u32) c->ipd);
	jfix_branch(jb, &f, BNE, R_S8, R_T3);
	jit_jump_to(c, m, lk, (const u8 *) (c->ipd + (((uintptr_t) nx - c->ipd + (u32) d) & 0xffff)));
	jfix_bind(jb, &f);
	jit_rel_target(c, nx, d);
	jit_jump(c, m, lk);
}

/* ---- the guest's registers in CPUI386 */
#define OFF(f) ((int) offsetof(CPUI386, f))
static inline int jit_reg_off(int sz, int r)
{
	return sz == 1 ? OFF(gprx) + fast_r8off[r] : OFF(gprx) + 4 * r;
}

/* load register r (size sz: 1 2 4) into d, sign-extended (the lazy flags keep values so) or zero-extended */
static void jit_ld_reg(struct jit_ctx *c, int d, int sz, int r, bool sx)
{
	struct jit_buf *jb = &c->b;
	const int o = jit_reg_off(sz, r);
	if (sz == 1) { if (sx) LB(d, R_S0, o); else LBU(d, R_S0, o); }
	else if (sz == 2) { if (sx) LH(d, R_S0, o); else LHU(d, R_S0, o); }
	else LW(d, R_S0, o);
}

static void jit_st_reg(struct jit_ctx *c, int v, int sz, int r)
{
	struct jit_buf *jb = &c->b;
	const int o = jit_reg_off(sz, r);
	if (sz == 1) SB(v, R_S0, o);
	else if (sz == 2) SH(v, R_S0, o);
	else SW(v, R_S0, o);
}

static void jit_ld_mem(struct jit_ctx *c, int d, int sz, int p, bool sx)
{
	struct jit_buf *jb = &c->b;
	if (sz == 1) { if (sx) LB(d, p, 0); else LBU(d, p, 0); }
	else if (sz == 2) { if (sx) LH(d, p, 0); else LHU(d, p, 0); }
	else LW(d, p, 0);
}

static void jit_st_mem(struct jit_ctx *c, int v, int sz, int p)
{
	struct jit_buf *jb = &c->b;
	if (sz == 1) SB(v, p, 0);
	else if (sz == 2) SH(v, p, 0);
	else SW(v, p, 0);
}

/* sign-extend the low sz bytes of r in place */
static void jit_sext(struct jit_ctx *c, int r, int sz)
{
	struct jit_buf *jb = &c->b;
	if (sz == 4) return;
	SLLI(r, r, 32 - 8 * sz);
	SRAI(r, r, 32 - 8 * sz);
}

/* the offset of uop u's memory operand (PD_EA) into d */
static void jit_ea(struct jit_ctx *c, const struct pd_uop *u, int d)
{
	struct jit_buf *jb = &c->b;
	CPUI386 *cpu = c->cpu;
	const bool hb = u->b != &pd_zero, hx = u->x != &pd_zero;
	if (hb) LW(d, R_S0, (int) ((const u8 *) u->b - (const u8 *) cpu));
	if (hx) {
		LW(R_T6, R_S0, (int) ((const u8 *) u->x - (const u8 *) cpu));
		if (u->scl) SLLI(R_T6, R_T6, u->scl);
		if (hb) ADD(d, d, R_T6);
		else MV(d, R_T6);
	}
	if (!hb && !hx) jit_li(jb, d, u->d);
	else if (u->d) {
		const s32 s = (s32) u->d;
		if (s >= -2048 && s < 2048) ADDI(d, d, s);
		else { jit_li(jb, R_T6, u->d); ADD(d, d, R_T6); }
	}
	if (u->ams == 16) { SLLI(d, d, 16); SRLI(d, d, 16); }
}

/* segments' bit in jit_segs and the null-segment mask: code that takes ES SS DS's bases to be 0; set in a run's
 * mask when one isn't */
#define JIT_FLAT 0x80
#define JIT_FLAT_SEGS ((1 << SEG_ES) | (1 << SEG_SS) | (1 << SEG_DS))

/* host address of a guest access (segment sg, offset in off) into d, as PD_PTR: through the TLB, or an exit.
 * A store checks pd_codeln too (PD_WROTE: one to a line with blocks' code goes to the handler). */
static void jit_ptr(struct jit_ctx *c, int d, int sg, int off, int size, bool wr)
{
	struct jit_buf *jb = &c->b;
	c->segs |= 1u << sg;
	if (c->flat && (JIT_FLAT_SEGS >> sg & 1)) {
		c->segs |= JIT_FLAT;
		MV(R_T5, off);                       /* t5: linear (the segment's base 0) */
	} else {
		LW(R_T5, R_S0, OFF(seg[sg].base));
		ADD(R_T5, R_T5, off);                /* t5: linear */
	}
	SRLI(R_T4, R_T5, 12);
	ANDI(R_T4, R_T4, FTLB_N - 1);
	SLLI(R_T4, R_T4, 4);
	ADD(R_T4, R_T4, R_S1);                   /* t4: the TLB entry */
	LW(R_T3, R_T4, wr ? (int) offsetof(struct ftlb_entry, jtag) : (int) offsetof(struct ftlb_entry, rtag));
	if (size > 1) { ADDI(R_T6, R_T5, size - 1); SRLI(R_T6, R_T6, 12); }
	else SRLI(R_T6, R_T5, 12);
	if (!wr) {
		jit_exit_if(c, BNE, R_T3, R_T6);     /* the page of its last byte */
	} else if (c->ncold < JIT_COLD_MOST && jb->p < jb->end) {
		/* a store: jtag has pages without blocks' code; others (or not yet) after the block's code */
		c->cold[c->ncold].br = jb->p;
		c->cold[c->ncold].k = c->k;
		c->cold[c->ncold].d = d;
		je(jb, 0);
	} else {
		jb->full = true;
	}
	LW(R_T3, R_T4, (int) offsetof(struct ftlb_entry, delta));
	ADD(d, R_T5, R_T3);
	if (wr && !jb->full) c->cold[c->ncold++].back = jb->p;
}

/* the stores jtag didn't have (jit_ptr): wtag's, as PD_PTR and PD_WROTE check them; a page without blocks'
 * code gets jtag (then stores there go straight on); a line with some, a miss: back to the handlers. Here
 * after the block's code, or with a jump over them when the branches to them would be too far. */
static void jit_cold_flush(struct jit_ctx *c, bool over)
{
	struct jit_buf *jb = &c->b;
	if (!c->ncold && !c->nx && !c->nj) return;
	u32 *jump = NULL;
	if (over) { jump = jb->p; je(jb, 0); }
	for (int i = 0; i < c->ncold; i++) {
		const int d = c->cold[i].d;
		const int at = (int) ((uintptr_t) jb->p - (uintptr_t) c->cold[i].br);
		if (at >= 4096) { jb->full = true; break; }
		if (!jb->full) *c->cold[i].br = rv_b(BNE, R_T3, R_T6, at);
		const int k0 = c->k;
		c->k = c->cold[i].k;
		LW(R_T3, R_T4, (int) offsetof(struct ftlb_entry, wtag));
		jit_exit_if(c, BNE, R_T3, R_T6);
		LW(R_T3, R_T4, (int) offsetof(struct ftlb_entry, delta));
		ADD(d, R_T5, R_T3);
		SUB(R_T3, d, R_S2);                  /* RAM address */
		struct jit_fixes f = { .n = 0 };
		jfix_branch(jb, &f, BGEU, R_T3, R_S4);   /* past the RAM the lines cover: no code */
		SRLI(R_T3, R_T3, 12);
		SLLI(R_T3, R_T3, 2);
		ADD(R_T3, R_T3, R_S3);
		LW(R_T3, R_T3, 0);                   /* the page's lines with code */
		je(jb, rv_b(BNE, R_T3, R_ZERO, 12));
		SW(R_T6, R_T4, (int) offsetof(struct ftlb_entry, jtag));   /* none: the page's stores go straight on */
		jfix_branch(jb, &f, BEQ, R_ZERO, R_ZERO);
		SUB(R_T6, d, R_S2);
		SRLI(R_T6, R_T6, 7);
		SRL(R_T3, R_T3, R_T6);               /* (shifts by the low 5 bits: the line in its page) */
		ANDI(R_T3, R_T3, 1);
		jit_exit_if(c, BNE, R_T3, R_ZERO);
		jfix_bind(jb, &f);
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) c->cold[i].back - (uintptr_t) jb->p)));
		c->k = k0;
	}
	c->ncold = 0;
	/* the jumps' shared parts, each for its branches */
	for (int i = 0; i < c->nji; i++) {
		u32 *const at = jb->p;
		bool used = false;
		for (int j = 0; j < c->nj; j++) {
			if (c->jbr[j].item != i) continue;
			const int off = (int) ((uintptr_t) at - (uintptr_t) c->jbr[j].br);
			if (off >= 4096) jb->full = true;
			else *c->jbr[j].br = rv_b(c->jbr[j].f3, c->jbr[j].a, c->jbr[j].b, off);
			used = true;
		}
		if (!used) continue;
		jit_li(jb, R_A3, (u32) (uintptr_t) c->jitem[i].t);
		jit_la(jb, R_A1, c->jitem[i].lk);
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[c->bk->code16][c->sp16] - (uintptr_t) jb->p)));
	}
	c->nj = c->nji = 0;
	/* the exits, one for each uop's branches */
	for (int i = 0; i < c->nx; i++) {
		if (!c->xbr[i].br) continue;
		const int k = c->xbr[i].k;
		u32 *const at = jb->p;
		for (int j = i; j < c->nx; j++) {
			if (!c->xbr[j].br || c->xbr[j].k != k) continue;
			const int off = (int) ((uintptr_t) at - (uintptr_t) c->xbr[j].br);
			if (off >= 4096) jb->full = true;
			else *c->xbr[j].br = rv_b(c->xbr[j].f3, c->xbr[j].a, c->xbr[j].b, off);
			c->xbr[j].br = NULL;
		}
		jit_exit_k(c, k);
	}
	c->nx = 0;
	if (jump && !jb->full) *jump = rv_jal(R_ZERO, (int) ((uintptr_t) jb->p - (uintptr_t) jump));
}

/* an operand's host address in d (PD_MEM) */
static void jit_mem(struct jit_ctx *c, const struct pd_uop *u, int d, int size, bool wr)
{
	jit_ea(c, u, R_T2);
	jit_ptr(c, d, u->sg, R_T2, size, wr);
}

/* the stack slot at SP + disp into d (PD_STACK), for the mask the block was compiled for; newsp: SP + disp */
static void jit_stack(struct jit_ctx *c, int d, int disp, int size, bool wr, int newsp)
{
	struct jit_buf *jb = &c->b;
	LW(newsp, R_S0, jit_reg_off(4, 4));
	if (disp) ADDI(newsp, newsp, disp);
	if (c->sp_mask != 0xffffffffu) { SLLI(newsp, newsp, 16); SRLI(newsp, newsp, 16); }
	jit_ptr(c, d, SEG_SS, newsp, size, wr);
}

/* ESP (or SP) := v (set_sp) */
static void jit_set_sp(struct jit_ctx *c, int v)
{
	struct jit_buf *jb = &c->b;
	if (c->sp_mask == 0xffffffffu) SW(v, R_S0, jit_reg_off(4, 4));
	else SH(v, R_S0, jit_reg_off(4, 4));
}

/* the lazy flags' op and mask, unless the code stored the same last */
static void jit_cc(struct jit_ctx *c, int op, int mask)
{
	struct jit_buf *jb = &c->b;
	if (op >= 0 && c->cc_op != op) { jit_li(jb, R_T6, op); SW(R_T6, R_S0, OFF(cc.op)); c->cc_op = op; }
	if (c->cc_mask != mask) { jit_li(jb, R_T6, mask); SW(R_T6, R_S0, OFF(cc.mask)); c->cc_mask = mask; }
}

/* d = s & imm (t6 for an immediate ANDI can't have) */
static void jit_andi(struct jit_ctx *c, int d, int s, s32 imm)
{
	struct jit_buf *jb = &c->b;
	if (imm >= -2048 && imm < 2048) ANDI(d, s, imm);
	else { jit_li(jb, R_T6, (u32) imm); AND(d, s, R_T6); }
}

/* cc.mask &= ~bits: those flags are cpu->flags' now (CLC, ROL...); the conditions on CF and OF no longer
 * the op's */
static void jit_mask_clear(struct jit_ctx *c, int bits)
{
	struct jit_buf *jb = &c->b;
	if (c->cc_mask >= 0) {
		if (c->cc_mask & bits) {
			c->cc_mask &= ~bits;
			jit_li(jb, R_T6, c->cc_mask);
			SW(R_T6, R_S0, OFF(cc.mask));
		}
	} else {
		LW(R_T5, R_S0, OFF(cc.mask));
		jit_andi(c, R_T5, R_T5, ~bits);
		SW(R_T5, R_S0, OFF(cc.mask));
	}
	if (c->ks != KS_NONE) c->ks = KS_ZS;
}

/* flag bit (CF, OF, DF...) of cpu->flags := v (0 or 1, in register v; t5 t6 taken) */
static void jit_set_flag(struct jit_ctx *c, int v, int bit)
{
	struct jit_buf *jb = &c->b;
	int sh = 0;
	while ((1 << sh) != bit) sh++;
	LW(R_T5, R_S0, OFF(flags));
	jit_andi(c, R_T5, R_T5, ~bit);
	if (sh) { SLLI(R_T6, v, sh); OR(R_T5, R_T5, R_T6); }
	else OR(R_T5, R_T5, v);
	SW(R_T5, R_S0, OFF(flags));
}

/* helpers */
static int jit_h_cond(CPUI386 *cpu, int c) { return fast_cond(cpu, c); }
static int jit_h_cf(CPUI386 *cpu) { return fast_get_CF(cpu); }
static void jit_h_keep_cf(CPUI386 *cpu)
{
	int cf = fast_get_CF(cpu);
	SET_BIT(cpu->flags, cf, CF);
}

/* ---- the uops */
enum { JA_ADD, JA_OR, JA_ADC, JA_SBB, JA_AND, JA_SUB, JA_XOR, JA_CMP, JA_TEST };

/* ALU on t0 (destination, sign-extended), t1 (source, sign-extended): the flags, the result in t2 */
static bool jit_alu_op(struct jit_ctx *c, int a, int sz)
{
	struct jit_buf *jb = &c->b;
	const int all = CF | PF | AF | ZF | SF | OF, logic = CF | PF | ZF | SF | OF;
	switch (a) {
	case JA_ADD: case JA_SUB: case JA_CMP:
		if (a == JA_ADD) ADD(R_T2, R_T0, R_T1);
		else SUB(R_T2, R_T0, R_T1);
		jit_sext(c, R_T2, sz);
		SW(R_T0, R_S0, OFF(cc.src1));
		SW(R_T1, R_S0, OFF(cc.src2));
		SW(R_T2, R_S0, OFF(cc.dst));
		jit_cc(c, a == JA_ADD ? CC_ADD : CC_SUB, all);
		c->ks = a == JA_ADD ? KS_ADD : KS_SUB;
		return true;
	case JA_OR: case JA_AND: case JA_XOR: case JA_TEST:
		/* (sign-extended operands: the result is sign-extended too) */
		if (a == JA_OR) OR(R_T2, R_T0, R_T1);
		else if (a == JA_XOR) XOR(R_T2, R_T0, R_T1);
		else AND(R_T2, R_T0, R_T1);
		SW(R_T2, R_S0, OFF(cc.dst));
		jit_cc(c, a == JA_OR ? CC_OR : a == JA_XOR ? CC_XOR : CC_AND, logic);
		c->ks = KS_LOGIC;
		return true;
	case JA_ADC: case JA_SBB:
		/* a5: the carry in (jit_carry, before the operands) */
		if (a == JA_ADC) { ADD(R_T2, R_T0, R_T1); ADD(R_T2, R_T2, R_A5); }
		else { SUB(R_T2, R_T0, R_T1); SUB(R_T2, R_T2, R_A5); }
		jit_sext(c, R_T2, sz);
		SW(R_T0, R_S0, OFF(cc.src1));
		SW(R_T1, R_S0, OFF(cc.src2));
		SW(R_T2, R_S0, OFF(cc.dst));
		/* the op: ADC (0) or ADD (1), SBB (2) or SUB (3), as the carry was */
		ADDI(R_T6, R_ZERO, a == JA_ADC ? CC_ADD : CC_SUB);
		SUB(R_T6, R_T6, R_A5);
		SW(R_T6, R_S0, OFF(cc.op));
		c->cc_op = -1;
		jit_cc(c, -1, all);
		c->ks = KS_ZS;
		return true;
	}
	return false;
}

/* condition cc (Jcc's 0-15) of the flags the code left: t0 (nonzero: true, the low bit of cc applied) */
static void jit_cond(struct jit_ctx *c, int cc)
{
	struct jit_buf *jb = &c->b;
	const int k = cc >> 1, neg = cc & 1;
	bool done = false;
	if (c->ks != KS_NONE) {
		if (k == 2) { LW(R_T0, R_S0, OFF(cc.dst)); SLTIU(R_T0, R_T0, 1); done = true; }          /* Z */
		else if (k == 4) { LW(R_T0, R_S0, OFF(cc.dst)); SLT(R_T0, R_T0, R_ZERO); done = true; } /* S */
	}
	if (!done && c->ks == KS_SUB) {
		/* (the operands kept sign-extended: their order is both the signed and the unsigned one) */
		LW(R_T0, R_S0, OFF(cc.src1));
		LW(R_T1, R_S0, OFF(cc.src2));
		switch (k) {
		case 1: SLTU(R_T0, R_T0, R_T1); done = true; break;                     /* B: a < b */
		case 3: SLTU(R_T0, R_T1, R_T0); XORI(R_T0, R_T0, 1); done = true; break;   /* BE: !(b < a) */
		case 6: SLT(R_T0, R_T0, R_T1); done = true; break;                      /* L */
		case 7: SLT(R_T0, R_T1, R_T0); XORI(R_T0, R_T0, 1); done = true; break;    /* LE */
		}
	} else if (!done && c->ks == KS_LOGIC) {
		/* CF = OF = 0 */
		switch (k) {
		case 0: case 1: ADDI(R_T0, R_ZERO, 0); done = true; break;                       /* O, B */
		case 3: LW(R_T0, R_S0, OFF(cc.dst)); SLTIU(R_T0, R_T0, 1); done = true; break;     /* BE: Z */
		case 6: LW(R_T0, R_S0, OFF(cc.dst)); SLT(R_T0, R_T0, R_ZERO); done = true; break;  /* L: S */
		case 7: LW(R_T0, R_S0, OFF(cc.dst)); SLTI(R_T0, R_T0, 1); done = true; break;      /* LE: <= 0 */
		}
	} else if (!done && c->ks == KS_ADD && k == 1) {
		LW(R_T0, R_S0, OFF(cc.dst));
		LW(R_T1, R_S0, OFF(cc.src2));
		SLTU(R_T0, R_T0, R_T1);   /* CF: dst < src2 */
		done = true;
	}
	if (done) {
		if (neg) XORI(R_T0, R_T0, 1);
		return;
	}
	/* the helper: the whole condition */
	ADDI(R_A1, R_ZERO, cc);
	jit_call(c, (const void *) jit_h_cond);
	MV(R_T0, R_A0);
}

/* the carry of the flags before into cpu->flags, as INC and DEC keep it (INCDEC_helper) */
static void jit_keep_cf(struct jit_ctx *c)
{
	struct jit_buf *jb = &c->b;
	if (c->cc_mask >= 0 && !(c->cc_mask & CF)) return;   /* there already */
	if (c->ks == KS_SUB) {
		LW(R_T0, R_S0, OFF(cc.src1)); LW(R_T1, R_S0, OFF(cc.src2)); SLTU(R_T0, R_T0, R_T1);
	} else if (c->ks == KS_ADD) {
		LW(R_T0, R_S0, OFF(cc.dst)); LW(R_T1, R_S0, OFF(cc.src2)); SLTU(R_T0, R_T0, R_T1);
	} else if (c->ks == KS_LOGIC) {
		ADDI(R_T0, R_ZERO, 0);
	} else {
		jit_call(c, (const void *) jit_h_keep_cf);
		return;
	}
	LW(R_T1, R_S0, OFF(flags));
	ANDI(R_T1, R_T1, ~CF);
	OR(R_T1, R_T1, R_T0);
	SW(R_T1, R_S0, OFF(flags));
}

/* CF of the flags the code left into d (0 or 1; the helper takes the caller-saved registers: before the
 * operands) */
static void jit_carry(struct jit_ctx *c, int d)
{
	struct jit_buf *jb = &c->b;
	if (c->cc_mask >= 0 && !(c->cc_mask & CF)) { LW(d, R_S0, OFF(flags)); ANDI(d, d, CF); }
	else if (c->ks == KS_SUB) { LW(R_T5, R_S0, OFF(cc.src1)); LW(R_T6, R_S0, OFF(cc.src2)); SLTU(d, R_T5, R_T6); }
	else if (c->ks == KS_ADD) { LW(R_T5, R_S0, OFF(cc.dst)); LW(R_T6, R_S0, OFF(cc.src2)); SLTU(d, R_T5, R_T6); }
	else if (c->ks == KS_LOGIC) ADDI(d, R_ZERO, 0);
	else { jit_call(c, (const void *) jit_h_cf); MV(d, R_A0); }
}

/* a relative jump's target (PD_REL16, PD_REL32) into a3: from the next instruction (at host nx) by d */
static void jit_rel_target(struct jit_ctx *c, const u8 *nx, s32 d)
{
	struct jit_buf *jb = &c->b;
	if (!c->bk->code16) {
		jit_li(jb, R_A3, (u32) (uintptr_t) (nx + d));
		return;
	}
	jit_li(jb, R_T0, (u32) (uintptr_t) nx);
	SUB(R_T0, R_T0, R_S8);                   /* its eip */
	jit_li(jb, R_T1, (u32) d);
	ADD(R_T0, R_T0, R_T1);
	SLLI(R_T0, R_T0, 16);
	SRLI(R_T0, R_T0, 16);
	ADD(R_A3, R_T0, R_S8);
}

/* operand rm of an uop: register u->rm, or memory (a2: its address, checked for a store if wr), into d */
static void jit_ld_rm(struct jit_ctx *c, const struct pd_uop *u, bool mem, int d, int sz, bool sx, bool wr)
{
	if (mem) { jit_mem(c, u, R_A2, sz, wr); jit_ld_mem(c, d, sz, R_A2, sx); }
	else jit_ld_reg(c, d, sz, u->rm, sx);
}
static void jit_st_rm(struct jit_ctx *c, const struct pd_uop *u, bool mem, int v, int sz)
{
	if (mem) jit_st_mem(c, v, sz, R_A2);
	else jit_st_reg(c, v, sz, u->rm);
}

/* SHL SHR SAR ROL ROR (SHL_helper... in i386.c), by an immediate or CL */
enum { JS_SHL, JS_SHR, JS_SAR, JS_ROL, JS_ROR };
static bool jit_shift(struct jit_ctx *c, const struct pd_uop *u, int op, bool mem, bool bycl, int sz)
{
	struct jit_buf *jb = &c->b;
	const int bits = 8 * sz, n = (u8) u->i & 0x1f;
	const int ks0 = c->ks;
	struct jit_fixes f0 = { .n = 0 };
	if (mem) jit_mem(c, u, R_A2, sz, true);
	if (bycl) {
		/* a3: the count (CL & 31); 0: nothing, the flags as they were */
		LBU(R_A3, R_S0, jit_reg_off(1, 1));
		ANDI(R_A3, R_A3, 0x1f);
		jfix_branch(jb, &f0, BEQ, R_A3, R_ZERO);
	} else if (n == 0) {
		return true;   /* (the access checked, as the handler does: nothing more) */
	}
	if (mem) jit_ld_mem(c, R_T0, sz, R_A2, op == JS_SAR);
	else jit_ld_reg(c, R_T0, sz, u->rm, op == JS_SAR);
	if (op <= JS_SAR) {
		/* t2: the result, t3: the last bit out (dst2) */
		switch (op) {
		case JS_SHL:
			if (bycl) SLL(R_T2, R_T0, R_A3); else SLLI(R_T2, R_T0, n);
			/* (x >> (bits - y)) & 1: shifted by the low 5 bits of bits - y, as the handler's code does */
			if (bycl) { ADDI(R_T1, R_ZERO, bits); SUB(R_T1, R_T1, R_A3); SRL(R_T3, R_T0, R_T1); }
			else SRLI(R_T3, R_T0, (bits - n) & 31);
			break;
		case JS_SHR:
			MV(R_T1, R_T0);
			jit_sext(c, R_T1, sz);
			SW(R_T1, R_S0, OFF(cc.src1));
			if (bycl) { SRL(R_T2, R_T0, R_A3); ADDI(R_T1, R_A3, -1); SRL(R_T3, R_T0, R_T1); }
			else { SRLI(R_T2, R_T0, n); SRLI(R_T3, R_T0, n - 1); }
			break;
		default:
			if (bycl) { SRA(R_T2, R_T0, R_A3); ADDI(R_T1, R_A3, -1); SRA(R_T3, R_T0, R_T1); }
			else { SRAI(R_T2, R_T0, n); SRAI(R_T3, R_T0, n - 1); }
			break;
		}
		jit_sext(c, R_T2, sz);
		ANDI(R_T3, R_T3, 1);
		SW(R_T2, R_S0, OFF(cc.dst));
		SW(R_T3, R_S0, OFF(cc.dst2));
		jit_cc(c, op == JS_SHL ? CC_SHL : op == JS_SHR ? CC_SHR : CC_SAR, CF | PF | ZF | SF | OF);
		c->ks = KS_ZS;
		jit_st_rm(c, u, mem, R_T2, sz);
	} else {
		/* ROL ROR: by y = count & (bits - 1) (0: the value as it was), CF and OF into cpu->flags */
		if (bycl) ANDI(R_A4, R_A3, bits - 1);
		else jit_li(jb, R_A4, (u8) u->i & (bits - 1));
		if (op == JS_ROL) SLL(R_T2, R_T0, R_A4); else SRL(R_T2, R_T0, R_A4);
		ADDI(R_T1, R_ZERO, bits);
		SUB(R_T1, R_T1, R_A4);
		if (op == JS_ROL) SRL(R_T3, R_T0, R_T1); else SLL(R_T3, R_T0, R_T1);
		OR(R_T2, R_T2, R_T3);
		jit_sext(c, R_T2, sz);
		je(jb, rv_b(BNE, R_A4, R_ZERO, 8));
		MV(R_T2, R_T0);
		jit_st_rm(c, u, mem, R_T2, sz);   /* (y 0: the same value) */
		if (op == JS_ROL) {
			ANDI(R_A3, R_T2, 1);             /* CF: bit 0 */
			SRLI(R_A4, R_T2, 31);
			XOR(R_A4, R_A4, R_A3);           /* OF: bit 31 ^ CF */
		} else {
			SRLI(R_A3, R_T2, bits - 1);
			ANDI(R_A3, R_A3, 1);             /* CF: the top bit */
			SLLI(R_A4, R_T2, 1);
			XOR(R_A4, R_A4, R_T2);
			SRLI(R_A4, R_A4, bits - 1);
			ANDI(R_A4, R_A4, 1);             /* OF: the top two bits differ */
		}
		jit_set_flag(c, R_A3, CF);
		jit_set_flag(c, R_A4, OF);
		jit_mask_clear(c, CF | OF);
	}
	if (bycl) {
		jfix_bind(jb, &f0);
		/* (either way: what the code left unknown) */
		c->cc_mask = -1;
		if (op <= JS_SAR) { c->cc_op = -1; c->ks = KS_NONE; }
		else c->ks = ks0 == KS_NONE ? KS_NONE : KS_ZS;
	}
	return true;
}

/* handler index of an uop */
static int jit_index(const void *h)
{
	for (int i = 0; i < PD_N; i++)
		if (pd_h[i] == h) return i;
	return -1;
}

/* one uop (false: not one the code knows) */
static bool jit_uop(struct jit_ctx *c, const struct pd_uop *u, int hi)
{
	struct jit_buf *jb = &c->b;
	const struct pd_block *bk = c->bk;
	const int k = c->k;
	if (hi == PD_nop) return true;
	if (hi == PD_end) {
		/* the block's end: on to the code after it, by the end's link slot */
		jit_jump_to(c, k, &u->link, bk->host + u->ip);
		c->dead = true;
		return true;
	}
	/* MOV: rr rm mr ri mi, b w d */
	if (hi >= PD_mov_rrb && hi <= PD_mov_mid) {
		const int f = (hi - PD_mov_rrb) / 3, sz = 1 << ((hi - PD_mov_rrb) % 3);
		switch (f) {
		case 0: jit_ld_reg(c, R_T0, sz, u->r, false); jit_st_reg(c, R_T0, sz, u->rm); return true;
		case 1: jit_mem(c, u, R_A1, sz, false); jit_ld_mem(c, R_T0, sz, R_A1, false); jit_st_reg(c, R_T0, sz, u->r); return true;
		case 2: jit_mem(c, u, R_A1, sz, true); jit_ld_reg(c, R_T0, sz, u->r, false); jit_st_mem(c, R_T0, sz, R_A1); return true;
		case 3: jit_li(jb, R_T0, u->i); jit_st_reg(c, R_T0, sz, u->rm); return true;
		case 4: jit_mem(c, u, R_A1, sz, true); jit_li(jb, R_T0, u->i); jit_st_mem(c, R_T0, sz, R_A1); return true;
		}
	}
	/* ALU: add or adc sbb and sub xor cmp test, each rr rm mr ri mi x b w d */
	if (hi >= PD_add_rrb && hi <= PD_test_mid) {
		const int a = (hi - PD_add_rrb) / 15, f = (hi - PD_add_rrb) % 15 / 3, sz = 1 << ((hi - PD_add_rrb) % 3);
		if (a == JA_ADC || a == JA_SBB) jit_carry(c, R_A5);   /* (first: a helper takes a1 a2) */
		const bool wb = a != JA_CMP && a != JA_TEST;
		const s32 imm = sz == 1 ? (s32) (s8) u->i : sz == 2 ? (s32) (s16) u->i : (s32) u->i;
		switch (f) {
		case 0: /* rr: rm op= r */
			jit_ld_reg(c, R_T0, sz, u->rm, true);
			jit_ld_reg(c, R_T1, sz, u->r, true);
			jit_alu_op(c, a, sz);
			if (wb) jit_st_reg(c, R_T2, sz, u->rm);
			return true;
		case 1: /* rm: r op= [m] */
			jit_mem(c, u, R_A1, sz, false);
			jit_ld_reg(c, R_T0, sz, u->r, true);
			jit_ld_mem(c, R_T1, sz, R_A1, true);
			jit_alu_op(c, a, sz);
			if (wb) jit_st_reg(c, R_T2, sz, u->r);
			return true;
		case 2: /* mr: [m] op= r */
			jit_mem(c, u, R_A1, sz, wb);
			jit_ld_mem(c, R_T0, sz, R_A1, true);
			jit_ld_reg(c, R_T1, sz, u->r, true);
			jit_alu_op(c, a, sz);
			if (wb) jit_st_mem(c, R_T2, sz, R_A1);
			return true;
		case 3: /* ri */
			jit_ld_reg(c, R_T0, sz, u->rm, true);
			jit_li(jb, R_T1, (u32) imm);
			jit_alu_op(c, a, sz);
			if (wb) jit_st_reg(c, R_T2, sz, u->rm);
			return true;
		case 4: /* mi */
			jit_mem(c, u, R_A1, sz, wb);
			jit_ld_mem(c, R_T0, sz, R_A1, true);
			jit_li(jb, R_T1, (u32) imm);
			jit_alu_op(c, a, sz);
			if (wb) jit_st_mem(c, R_T2, sz, R_A1);
			return true;
		}
	}
	/* INC, DEC: r m x b w d */
	if (hi >= PD_inc_rb && hi <= PD_dec_md) {
		const int g = (hi - PD_inc_rb) / 3, sz = 1 << ((hi - PD_inc_rb) % 3);
		const bool dec = g >= 2, mem = g & 1;
		/* (first: its helper takes the caller-saved registers; an exit after it changes nothing the guest
		 * sees, cc.mask still having CF) */
		jit_keep_cf(c);
		if (mem) { jit_mem(c, u, R_A2, sz, true); jit_ld_mem(c, R_T0, sz, R_A2, true); }
		else jit_ld_reg(c, R_T0, sz, u->rm, true);
		ADDI(R_T2, R_T0, dec ? -1 : 1);
		jit_sext(c, R_T2, sz);
		SW(R_T2, R_S0, OFF(cc.dst));
		jit_cc(c, (dec ? CC_DEC8 : CC_INC8) + (sz == 1 ? 0 : sz == 2 ? 1 : 2), PF | AF | ZF | SF | OF);
		c->ks = KS_INCDEC;
		if (mem) jit_st_mem(c, R_T2, sz, R_A2);
		else jit_st_reg(c, R_T2, sz, u->rm);
		return true;
	}
	switch (hi) {
	case PD_push_rw: case PD_push_rd: case PD_push_iw: case PD_push_id: {
		const int sz = hi == PD_push_rw || hi == PD_push_iw ? 2 : 4;
		jit_stack(c, R_A1, -sz, sz, true, R_A2);
		if (hi == PD_push_rw || hi == PD_push_rd) jit_ld_reg(c, R_T0, sz, u->r, false);
		else jit_li(jb, R_T0, u->i);
		jit_set_sp(c, R_A2);
		jit_st_mem(c, R_T0, sz, R_A1);
		return true;
	}
	case PD_pop_rw: case PD_pop_rd: {
		const int sz = hi == PD_pop_rw ? 2 : 4;
		jit_stack(c, R_A1, 0, sz, false, R_A2);
		jit_ld_mem(c, R_T0, sz, R_A1, false);
		ADDI(R_A2, R_A2, sz);
		jit_set_sp(c, R_A2);
		jit_st_reg(c, R_T0, sz, u->r);   /* (POP ESP: the value popped wins) */
		return true;
	}
	case PD_leaw: case PD_lead:
		jit_ea(c, u, R_T0);
		jit_st_reg(c, R_T0, hi == PD_leaw ? 2 : 4, u->r);
		return true;
	case PD_zbw_r: case PD_zbd_r: case PD_zwd_r: case PD_sbw_r: case PD_sbd_r: case PD_swd_r:
	case PD_zbw_m: case PD_zbd_m: case PD_zwd_m: case PD_sbw_m: case PD_sbd_m: case PD_swd_m: {
		const bool sx = hi >= PD_sbw_r, mem = (hi - (sx ? PD_sbw_r : PD_zbw_r)) & 1;
		const int n = (hi - (sx ? PD_sbw_r : PD_zbw_r)) >> 1;   /* 0 bw, 1 bd, 2 wd */
		const int from = n == 2 ? 2 : 1, to = n == 0 ? 2 : 4;
		if (mem) { jit_mem(c, u, R_A1, from, false); jit_ld_mem(c, R_T0, from, R_A1, sx); }
		else jit_ld_reg(c, R_T0, from, u->rm, sx);
		jit_st_reg(c, R_T0, to, u->r);
		return true;
	}
	case PD_jmp16: case PD_jmp32:
		jit_jump_rel(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->i);
		c->dead = true;
		return true;
	case PD_call16: case PD_call32: {
		const int sz = hi == PD_call16 ? 2 : 4;
		jit_stack(c, R_A1, -sz, sz, true, R_A2);
		jit_li(jb, R_T0, (u32) (uintptr_t) (bk->host + u[1].ip));
		SUB(R_T0, R_T0, R_S8);                   /* the return address: the next instruction's eip */
		jit_set_sp(c, R_A2);
		jit_st_mem(c, R_T0, sz, R_A1);
		jit_jump_rel(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->i);
		c->dead = true;
		return true;
	}
	case PD_ret16: case PD_ret32: case PD_reti16: case PD_reti32: {
		const int sz = hi == PD_ret16 || hi == PD_reti16 ? 2 : 4;
		jit_stack(c, R_A1, 0, sz, false, R_A2);
		jit_ld_mem(c, R_T0, sz, R_A1, false);
		const int pop = sz + (hi == PD_reti16 || hi == PD_reti32 ? (u16) u->i : 0);
		if (pop < 2048) ADDI(R_A2, R_A2, pop);
		else { jit_li(jb, R_T1, pop); ADD(R_A2, R_A2, R_T1); }
		jit_set_sp(c, R_A2);
		ADD(R_A3, R_T0, R_S8);                   /* ipd + the eip popped */
		jit_jump(c, k + 1, &u->link);
		c->dead = true;
		return true;
	}
	}
	if (hi >= PD_shl_rib && hi <= PD_ror_mcd) {
		const int n = hi - PD_shl_rib, f = n % 12 / 3;
		return jit_shift(c, u, n / 12, f >= 2, f & 1, 1 << (n % 3));
	}
	/* NOT NEG */
	if (hi >= PD_not_rb && hi <= PD_neg_md) {
		const int g = (hi - PD_not_rb) / 3, sz = 1 << ((hi - PD_not_rb) % 3);
		const bool mem = g & 1, neg = g >= 2;
		jit_ld_rm(c, u, mem, R_T0, sz, true, true);
		if (!neg) {
			XORI(R_T2, R_T0, -1);
		} else {
			SW(R_T0, R_S0, OFF(cc.src1));
			SUB(R_T2, R_ZERO, R_T0);
			jit_sext(c, R_T2, sz);
			SW(R_T2, R_S0, OFF(cc.dst));
			jit_cc(c, CC_NEG8 + (sz == 1 ? 0 : sz == 2 ? 1 : 2), CF | PF | AF | ZF | SF | OF);
			c->ks = KS_ZS;
		}
		jit_st_rm(c, u, mem, R_T2, sz);
		return true;
	}
	/* MUL IMUL (one operand: AL AX EAX by it) */
	if (hi >= PD_mul_rb && hi <= PD_imul_md) {
		const int g = (hi - PD_mul_rb) / 3, sz = 1 << ((hi - PD_mul_rb) % 3);
		const bool mem = g & 1, sgn = g >= 2;
		jit_ld_rm(c, u, mem, R_T1, sz, sgn, false);
		jit_ld_reg(c, R_T0, sz, 0, sgn);
		SW(R_T0, R_S0, OFF(cc.src1));
		SW(R_T1, R_S0, OFF(cc.src2));
		MUL(R_T2, R_T0, R_T1);
		if (sz == 1 && !sgn) jit_sext(c, R_T2, 2);
		SW(R_T2, R_S0, OFF(cc.dst));
		if (sz == 4) {
			if (sgn) MULH(R_T3, R_T0, R_T1); else MULHU(R_T3, R_T0, R_T1);
			SW(R_T3, R_S0, OFF(cc.dst2));
		}
		jit_cc(c, (sgn ? CC_IMUL8 : CC_MUL8) + (sz == 1 ? 0 : sz == 2 ? 1 : 2), CF | PF | AF | ZF | SF | OF);
		c->ks = KS_ZS;
		if (sz == 1) {
			jit_st_reg(c, R_T2, 2, 0);
		} else if (sz == 2) {
			jit_st_reg(c, R_T2, 2, 0);
			SRLI(R_T3, R_T2, 16);
			jit_st_reg(c, R_T3, 2, 2);
		} else {
			jit_st_reg(c, R_T2, 4, 0);
			jit_st_reg(c, R_T3, 4, 2);
		}
		return true;
	}
	/* XCHG */
	if (hi >= PD_xchg_rrb && hi <= PD_xchg_mrd) {
		const int sz = 1 << ((hi - PD_xchg_rrb) % 3);
		if (hi <= PD_xchg_rrd) {
			jit_ld_reg(c, R_T0, sz, u->rm, false);
			jit_ld_reg(c, R_T1, sz, u->r, false);
			jit_st_reg(c, R_T0, sz, u->r);
			jit_st_reg(c, R_T1, sz, u->rm);
		} else {
			jit_mem(c, u, R_A2, sz, true);
			jit_ld_mem(c, R_T0, sz, R_A2, false);
			jit_ld_reg(c, R_T1, sz, u->r, false);
			jit_st_reg(c, R_T0, sz, u->r);
			jit_st_mem(c, R_T1, sz, R_A2);
		}
		return true;
	}
	switch (hi) {
	case PD_imul2_rw: case PD_imul2_rd: case PD_imul2_mw: case PD_imul2_md:
	case PD_imul3_rw: case PD_imul3_rd: case PD_imul3_mw: case PD_imul3_md: {
		const bool three = hi >= PD_imul3_rw;
		const int n = hi - (three ? PD_imul3_rw : PD_imul2_rw), sz = n & 1 ? 4 : 2;
		const bool mem = n >= 2;
		if (!three) {
			jit_ld_rm(c, u, mem, R_T1, sz, true, false);
			jit_ld_reg(c, R_T0, sz, u->r, true);
		} else {
			jit_ld_rm(c, u, mem, R_T0, sz, true, false);
			jit_li(jb, R_T1, sz == 2 ? (u32) (s32) (s16) u->i : u->i);
		}
		SW(R_T0, R_S0, OFF(cc.src1));
		SW(R_T1, R_S0, OFF(cc.src2));
		MUL(R_T2, R_T0, R_T1);
		SW(R_T2, R_S0, OFF(cc.dst));
		if (sz == 4) { MULH(R_T3, R_T0, R_T1); SW(R_T3, R_S0, OFF(cc.dst2)); }
		jit_cc(c, sz == 2 ? CC_IMUL16 : CC_IMUL32, CF | PF | AF | ZF | SF | OF);
		c->ks = KS_ZS;
		jit_st_reg(c, R_T2, sz, u->r);
		return true;
	}
	case PD_setcc_r: case PD_setcc_m:
		jit_cond(c, u->i & 15);                 /* t0: 0 or 1 (before the access: the helper takes a2) */
		if (hi == PD_setcc_r) jit_st_reg(c, R_T0, 1, u->rm);
		else { jit_mem(c, u, R_A2, 1, true); SB(R_T0, R_A2, 0); }
		return true;
	case PD_clc: case PD_stc:
		jit_mask_clear(c, CF);
		LW(R_T0, R_S0, OFF(flags));
		if (hi == PD_clc) ANDI(R_T0, R_T0, ~CF); else ORI(R_T0, R_T0, CF);
		SW(R_T0, R_S0, OFF(flags));
		return true;
	case PD_cmc:
		jit_carry(c, R_A5);
		jit_mask_clear(c, CF);
		XORI(R_A5, R_A5, 1);
		jit_set_flag(c, R_A5, CF);
		return true;
	case PD_cld: case PD_std:
		LW(R_T0, R_S0, OFF(flags));
		if (hi == PD_cld) ANDI(R_T0, R_T0, ~DF); else ORI(R_T0, R_T0, DF);
		SW(R_T0, R_S0, OFF(flags));
		return true;
	case PD_cbw: LB(R_T0, R_S0, jit_reg_off(1, 0)); jit_st_reg(c, R_T0, 2, 0); return true;
	case PD_cwde: LH(R_T0, R_S0, jit_reg_off(2, 0)); jit_st_reg(c, R_T0, 4, 0); return true;
	case PD_cwd: LH(R_T0, R_S0, jit_reg_off(2, 0)); SRAI(R_T0, R_T0, 31); jit_st_reg(c, R_T0, 2, 2); return true;
	case PD_cdq: LW(R_T0, R_S0, jit_reg_off(4, 0)); SRAI(R_T0, R_T0, 31); jit_st_reg(c, R_T0, 4, 2); return true;
	case PD_leavew: case PD_leaved: {
		/* ESP := EBP + size, EBP := [SS:EBP] */
		const int sz = hi == PD_leavew ? 2 : 4;
		LW(R_A3, R_S0, jit_reg_off(4, 5));
		if (c->sp_mask != 0xffffffffu) { SLLI(R_T0, R_A3, 16); SRLI(R_T0, R_T0, 16); }
		else MV(R_T0, R_A3);
		jit_ptr(c, R_A1, SEG_SS, R_T0, sz, false);
		jit_ld_mem(c, R_T1, sz, R_A1, false);
		ADDI(R_T2, R_A3, sz);
		jit_set_sp(c, R_T2);
		jit_st_reg(c, R_T1, sz, 5);
		return true;
	}
	case PD_push_mw: case PD_push_md: {
		const int sz = hi == PD_push_mw ? 2 : 4;
		jit_mem(c, u, R_A1, sz, false);
		jit_ld_mem(c, R_A4, sz, R_A1, false);
		jit_stack(c, R_A1, -sz, sz, true, R_A2);
		jit_set_sp(c, R_A2);
		jit_st_mem(c, R_A4, sz, R_A1);
		return true;
	}
	case PD_loop16: case PD_loop32: case PD_loope16: case PD_loope32: case PD_loopne16: case PD_loopne32:
	case PD_jcxz16: case PD_jcxz32: {
		const bool w = hi == PD_loop16 || hi == PD_loope16 || hi == PD_loopne16 || hi == PD_jcxz16;
		const int sz = w ? 2 : 4;
		struct jit_fixes f = { .n = 0 };
		if (hi == PD_loope16 || hi == PD_loope32 || hi == PD_loopne16 || hi == PD_loopne32) {
			jit_cond(c, 4);                     /* ZF (first: the helper) */
			MV(R_A5, R_T0);
		}
		jit_ld_reg(c, R_T1, sz, 1, false);
		if (hi != PD_jcxz16 && hi != PD_jcxz32) {
			ADDI(R_T1, R_T1, -1);
			jit_st_reg(c, R_T1, sz, 1);
			if (w) { SLLI(R_T1, R_T1, 16); SRLI(R_T1, R_T1, 16); }
			jfix_branch(jb, &f, BEQ, R_T1, R_ZERO);   /* the count 0: on */
			if (hi == PD_loope16 || hi == PD_loope32) jfix_branch(jb, &f, BEQ, R_A5, R_ZERO);
			if (hi == PD_loopne16 || hi == PD_loopne32) jfix_branch(jb, &f, BNE, R_A5, R_ZERO);
		} else {
			jfix_branch(jb, &f, BNE, R_T1, R_ZERO);
		}
		jit_jump_rel(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->i);
		jfix_bind(jb, &f);
		return true;
	}
	case PD_jmpi_rw: case PD_jmpi_rd: case PD_jmpi_mw: case PD_jmpi_md:
	case PD_calli_rw: case PD_calli_rd: case PD_calli_mw: case PD_calli_md: {
		const bool call = hi >= PD_calli_rw;
		const int n = hi - (call ? PD_calli_rw : PD_jmpi_rw), sz = n & 1 ? 4 : 2;
		/* a4: the target's eip */
		if (n >= 2) { jit_mem(c, u, R_A1, sz, false); jit_ld_mem(c, R_A4, sz, R_A1, false); }
		else jit_ld_reg(c, R_A4, sz, u->rm, false);
		if (call) {
			jit_stack(c, R_A1, -sz, sz, true, R_A2);
			jit_li(jb, R_T0, (u32) (uintptr_t) (bk->host + u[1].ip));
			SUB(R_T0, R_T0, R_S8);
			jit_set_sp(c, R_A2);
			jit_st_mem(c, R_T0, sz, R_A1);
		}
		ADD(R_A3, R_A4, R_S8);
		jit_jump(c, k + 1, &u->link);
		c->dead = true;
		return true;
	}
	}
	if (hi >= PD_j16_0 && hi <= PD_j32_f) {
		/* Jcc: on if not taken, else the jump */
		struct jit_fixes f = { .n = 0 };
		jit_cond(c, (hi - PD_j16_0) & 15);
		jfix_branch(jb, &f, BEQ, R_T0, R_ZERO);
		jit_jump_rel(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->i);
		jfix_bind(jb, &f);
		return true;
	}
	return false;
}

/* compile bk's uops (from the first, as far as known ones go): bk->jit, or bk->jit_done if not worth it */
static void jit_compile(CPUI386 *cpu, struct pd_block *bk, uword sp_mask, uintptr_t ipd, bool flat)
{
	const int sp16 = sp_mask != 0xffffffffu;
	bk->jit_done |= 1 << sp16;
	if (jit_failed) return;
	if (!jit_code) {
		jit_code = jit_code_alloc(JIT_CODE_SIZE);
		if (!jit_code) { jit_failed = true; return; }
		/* the shared exit: the steps left, the frame's registers back, a0 as set; the shared jumps */
		struct jit_buf eb = { jit_code, jit_code + 512, false }, *jb = &eb;
		SW(R_S6, R_S5, RUN(steps));
		for (int r = 0; r < 13; r++) LW(r == 0 ? R_RA : r <= 2 ? R_S0 + r - 1 : R_S2 + r - 3, R_SP, 60 - 4 * r);
		ADDI(R_SP, R_SP, 64);
		JALR(R_ZERO, R_RA, 0);
		jit_exit = jit_code;
		/* the shared entry: the frame, the pointers the code keeps, then the block's code (a2) */
		jit_entry = jb->p;
		ADDI(R_SP, R_SP, -64);
		for (int r = 0; r < 13; r++) SW(r == 0 ? R_RA : r <= 2 ? R_S0 + r - 1 : R_S2 + r - 3, R_SP, 60 - 4 * r);
		MV(R_S0, R_A0);
		MV(R_S5, R_A1);
		jit_lw_abs(jb, R_S1, &ftlb);
		LW(R_S2, R_S0, OFF(phys_mem));
		jit_lw_abs(jb, R_S3, &pd_codeln);
		jit_lw_abs(jb, R_S4, &pd_ram);
		LW(R_S6, R_S5, RUN(steps));
		LW(R_S7, R_S5, RUN(ep));
		LW(R_S8, R_S5, RUN(ipd));
		LW(R_S9, R_S5, RUN(nullsegs));
		LW(R_S10, R_S5, RUN(win_lo));
		LW(R_S11, R_S5, RUN(win_len));
		JALR(R_ZERO, R_A2, 0);
		for (int k16 = 0; k16 < 2; k16++)
			for (int s16 = 0; s16 < 2; s16++) jit_slow[k16][s16] = jit_slow_stub(jb, k16, s16);
		if (eb.full) { jit_failed = true; return; }
		jit_code_sync(jit_code, (eb.p - jit_code) * 4);
		jit_first = jit_free = eb.p;
	}
	if (jit_free + JIT_BLOCK_MOST / 4 > jit_code + JIT_CODE_SIZE / 4) {
		/* full: all code goes (the shared parts stay); pd_ep too (a block's code is current while its ep is) */
		jit_free = jit_first;
		jit_gen++;
		pd_ep++;
		jit_st.flushes++;
		bk->jit_gen = jit_gen;
		bk->jit_done = 1 << sp16;
		bk->jit_segs = 0;
	}
	struct jit_ctx c = { .b = { jit_free, jit_free + JIT_BLOCK_MOST / 4, false }, .cpu = cpu, .bk = bk,
			     .start = jit_free, .ipd = ipd, .flat = flat, .sp16 = sp16, .sp_mask = sp_mask, .ks = KS_NONE,
			     .cc_op = -1, .cc_mask = -1 };
	struct jit_buf *jb = &c.b;
	int k, done = 0;
	for (k = 0; k < bk->n && !jb->full && !c.dead; k++) {
		const struct pd_uop *u = &bk->u[k];
		c.k = k;
		u32 *mark = jb->p;
		const struct jit_ctx keep = c;
		if (!jit_uop(&c, u, jit_index(u->h))) {
			c = keep;
			jb->p = mark;
			break;
		}
		done = k + 1;
		/* (the cold parts before their branches would be too far) */
		const u32 *oldest = c.ncold ? c.cold[0].br : NULL;
		if (c.nx && (!oldest || c.xbr[0].br < oldest)) oldest = c.xbr[0].br;
		if (c.nj && (!oldest || c.jbr[0].br < oldest)) oldest = c.jbr[0].br;
		if (oldest && (uintptr_t) jb->p - (uintptr_t) oldest > 1024) jit_cold_flush(&c, !c.dead);
	}
	if (done < 2 || jb->full) return;   /* (too little for a call to be worth it) */
	if (!c.dead) {
		c.k = k;
		jit_exit_k(&c, k);
	}
	jit_cold_flush(&c, false);
	if (jb->full) return;
	const size_t bytes = (jb->p - jit_free) * 4;
	jit_code_sync(jit_free, bytes);
	bk->jit[sp16] = jit_free;
	jit_st.blocks++;
	jit_st.uops += done;
	jit_st.bytes += bytes;
	bk->jit_segs |= c.segs;
	bk->jit_gen = jit_gen;
	jit_free = jb->p;
}

#ifdef JIT_EXIT_STATS
unsigned long jit_exit_uop[PD_N], jit_exit_steps, jit_exit_jump, jit_exit_why[9];
const int jit_pd_n = PD_N;
#endif

/* at a block's start: its code runs, if it has some (or is due some). r: what it leaves (struct jit_run); the
 * result as the code's (k >= 0: on from uop k of r->bk; k < 0: the jump to r->pc by r->lk) */
static inline int jit_enter(CPUI386 *cpu, struct pd_block *bk, struct jit_run *r)
{
	const int sp16 = r->sp_mask0 != 0xffffffffu;
	/* (the segments' bases don't change while the code runs: it loads none) */
	if (cpu->seg[SEG_ES].base | cpu->seg[SEG_SS].base | cpu->seg[SEG_DS].base) r->nullsegs |= JIT_FLAT;
	if (bk->jit_gen != jit_gen) {
		bk->jit[0] = bk->jit[1] = NULL;
		bk->jit_gen = jit_gen;
		bk->jit_hits = 0;
		bk->jit_done = 0;
		bk->jit_segs = 0;
	}
	if (!bk->jit[sp16]) {
		if ((bk->jit_done >> sp16 & 1) || ++bk->jit_hits < JIT_HOT) return 0;
		jit_compile(cpu, bk, r->sp_mask0, r->ipd, !(r->nullsegs & JIT_FLAT));
		if (!bk->jit[sp16]) return 0;
	}
	if (r->nullsegs & bk->jit_segs) return 0;
	const int steps = r->steps;
	r->ep = pd_ep;
	const int k = ((int (*)(CPUI386 *, struct jit_run *, void *)) jit_entry)(cpu, r, bk->jit[sp16]);
	jit_st.calls++;
	jit_st.ran += steps - r->steps + (k > 0 ? k : 0);
#ifdef JIT_EXIT_STATS
	/* why the code returned: the uop it stopped before (k >= 0), or a jump it didn't follow */
	if (k >= 0) jit_exit_uop[jit_index(r->bk->u[k].h)]++;
	else if (r->steps < 0) jit_exit_steps++;
	else {
		jit_exit_jump++;
		const struct pd_block *t = *r->lk;
		const uintptr_t off = (uintptr_t) r->pc - (uintptr_t) r->win_lo;
		int why = !t ? 0 : t->host != r->pc ? 1 : off >= r->win_len ? 2 : t->code16 != r->bk->code16 ? 3 :
			off + t->span >= r->win_len ? 4 : t->ep != pd_ep ? 5 : t->jit_gen != jit_gen ? 6 :
			!t->jit[sp16] ? 7 : 8;
		jit_exit_why[why]++;
	}
#endif
	return k;
}
