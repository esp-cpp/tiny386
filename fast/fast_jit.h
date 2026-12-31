/*
 * A recompiler for pre-decoded blocks (fast_pd.h) on RV32 hosts (FAST_JIT, with FAST_PD).
 *
 * A block that has run JIT_HOT times gets its uops compiled into RISC-V code, as far as the uops it knows go
 * (moved to the tenured blocks first: fast_pd.h's pd_tenure).
 * fast_exec calls the code at a block's start (pd_start, jit_enter). The code runs the block's uops, and at
 * its jumps (a Jcc taken, JMP, CALL, RET, the block's end) it goes on into the next block's code itself when
 * fast_exec would run that block next and it has code: the block the jump's link slot has, in the code
 * window, unchanged since checked (ep), with steps left. It returns to fast_exec:
 *  - before an uop it doesn't do (k >= 0: the handlers run the block on from uop k): one it doesn't know,
 *    an access the TLB doesn't have, an access to MMIO or a store to a line with blocks' code (the handler
 *    does it, and what tiny386 does about it);
 *  - after a jump it doesn't follow (k < 0: fast_exec goes to pd_go with the jump's target and link slot).
 *
 * While the code runs, the guest's registers are in host registers, and the lazy flags of the last uop that
 * set them may be too (pending: CPUI386's cc not yet stored); both go back to CPUI386 when the code returns
 * (the flags also before a jump and before a helper, which reads them there). An uop's accesses are all
 * checked before it changes anything, so the state at an exit is the one before the uop.
 *
 * Registers: s0 cpu, s1 the TLB (ftlb), s5 the run (struct jit_run: its bk the block running), s6 steps left
 * at the block's start, s7 pd_ep, s8 ipd, s9 the null segments; the guest's EAX ECX EDX EBX ESP in s2 s3 s4
 * s10 s11, EBP ESI EDI in ra a6 a7 (kept over helpers); pending flags src1 src2 dst in a5 a4 a3; t0-t6,
 * a0-a2 scratch. Helpers (C) get a0 = cpu.
 *
 * JIT_ASYNC: the code is made by another thread, on another CPU (fast_jit_async.h), which the platform provides: it calls
 * jit_worker() until that is false, waits a little and calls it again; not before or after the CPU's life.
 *
 * The platform provides the memory: jit_code_alloc(&bytes) (writable and executable at the same address, or
 * NULL: no recompiler; asked for JIT_CODE_SIZE bytes, it may give less and says how many) and
 * jit_code_sync(code, bytes) after writing code there.
 */

#include <stddef.h>

void *jit_code_alloc(size_t *bytes);
void jit_code_sync(void *code, size_t bytes);

#ifndef JIT_HOT
#define JIT_HOT 8                  /* runs of a block before it is compiled */
#endif
#ifndef JIT_CODE_SIZE
#define JIT_CODE_SIZE (512 << 10)  /* memory for code asked for (jit_code_alloc: jit_code_bytes): a ring (jit_room) */
#endif
#define JIT_CODE_MOST (1 << 20)    /* at most: all code jumps to the shared parts at its start with jal (1 MB away) */
#if JIT_CODE_SIZE > JIT_CODE_MOST
#error "JIT_CODE_SIZE: jal reaches 1 MB"
#endif
#ifndef JIT_BLOCK_MOST
#define JIT_BLOCK_MOST (16 << 10)  /* code for one block at most */
#endif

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

typedef u16 jcode;             /* the code: instructions of 2 or 4 bytes (je) */
static jcode *jit_code, *jit_free, *jit_exit;   /* the code, its free part, the shared exit */
static size_t jit_code_bytes;                 /* the code's memory (jit_code_alloc's) */
static jcode *jit_slow[2][2];   /* the shared jumps (jit_slow_stub), by code16 and a 16-bit stack */
/* the shared exits that store pending flags first (jit_exit_x), by what they store */
static struct { jcode *code; u16 op, mask; u8 has; } jit_pfexit[24];
static jcode *jit_pfcode[25];   /* (their code, from 1: jit_access_fail_stub's) */
static jcode *jit_access_fail;
static jcode *jit_fill;         /* the shared call for a page that isn't in the TLB (jit_fill_stub) */
static int jit_npfexit;
static jcode *jit_first;        /* the first block's code (after the shared parts) */
static jcode *jit_clear;        /* the code from jit_free to here is free (jit_room) */
static jcode *jit_entry;        /* the shared entry (jit_enter's call: the frame, the registers, the block's code) */
static jcode *jit_access[2][4]; /* the shared TLB lookups (jit_access_stub), by store and size 1 2 4 8 */
/* jit_gen (fast_pd.h): +1 when all blocks go (pd_flush); a block's code is valid while its jit_gen is it */
static bool jit_failed;

/* counts, for measuring (jit_stats()) */
struct jit_stats {
	unsigned long blocks, uops, bytes;   /* compiled */
	unsigned long calls, ran;            /* the code run from fast_exec, the uops it ran */
	unsigned long flushes;
	unsigned long pd_flushes;            /* the pre-decoded blocks' (fast_pd.h's pd_flush, after the first) */
};
static struct jit_stats jit_st;
const struct jit_stats *jit_stats(void) { jit_st.pd_flushes = pd_gen ? pd_gen - 1 : 0; return &jit_st; }
u32 *jit_dump_end(void) { return (u32 *) (((uintptr_t) jit_free + 3) & ~(uintptr_t) 3); }

/* ---- RV32 encoding */
enum { R_ZERO = 0, R_RA = 1, R_SP = 2, R_T0 = 5, R_T1 = 6, R_T2 = 7, R_S0 = 8, R_S1 = 9, R_A0 = 10, R_A1 = 11,
       R_A2 = 12, R_A3 = 13, R_A4 = 14, R_A5 = 15, R_A6 = 16, R_A7 = 17, R_S2 = 18, R_S3 = 19, R_S4 = 20, R_S5 = 21, R_S6 = 22,
       R_S7 = 23, R_S8 = 24, R_S9 = 25, R_S10 = 26, R_S11 = 27, R_T3 = 28, R_T4 = 29, R_T5 = 30, R_T6 = 31 };

struct jit_buf {
	jcode *p, *end;
	bool full;
};

/* The 2-byte form (RVC) of an instruction, 0 without one. Most of the time goes into waiting for memory, and the
 * blocks' code was larger than its memory: Windows 95's was compiled again and again. (Branches and JAL have
 * none here: their offsets are written later, jpatch.) */
#ifndef JIT_RVC
#define JIT_RVC 1
#endif
static u32 rvc(u32 i)
{
	const u32 rd = i >> 7 & 31, f3 = i >> 12 & 7, a = i >> 15 & 31, b = i >> 20 & 31, f7 = i >> 25;
	const s32 imm = (s32) i >> 20;
	const bool i6 = imm >= -32 && imm < 32;
	const u32 ci = ((u32) imm >> 5 & 1) << 12 | rd << 7 | ((u32) imm & 31) << 2;   /* CI: imm[5] rd imm[4:0] */
#define RVC_R(r) ((r) >= 8 && (r) < 16)      /* x8 .. x15: a 3-bit register */
	switch (i & 0x7f) {
	case 0x13:
		if (!rd) return 0;
		switch (f3) {
		case 0:
			if (!a) return i6 ? 0x4001 | ci : 0;                               /* c.li */
			if (!imm) return 0x8002 | rd << 7 | a << 2;                        /* c.mv */
			if (rd == a && i6) return 0x0001 | ci;                             /* c.addi */
			if (rd == 2 && a == 2 && !(imm & 15) && imm >= -512 && imm < 512)  /* c.addi16sp */
				return 0x6101 | ((u32) imm >> 9 & 1) << 12 | ((u32) imm >> 4 & 1) << 6 | ((u32) imm >> 6 & 1) << 5 |
				       ((u32) imm >> 7 & 3) << 3 | ((u32) imm >> 5 & 1) << 2;
			return 0;
		case 1: return rd == a && !f7 && b ? 0x0002 | rd << 7 | b << 2 : 0;    /* c.slli */
		case 5: return rd == a && RVC_R(rd) && b && !(f7 & 0x5f) ?             /* c.srli, c.srai */
				0x8001 | (f7 >> 5) << 10 | (rd - 8) << 7 | b << 2 : 0;
		case 7: return rd == a && RVC_R(rd) && i6 ?                            /* c.andi */
				0x8801 | ((u32) imm >> 5 & 1) << 12 | (rd - 8) << 7 | ((u32) imm & 31) << 2 : 0;
		}
		return 0;
	case 0x37: {                                                                    /* c.lui */
		const s32 hi = (s32) i >> 12;
		return rd && rd != 2 && hi && hi >= -32 && hi < 32 ?
			0x6001 | ((u32) hi >> 5 & 1) << 12 | rd << 7 | ((u32) hi & 31) << 2 : 0;
	}
	case 0x33: {
		if (f3 == 0 && !f7) {                                                   /* c.add, c.mv */
			if (!rd || !a || !b) return 0;
			return rd == a ? 0x9002 | rd << 7 | b << 2 : rd == b ? 0x9002 | rd << 7 | a << 2 : 0;
		}
		const u32 op = f3 == 0 && f7 == 0x20 ? 0x8c01 : f7 ? 0 : f3 == 4 ? 0x8c21 : f3 == 6 ? 0x8c41 : f3 == 7 ? 0x8c61 : 0;
		if (!op || !RVC_R(rd) || !RVC_R(a) || !RVC_R(b)) return 0;              /* c.sub, c.xor, c.or, c.and */
		if (rd == a) return op | (rd - 8) << 7 | (b - 8) << 2;
		return rd == b && op != 0x8c01 ? op | (rd - 8) << 7 | (a - 8) << 2 : 0;
	}
	case 0x03:
		if (f3 != 2 || imm < 0 || imm & 3 || !rd) return 0;
		if (a == 2) return imm < 256 ? 0x4002 | ((u32) imm >> 5 & 1) << 12 | rd << 7 | ((u32) imm >> 2 & 7) << 4 |
						((u32) imm >> 6 & 3) << 2 : 0;                              /* c.lwsp */
		return imm < 128 && RVC_R(rd) && RVC_R(a) ? 0x4000 | ((u32) imm >> 3 & 7) << 10 | (a - 8) << 7 |
			((u32) imm >> 2 & 1) << 6 | ((u32) imm >> 6 & 1) << 5 | (rd - 8) << 2 : 0;      /* c.lw */
	case 0x23: {
		const s32 o = (s32) (i & 0xfe000000u) >> 20 | (s32) rd;
		if (f3 != 2 || o < 0 || o & 3) return 0;
		if (a == 2) return o < 256 ? 0xc002 | ((u32) o >> 2 & 15) << 9 | ((u32) o >> 6 & 3) << 7 | b << 2 : 0;   /* c.swsp */
		return o < 128 && RVC_R(b) && RVC_R(a) ? 0xc000 | ((u32) o >> 3 & 7) << 10 | (a - 8) << 7 |
			((u32) o >> 2 & 1) << 6 | ((u32) o >> 6 & 1) << 5 | (b - 8) << 2 : 0;           /* c.sw */
	}
	case 0x67: return !f3 && !imm && a && rd < 2 ? (rd ? 0x9002 : 0x8002) | a << 7 : 0;    /* c.jr, c.jalr */
	}
	return 0;
#undef RVC_R
}

/* (a 4-byte instruction needn't start at a multiple of 4) */
static inline void jpatch(jcode *at, u32 ins)
{
	at[0] = (jcode) ins;
	at[1] = (jcode) (ins >> 16);
}

static __attribute__((__noinline__)) void je(struct jit_buf *b, u32 ins)
{
	const u32 c = JIT_RVC ? rvc(ins) : 0;
	if (b->end - b->p < 2) {
		b->full = true;
	} else if (c) {
		*b->p++ = (jcode) c;
	} else {
		jpatch(b->p, ins);
		b->p += 2;
	}
}

#define RV_R(f7, rs2, rs1, f3, rd, op) ((u32) (f7) << 25 | (u32) (rs2) << 20 | (u32) (rs1) << 15 | (u32) (f3) << 12 | \
					 (u32) (rd) << 7 | (op))
/* an I or S instruction's immediate: 12 bits, signed. One that doesn't fit would be cut (ANDI x, 0xfff is
 * ANDI x, -1): the code it's in is dropped instead (jit_imm_bad: jit_compile, jit_shared); -DJIT_CHECK_IMM (the
 * rv32bench builds) asserts */
static bool jit_imm_bad;
static inline u32 rv_imm12(s32 imm)
{
	if (imm < -2048 || imm > 2047) {
		jit_imm_bad = true;
#ifdef JIT_CHECK_IMM
		assert(!"a 12-bit immediate out of range");
#endif
	}
	return (u32) imm & 0xfff;
}
#define RV_I(imm, rs1, f3, rd, op) (rv_imm12((s32) (imm)) << 20 | (u32) (rs1) << 15 | (u32) (f3) << 12 | \
				    (u32) (rd) << 7 | (op))
#define RV_S(imm, rs2, rs1, f3, op) (((rv_imm12((s32) (imm)) >> 5) & 0x7f) << 25 | (u32) (rs2) << 20 | \
				     (u32) (rs1) << 15 | (u32) (f3) << 12 | (rv_imm12((s32) (imm)) & 0x1f) << 7 | (op))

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
#define REMU(d, a, b) je(jb, RV_R(0x01, b, a, 7, d, 0x33))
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
	jcode *at[JIT_FIX_MOST];
	u8 f3[JIT_FIX_MOST], a[JIT_FIX_MOST], b[JIT_FIX_MOST];
	int n;
};
static void jfix_branch(struct jit_buf *jb, struct jit_fixes *f, int f3, int a, int b)
{
	if (f->n < JIT_FIX_MOST && jb->end - jb->p >= 2) {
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
		else jpatch(f->at[i], rv_b(f->f3[i], f->a[i], f->b[i], off));
	}
	f->n = 0;
}

/* ---- the frame (96 bytes): ra, s0-s11; below them room for what the code keeps over a call */
#define JF_SIZE 96
#define JF_RA 92
#define JF_S(i) (88 - 4 * (i))        /* s0 .. s11 */
#define JF_A3 0                        /* (the shared jump: its target, its slot; the guest's ra a6 a7) */
#define JF_A1 4
#define JF_KEEP 8
#define JF_TMP 20                      /* (a value kept over a helper) */
static const u8 jit_sreg[12] = { R_S0, R_S1, R_S2, R_S3, R_S4, R_S5, R_S6, R_S7, R_S8, R_S9, R_S10, R_S11 };

/* the guest's registers: EAX ECX EDX EBX ESP EBP ESI EDI */
static const u8 jit_greg[8] = { R_S2, R_S3, R_S4, R_S10, R_S11, R_RA, R_A6, R_A7 };
#define G(r) (jit_greg[(r) & 7])
/* the pending flags */
#define P_SRC1 R_A5
#define P_SRC2 R_A4
#define P_DST R_A3
enum { PF_SRC1 = 1, PF_SRC2 = 2, PF_DST = 4 };
struct jit_pf {
	bool on;               /* the last flags are in a5 a4 a3 (has: which of src1 src2 dst), op and mask, not in cc */
	u8 has;
	int op, mask;
};

/* the state of the flags at an exit's point (the exit stores pending ones) */
struct jit_xstate {
	struct jit_pf pf;
	int cc_op, cc_mask;    /* what cc has */
	u8 k;
};

/* ---- what is compiled: the block, the uop, the state the code has left */
struct jit_ctx {
	struct jit_buf b;
	CPUI386 *cpu;
	struct pd_block *bk;
	jcode *start;          /* the block's code */
	uintptr_t moved;       /* the block itself - bk, when that is a copy: its link slots are there */
	uintptr_t ipd;         /* ipd when compiled (16-bit code's jumps: their targets for it) */
	bool flat;             /* ES SS DS based at 0 when compiled: their accesses without the base (JIT_FLAT) */
	int sp16;              /* compiled for a 16-bit stack */
	int k;                 /* the uop's index: an exit before it returns k */
	uword sp_mask;
	unsigned segs;         /* segments the code reads through */
	bool dead;             /* after a JMP, CALL, RET: nothing more */
	/* the lazy flags the code left: their kind (whose conditions it knows), where they are */
	enum { KS_NONE, KS_SUB, KS_ADD, KS_LOGIC, KS_INCDEC, KS_ZS } ks;   /* KS_ZS: only ZF, SF known (dst) */
	struct jit_pf pf;      /* pending in registers */
	int cc_op;             /* cc.op and cc.mask in CPUI386 (-1: unknown) */
	int cc_mask;
	/* out of the way, after the block's code (jit_cold_flush): the exits (a branch to the one for the uop and
	 * flags), the jumps' shared part (li, la, jal) */
#define JIT_COLD_MOST 96
	struct { jcode *br; u8 f3, a, b; struct jit_xstate x; } xbr[JIT_COLD_MOST];
	int nx;
	struct { jcode *br; u8 f3, a, b, item; } jbr[JIT_COLD_MOST];
	int nj;
	struct { const u8 *t; struct pd_block *const *lk; } jitem[PD_MAX];
	int nji;
	struct jit_fixes head; /* jit_link_head's branches */
};

/* ---- the lazy flags */
#define OFF(f) ((int) offsetof(CPUI386, f))

/* cc.op := op, cc.mask := mask (-1: as they are); a word for both (op, mask: its halves) when both change */
static void jit_cc_store(struct jit_ctx *c, int op, int mask, int op_all, int mask_all)
{
	struct jit_buf *jb = &c->b;
	_Static_assert(offsetof(CPUI386, cc.mask) == offsetof(CPUI386, cc.op) + 2, "cc.op, cc.mask: one word");
	if (op >= 0 && mask >= 0) {
		jit_li(jb, R_T6, (u32) op | (u32) mask << 16);
		SW(R_T6, R_S0, OFF(cc.op));
	} else if (op >= 0) {
		jit_li(jb, R_T6, op);
		SH(R_T6, R_S0, OFF(cc.op));
	} else if (mask >= 0) {
		jit_li(jb, R_T6, mask);
		SH(R_T6, R_S0, OFF(cc.mask));
	}
	(void) op_all;
	(void) mask_all;
}

/* pending flags pf into CPUI386's cc (op and mask unless they are known there already) */
static void jit_store_pf(struct jit_ctx *c, const struct jit_pf *pf, int cc_op, int cc_mask)
{
	struct jit_buf *jb = &c->b;
	if (!pf->on) return;
	if (pf->has & PF_SRC1) SW(P_SRC1, R_S0, OFF(cc.src1));
	if (pf->has & PF_SRC2) SW(P_SRC2, R_S0, OFF(cc.src2));
	if (pf->has & PF_DST) SW(P_DST, R_S0, OFF(cc.dst));
	jit_cc_store(c, pf->op != cc_op ? pf->op : -1, pf->mask != cc_mask ? pf->mask : -1, pf->op, pf->mask);
}

/* the pending flags into cc: from here on they are there */
static void jit_flush(struct jit_ctx *c)
{
	if (!c->pf.on) return;
	jit_store_pf(c, &c->pf, c->cc_op, c->cc_mask);
	c->cc_op = c->pf.op;
	c->cc_mask = c->pf.mask;
	c->pf.on = false;
}

/* an uop's flags, pending: op, mask, the registers with them (has), their kind (all the flags the guest may
 * read: the ones before are no longer anyone's) */
static void jit_pend(struct jit_ctx *c, int op, int mask, int has, int ks)
{
	c->pf.on = true;
	c->pf.op = op;
	c->pf.mask = mask;
	c->pf.has = has;
	c->ks = ks;
}

/* the mask the flags have now (pending or in cc; -1 unknown) */
static inline int jit_mask_now(const struct jit_ctx *c) { return c->pf.on ? c->pf.mask : c->cc_mask; }

/* the state an exit at this point leaves the flags in */
static inline struct jit_xstate jit_xnow(const struct jit_ctx *c)
{
	struct jit_xstate x = { c->pf, c->cc_op, c->cc_mask, (u8) c->k };
	return x;
}

/* to the shared exit, a0 = k (the flags in cc already) */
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
	if (c->nx < JIT_COLD_MOST && jb->end - jb->p >= 2) {
		c->xbr[c->nx].br = jb->p;
		c->xbr[c->nx].f3 = f3;
		c->xbr[c->nx].a = a;
		c->xbr[c->nx].b = b;
		c->xbr[c->nx].x = jit_xnow(c);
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
	if (c->nj < JIT_COLD_MOST && jb->end - jb->p >= 2) {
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

/* call a C helper with a0 = cpu (args from a1; the result in a0): the pending flags into cc first, the guest's
 * registers in caller-saved ones kept over it */
static void jit_call(struct jit_ctx *c, const void *fn)
{
	struct jit_buf *jb = &c->b;
	jit_flush(c);
	SW(R_RA, R_SP, JF_KEEP);
	SW(R_A6, R_SP, JF_KEEP + 4);
	SW(R_A7, R_SP, JF_KEEP + 8);
	MV(R_A0, R_S0);
	jit_li(jb, R_T0, (u32) (uintptr_t) fn);
	JALR(R_RA, R_T0, 0);
	LW(R_RA, R_SP, JF_KEEP);
	LW(R_A6, R_SP, JF_KEEP + 4);
	LW(R_A7, R_SP, JF_KEEP + 8);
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
 * it, the flags in cc. On into the next block's code when fast_exec would run that block next (pd_go, pd_run,
 * jit_enter): the slot's block, or the hash's (jit_h_find), in the window, checked this epoch (ep: s7), no
 * null segment it reads through, with code; else back to fast_exec with the jump. (Code taken from its block
 * leaves its jit[] NULL: jit_room.) A jump out of the window with paging on (another page: Windows 95's calls
 * and returns, mostly) takes the target's page as the window, as fast_exec's refill would, when the TLB has it
 * for reads: a3 - s8 is its eip, the TLB gives its host address; the run's window and ipd (s8) are then the
 * page's (fast_exec takes them back from the run). */
static jcode *jit_slow_stub(struct jit_buf *jb, int code16, int sp16)
{
	jcode *const stub = jb->p;
	struct jit_fixes f = { .n = 0 }, nf = { .n = 0 }, xw = { .n = 0 };   /* f: to fast_exec; nf: to the lookup;
									       * xw: to another page */
	jfix_branch(jb, &f, BLT, R_S6, R_ZERO);              /* no steps left: pd_go stops there */
	LW(R_T3, R_S5, RUN(win_lo));
	LW(R_T4, R_S5, RUN(win_len));
	SUB(R_T1, R_A3, R_T3);
	jfix_branch(jb, &xw, BGEU, R_T1, R_T4);              /* outside the window */
	jcode *const inwin = jb->p;                            /* (another page's comes back here with t1, t4) */
	LW(R_T0, R_A1, 0);                                   /* t0: the block the jump went to last */
	jfix_branch(jb, &nf, BEQ, R_T0, R_ZERO);
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, host));
	jfix_branch(jb, &nf, BNE, R_T2, R_A3);
	jcode *const found = jb->p;                            /* (the lookup comes back here with t0, t1, t4) */
	LBU(R_T2, R_T0, (int) offsetof(struct pd_block, code16));
	if (code16) ADDI(R_T2, R_T2, -1);
	jfix_branch(jb, &f, BNE, R_T2, R_ZERO);
	LBU(R_T2, R_T0, (int) offsetof(struct pd_block, span));
	ADD(R_T2, R_T2, R_T1);
	jfix_branch(jb, &f, BGEU, R_T2, R_T4);               /* its last instruction past the window */
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, ep));
	jfix_branch(jb, &f, BNE, R_T2, R_S7);                /* to be checked (pd_run) */
	LBU(R_T2, R_T0, (int) offsetof(struct pd_block, jit_segs));
	AND(R_T2, R_T2, R_S9);
	jfix_branch(jb, &f, BNE, R_T2, R_ZERO);              /* a null segment it reads through */
	LW(R_T2, R_T0, (int) offsetof(struct pd_block, jit) + 4 * sp16);
	jfix_branch(jb, &f, BEQ, R_T2, R_ZERO);              /* no code (yet) */
	SW(R_T0, R_S5, RUN(bk));
	JALR(R_ZERO, R_T2, 0);
	/* the lookup (the jump's target and slot, the guest's caller-saved registers kept over the call) */
	jfix_bind(jb, &nf);
	SW(R_A3, R_SP, JF_A3);
	SW(R_A1, R_SP, JF_A1);
	SW(R_RA, R_SP, JF_KEEP);
	SW(R_A6, R_SP, JF_KEEP + 4);
	SW(R_A7, R_SP, JF_KEEP + 8);
	MV(R_A0, R_A3);
	ADDI(R_A2, R_ZERO, code16);
	ADDI(R_A3, R_ZERO, sp16);
	jit_li(jb, R_T0, (u32) (uintptr_t) jit_h_find);
	JALR(R_RA, R_T0, 0);
	LW(R_A3, R_SP, JF_A3);
	LW(R_A1, R_SP, JF_A1);
	LW(R_RA, R_SP, JF_KEEP);
	LW(R_A6, R_SP, JF_KEEP + 4);
	LW(R_A7, R_SP, JF_KEEP + 8);
	MV(R_T0, R_A0);
	LW(R_T3, R_S5, RUN(win_lo));
	LW(R_T4, R_S5, RUN(win_len));
	SUB(R_T1, R_A3, R_T3);
	jfix_branch(jb, &f, BEQ, R_T0, R_ZERO);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) found - (uintptr_t) jb->p)));
	jfix_bind(jb, &f);
	/* the jump to fast_exec */
	jcode *const to_exec = jb->p;
#define TO_EXEC(f3, a, b) je(jb, rv_b(f3, a, b, (int) ((uintptr_t) to_exec - (uintptr_t) jb->p)))
	SW(R_A3, R_S5, RUN(pc));
	SW(R_A1, R_S5, RUN(lk));
	ADDI(R_A0, R_ZERO, -1);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_exit - (uintptr_t) jb->p)));
	/* another page: with paging on, its window (fast_window's: the page but its last 15 bytes), when the TLB
	 * maps its eip for reads, to RAM */
	jfix_bind(jb, &xw);
	LW(R_T2, R_S0, OFF(cr0));
	TO_EXEC(BGE, R_T2, R_ZERO);                          /* (CR0_PG is bit 31) no paging */
	SUB(R_T0, R_A3, R_S8);                               /* t0: the eip */
	LW(R_T2, R_S0, OFF(seg[SEG_CS].base));
	ADD(R_T5, R_T0, R_T2);                               /* t5: linear */
	SRLI(R_T6, R_T5, 12);
	ANDI(R_T2, R_T6, FTLB_N - 1);
	SLLI(R_T2, R_T2, 4);
	ADD(R_T2, R_T2, R_S1);                               /* t2: the TLB entry */
	LW(R_T3, R_T2, (int) offsetof(struct ftlb_entry, rtag));
	TO_EXEC(BNE, R_T3, R_T6);                            /* not in the TLB (for reads) */
	SLLI(R_T6, R_T5, 20);
	SRLI(R_T6, R_T6, 20);                                /* t6: the place in the page (ANDI's 0xfff is -1) */
	jit_li(jb, R_T3, 4096 - 15);
	TO_EXEC(BGEU, R_T6, R_T3);                           /* in its last 15 bytes */
	LW(R_T1, R_T2, (int) offsetof(struct ftlb_entry, delta));
	ADD(R_T4, R_T5, R_T1);                               /* t4: the host address */
	LW(R_T1, R_S0, OFF(phys_mem));
	SUB(R_T1, R_T4, R_T1);
	jit_lw_abs(jb, R_T3, &pd_ram);
	TO_EXEC(BGEU, R_T1, R_T3);                           /* not RAM */
#undef TO_EXEC
	SUB(R_T3, R_T4, R_T6);
	SW(R_T3, R_S5, RUN(win_lo));                         /* the window: the page */
	jit_li(jb, R_T3, 4096 - 15);
	SW(R_T3, R_S5, RUN(win_len));
	SUB(R_S8, R_T4, R_T0);                               /* ipd: host - eip */
	SW(R_S8, R_S5, RUN(ipd));
	MV(R_A3, R_T4);
	MV(R_T1, R_T6);
	jit_li(jb, R_T4, 4096 - 15);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) inwin - (uintptr_t) jb->p)));
	return stub;
}

/* A jump to the host address in a3 (computed: a RET, an indirect jump, 16-bit code's), after m uops of this
 * block, by the uop whose link slot is lk: the shared jump (the flags in cc already) */
static void jit_jump(struct jit_ctx *c, int m, struct pd_block *const *lk)
{
	struct jit_buf *jb = &c->b;
	if (m) ADDI(R_S6, R_S6, -m);
	lk = (struct pd_block *const *) ((uintptr_t) lk + c->moved);
	jit_la(jb, R_A1, lk);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[c->bk->code16][c->sp16] - (uintptr_t) jb->p)));
}

/* A jump to host address t (a relative jump's, the block's end), after m uops, by the uop whose link slot is
 * lk (the flags in cc already). To a place in this block's page, not near its end, the slot's block is t's
 * (pd_go, jit_h_find only put one for the place there; for this code16), in the window (the page's, or one with
 * all of it), all its code too: what's left to check is steps, its epoch, its segments, its code (its jlink).
 * To the block itself (a loop): only the steps. Else, or when they fail, the shared jump. */
static void jit_jump_to(struct jit_ctx *c, int m, struct pd_block *const *lk, const u8 *t)
{
	struct jit_buf *jb = &c->b;
	/* (the guest's pages, not the host's: its RAM needn't be 4 KB aligned in the host's, and a jump into another
	 * page is jit_slow_stub's, which takes its window. The slot of one the code took as near, linked by
	 * jit_slow_stub there, sent the code into the other page's block with this window) */
	const uintptr_t ph = (uintptr_t) c->cpu->phys_mem, pg = ((uintptr_t) c->bk->host - ph) & ~(uintptr_t) 0xfff;
	const bool near = (((uintptr_t) t - ph) & ~(uintptr_t) 0xfff) == pg && (((uintptr_t) t - ph) & 0xfff) < 0x1000 - 15 - PD_MAXB;
	if (m) ADDI(R_S6, R_S6, -m);
	lk = (struct pd_block *const *) ((uintptr_t) lk + c->moved);
	if (!near || c->nji >= PD_MAX) {
		jit_li(jb, R_A3, (u32) (uintptr_t) t);
		jit_la(jb, R_A1, lk);
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[c->bk->code16][c->sp16] - (uintptr_t) jb->p)));
		return;
	}
	if (t != c->bk->host) {
		/* the checks are the target's (jit_link_head), once and not in each jump to it; the slot always has a
		 * block (pd_nolink at least), a block always a jlink. a1, a2: the slot, its block */
		jit_la(jb, R_A1, lk);
		LW(R_A2, R_A1, 0);
		LW(R_A5, R_A2, (int) offsetof(struct pd_block, jlink) + 4 * c->sp16);
		JALR(R_ZERO, R_A5, 0);
		return;
	}
	/* (the shared part after the block's code) */
	const int i = c->nji++;
	c->jitem[i].t = t;
	c->jitem[i].lk = lk;
	const int back = (int) ((uintptr_t) c->start - (uintptr_t) jb->p);
	if (back >= -4096) {
		je(jb, rv_b(BGE, R_S6, R_ZERO, back));
		jit_jump_if(c, i, BEQ, R_ZERO, R_ZERO);
	} else {
		jit_jump_if(c, i, BLT, R_S6, R_ZERO);
		je(jb, rv_jal(R_ZERO, back));
	}
}

/* Before a block's code: where other blocks' jumps to it come (bk->jlink; a1: the link slot, a2: this block):
 * steps left, the block's epoch, no null segment it reads through (which: known after its code, *segs patched
 * then), else jit_linkfail. */
static jcode *jit_link_head(struct jit_ctx *c, jcode **segs)
{
	struct jit_buf *jb = &c->b;
	jcode *const head = jb->p;
	c->head.n = 0;                                        /* (to jit_linkfail: jit_cold_flush) */
	jfix_branch(jb, &c->head, BLT, R_S6, R_ZERO);
	LW(R_A5, R_A2, (int) offsetof(struct pd_block, ep));
	jfix_branch(jb, &c->head, BNE, R_A5, R_S7);
	*segs = jb->p;
	ANDI(R_A5, R_S9, 0);
	jfix_branch(jb, &c->head, BNE, R_A5, R_ZERO);
	SW(R_A2, R_S5, RUN(bk));
	return head;
}

/* where the jump by the link slot lk of a uop of bk goes (jit_jump_to's t) */
static const u8 *jit_h_target(const struct pd_block *bk, struct pd_block *const *lk, uintptr_t ipd)
{
	const struct pd_uop *u = (const struct pd_uop *) ((const u8 *) lk - offsetof(struct pd_uop, link));
	if (u->op == PD_end) return bk->host + u->ip;
	const u8 *nx = bk->host + u[1].ip;
	return bk->code16 ? (const u8 *) (ipd + (((uintptr_t) nx - ipd + u->d) & 0xffff)) : nx + (s32) u->d;
}

/* A jump by a link slot (a1) whose block (a2) can't run now or has no code (one per stack size): the shared
 * jump, to the block's place, or with none (pd_nolink, one tenured since) to where the uop jumps */
static jcode *jit_linkfail_stub(struct jit_buf *jb, int sp16)
{
	jcode *const stub = jb->p;
	struct jit_fixes has = { .n = 0 }, c16 = { .n = 0 };
	LW(R_A3, R_A2, (int) offsetof(struct pd_block, host));
	jfix_branch(jb, &has, BNE, R_A3, R_ZERO);
	SW(R_A1, R_SP, JF_A1);
	SW(R_RA, R_SP, JF_KEEP);
	SW(R_A6, R_SP, JF_KEEP + 4);
	SW(R_A7, R_SP, JF_KEEP + 8);
	LW(R_A0, R_S5, RUN(bk));
	MV(R_A2, R_S8);
	jit_li(jb, R_T0, (u32) (uintptr_t) jit_h_target);
	JALR(R_RA, R_T0, 0);
	MV(R_A3, R_A0);
	LW(R_A1, R_SP, JF_A1);
	LW(R_RA, R_SP, JF_KEEP);
	LW(R_A6, R_SP, JF_KEEP + 4);
	LW(R_A7, R_SP, JF_KEEP + 8);
	jfix_bind(jb, &has);
	LW(R_T0, R_S5, RUN(bk));                             /* (the block jumping: pd_nolink's code16 is none) */
	LBU(R_T0, R_T0, (int) offsetof(struct pd_block, code16));
	jfix_branch(jb, &c16, BNE, R_T0, R_ZERO);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[0][sp16] - (uintptr_t) jb->p)));
	jfix_bind(jb, &c16);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[1][sp16] - (uintptr_t) jb->p)));
	return stub;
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

/* a conditional jump's taken side (the flags go to cc there; the code after it still has them pending) */
static void jit_jump_rel_taken(struct jit_ctx *c, int m, struct pd_block *const *lk, const u8 *nx, s32 d)
{
	const struct jit_pf pf = c->pf;
	const int cc_op = c->cc_op, cc_mask = c->cc_mask;
	jit_flush(c);
	jit_jump_rel(c, m, lk, nx, d);
	c->pf = pf;
	c->cc_op = cc_op;
	c->cc_mask = cc_mask;
}

/* ---- the guest's registers */
/* register r (size sz: 1 2 4) as a value: its host register (32 bits), or tmp (sign- or zero-extended) */
static int jit_rd(struct jit_ctx *c, int tmp, int sz, int r, bool sx)
{
	struct jit_buf *jb = &c->b;
	if (sz == 4) return G(r);
	if (sz == 2) {
		SLLI(tmp, G(r), 16);
		if (sx) SRAI(tmp, tmp, 16); else SRLI(tmp, tmp, 16);
		return tmp;
	}
	SLLI(tmp, G(r & 3), r & 4 ? 16 : 24);   /* (AH CH DH BH: bits 8-15 of EAX ECX EDX EBX) */
	if (sx) SRAI(tmp, tmp, 24); else SRLI(tmp, tmp, 24);
	return tmp;
}

/* register r to store sz bytes of (the ones above: anything), or tmp with it */
static int jit_low(struct jit_ctx *c, int tmp, int sz, int r)
{
	struct jit_buf *jb = &c->b;
	if (sz > 1 || !(r & 4)) return G(r);
	SRLI(tmp, G(r & 3), 8);
	return tmp;
}

/* into d (a copy for 32 bits) */
static void jit_ld_reg(struct jit_ctx *c, int d, int sz, int r, bool sx)
{
	struct jit_buf *jb = &c->b;
	const int s = jit_rd(c, d, sz, r, sx);
	if (s != d) MV(d, s);
}

/* register r (size sz) := v (t6 taken: v not t6) */
static void jit_st_reg(struct jit_ctx *c, int v, int sz, int r)
{
	struct jit_buf *jb = &c->b;
	if (sz == 4) {
		if (G(r) != v) MV(G(r), v);
		return;
	}
	const int g = sz == 2 ? G(r) : G(r & 3);
	if (sz == 2) {                           /* g ^= (g ^ v) & 0xffff */
		XOR(R_T6, g, v);
		SLLI(R_T6, R_T6, 16);
		SRLI(R_T6, R_T6, 16);
		XOR(g, g, R_T6);
	} else if (!(r & 4)) {                   /* g ^= (g ^ v) & 0xff */
		XOR(R_T6, g, v);
		ANDI(R_T6, R_T6, 255);
		XOR(g, g, R_T6);
	} else {                                 /* g ^= ((v << 8) ^ g) & 0xff00 */
		SLLI(R_T6, v, 8);
		XOR(R_T6, R_T6, g);
		SRLI(R_T6, R_T6, 8);
		ANDI(R_T6, R_T6, 255);
		SLLI(R_T6, R_T6, 8);
		XOR(g, g, R_T6);
	}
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

/* the guest register of a memory operand's base or index (PD_EA), or -1 (PD_NOREG) */
static int jit_ea_reg(u8 o)
{
	return o == PD_NOREG ? -1 : o >> 2;
}

/* the offset of uop u's memory operand (PD_EA): the register it is in (d, or the guest's register itself) */
static int jit_ea(struct jit_ctx *c, const struct pd_uop *u, int d)
{
	struct jit_buf *jb = &c->b;
	const int rb = jit_ea_reg(u->b), rx = jit_ea_reg(u->x), scl = PD_SCL(u);
	int s = -1;
	if (rb >= 0 && rx >= 0) {
		int x = G(rx);
		if (scl) { SLLI(R_T6, x, scl); x = R_T6; }
		ADD(d, G(rb), x);
		s = d;
	} else if (rb >= 0) {
		s = G(rb);
	} else if (rx >= 0) {
		if (scl) { SLLI(d, G(rx), scl); s = d; }
		else s = G(rx);
	}
	const s32 disp = (s32) u->d;
	if (s < 0) {
		jit_li(jb, d, u->d);
		s = d;
	} else if (disp >= -2048 && disp < 2048) {
		if (disp) { ADDI(d, s, disp); s = d; }
	} else {
		jit_li(jb, R_T6, u->d);
		ADD(d, s, R_T6);
		s = d;
	}
	if (u->sa & PD_A16) {
		SLLI(d, s, 16);
		SRLI(d, d, 16);
		s = d;
	}
	return s;
}

/* segments' bit in jit_segs and the null-segment mask: code that takes ES SS DS's bases to be 0; set in a run's
 * mask when one isn't */
#define JIT_FLAT 0x80
#define JIT_FLAT_SEGS ((1 << SEG_ES) | (1 << SEG_SS) | (1 << SEG_DS))

/* The shared TLB lookup for an access of size bytes (1 2 4; store: wr), from t0's jal (its link): t5 the
 * linear address in; t4 the host address out (PD_PTR). A page that isn't in the TLB goes there first (jit_fill),
 * if it can: a block that left its code for that ran its other uops in the handlers, and Windows 95 empties the
 * TLB with each thread it switches to. When the handler has to do the access: the exit by t1
 * (jit_access_fail_stub's: the uop and the flags pending there), or with t1 < 0 back to t0 with t3 not 0 (else 0).
 * A store's page needs jtag (no blocks' code there), else wtag and a line without code (PD_WROTE): a page
 * without any gets jtag. Takes t2 t3 t4 t5 t6. */
#define JIT_FILL_WR 64
static jcode *jit_access_stub(struct jit_buf *jb, bool wr, int size)
{
	jcode *const stub = jb->p;
	SRLI(R_T2, R_T5, 12);
	ANDI(R_T2, R_T2, FTLB_N - 1);
	SLLI(R_T2, R_T2, 4);
	ADD(R_T2, R_T2, R_S1);                   /* t2: the TLB entry */
	LW(R_T3, R_T2, wr ? (int) offsetof(struct ftlb_entry, jtag) : (int) offsetof(struct ftlb_entry, rtag));
	LW(R_T4, R_T2, (int) offsetof(struct ftlb_entry, delta));
	if (size > 1) { ADDI(R_T6, R_T5, size - 1); SRLI(R_T6, R_T6, 12); }
	else SRLI(R_T6, R_T5, 12);               /* t6: the page of its last byte */
	SUB(R_T3, R_T3, R_T6);
	ADD(R_T4, R_T4, R_T5);
#define FAIL_IF(f3, a, b) je(jb, rv_b(f3, a, b, (int) ((uintptr_t) jit_access_fail - (uintptr_t) jb->p)))
	/* (the page into the TLB, and once more; jit_fill leaves by jit_access_fail if it can't) */
#define FILL() do { \
		ADDI(R_T3, R_ZERO, size | (wr ? JIT_FILL_WR : 0)); \
		je(jb, rv_jal(R_T2, (int) ((uintptr_t) jit_fill - (uintptr_t) jb->p))); \
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) stub - (uintptr_t) jb->p))); \
	} while (0)
	struct jit_fixes miss = { .n = 0 };
	if (!wr) {
		jfix_branch(jb, &miss, BNE, R_T3, R_ZERO);
		JALR(R_ZERO, R_T0, 0);
		jfix_bind(jb, &miss);
		FILL();
		return stub;
	}
	struct jit_fixes f = { .n = 0 }, ok = { .n = 0 }, lines = { .n = 0 };
	jfix_branch(jb, &f, BNE, R_T3, R_ZERO);
	JALR(R_ZERO, R_T0, 0);
	/* not jtag: wtag (else a miss: t3 not 0), then the lines with code */
	jfix_bind(jb, &f);
	LW(R_T3, R_T2, (int) offsetof(struct ftlb_entry, wtag));
	SUB(R_T3, R_T3, R_T6);
	jfix_branch(jb, &miss, BNE, R_T3, R_ZERO);
	SW(R_T1, R_SP, JF_KEEP);
	LW(R_T1, R_S0, OFF(phys_mem));
	SUB(R_T1, R_T4, R_T1);                   /* t1: the RAM address */
	jit_lw_abs(jb, R_T3, &pd_ram);
	jfix_branch(jb, &ok, BGEU, R_T1, R_T3);  /* past the RAM the lines cover: no code */
	SRLI(R_T3, R_T1, 12);
	SLLI(R_T3, R_T3, 2);
	jit_lw_abs(jb, R_T5, &pd_codeln);
	ADD(R_T3, R_T3, R_T5);
	LW(R_T3, R_T3, 0);                       /* the page's lines with code */
	jfix_branch(jb, &lines, BNE, R_T3, R_ZERO);
	SW(R_T6, R_T2, (int) offsetof(struct ftlb_entry, jtag));   /* none: the page's stores go straight on */
	jfix_bind(jb, &ok);
	ADDI(R_T3, R_ZERO, 0);
	JALR(R_ZERO, R_T0, 0);
	jfix_bind(jb, &lines);
	SRLI(R_T1, R_T1, 7);
	SRL(R_T3, R_T3, R_T1);                   /* (shifts by the low 5 bits: the line in its page) */
	ANDI(R_T3, R_T3, 1);
	LW(R_T1, R_SP, JF_KEEP);
	FAIL_IF(BNE, R_T3, R_ZERO);
	JALR(R_ZERO, R_T0, 0);
	jfix_bind(jb, &miss);
	FILL();
#undef FILL
#undef FAIL_IF
	return stub;
}

/* The page of an access of what bytes (JIT_FILL_WR: a store) at linear address lin into the TLB: false: the handler has to
 * do it (not RAM, across two pages, or a fault). It changes nothing else that the code has in registers: the
 * accessed and dirty bits it sets are in the guest's page tables */
static bool jit_h_fill(CPUI386 *cpu, uword lin, int what)
{
	return ftlb_miss(cpu, lin, what & ~JIT_FILL_WR, what & JIT_FILL_WR) != NULL;
}

/* jit_h_fill() for an access stub, from its jal t2 (its link; t3 what): all registers that C may change and the code may
 * have something in kept over it. Back to t2 if the page is there now, else on to jit_access_fail */
static jcode *jit_fill_stub(struct jit_buf *jb)
{
	static const u8 keep[] = { R_RA, R_A0, R_A1, R_A2, R_A3, R_A4, R_A5, R_A6, R_A7, R_T0, R_T1, R_T2, R_T3, R_T5 };
	enum { N = sizeof(keep) };
	jcode *const stub = jb->p;
	ADDI(R_SP, R_SP, -64);
	for (int i = 0; i < N; i++) SW(keep[i], R_SP, 4 * i);
	MV(R_A0, R_S0);
	MV(R_A1, R_T5);
	MV(R_A2, R_T3);
	jit_li(jb, R_T0, (u32) (uintptr_t) jit_h_fill);
	JALR(R_RA, R_T0, 0);
	MV(R_T4, R_A0);
	for (int i = 0; i < N; i++) LW(keep[i], R_SP, 4 * i);
	ADDI(R_SP, R_SP, 64);
	je(jb, rv_b(BEQ, R_T4, R_ZERO, (int) ((uintptr_t) jit_access_fail - (uintptr_t) jb->p)));
	JALR(R_ZERO, R_T2, 0);
	return stub;
}

/* An access the handler has to do: the exit by t1, k | the flags pending << 6 (jit_pfexit's index + 1, 0: none);
 * t1 < 0: back to t0 (t3 not 0), the code has its own exit */
static jcode *jit_access_fail_stub(struct jit_buf *jb)
{
	jcode *const stub = jb->p;
	struct jit_fixes own = { .n = 0 }, pf = { .n = 0 };
	jfix_branch(jb, &own, BLT, R_T1, R_ZERO);
	SRLI(R_T2, R_T1, 6);
	ANDI(R_A0, R_T1, 63);
	jfix_branch(jb, &pf, BNE, R_T2, R_ZERO);
	je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_exit - (uintptr_t) jb->p)));
	jfix_bind(jb, &pf);
	SLLI(R_T2, R_T2, 2);
	jit_li(jb, R_A1, (u32) (uintptr_t) jit_pfcode);
	ADD(R_A1, R_A1, R_T2);
	LW(R_A1, R_A1, 0);
	JALR(R_ZERO, R_A1, 0);
	jfix_bind(jb, &own);
	JALR(R_ZERO, R_T0, 0);
	return stub;
}
_Static_assert(PD_MAX <= 64, "a uop's number in 6 bits");

/* the shared exit for the pending flags pf (jit_pfexit's index; -1: none) */
static int jit_pfexit_of(const struct jit_pf *pf)
{
	for (int i = 0; i < jit_npfexit; i++)
		if (jit_pfexit[i].op == pf->op && jit_pfexit[i].mask == pf->mask && jit_pfexit[i].has == pf->has) return i;
	return -1;
}

/* host address of a guest access (segment sg, offset in off) into d, as PD_PTR: the shared lookup, or an exit
 * (t0 to t6 taken) */
static void jit_ptr(struct jit_ctx *c, int d, int sg, int off, int size, bool wr)
{
	struct jit_buf *jb = &c->b;
	c->segs |= 1u << sg;
	if (c->flat && (JIT_FLAT_SEGS >> sg & 1)) {
		c->segs |= JIT_FLAT;
		if (off != R_T5) MV(R_T5, off);      /* t5: linear (the segment's base 0) */
	} else {
		LW(R_T4, R_S0, OFF(seg[sg].base));
		ADD(R_T5, R_T4, off);                /* t5: linear */
	}
	if ((wr && size > 4) || size > 8) {
		/* (a store of 8 bytes, or 32 (PUSHAD), within a line of 128: the stub checks the first byte's; and so
		 * within the page) */
		ANDI(R_T6, R_T5, 127);
		SLTIU(R_T6, R_T6, 128 - size + 1);
		jit_exit_if(c, BEQ, R_T6, R_ZERO);
	}
	const jcode *stub = jit_access[wr][size == 1 ? 0 : size == 2 ? 1 : size == 4 ? 2 : 3];
	const int x = c->pf.on ? jit_pfexit_of(&c->pf) + 1 : 0, own = c->pf.on && !x;
	ADDI(R_T1, R_ZERO, own ? -1 : x << 6 | c->k);
	je(jb, rv_jal(R_T0, (int) ((uintptr_t) stub - (uintptr_t) jb->p)));
	if (own) jit_exit_if(c, BNE, R_T3, R_ZERO);
	if (d != R_T4) MV(d, R_T4);
}

#define FL_ALL (CF | PF | AF | ZF | SF | OF)
#define FL_LOGIC (CF | PF | ZF | SF | OF)
/* the exit for an uop's state x: the flags into cc, a0 = its k */
static void jit_exit_x(struct jit_ctx *c, const struct jit_xstate *x)
{
	const int i = x->pf.on ? jit_pfexit_of(&x->pf) : -1;
	if (i >= 0) {
		struct jit_buf *jb = &c->b;
		ADDI(R_A0, R_ZERO, x->k);
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_pfexit[i].code - (uintptr_t) jb->p)));
		return;
	}
	jit_store_pf(c, &x->pf, x->cc_op, x->cc_mask);
	jit_exit_k(c, x->k);
}

/* The exits for the flags most uops leave pending: nearly every access has an exit, and with their stores in each
 * they were a fifth of the code. (op and mask both, though cc may have one already: the same.) */
static void jit_pf_exits(struct jit_buf *jb)
{
	static const struct { u16 op, mask; u8 has; } kinds[] = {
		{ CC_ADD, FL_ALL, PF_SRC1 | PF_SRC2 | PF_DST }, { CC_SUB, FL_ALL, PF_SRC1 | PF_SRC2 | PF_DST },
		{ CC_AND, FL_LOGIC, PF_DST }, { CC_OR, FL_LOGIC, PF_DST }, { CC_XOR, FL_LOGIC, PF_DST },
		{ CC_INC8, PF | AF | ZF | SF | OF, PF_DST }, { CC_INC16, PF | AF | ZF | SF | OF, PF_DST },
		{ CC_INC32, PF | AF | ZF | SF | OF, PF_DST }, { CC_DEC8, PF | AF | ZF | SF | OF, PF_DST },
		{ CC_DEC16, PF | AF | ZF | SF | OF, PF_DST }, { CC_DEC32, PF | AF | ZF | SF | OF, PF_DST },
		{ CC_SHL, FL_LOGIC, PF_DST }, { CC_SHR, FL_LOGIC, PF_SRC1 | PF_DST }, { CC_SAR, FL_LOGIC, PF_DST },
	};
	_Static_assert(sizeof(kinds) / sizeof(kinds[0]) <= sizeof(jit_pfexit) / sizeof(jit_pfexit[0]), "room for each");
	jit_npfexit = 0;
	for (unsigned i = 0; i < sizeof(kinds) / sizeof(kinds[0]); i++) {
		jit_pfexit[i].code = jit_pfcode[i + 1] = jb->p;
		jit_pfexit[i].op = kinds[i].op;
		jit_pfexit[i].mask = kinds[i].mask;
		jit_pfexit[i].has = kinds[i].has;
		if (kinds[i].has & PF_SRC1) SW(P_SRC1, R_S0, OFF(cc.src1));
		if (kinds[i].has & PF_SRC2) SW(P_SRC2, R_S0, OFF(cc.src2));
		if (kinds[i].has & PF_DST) SW(P_DST, R_S0, OFF(cc.dst));
		jit_li(jb, R_A1, (u32) kinds[i].op | (u32) kinds[i].mask << 16);
		SW(R_A1, R_S0, OFF(cc.op));
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_exit - (uintptr_t) jb->p)));
	}
	jit_npfexit = sizeof(kinds) / sizeof(kinds[0]);
}

static bool jit_xsame(const struct jit_xstate *a, const struct jit_xstate *b)
{
	return a->k == b->k && a->pf.on == b->pf.on && (!a->pf.on || (a->pf.has == b->pf.has &&
		a->pf.op == b->pf.op && a->pf.mask == b->pf.mask && a->cc_op == b->cc_op && a->cc_mask == b->cc_mask));
}

/* After the block's code (or with a jump over them when the branches to them would be too far): the jumps'
 * shared parts, the exits (one for each uop and flags' state) */
static void jit_cold_flush(struct jit_ctx *c, bool over)
{
	struct jit_buf *jb = &c->b;
	if (!c->nx && !c->nj && !c->head.n) return;
	jcode *jump = NULL;
	if (over) { jump = jb->p; je(jb, 0); }
	if (c->head.n) {
		jfix_bind(jb, &c->head);
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_linkfail[c->sp16] - (uintptr_t) jb->p)));
	}
	/* the jumps' shared parts, each for its branches */
	for (int i = 0; i < c->nji; i++) {
		jcode *const at = jb->p;
		bool used = false;
		for (int j = 0; j < c->nj; j++) {
			if (c->jbr[j].item != i) continue;
			const int off = (int) ((uintptr_t) at - (uintptr_t) c->jbr[j].br);
			if (off >= 4096) jb->full = true;
			else jpatch(c->jbr[j].br, rv_b(c->jbr[j].f3, c->jbr[j].a, c->jbr[j].b, off));
			used = true;
		}
		if (!used) continue;
		jit_li(jb, R_A3, (u32) (uintptr_t) c->jitem[i].t);
		jit_la(jb, R_A1, c->jitem[i].lk);
		je(jb, rv_jal(R_ZERO, (int) ((uintptr_t) jit_slow[c->bk->code16][c->sp16] - (uintptr_t) jb->p)));
	}
	c->nj = c->nji = 0;
	/* the exits, one for each uop and flags' state */
	for (int i = 0; i < c->nx; i++) {
		if (!c->xbr[i].br) continue;
		const struct jit_xstate x = c->xbr[i].x;
		jcode *const at = jb->p;
		for (int j = i; j < c->nx; j++) {
			if (!c->xbr[j].br || !jit_xsame(&c->xbr[j].x, &x)) continue;
			const int off = (int) ((uintptr_t) at - (uintptr_t) c->xbr[j].br);
			if (off >= 4096) jb->full = true;
			else jpatch(c->xbr[j].br, rv_b(c->xbr[j].f3, c->xbr[j].a, c->xbr[j].b, off));
			c->xbr[j].br = NULL;
		}
		jit_exit_x(c, &x);
	}
	c->nx = 0;
	if (jump && !jb->full) jpatch(jump, rv_jal(R_ZERO, (int) ((uintptr_t) jb->p - (uintptr_t) jump)));
}

/* an operand's host address in d (PD_MEM) */
static void jit_mem(struct jit_ctx *c, const struct pd_uop *u, int d, int size, bool wr)
{
	const int off = jit_ea(c, u, R_T5);
	jit_ptr(c, d, PD_SG(u), off, size, wr);
}

/* the stack slot at SP + disp into d (PD_STACK), for the mask the block was compiled for; newsp: SP + disp */
static void jit_stack(struct jit_ctx *c, int d, int disp, int size, bool wr, int newsp)
{
	struct jit_buf *jb = &c->b;
	if (c->sp_mask != 0xffffffffu) {
		ADDI(newsp, G(4), disp);
		SLLI(newsp, newsp, 16);
		SRLI(newsp, newsp, 16);
		if (size > 4) {   /* (slots wrapping around at 64K: tiny386's, as PD_STACK) */
			jit_li(jb, R_T6, 0x10000 - size);
			jit_exit_if(c, BLTU, R_T6, newsp);
		}
	} else {
		ADDI(newsp, G(4), disp);
	}
	jit_ptr(c, d, SEG_SS, newsp, size, wr);
}

/* ESP (or SP) := v (set_sp) */
static void jit_set_sp(struct jit_ctx *c, int v)
{
	jit_st_reg(c, v, c->sp_mask == 0xffffffffu ? 4 : 2, 4);
}

/* the lazy flags' op and mask in cc (the flags in cc), unless the code stored the same last */
static void jit_cc(struct jit_ctx *c, int op, int mask)
{
	struct jit_buf *jb = &c->b;
	jit_cc_store(c, op >= 0 && c->cc_op != op ? op : -1, c->cc_mask != mask ? mask : -1, op, mask);
	if (op >= 0) c->cc_op = op;
	c->cc_mask = mask;
}

/* d = s & imm (t6 for an immediate ANDI can't have) */
static void jit_andi(struct jit_ctx *c, int d, int s, s32 imm)
{
	struct jit_buf *jb = &c->b;
	if (imm >= -2048 && imm < 2048) ANDI(d, s, imm);
	else { jit_li(jb, R_T6, (u32) imm); AND(d, s, R_T6); }
}

/* mask &= ~bits: those flags are cpu->flags' now (CLC, ROL...); the conditions on CF and OF no longer the op's.
 * Pending flags: their mask (when stored); else cc.mask */
static void jit_mask_clear(struct jit_ctx *c, int bits)
{
	struct jit_buf *jb = &c->b;
	if (c->pf.on) {
		c->pf.mask &= ~bits;
	} else if (c->cc_mask >= 0) {
		if (c->cc_mask & bits) {
			c->cc_mask &= ~bits;
			jit_li(jb, R_T6, c->cc_mask);
			SH(R_T6, R_S0, OFF(cc.mask));
		}
	} else {
		LHU(R_T5, R_S0, OFF(cc.mask));
		jit_andi(c, R_T5, R_T5, ~bits);
		SH(R_T5, R_S0, OFF(cc.mask));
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

/* DIV, IDIV of EDX:EAX (the guest's, as the code has them) by v (op: 1 2 4 the size, 8 signed): EAX and EDX
 * then in gprx (all 32 bits); false for #DE (tiny386's then, from the uop). As i386.c's, its 8086-era quirks too */
static bool jit_h_div(CPUI386 *cpu, u32 v, u32 eax, u32 edx, int op)
{
	const int sz = op & 7;
	if (op & 8) {
		const int64_t a = sz == 1 ? (int16_t) eax : sz == 2 ? (int32_t) ((eax & 0xffff) | edx << 16) :
			(int64_t) ((uint64_t) edx << 32 | eax);
		const int64_t b = sz == 1 ? (int8_t) v : sz == 2 ? (int16_t) v : (int32_t) v;
		if (!b || (b == -1 && a == INT64_MIN)) return false;
		const int64_t q = a / b, r = a % b, lim = sz == 1 ? 127 : sz == 2 ? 32767 : 2147483647;
		if (q > lim || q < -lim - 1) return false;
		if (sz == 1) {
			eax = (eax & 0xffff0000u) | (u8) q | (u32) (u8) r << 8;
		} else if (sz == 2) {
			eax = (eax & 0xffff0000u) | (u16) q;
			edx = (edx & 0xffff0000u) | (u16) r;
		} else {
			eax = (u32) q;
			edx = (u32) r;
		}
	} else {
		const uint64_t a = sz == 1 ? (eax & 0xffff) : sz == 2 ? ((eax & 0xffff) | edx << 16) : ((uint64_t) edx << 32 | eax);
		const uint64_t b = sz == 1 ? (v & 0xff) : sz == 2 ? (v & 0xffff) : v;
		if (!b || a / b > (sz == 1 ? 0xffu : sz == 2 ? 0xffffu : 0xffffffffu)) return false;
		const uint64_t q = a / b, r = a % b;
		if (sz == 1) {
			if (a == 5 && b == 2) { cpu->cc.mask &= ~ZF; cpu->flags |= ZF; }   /* (the Cyrix 5/2 test) */
			eax = (eax & 0xffff0000u) | (u8) q | (u32) (u8) r << 8;
		} else if (sz == 2) {
			if (a == 0x5555 && b == 2) { cpu->cc.mask &= ~ZF; cpu->flags &= ~ZF; }   /* (the NexGen test) */
			eax = (eax & 0xffff0000u) | (u16) q;
			edx = (edx & 0xffff0000u) | (u16) r;
		} else {
			eax = (u32) q;
			edx = (u32) r;
		}
	}
	cpu->gprx[0].r32 = eax;
	cpu->gprx[2].r32 = edx;
	return true;
}

/* PUSHF's flags (the lazy ones into them), 0 if virtual-8086 mode traps it (tiny386's then) */
/* POPF of v (n: 2, 4): 1; 0 (nothing changed) for tiny386 or fast_ops.h: in virtual-8086 mode with IOPL below 3,
 * letting an interrupt in, or TF */
static int jit_h_popf(CPUI386 *cpu, u32 v, int n)
{
	if ((cpu->flags & VM) && get_IOPL(cpu) != 3) return 0;
	const uword f = fast_popf(cpu, v, n);
	if ((f & TF) || (cpu->intr && (f & IF))) return 0;
	cpu->flags = f;
	cpu->cc.mask = 0;
	return 1;
}

static u32 jit_h_flags(CPUI386 *cpu)
{
	if (!((cpu->cr0 & 1) && (cpu->flags & VM)) || ((cpu->flags >> 12) & 3) == 3) {
		refresh_flags(cpu);
		cpu->cc.mask = 0;
		return cpu->flags;
	}
	return 0;
}

/* a segment register loaded (MOV, POP, LES...: as PD_LOAD_SEG): the null segments' mask then, with JIT_FLAT if
 * ES SS DS aren't all based at 0 (as s9's: the code goes on while it's the same); -1 for a fault (tiny386's
 * then: set_seg changes nothing before one). fast_exec takes the null segments again after (jit_seg_loaded) */
static bool jit_seg_loaded;
static int jit_h_seg(CPUI386 *cpu, int sg, int sel)
{
	if (!set_seg(cpu, sg, sel)) return -1;
	jit_seg_loaded = true;
	int m = fast_nullsegs(cpu);
	if (cpu->seg[SEG_ES].base | cpu->seg[SEG_SS].base | cpu->seg[SEG_DS].base) m |= 0x80;   /* JIT_FLAT */
	return m;
}
static int jit_h_cf(CPUI386 *cpu) { return fast_get_CF(cpu); }
static void jit_h_keep_cf(CPUI386 *cpu)
{
	int cf = fast_get_CF(cpu);
	SET_BIT(cpu->flags, cf, CF);
}

#ifdef PD_X87_ENABLED
/* x87 (pd_x87_reg, pd_x87_mem, pd_x87_memg): 0 not done (no FPU, CR0's EM or TS: #NM; or a fault: the
 * handler does the instruction again, and the fault) */
static int jit_h_x87_reg(CPUI386 *cpu, int opgi)
{
	if (!cpu->fpu || (cpu->cr0 & 0xc)) return 0;
	return fpu_exec1(cpu->fpu, cpu, opgi & 7, (opgi >> 3) & 7, opgi >> 6);
}
static int jit_h_x87_mov64(CPUI386 *cpu, int group, void *p)
{
	if (!cpu->fpu || (cpu->cr0 & 0xc)) return 0;
	fpu_move_real64(cpu->fpu, group, p);
	return 1;
}
static int jit_h_x87_memg(CPUI386 *cpu, int opgs, uword off)
{
	if (!cpu->fpu || (cpu->cr0 & 0xc)) return 0;
	return fpu_exec2(cpu->fpu, cpu, opgs >> 6 & 1, opgs & 7, opgs >> 3 & 7, opgs >> 8, off);
}
#endif

/* a field of the flags into a register: the pending one's, or tmp loaded from cc */
static int jit_fl(struct jit_ctx *c, int tmp, int has, int preg, int off)
{
	struct jit_buf *jb = &c->b;
	if (c->pf.on && (c->pf.has & has)) return preg;
	LW(tmp, R_S0, off);
	return tmp;
}
#define FL_SRC1(tmp) jit_fl(c, tmp, PF_SRC1, P_SRC1, OFF(cc.src1))
#define FL_SRC2(tmp) jit_fl(c, tmp, PF_SRC2, P_SRC2, OFF(cc.src2))
#define FL_DST(tmp) jit_fl(c, tmp, PF_DST, P_DST, OFF(cc.dst))

/* condition cc (Jcc's 0-15) of the flags the code left: t0 (0 or 1) */
static void jit_cond(struct jit_ctx *c, int cc)
{
	struct jit_buf *jb = &c->b;
	const int k = cc >> 1, neg = cc & 1;
	bool done = false;
	if (c->ks != KS_NONE) {
		if (k == 2) { SLTIU(R_T0, FL_DST(R_T0), 1); done = true; }          /* Z */
		else if (k == 4) { SLT(R_T0, FL_DST(R_T0), R_ZERO); done = true; }  /* S */
	}
	if (!done && c->ks == KS_SUB) {
		/* (the operands kept sign-extended: their order is both the signed and the unsigned one) */
		const int a = FL_SRC1(R_T0), b = FL_SRC2(R_T1);
		switch (k) {
		case 1: SLTU(R_T0, a, b); done = true; break;                     /* B: a < b */
		case 3: SLTU(R_T0, b, a); XORI(R_T0, R_T0, 1); done = true; break;   /* BE: !(b < a) */
		case 6: SLT(R_T0, a, b); done = true; break;                      /* L */
		case 7: SLT(R_T0, b, a); XORI(R_T0, R_T0, 1); done = true; break;    /* LE */
		}
	} else if (!done && c->ks == KS_LOGIC) {
		/* CF = OF = 0 */
		switch (k) {
		case 0: case 1: ADDI(R_T0, R_ZERO, 0); done = true; break;                 /* O, B */
		case 3: SLTIU(R_T0, FL_DST(R_T0), 1); done = true; break;                  /* BE: Z */
		case 6: SLT(R_T0, FL_DST(R_T0), R_ZERO); done = true; break;               /* L: S */
		case 7: SLTI(R_T0, FL_DST(R_T0), 1); done = true; break;                   /* LE: <= 0 */
		}
	} else if (!done && c->ks == KS_ADD && k == 1) {
		const int d = FL_DST(R_T0), b = FL_SRC2(R_T1);
		SLTU(R_T0, d, b);   /* CF: dst < src2 */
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

/* a branch to f unless condition cc: the comparison itself where the flags are one's, else jit_cond's 0 or 1 */
static void jit_unless(struct jit_ctx *c, struct jit_fixes *f, int cc)
{
	struct jit_buf *jb = &c->b;
	const int k = cc >> 1, neg = cc & 1;
	/* (each: the branch if the condition without its "not" holds, and its opposite) */
#define UNLESS(yes, no, x, y) do { const int a_ = (x), b_ = (y); jfix_branch(jb, f, neg ? yes : no, a_, b_); return; } while (0)
	if (c->ks != KS_NONE) {
		if (k == 2 || (k == 3 && c->ks == KS_LOGIC)) UNLESS(BEQ, BNE, FL_DST(R_T0), R_ZERO);        /* Z; BE */
		if (k == 4 || (k == 6 && c->ks == KS_LOGIC)) UNLESS(BLT, BGE, FL_DST(R_T0), R_ZERO);        /* S; L */
	}
	if (c->ks == KS_SUB) {
		if (k == 1) UNLESS(BLTU, BGEU, FL_SRC1(R_T0), FL_SRC2(R_T1));                                /* B */
		if (k == 3) UNLESS(BGEU, BLTU, FL_SRC2(R_T1), FL_SRC1(R_T0));                                /* BE: b >= a */
		if (k == 6) UNLESS(BLT, BGE, FL_SRC1(R_T0), FL_SRC2(R_T1));                                  /* L */
		if (k == 7) UNLESS(BGE, BLT, FL_SRC2(R_T1), FL_SRC1(R_T0));                                  /* LE */
	} else if (c->ks == KS_LOGIC && k == 7) {
		UNLESS(BGE, BLT, R_ZERO, FL_DST(R_T0));                                                       /* LE: 0 >= dst */
	} else if (c->ks == KS_ADD && k == 1) {
		UNLESS(BLTU, BGEU, FL_DST(R_T0), FL_SRC2(R_T1));                                              /* B: dst < src2 */
	}
#undef UNLESS
	jit_cond(c, cc);
	jfix_branch(jb, f, BEQ, R_T0, R_ZERO);
}

/* the carry of the flags before into cpu->flags, as INC and DEC keep it (INCDEC_helper) */
static void jit_keep_cf(struct jit_ctx *c)
{
	struct jit_buf *jb = &c->b;
	const int mask = jit_mask_now(c);
	if (mask >= 0 && !(mask & CF)) return;   /* there already */
	if (c->ks == KS_SUB) {
		const int a = FL_SRC1(R_T0), b = FL_SRC2(R_T1);
		SLTU(R_T0, a, b);
	} else if (c->ks == KS_ADD) {
		const int d = FL_DST(R_T0), b = FL_SRC2(R_T1);
		SLTU(R_T0, d, b);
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

/* CF of the flags the code left into a0 (0 or 1; the helper takes the caller-saved registers and flushes
 * the flags: before the operands) */
static void jit_carry(struct jit_ctx *c)
{
	struct jit_buf *jb = &c->b;
	const int mask = jit_mask_now(c);
	if (mask >= 0 && !(mask & CF)) { LW(R_A0, R_S0, OFF(flags)); ANDI(R_A0, R_A0, CF); }
	else if (c->ks == KS_SUB) { const int a = FL_SRC1(R_T5), b = FL_SRC2(R_T6); SLTU(R_A0, a, b); }
	else if (c->ks == KS_ADD) { const int d = FL_DST(R_T5), b = FL_SRC2(R_T6); SLTU(R_A0, d, b); }
	else if (c->ks == KS_LOGIC) ADDI(R_A0, R_ZERO, 0);
	else jit_call(c, (const void *) jit_h_cf);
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

/* ---- the uops */
enum { JA_ADD, JA_OR, JA_ADC, JA_SBB, JA_AND, JA_SUB, JA_XOR, JA_CMP, JA_TEST };

/* ALU: a5 (destination's value, sign-extended), a4 (source's, sign-extended): the result in a3, the flags
 * pending (ADC SBB: in cc; a0 the carry in) */
static void jit_alu_op(struct jit_ctx *c, int a, int sz)
{
	struct jit_buf *jb = &c->b;
	switch (a) {
	case JA_ADD: case JA_SUB: case JA_CMP:
		if (a == JA_ADD) ADD(P_DST, P_SRC1, P_SRC2);
		else SUB(P_DST, P_SRC1, P_SRC2);
		jit_sext(c, P_DST, sz);
		jit_pend(c, a == JA_ADD ? CC_ADD : CC_SUB, FL_ALL, PF_SRC1 | PF_SRC2 | PF_DST, a == JA_ADD ? KS_ADD : KS_SUB);
		return;
	case JA_OR: case JA_AND: case JA_XOR: case JA_TEST:
		/* (sign-extended operands: the result is sign-extended too) */
		if (a == JA_OR) OR(P_DST, P_SRC1, P_SRC2);
		else if (a == JA_XOR) XOR(P_DST, P_SRC1, P_SRC2);
		else AND(P_DST, P_SRC1, P_SRC2);
		jit_pend(c, a == JA_OR ? CC_OR : a == JA_XOR ? CC_XOR : CC_AND, FL_LOGIC, PF_DST, KS_LOGIC);
		return;
	default:   /* ADC, SBB: all of cc from here (the flags before no longer anyone's) */
		if (a == JA_ADC) { ADD(P_DST, P_SRC1, P_SRC2); ADD(P_DST, P_DST, R_A0); }
		else { SUB(P_DST, P_SRC1, P_SRC2); SUB(P_DST, P_DST, R_A0); }
		jit_sext(c, P_DST, sz);
		SW(P_SRC1, R_S0, OFF(cc.src1));
		SW(P_SRC2, R_S0, OFF(cc.src2));
		SW(P_DST, R_S0, OFF(cc.dst));
		/* the op: ADC (0) or ADD (1), SBB (2) or SUB (3), as the carry was */
		ADDI(R_T6, R_ZERO, a == JA_ADC ? CC_ADD : CC_SUB);
		SUB(R_T6, R_T6, R_A0);
		SH(R_T6, R_S0, OFF(cc.op));
		c->pf.on = false;
		c->cc_op = -1;
		jit_cc(c, -1, FL_ALL);
		c->ks = KS_ZS;
		return;
	}
}

/* SHL SHR SAR ROL ROR RCL RCR (SHL_helper... in i386.c), by an immediate or CL */
enum { JS_SHL, JS_SHR, JS_SAR, JS_ROL, JS_ROR, JS_RCL, JS_RCR };

/* RCL RCR: by y = (count & 31) % (bits + 1), through CF (into cpu->flags with OF) */
static bool jit_rotc(struct jit_ctx *c, const struct pd_uop *u, bool rcl, bool mem, bool bycl, int sz)
{
	struct jit_buf *jb = &c->b;
	const int bits = 8 * sz, y = ((u8) u->i & 0x1f) % (bits + 1);
	struct jit_fixes f0 = { .n = 0 };
	if (!bycl && y == 0) {
		if (mem) jit_mem(c, u, R_A2, sz, true);
		return true;   /* (the access checked, as the handler does: nothing more) */
	}
	jit_carry(c);                            /* a0: CF (first: a helper takes a2) */
	jit_flush(c);
	if (mem) jit_mem(c, u, R_A2, sz, true);
	if (bycl) {
		jit_ld_reg(c, R_A3, 1, 1, false);
		ANDI(R_A3, R_A3, 0x1f);
		if (bits < 32) { ADDI(R_T1, R_ZERO, bits + 1); REMU(R_A3, R_A3, R_T1); }
		jfix_branch(jb, &f0, BEQ, R_A3, R_ZERO);   /* 0: nothing */
	} else {
		ADDI(R_A3, R_ZERO, y);
	}
	if (mem) jit_ld_mem(c, R_T0, sz, R_A2, false);
	else jit_ld_reg(c, R_T0, sz, u->rm, false);
	/* t2: the result; a4: CF; t3: OF */
	struct jit_fixes f1 = { .n = 0 };
	if (rcl) {
		SLL(R_T2, R_T0, R_A3);                       /* x << y */
		ADDI(R_T1, R_A3, -1);
		SLL(R_T3, R_A0, R_T1);                       /* cf << (y - 1) */
		OR(R_T2, R_T2, R_T3);
		if (bycl || y != 1) {
			if (bycl) jfix_branch(jb, &f1, BEQ, R_T1, R_ZERO);
			ADDI(R_T1, R_ZERO, bits + 1);
			SUB(R_T1, R_T1, R_A3);
			SRL(R_T3, R_T0, R_T1);                   /* x >> (bits + 1 - y) */
			OR(R_T2, R_T2, R_T3);
			jfix_bind(jb, &f1);
		}
		jit_sext(c, R_T2, sz);
		ADDI(R_T1, R_ZERO, bits);
		SUB(R_T1, R_T1, R_A3);
		SRL(R_A4, R_T0, R_T1);
		ANDI(R_A4, R_A4, 1);                         /* CF: x >> (bits - y) */
		SRLI(R_T3, R_T2, 31);
		XOR(R_T3, R_T3, R_A4);                       /* OF: the top bit ^ CF */
	} else {
		SRL(R_T2, R_T0, R_A3);                       /* x >> y */
		ADDI(R_T1, R_ZERO, bits);
		SUB(R_T1, R_T1, R_A3);
		SLL(R_T3, R_A0, R_T1);                       /* cf << (bits - y) */
		OR(R_T2, R_T2, R_T3);
		if (bycl || y != 1) {
			ADDI(R_T1, R_A3, -1);
			if (bycl) jfix_branch(jb, &f1, BEQ, R_T1, R_ZERO);
			ADDI(R_T1, R_ZERO, bits + 1);
			SUB(R_T1, R_T1, R_A3);
			SLL(R_T3, R_T0, R_T1);                   /* x << (bits + 1 - y) */
			OR(R_T2, R_T2, R_T3);
			jfix_bind(jb, &f1);
		}
		jit_sext(c, R_T2, sz);
		ADDI(R_T1, R_A3, -1);
		SRL(R_A4, R_T0, R_T1);
		ANDI(R_A4, R_A4, 1);                         /* CF: x >> (y - 1) */
		SLLI(R_T3, R_T2, 1);
		XOR(R_T3, R_T3, R_T2);
		SRLI(R_T3, R_T3, bits - 1);
		ANDI(R_T3, R_T3, 1);                         /* OF: the top two bits differ */
	}
	jit_st_rm(c, u, mem, R_T2, sz);
	jit_set_flag(c, R_A4, CF);
	jit_set_flag(c, R_T3, OF);
	const int ks0 = c->ks;
	jit_mask_clear(c, CF | OF);
	if (bycl) {
		jfix_bind(jb, &f0);
		c->cc_mask = -1;
		c->ks = ks0 == KS_NONE ? KS_NONE : KS_ZS;
	}
	return true;
}

/* SHLD SHRD by an immediate (SHLD_helper SHRD_helper): the flags pending (src1, dst), dst2 in cc */
static bool jit_shxd(struct jit_ctx *c, const struct pd_uop *u, bool left, bool mem, int sz)
{
	struct jit_buf *jb = &c->b;
	const int bits = 8 * sz;
	int n = (u8) u->i & 0x1f;
	if (mem) jit_mem(c, u, R_A2, sz, true);
	if (n == 0) return true;
	/* t0: the destination's value (x), t1: the source register's (y), zero-extended */
	if (mem) jit_ld_mem(c, R_T0, sz, R_A2, false);
	else jit_ld_reg(c, R_T0, sz, u->rm, false);
	jit_ld_reg(c, R_T1, sz, u->r, false);
	if (left) { MV(P_SRC1, R_T0); jit_sext(c, P_SRC1, sz); }
	int x = R_T0, y = R_T1;
	if (bits < n) { x = R_T1; y = R_T0; n -= bits; }   /* (undocumented) */
	if (!left) { MV(P_SRC1, x); jit_sext(c, P_SRC1, sz); }
	/* dst: (x << n) | (y >> (bits - n)) (SHRD: x >> n, y << (bits - n)); dst2 the same by n - 1, or x */
	if (left) { SLLI(P_DST, x, n); SRLI(R_T2, y, (bits - n) & 31); }
	else { SRLI(P_DST, x, n); SLLI(R_T2, y, (bits - n) & 31); }
	if (bits - n == 32 || (bits - n) < 0) ADDI(R_T2, R_ZERO, 0);
	OR(P_DST, P_DST, R_T2);
	jit_sext(c, P_DST, sz);
	if (n == 1) {
		MV(R_T3, x);
	} else {
		if (left) { SLLI(R_T3, x, n - 1); SRLI(R_T2, y, (bits - n + 1) & 31); }
		else { SRLI(R_T3, x, n - 1); SLLI(R_T2, y, (bits - n + 1) & 31); }
		OR(R_T3, R_T3, R_T2);
	}
	jit_sext(c, R_T3, sz);
	SW(R_T3, R_S0, OFF(cc.dst2));
	jit_pend(c, left ? CC_SHLD : CC_SHRD, FL_LOGIC, PF_SRC1 | PF_DST, KS_ZS);
	jit_st_rm(c, u, mem, P_DST, sz);
	return true;
}
static bool jit_shift(struct jit_ctx *c, const struct pd_uop *u, int op, bool mem, bool bycl, int sz)
{
	struct jit_buf *jb = &c->b;
	const int bits = 8 * sz, n = (u8) u->i & 0x1f;
	if (mem) jit_mem(c, u, R_A2, sz, true);
	if (!bycl && n == 0) return true;        /* (the access checked, as the handler does: nothing more) */
	if (!bycl && op <= JS_SAR) {
		/* by an immediate: the flags pending (src1 for SHR, dst), dst2 in cc */
		if (mem) jit_ld_mem(c, R_T0, sz, R_A2, op == JS_SAR);
		else jit_ld_reg(c, R_T0, sz, u->rm, op == JS_SAR);
		if (op == JS_SHL) {
			SLLI(P_DST, R_T0, n);
			/* (x >> (bits - y)) & 1: shifted by the low 5 bits of bits - y, as the handler's code does */
			SRLI(R_T3, R_T0, (bits - n) & 31);
		} else if (op == JS_SHR) {
			MV(P_SRC1, R_T0);
			jit_sext(c, P_SRC1, sz);
			SRLI(P_DST, R_T0, n);
			SRLI(R_T3, R_T0, n - 1);
		} else {
			SRAI(P_DST, R_T0, n);
			SRAI(R_T3, R_T0, n - 1);
		}
		jit_sext(c, P_DST, sz);
		ANDI(R_T3, R_T3, 1);
		SW(R_T3, R_S0, OFF(cc.dst2));
		jit_pend(c, op == JS_SHL ? CC_SHL : op == JS_SHR ? CC_SHR : CC_SAR, FL_LOGIC,
			 op == JS_SHR ? PF_SRC1 | PF_DST : PF_DST, KS_ZS);
		jit_st_rm(c, u, mem, P_DST, sz);
		return true;
	}
	/* by CL (0: the flags as they were) or ROL ROR: the flags in cc */
	const int ks0 = c->ks;
	struct jit_fixes f0 = { .n = 0 };
	if (bycl || op > JS_SAR) jit_flush(c);
	if (bycl) {
		/* a3: the count (CL & 31); 0: nothing */
		jit_ld_reg(c, R_A3, 1, 1, false);
		ANDI(R_A3, R_A3, 0x1f);
		jfix_branch(jb, &f0, BEQ, R_A3, R_ZERO);
	}
	if (mem) jit_ld_mem(c, R_T0, sz, R_A2, op == JS_SAR);
	else jit_ld_reg(c, R_T0, sz, u->rm, op == JS_SAR);
	if (op <= JS_SAR) {
		/* t2: the result, t3: the last bit out (dst2) */
		switch (op) {
		case JS_SHL:
			SLL(R_T2, R_T0, R_A3);
			ADDI(R_T1, R_ZERO, bits);
			SUB(R_T1, R_T1, R_A3);
			SRL(R_T3, R_T0, R_T1);
			break;
		case JS_SHR:
			MV(R_T1, R_T0);
			jit_sext(c, R_T1, sz);
			SW(R_T1, R_S0, OFF(cc.src1));
			SRL(R_T2, R_T0, R_A3);
			ADDI(R_T1, R_A3, -1);
			SRL(R_T3, R_T0, R_T1);
			break;
		default:
			SRA(R_T2, R_T0, R_A3);
			ADDI(R_T1, R_A3, -1);
			SRA(R_T3, R_T0, R_T1);
			break;
		}
		jit_sext(c, R_T2, sz);
		ANDI(R_T3, R_T3, 1);
		SW(R_T2, R_S0, OFF(cc.dst));
		SW(R_T3, R_S0, OFF(cc.dst2));
		jit_cc(c, op == JS_SHL ? CC_SHL : op == JS_SHR ? CC_SHR : CC_SAR, FL_LOGIC);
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
		struct jit_fixes fy = { .n = 0 };
		jfix_branch(jb, &fy, BNE, R_A4, R_ZERO);
		MV(R_T2, R_T0);
		jfix_bind(jb, &fy);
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

/* one uop (false: not one the code knows) */
static bool jit_uop(struct jit_ctx *c, const struct pd_uop *u, int hi)
{
	struct jit_buf *jb = &c->b;
	const struct pd_block *bk = c->bk;
	const int k = c->k;
	if (hi == PD_nop) return true;
	/* known code (fast_known.h): all registers through gprx */
	if (hi == PD_known) {
		if (u->i == FK_AM_TIMER) return true;
		c->segs |= (1u << SEG_DS) | (1u << SEG_SS);
		jit_flush(c);
		for (int r = 0; r < 8; r++) SW(G(r), R_S0, OFF(gprx) + 4 * r);
		jit_li(jb, R_A1, u->i);
		jit_li(jb, R_A2, (u32) (uintptr_t) bk->host);
		jit_call(c, (const void *) fast_known);
		for (int r = 0; r < 8; r++) if (r != 4) LW(G(r), R_S0, OFF(gprx) + 4 * r);
		return true;
	}
	if (hi == PD_end) {
		/* the block's end: on to the code after it, by the end's link slot */
		jit_flush(c);
		jit_jump_to(c, k, &u->link, bk->host + u->ip);
		c->dead = true;
		return true;
	}
	/* MOV: rr rm mr ri mi, b w d */
	if (hi >= PD_mov_rrb && hi <= PD_mov_mid) {
		const int f = (hi - PD_mov_rrb) / 3, sz = 1 << ((hi - PD_mov_rrb) % 3);
		switch (f) {
		case 0:
			if (sz == 4) jit_st_reg(c, G(u->r), 4, u->rm);
			else jit_st_reg(c, jit_rd(c, R_T0, sz, u->r, false), sz, u->rm);
			return true;
		case 1:
			jit_mem(c, u, R_A1, sz, false);
			if (sz == 4) { LW(G(u->r), R_A1, 0); return true; }
			jit_ld_mem(c, R_T0, sz, R_A1, false);
			jit_st_reg(c, R_T0, sz, u->r);
			return true;
		case 2:
			jit_mem(c, u, R_A1, sz, true);
			jit_st_mem(c, jit_low(c, R_T0, sz, u->r), sz, R_A1);
			return true;
		case 3:
			if (sz == 4) { jit_li(jb, G(u->rm), u->i); return true; }
			jit_li(jb, R_T0, u->i);
			jit_st_reg(c, R_T0, sz, u->rm);
			return true;
		case 4:
			jit_mem(c, u, R_A1, sz, true);
			if (u->i) { jit_li(jb, R_T0, u->i); jit_st_mem(c, R_T0, sz, R_A1); }
			else jit_st_mem(c, R_ZERO, sz, R_A1);
			return true;
		}
	}
	/* LODS STOS MOVS without REP (16- or 32-bit addresses; b w d): the accesses checked first, then the copy,
	 * then SI and DI on by the size, back if DF */
	if (hi >= PD_lods16b && hi <= PD_movs32d) {
		const int f = (hi - PD_lods16b) / 6, a16 = (hi - PD_lods16b) % 6 < 3, sz = 1 << ((hi - PD_lods16b) % 3);
		if (f != 1) {   /* LODS, MOVS: from sg:SI */
			int off = G(6);
			if (a16) { SLLI(R_T5, G(6), 16); SRLI(R_T5, R_T5, 16); off = R_T5; }
			jit_ptr(c, R_A1, PD_SG(u), off, sz, false);
		}
		if (f != 0) {   /* STOS, MOVS: to ES:DI */
			int off = G(7);
			if (a16) { SLLI(R_T5, G(7), 16); SRLI(R_T5, R_T5, 16); off = R_T5; }
			jit_ptr(c, R_A2, SEG_ES, off, sz, true);
		}
		if (f == 0) {
			jit_ld_mem(c, R_T0, sz, R_A1, false);
			jit_st_reg(c, R_T0, sz, 0);
		} else if (f == 1) {
			jit_st_mem(c, G(0), sz, R_A2);
		} else {
			jit_ld_mem(c, R_T0, sz, R_A1, false);
			jit_st_mem(c, R_T0, sz, R_A2);
		}
		/* t1: the step, sz or -sz by DF */
		LW(R_T0, R_S0, OFF(flags));
		SRLI(R_T0, R_T0, __builtin_ctz(DF));
		ANDI(R_T0, R_T0, 1);
		SLLI(R_T0, R_T0, sz == 1 ? 1 : sz == 2 ? 2 : 3);
		ADDI(R_T1, R_ZERO, sz);
		SUB(R_T1, R_T1, R_T0);
		for (int r = 6; r <= 7; r++) {
			if ((r == 6 && f == 1) || (r == 7 && f == 0)) continue;
			if (a16) { ADD(R_T2, G(r), R_T1); jit_st_reg(c, R_T2, 2, r); }
			else ADD(G(r), G(r), R_T1);
		}
		return true;
	}
	/* BT BTS BTR BTC Ev,Gv / Ev,Ib (w d): CF the bit (out of the lazy mask, as CLC's); in memory with a
	 * register's bit offset the word or dword it's in (the offset unsigned: of the low 16 bits for w) */
	if (hi >= PD_bt_rrw && hi <= PD_btc_mid) {
		const int g = hi - PD_bt_rrw, k = g >> 3, f = g & 7, sz = (f & 1) ? 4 : 2;
		const bool mem = f & 2, im = f & 4;
		const int v = R_A0;
		if (mem) {
			int off = jit_ea(c, u, R_T5);
			if (!im) {
				const int r = G(u->r);
				if (sz == 2) { SLLI(R_T6, r, 16); SRLI(R_T6, R_T6, 20); SLLI(R_T6, R_T6, 1); }
				else { SRLI(R_T6, r, 5); SLLI(R_T6, R_T6, 2); }
				ADD(R_T5, off, R_T6);
				off = R_T5;
			}
			jit_ptr(c, R_A2, PD_SG(u), off, sz, k != 0);
			jit_ld_mem(c, v, sz, R_A2, false);
		} else {
			jit_ld_reg(c, v, sz, u->rm, false);
		}
		if (im) ADDI(R_T1, R_ZERO, (int) (u->i & (sz * 8 - 1)));
		else ANDI(R_T1, G(u->r), sz * 8 - 1);
		SRL(R_T2, v, R_T1);
		ANDI(R_T2, R_T2, 1);   /* the bit */
		if (k) {
			ADDI(R_T3, R_ZERO, 1);
			SLL(R_T3, R_T3, R_T1);
			if (k == 1) OR(v, v, R_T3);
			else if (k == 2) { XORI(R_T3, R_T3, -1); AND(v, v, R_T3); }
			else XOR(v, v, R_T3);
			if (mem) jit_st_mem(c, v, sz, R_A2);
			else jit_st_reg(c, v, sz, u->rm);
		}
		jit_mask_clear(c, CF);
		jit_set_flag(c, R_T2, CF);
		return true;
	}
	/* REP STOS MOVS: fast_rep, the registers through gprx (its segments in jit_segs: none null); 0 (not all
	 * done, the registers as far as it got): before the uop (the handler's then) */
	if (hi >= PD_rstos16b && hi <= PD_rmovs32d) {
		const bool movs = hi >= PD_rmovs16b;
		c->segs |= (1u << SEG_ES) | (movs ? 1u << PD_SG(u) : 0);
		jit_flush(c);   /* (a3 a4 a5 are the helper's then) */
		static const u8 rr[4] = { 0, 1, 6, 7 };
		for (int i = 0; i < 4; i++) SW(G(rr[i]), R_S0, OFF(gprx) + 4 * rr[i]);
		jit_li(jb, R_A1, (u32) hi);
		ADDI(R_A2, R_ZERO, PD_SG(u));
		ADDI(R_A3, R_ZERO, 0);
		ADDI(R_A4, R_ZERO, 0);
		ADDI(R_A5, R_ZERO, 0);
		jit_call(c, (const void *) fast_rep);
		for (int i = 1; i < 4; i++) LW(G(rr[i]), R_S0, OFF(gprx) + 4 * rr[i]);
		jit_exit_if(c, BEQ, R_A0, R_ZERO);
		return true;
	}
	/* ALU: add or adc sbb and sub xor cmp test, each rr rm mr ri mi x b w d */
	if (hi >= PD_add_rrb && hi <= PD_test_mid) {
		const int a = (hi - PD_add_rrb) / 15, f = (hi - PD_add_rrb) % 15 / 3, sz = 1 << ((hi - PD_add_rrb) % 3);
		const bool wb = a != JA_CMP && a != JA_TEST;
		const s32 imm = sz == 1 ? (s32) (s8) u->i : sz == 2 ? (s32) (s16) u->i : (s32) u->i;
		if (a == JA_ADC || a == JA_SBB) jit_carry(c);   /* a0 (first: a helper takes a1 a2) */
		/* the operands: a5 the destination's, a4 the source's (after the access's checks) */
		switch (f) {
		case 0: jit_ld_reg(c, P_SRC1, sz, u->rm, true); jit_ld_reg(c, P_SRC2, sz, u->r, true); break;
		case 1: jit_mem(c, u, R_A1, sz, false); jit_ld_reg(c, P_SRC1, sz, u->r, true); jit_ld_mem(c, P_SRC2, sz, R_A1, true); break;
		case 2: jit_mem(c, u, R_A1, sz, wb); jit_ld_mem(c, P_SRC1, sz, R_A1, true); jit_ld_reg(c, P_SRC2, sz, u->r, true); break;
		case 3: jit_ld_reg(c, P_SRC1, sz, u->rm, true); jit_li(jb, P_SRC2, (u32) imm); break;
		case 4: jit_mem(c, u, R_A1, sz, wb); jit_ld_mem(c, P_SRC1, sz, R_A1, true); jit_li(jb, P_SRC2, (u32) imm); break;
		}
		jit_alu_op(c, a, sz);
		if (wb) {
			if (f == 2 || f == 4) jit_st_mem(c, P_DST, sz, R_A1);
			else jit_st_reg(c, P_DST, sz, f == 1 ? u->r : u->rm);
		}
		return true;
	}
	/* INC, DEC: r m x b w d */
	if (hi >= PD_inc_rb && hi <= PD_dec_md) {
		const int g = (hi - PD_inc_rb) / 3, sz = 1 << ((hi - PD_inc_rb) % 3);
		const bool dec = g >= 2, mem = g & 1;
		/* (first: its helper takes the caller-saved registers; an exit after it changes nothing the guest
		 * sees, the mask still having CF) */
		jit_keep_cf(c);
		if (mem) { jit_mem(c, u, R_A2, sz, true); jit_ld_mem(c, R_T0, sz, R_A2, true); ADDI(P_DST, R_T0, dec ? -1 : 1); }
		else ADDI(P_DST, jit_rd(c, R_T0, sz, u->rm, true), dec ? -1 : 1);
		jit_sext(c, P_DST, sz);
		jit_pend(c, (dec ? CC_DEC8 : CC_INC8) + (sz == 1 ? 0 : sz == 2 ? 1 : 2), PF | AF | ZF | SF | OF, PF_DST,
			 KS_INCDEC);
		jit_st_rm(c, u, mem, P_DST, sz);
		return true;
	}
	switch (hi) {
	case PD_push_rw: case PD_push_rd: case PD_push_iw: case PD_push_id: {
		const int sz = hi == PD_push_rw || hi == PD_push_iw ? 2 : 4;
		const bool sp32 = c->sp_mask == 0xffffffffu;
		if (sp32) { ADDI(R_T5, G(4), -sz); jit_ptr(c, R_T4, SEG_SS, R_T5, sz, true); }
		else jit_stack(c, R_T4, -sz, sz, true, R_A2);
		int v;
		if (hi == PD_push_rw || hi == PD_push_rd) v = G(u->r);
		else if (u->i) { jit_li(jb, R_T0, u->i); v = R_T0; }
		else v = R_ZERO;
		jit_st_mem(c, v, sz, R_T4);   /* (PUSH ESP: the value before) */
		if (sp32) ADDI(G(4), G(4), -sz);
		else jit_set_sp(c, R_A2);
		return true;
	}
	case PD_pop_rw: case PD_pop_rd: {
		const int sz = hi == PD_pop_rw ? 2 : 4;
		if (c->sp_mask == 0xffffffffu) {
			jit_ptr(c, R_T4, SEG_SS, G(4), sz, false);
			if (sz == 4) {
				jit_ld_mem(c, G(u->r), 4, R_T4, false);
				if (u->r != 4) ADDI(G(4), G(4), 4);   /* (POP ESP: the value popped) */
				return true;
			}
			jit_ld_mem(c, R_T0, 2, R_T4, false);
			ADDI(G(4), G(4), 2);
			jit_st_reg(c, R_T0, 2, u->r);
			return true;
		}
		jit_stack(c, R_A1, 0, sz, false, R_A2);
		jit_ld_mem(c, R_T0, sz, R_A1, false);
		ADDI(R_A2, R_A2, sz);
		jit_set_sp(c, R_A2);
		jit_st_reg(c, R_T0, sz, u->r);   /* (POP ESP: the value popped wins) */
		return true;
	}
	case PD_leaw: case PD_lead:
		jit_st_reg(c, jit_ea(c, u, R_T0), hi == PD_leaw ? 2 : 4, u->r);
		return true;
	case PD_zbw_r: case PD_zbd_r: case PD_zwd_r: case PD_sbw_r: case PD_sbd_r: case PD_swd_r:
	case PD_zbw_m: case PD_zbd_m: case PD_zwd_m: case PD_sbw_m: case PD_sbd_m: case PD_swd_m: {
		const bool sx = hi >= PD_sbw_r, mem = (hi - (sx ? PD_sbw_r : PD_zbw_r)) & 1;
		const int n = (hi - (sx ? PD_sbw_r : PD_zbw_r)) >> 1;   /* 0 bw, 1 bd, 2 wd */
		const int from = n == 2 ? 2 : 1, to = n == 0 ? 2 : 4;
		if (mem) {
			jit_mem(c, u, R_A1, from, false);
			if (to == 4) { jit_ld_mem(c, G(u->r), from, R_A1, sx); return true; }
			jit_ld_mem(c, R_T0, from, R_A1, sx);
			jit_st_reg(c, R_T0, to, u->r);
		} else {
			jit_st_reg(c, jit_rd(c, R_T0, from, u->rm, sx), to, u->r);
		}
		return true;
	}
	case PD_jmp16: case PD_jmp32:
		jit_flush(c);
		jit_jump_rel(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->d);
		c->dead = true;
		return true;
	case PD_call16: case PD_call32: {
		const int sz = hi == PD_call16 ? 2 : 4;
		jit_stack(c, R_A1, -sz, sz, true, R_A2);
		jit_li(jb, R_T0, (u32) (uintptr_t) (bk->host + u[1].ip));
		SUB(R_T0, R_T0, R_S8);                   /* the return address: the next instruction's eip */
		jit_set_sp(c, R_A2);
		jit_st_mem(c, R_T0, sz, R_A1);
		jit_flush(c);
		jit_jump_rel(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->d);
		c->dead = true;
		return true;
	}
	case PD_ret16: case PD_ret32: case PD_reti16: case PD_reti32: {
		const int sz = hi == PD_ret16 || hi == PD_reti16 ? 2 : 4;
		jit_stack(c, R_A1, 0, sz, false, R_A2);
		jit_ld_mem(c, R_T0, sz, R_A1, false);
		const int pop = sz + (hi == PD_reti16 || hi == PD_reti32 ? (u16) u->d : 0);
		if (pop < 2048) ADDI(R_A2, R_A2, pop);
		else { jit_li(jb, R_T1, pop); ADD(R_A2, R_A2, R_T1); }
		jit_set_sp(c, R_A2);
		jit_flush(c);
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
	if (hi >= PD_rcl_rib && hi <= PD_rcr_mcd) {
		const int n = hi - PD_rcl_rib, f = n % 12 / 3;
		return jit_rotc(c, u, n < 12, f >= 2, f & 1, 1 << (n % 3));
	}
	if (hi >= PD_shld_rw && hi <= PD_shrd_md) {
		const int n = hi - PD_shld_rw;
		return jit_shxd(c, u, n < 4, (n & 3) >= 2, n & 1 ? 4 : 2);
	}
	/* NOT NEG */
	if (hi >= PD_not_rb && hi <= PD_neg_md) {
		const int g = (hi - PD_not_rb) / 3, sz = 1 << ((hi - PD_not_rb) % 3);
		const bool mem = g & 1, neg = g >= 2;
		if (!neg) {
			jit_ld_rm(c, u, mem, R_T0, sz, false, true);
			XORI(R_T0, R_T0, -1);
			jit_st_rm(c, u, mem, R_T0, sz);
			return true;
		}
		jit_ld_rm(c, u, mem, P_SRC1, sz, true, true);
		SUB(P_DST, R_ZERO, P_SRC1);
		jit_sext(c, P_DST, sz);
		jit_pend(c, CC_NEG8 + (sz == 1 ? 0 : sz == 2 ? 1 : 2), FL_ALL, PF_SRC1 | PF_DST, KS_ZS);
		jit_st_rm(c, u, mem, P_DST, sz);
		return true;
	}
	/* MUL IMUL (one operand: AL AX EAX by it) */
	if (hi >= PD_mul_rb && hi <= PD_imul_md) {
		const int g = (hi - PD_mul_rb) / 3, sz = 1 << ((hi - PD_mul_rb) % 3);
		const bool mem = g & 1, sgn = g >= 2;
		jit_ld_rm(c, u, mem, P_SRC2, sz, sgn, false);
		jit_ld_reg(c, P_SRC1, sz, 0, sgn);
		MUL(P_DST, P_SRC1, P_SRC2);
		if (sz == 1 && !sgn) jit_sext(c, P_DST, 2);
		if (sz == 4) {
			if (sgn) MULH(R_T3, P_SRC1, P_SRC2); else MULHU(R_T3, P_SRC1, P_SRC2);
			SW(R_T3, R_S0, OFF(cc.dst2));
		}
		jit_pend(c, (sgn ? CC_IMUL8 : CC_MUL8) + (sz == 1 ? 0 : sz == 2 ? 1 : 2), FL_ALL,
			 PF_SRC1 | PF_SRC2 | PF_DST, KS_ZS);
		if (sz == 1) {
			jit_st_reg(c, P_DST, 2, 0);
		} else if (sz == 2) {
			jit_st_reg(c, P_DST, 2, 0);
			SRLI(R_T3, P_DST, 16);
			jit_st_reg(c, R_T3, 2, 2);
		} else {
			jit_st_reg(c, P_DST, 4, 0);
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
			jit_st_mem(c, jit_low(c, R_T1, sz, u->r), sz, R_A2);
			jit_st_reg(c, R_T0, sz, u->r);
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
			jit_ld_rm(c, u, mem, P_SRC2, sz, true, false);
			jit_ld_reg(c, P_SRC1, sz, u->r, true);
		} else {
			jit_ld_rm(c, u, mem, P_SRC1, sz, true, false);
			jit_li(jb, P_SRC2, sz == 2 ? (u32) (s32) (s16) u->i : u->i);
		}
		MUL(P_DST, P_SRC1, P_SRC2);
		if (sz == 4) { MULH(R_T3, P_SRC1, P_SRC2); SW(R_T3, R_S0, OFF(cc.dst2)); }
		jit_pend(c, sz == 2 ? CC_IMUL16 : CC_IMUL32, FL_ALL, PF_SRC1 | PF_SRC2 | PF_DST, KS_ZS);
		jit_st_reg(c, P_DST, sz, u->r);
		return true;
	}
	case PD_setcc_r: case PD_setcc_m:
		jit_cond(c, u->i & 15);                 /* t0: 0 or 1 (before the access: the helper takes a2) */
		if (hi == PD_setcc_r) jit_st_reg(c, R_T0, 1, u->rm);
		else { MV(R_A0, R_T0); jit_mem(c, u, R_A2, 1, true); SB(R_A0, R_A2, 0); }
		return true;
	case PD_clc: case PD_stc:
		jit_mask_clear(c, CF);
		LW(R_T0, R_S0, OFF(flags));
		if (hi == PD_clc) ANDI(R_T0, R_T0, ~CF); else ORI(R_T0, R_T0, CF);
		SW(R_T0, R_S0, OFF(flags));
		return true;
	case PD_cmc:
		jit_carry(c);
		jit_mask_clear(c, CF);
		XORI(R_A0, R_A0, 1);
		jit_set_flag(c, R_A0, CF);
		return true;
	case PD_div_rb: case PD_div_rw: case PD_div_rd: case PD_div_mb: case PD_div_mw: case PD_div_md:
	case PD_idiv_rb: case PD_idiv_rw: case PD_idiv_rd: case PD_idiv_mb: case PD_idiv_mw: case PD_idiv_md: {
		/* the helper (a #DE: before the uop), EAX EDX back from gprx */
		const bool sgn = hi >= PD_idiv_rb, mem = ((hi - (sgn ? PD_idiv_rb : PD_div_rb)) / 3) & 1;
		const int sz = 1 << ((hi - (sgn ? PD_idiv_rb : PD_div_rb)) % 3);
		jit_flush(c);   /* (a3 a4 a5 are the helper's then) */
		jit_ld_rm(c, u, mem, R_A1, sz, false, false);
		MV(R_A2, G(0));
		MV(R_A3, G(2));
		ADDI(R_A4, R_ZERO, sz | (sgn ? 8 : 0));
		jit_call(c, (const void *) jit_h_div);
		jit_exit_if(c, BEQ, R_A0, R_ZERO);
		LW(G(0), R_S0, OFF(gprx[0].r32));
		LW(G(2), R_S0, OFF(gprx[2].r32));
		if (!sgn && sz < 4) c->cc_op = c->cc_mask = -1;   /* (the quirks' ZF) */
		return true;
	}
	case PD_pushaw: case PD_pushad: {
		const int sz = hi == PD_pushaw ? 2 : 4;
		jit_stack(c, R_A1, -8 * sz, 8 * sz, true, R_A2);
		for (int i = 0; i < 8; i++) {
			const int v = jit_rd(c, R_T0, sz, i, false);   /* (ESP: the one before) */
			if (sz == 4) SW(v, R_A1, 28 - 4 * i); else SH(v, R_A1, 14 - 2 * i);
		}
		jit_set_sp(c, R_A2);
		return true;
	}
	case PD_popaw: case PD_popad: {
		const int sz = hi == PD_popaw ? 2 : 4;
		jit_stack(c, R_A1, 0, 8 * sz, false, R_A2);
		for (int i = 0; i < 8; i++) {
			if (i == 4) continue;
			if (sz == 4) LW(G(i), R_A1, 28 - 4 * i);
			else { LHU(R_T0, R_A1, 14 - 2 * i); jit_st_reg(c, R_T0, 2, i); }
		}
		ADDI(R_T0, G(4), 8 * sz);
		jit_set_sp(c, R_T0);
		return true;
	}
	case PD_enterw: case PD_enterd: {
		/* (level 0) push EBP, EBP := the new ESP, ESP -= the frame's size */
		const int sz = hi == PD_enterw ? 2 : 4;
		jit_stack(c, R_A1, -sz, sz, true, R_A2);
		jit_st_mem(c, jit_rd(c, R_T0, sz, 5, false), sz, R_A1);
		jit_st_reg(c, R_A2, sz, 5);
		jit_li(jb, R_T0, (u16) u->i);
		SUB(R_T0, R_A2, R_T0);
		jit_set_sp(c, R_T0);
		return true;
	}
	case PD_cli:
		/* IF := 0 (IOPL below CPL: tiny386's #GP) */
		LW(R_T0, R_S0, OFF(flags));
		LW(R_T1, R_S0, OFF(cpl));
		SRLI(R_T2, R_T0, 12);
		ANDI(R_T2, R_T2, 3);
		jit_exit_if(c, BLT, R_T2, R_T1);
		ANDI(R_T0, R_T0, ~IF);
		SW(R_T0, R_S0, OFF(flags));
		return true;
	case PD_sti:
		/* IF := 1 (IOPL below CPL: tiny386's #GP; an interrupt waiting: before the uop, fast_ops.h's lets it
		 * in after the next instruction) */
		LW(R_T0, R_S0, OFF(flags));
		LW(R_T1, R_S0, OFF(cpl));
		SRLI(R_T2, R_T0, 12);
		ANDI(R_T2, R_T2, 3);
		jit_exit_if(c, BLT, R_T2, R_T1);
		LBU(R_T1, R_S0, OFF(intr));
		jit_exit_if(c, BNE, R_T1, R_ZERO);
		ORI(R_T0, R_T0, IF);
		SW(R_T0, R_S0, OFF(flags));
		return true;
	case PD_popfw: case PD_popfd: {
		/* the value popped to the helper (0: before the uop); all the flags in flags then */
		const int sz = hi == PD_popfw ? 2 : 4;
		jit_flush(c);
		jit_stack(c, R_A1, 0, sz, false, R_A2);
		jit_ld_mem(c, R_A1, sz, R_A1, false);
		ADDI(R_A2, R_ZERO, sz);
		jit_call(c, (const void *) jit_h_popf);
		jit_exit_if(c, BEQ, R_A0, R_ZERO);
		c->cc_op = -1;
		c->cc_mask = 0;
		c->ks = KS_NONE;
		ADDI(R_T0, G(4), sz);
		jit_set_sp(c, R_T0);
		return true;
	}
	case PD_pushfw: case PD_pushfd: {
		const int sz = hi == PD_pushfw ? 2 : 4;
		jit_call(c, (const void *) jit_h_flags);
		jit_exit_if(c, BEQ, R_A0, R_ZERO);
		c->cc_op = -1;
		c->cc_mask = 0;   /* (all in flags now) */
		c->ks = KS_NONE;
		if (sz == 4) { jit_li(jb, R_T0, ~(u32) (RF | VM)); AND(R_A0, R_A0, R_T0); }
		jit_stack(c, R_A1, -sz, sz, true, R_A2);
		jit_st_mem(c, R_A0, sz, R_A1);
		jit_set_sp(c, R_A2);
		return true;
	}
	case PD_mov_rs:
		LW(R_T0, R_S0, OFF(seg[u->r].sel));
		jit_st_reg(c, R_T0, u->i ? 2 : 4, u->rm);
		return true;
	case PD_mov_ms:
		jit_mem(c, u, R_A1, 2, true);
		LW(R_T0, R_S0, OFF(seg[u->r].sel));
		jit_st_mem(c, R_T0, 2, R_A1);
		return true;
	case PD_push_sw: case PD_push_sd: {
		/* (a 32-bit push stores the selector's two bytes) */
		const int sz = hi == PD_push_sw ? 2 : 4;
		jit_stack(c, R_A1, -sz, 2, true, R_A2);
		LW(R_T0, R_S0, OFF(seg[u->r].sel));
		jit_st_mem(c, R_T0, 2, R_A1);
		jit_set_sp(c, R_A2);
		return true;
	}
	case PD_mov_sr: case PD_mov_sm: case PD_pop_sw: case PD_pop_sd: case PD_lesw: case PD_lesd: {
		/* the selector in a2 (LES...: the offset kept), the helper; a fault: before the uop; other null segments
		 * or bases (s9): out after it */
		const bool les = hi == PD_lesw || hi == PD_lesd;
		const int sg = les ? (int) u->i : u->r, sz = hi == PD_lesd ? 4 : 2;
		if (sg != SEG_ES && sg != SEG_DS && sg != SEG_FS && sg != SEG_GS) return false;   /* (SS, CS: tiny386's) */
		if (hi == PD_mov_sr) {
			const int v = jit_rd(c, R_T0, 2, u->rm, false);
			if (v != R_A2) MV(R_A2, v);
		} else if (hi == PD_mov_sm) {
			jit_mem(c, u, R_A1, 2, false);
			LHU(R_A2, R_A1, 0);
		} else if (les) {
			jit_mem(c, u, R_A1, sz + 2, false);
			jit_ld_mem(c, R_T0, sz, R_A1, false);
			SW(R_T0, R_SP, JF_TMP);
			LHU(R_A2, R_A1, sz);
		} else {
			jit_stack(c, R_A1, 0, 2, false, R_A2);
			LHU(R_A2, R_A1, 0);
		}
		ADDI(R_A1, R_ZERO, sg);
		jit_call(c, (const void *) jit_h_seg);
		jit_exit_if(c, BLT, R_A0, R_ZERO);
		if (les) {
			LW(R_T0, R_SP, JF_TMP);
			jit_st_reg(c, R_T0, sz, u->r);
		} else if (hi == PD_pop_sw || hi == PD_pop_sd) {
			ADDI(R_T0, G(4), hi == PD_pop_sw ? 2 : 4);
			jit_set_sp(c, R_T0);
		}
		c->k = k + 1;
		jit_exit_if(c, BNE, R_A0, R_S9);
		c->k = k;
		return true;
	}
	case PD_cld: case PD_std:
		LW(R_T0, R_S0, OFF(flags));
		if (hi == PD_cld) ANDI(R_T0, R_T0, ~DF); else ORI(R_T0, R_T0, DF);
		SW(R_T0, R_S0, OFF(flags));
		return true;
	case PD_cbw: jit_st_reg(c, jit_rd(c, R_T0, 1, 0, true), 2, 0); return true;
	case PD_cwde: jit_st_reg(c, jit_rd(c, R_T0, 2, 0, true), 4, 0); return true;
	case PD_cwd: SRAI(R_T0, jit_rd(c, R_T0, 2, 0, true), 31); jit_st_reg(c, R_T0, 2, 2); return true;
	case PD_cdq: SRAI(G(2), G(0), 31); return true;
	case PD_leavew: case PD_leaved: {
		/* ESP := EBP + size, EBP := [SS:EBP] */
		const int sz = hi == PD_leavew ? 2 : 4;
		if (c->sp_mask != 0xffffffffu) { SLLI(R_T0, G(5), 16); SRLI(R_T0, R_T0, 16); }
		else MV(R_T0, G(5));
		jit_ptr(c, R_A1, SEG_SS, R_T0, sz, false);
		jit_ld_mem(c, R_T1, sz, R_A1, false);
		ADDI(R_T2, G(5), sz);
		jit_set_sp(c, R_T2);
		jit_st_reg(c, R_T1, sz, 5);
		return true;
	}
	case PD_push_mw: case PD_push_md: {
		const int sz = hi == PD_push_mw ? 2 : 4;
		jit_mem(c, u, R_A1, sz, false);
		jit_ld_mem(c, R_A0, sz, R_A1, false);
		jit_stack(c, R_A1, -sz, sz, true, R_A2);
		jit_set_sp(c, R_A2);
		jit_st_mem(c, R_A0, sz, R_A1);
		return true;
	}
	case PD_loop16: case PD_loop32: case PD_loope16: case PD_loope32: case PD_loopne16: case PD_loopne32:
	case PD_jcxz16: case PD_jcxz32: {
		const bool w = hi == PD_loop16 || hi == PD_loope16 || hi == PD_loopne16 || hi == PD_jcxz16;
		const int sz = w ? 2 : 4;
		struct jit_fixes f = { .n = 0 };
		if (hi == PD_loope16 || hi == PD_loope32 || hi == PD_loopne16 || hi == PD_loopne32) {
			jit_cond(c, 4);                     /* ZF (first: the helper) */
			MV(R_A0, R_T0);
		}
		if (hi != PD_jcxz16 && hi != PD_jcxz32) {
			if (sz == 4) {
				ADDI(G(1), G(1), -1);
				jfix_branch(jb, &f, BEQ, G(1), R_ZERO);   /* the count 0: on */
			} else {
				ADDI(R_T1, G(1), -1);
				jit_st_reg(c, R_T1, 2, 1);
				SLLI(R_T1, R_T1, 16);
				jfix_branch(jb, &f, BEQ, R_T1, R_ZERO);
			}
			if (hi == PD_loope16 || hi == PD_loope32) jfix_branch(jb, &f, BEQ, R_A0, R_ZERO);
			if (hi == PD_loopne16 || hi == PD_loopne32) jfix_branch(jb, &f, BNE, R_A0, R_ZERO);
		} else {
			jfix_branch(jb, &f, BNE, jit_rd(c, R_T1, sz, 1, false), R_ZERO);
		}
		jit_jump_rel_taken(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->d);
		jfix_bind(jb, &f);
		return true;
	}
	case PD_jmpi_rw: case PD_jmpi_rd: case PD_jmpi_mw: case PD_jmpi_md:
	case PD_calli_rw: case PD_calli_rd: case PD_calli_mw: case PD_calli_md: {
		const bool call = hi >= PD_calli_rw;
		const int n = hi - (call ? PD_calli_rw : PD_jmpi_rw), sz = n & 1 ? 4 : 2;
		/* a0: the target's eip */
		if (n >= 2) { jit_mem(c, u, R_A1, sz, false); jit_ld_mem(c, R_A0, sz, R_A1, false); }
		else jit_ld_reg(c, R_A0, sz, u->rm, false);
		if (call) {
			jit_stack(c, R_A1, -sz, sz, true, R_A2);
			jit_li(jb, R_T0, (u32) (uintptr_t) (bk->host + u[1].ip));
			SUB(R_T0, R_T0, R_S8);
			jit_set_sp(c, R_A2);
			jit_st_mem(c, R_T0, sz, R_A1);
		}
		jit_flush(c);
		ADD(R_A3, R_A0, R_S8);
		jit_jump(c, k + 1, &u->link);
		c->dead = true;
		return true;
	}
	}
#ifdef PD_X87_ENABLED
	/* x87: helpers (the flags may change: cpu_setflags; FSTSW AX writes AX) */
	if (hi == PD_x87_reg) {
		const bool ax = u->i == 7 && u->r == 4;   /* DF E0: FSTSW AX */
		if (ax) SW(G(0), R_S0, OFF(gprx));
		jit_li(jb, R_A1, (u32) (u->i | u->r << 3 | u->rm << 6));
		jit_call(c, (const void *) jit_h_x87_reg);
		jit_exit_if(c, BEQ, R_A0, R_ZERO);
		if (ax) LW(G(0), R_S0, OFF(gprx));
		c->cc_op = c->cc_mask = -1;
		c->ks = KS_NONE;
		return true;
	}
	if (hi == PD_x87_mem) {
		/* FLD FST FSTP m64: the access checked, its eight bytes moved */
		jit_mem(c, u, R_A2, 8, u->r != 0);
		ADDI(R_A1, R_ZERO, u->r);
		jit_call(c, (const void *) jit_h_x87_mov64);
		jit_exit_if(c, BEQ, R_A0, R_ZERO);
		return true;
	}
	if (hi == PD_x87_memg) {
		/* the others: fpu_exec2 (its stores tiny386's: they may mark blocks, this one too, so back to fast_exec after it) */
		{
			const int off = jit_ea(c, u, R_A2);
			if (off != R_A2) MV(R_A2, off);
		}
		jit_li(jb, R_A1, (u32) (u->i | u->r << 3 | (u->rm & 1) << 6 | PD_SG(u) << 8));
		jit_call(c, (const void *) jit_h_x87_memg);
		jit_exit_if(c, BEQ, R_A0, R_ZERO);
		c->cc_op = c->cc_mask = -1;
		c->ks = KS_NONE;
		c->k = k + 1;
		jit_exit_k(c, k + 1);
		c->dead = true;
		return true;
	}
#endif
	if (hi >= PD_j16_0 && hi <= PD_j32_f) {
		/* Jcc: on if not taken, else the jump */
		struct jit_fixes f = { .n = 0 };
		jit_unless(c, &f, (hi - PD_j16_0) & 15);
		jit_jump_rel_taken(c, k + 1, &u->link, bk->host + u[1].ip, (s32) u->d);
		jfix_bind(jb, &f);
		return true;
	}
	return false;
}

/* the shared parts: the exit (a0 = k: the steps left, the guest's registers, the frame's back), the entry (the
 * frame, the pointers the code keeps, the guest's registers, then the block's code: a2), the jumps */
static bool jit_shared(void)
{
	struct jit_buf eb = { jit_code, jit_code + 4096 / sizeof(jcode), false }, *jb = &eb;   /* (they take a few hundred) */
	jit_exit = jb->p;
	SW(R_S6, R_S5, RUN(steps));
	for (int r = 0; r < 8; r++) SW(jit_greg[r], R_S0, OFF(gprx) + 4 * r);
	LW(R_RA, R_SP, JF_RA);
	for (int i = 0; i < 12; i++) LW(jit_sreg[i], R_SP, JF_S(i));
	ADDI(R_SP, R_SP, JF_SIZE);
	JALR(R_ZERO, R_RA, 0);
	jit_entry = jb->p;
	ADDI(R_SP, R_SP, -JF_SIZE);
	SW(R_RA, R_SP, JF_RA);
	for (int i = 0; i < 12; i++) SW(jit_sreg[i], R_SP, JF_S(i));
	MV(R_S0, R_A0);
	MV(R_S5, R_A1);
	jit_lw_abs(jb, R_S1, &ftlb);
	LW(R_S6, R_S5, RUN(steps));
	LW(R_S7, R_S5, RUN(ep));
	LW(R_S8, R_S5, RUN(ipd));
	LW(R_S9, R_S5, RUN(nullsegs));
	for (int r = 0; r < 8; r++) LW(jit_greg[r], R_S0, OFF(gprx) + 4 * r);
	JALR(R_ZERO, R_A2, 0);
	for (int k16 = 0; k16 < 2; k16++)
		for (int s16 = 0; s16 < 2; s16++) jit_slow[k16][s16] = jit_slow_stub(jb, k16, s16);
	for (int s16 = 0; s16 < 2; s16++) jit_linkfail[s16] = jit_linkfail_stub(jb, s16);
	jit_access_fail = jit_access_fail_stub(jb);
	jit_fill = jit_fill_stub(jb);
	for (int w = 0; w < 2; w++)
		for (int z = 0; z < 4; z++) jit_access[w][z] = jit_access_stub(jb, w, 1 << z);
	jit_pf_exits(jb);
	if (eb.full || jit_imm_bad) return false;
	jit_code_sync(jit_code, (eb.p - jit_code) * sizeof(jcode));
	jit_first = jit_free = eb.p;
	jit_clear = jit_code + jit_code_bytes / sizeof(jcode);
	return true;
}

#ifndef JIT_ASYNC
/* Room for a block's code at jit_free. The code is a ring: when its end is near, the blocks are written from
 * the start again, the oldest code (JIT_EVICT at a time) taken from its blocks first; they are compiled again
 * when they've run JIT_HOT times more. (All code went at once before: Windows 95 had the hot loops of Golf
 * compiled again every 10 s.) Code reaches other blocks' code only through their jit[] and jlink[] (its start),
 * and every block with code is a tenured one: those are all that need looking at. */
#ifndef JIT_EVICT
#define JIT_EVICT (64 << 10)
#endif
static void jit_evict(const jcode *from, const jcode *to)
{
	for (int s = 0; s < PD_TSEGS; s++)
		for (u8 *p = PD_TSEG(s); p < pd_tseg_end[s];) {
			struct pd_block *bk = (struct pd_block *) p;
			p += PD_SIZE(bk);
			for (int i = 0; i < 2; i++)
				if (bk->jit[i] && (const jcode *) bk->jlink[i] >= from && (const jcode *) bk->jlink[i] < to) {
					bk->jit[i] = NULL;
					bk->jlink[i] = jit_linkfail[i];
					bk->jit_done &= ~(1 << i);
					bk->jit_hits = 0;
				}
		}
}
static void jit_room(void)
{
	jcode *const end = jit_code + jit_code_bytes / sizeof(jcode);
	if (jit_free + JIT_BLOCK_MOST / sizeof(jcode) > end) {
		jit_free = jit_clear = jit_first;
		jit_st.flushes++;
	}
	while (jit_clear < jit_free + JIT_BLOCK_MOST / sizeof(jcode)) {
		jcode *const to = end - jit_clear > (ptrdiff_t) (JIT_EVICT / sizeof(jcode)) ? jit_clear + JIT_EVICT / sizeof(jcode) : end;
		jit_evict(jit_clear, to);
		jit_clear = to;
	}
}
#endif

#ifdef JIT_ASYNC
static bool jit_async_start(void);
#endif

/* the code's memory and shared parts (pd_init, before there are blocks) */
static void jit_start(void)
{
	jit_code_bytes = JIT_CODE_SIZE;
	jit_code = jit_code_alloc(&jit_code_bytes);
	if (jit_code_bytes > JIT_CODE_MOST) jit_code_bytes = JIT_CODE_MOST;
	if (!jit_code || jit_code_bytes < 4 * JIT_BLOCK_MOST || !jit_shared()) jit_failed = true;
#ifdef JIT_ASYNC
	else if (!jit_async_start()) jit_failed = true;
#endif
	pd_nocode(&pd_nolink_block);
}

/* bk's uops (from the first, as far as known ones go) into code at jit_free, where JIT_BLOCK_MOST bytes are free: its
 * size, 0 if it isn't worth it. bk may be a copy of the block at. It reads nothing else of the guest: this may run beside
 * it, on another CPU (JIT_ASYNC) */
struct jit_out {
	jcode *start, *head;       /* for its jit[], its jlink[] */
	unsigned segs, uops;       /* the segments it reads through; the uops in it */
};
static size_t jit_translate(CPUI386 *cpu, struct pd_block *bk, const struct pd_block *at, uword sp_mask, uintptr_t ipd,
			    bool flat, struct jit_out *o)
{
	jit_imm_bad = false;
	/* (c is big with the cold parts' lists; an uop only adds to them, and only between uops does jit_cold_flush
	 * change them: so the state before an uop is the scalars before the lists, and the lists' lengths) */
#define JIT_CTX_HEAD offsetof(struct jit_ctx, xbr)
	static struct jit_ctx c;
	struct { u8 head[JIT_CTX_HEAD]; int nx, nj, nji; } keep;
	memset(&c, 0, JIT_CTX_HEAD);
	c.nx = c.nj = c.nji = 0;
	c.b.p = jit_free;
	c.b.end = jit_free + JIT_BLOCK_MOST / sizeof(jcode);
	c.cpu = cpu;
	c.bk = bk;
	c.moved = (uintptr_t) at - (uintptr_t) bk;
	c.ipd = ipd;
	c.flat = flat;
	c.sp16 = sp_mask != 0xffffffffu;
	c.sp_mask = sp_mask;
	c.ks = KS_NONE;
	c.cc_op = -1;
	c.cc_mask = -1;
	struct jit_buf *jb = &c.b;
	jcode *segs, *const head = jit_link_head(&c, &segs);
	c.start = jb->p;
	int k, done = 0;
	for (k = 0; k < bk->n && !jb->full && !c.dead; k++) {
		const struct pd_uop *u = &bk->u[k];
		c.k = k;
		jcode *mark = jb->p;
		memcpy(keep.head, &c, JIT_CTX_HEAD);
		keep.nx = c.nx;
		keep.nj = c.nj;
		keep.nji = c.nji;
		if (!jit_uop(&c, u, u->op)) {
			memcpy(&c, keep.head, JIT_CTX_HEAD);
			c.nx = keep.nx;
			c.nj = keep.nj;
			c.nji = keep.nji;
			jb->p = mark;
			break;
		}
		done = k + 1;
		/* (the cold parts before their branches would be too far) */
		const jcode *oldest = c.nx ? c.xbr[0].br : NULL;
		if (c.nj && (!oldest || c.jbr[0].br < oldest)) oldest = c.jbr[0].br;
		if ((oldest && (uintptr_t) jb->p - (uintptr_t) oldest > 1024) ||
		    (c.head.n && (uintptr_t) jb->p - (uintptr_t) head > 2560))
			jit_cold_flush(&c, !c.dead);
	}
	/* (one uop is too little for a call to be worth it, unless it's a jump: the code goes on in the next block's.
	 * A JMP alone, after a JCXZ or in a DLL's import table, else took each turn of a loop out to fast_exec) */
	if (done < (c.dead ? 1 : 2) || jb->full || jit_imm_bad) return 0;
	if (!c.dead) {
		c.k = k;
		jit_flush(&c);
		jit_exit_k(&c, k);
	}
	jit_cold_flush(&c, false);
	if (jb->full || jit_imm_bad) return 0;
	jpatch(segs, RV_I(c.segs, R_S9, 7, R_A5, 0x13));     /* (ANDI) */
	*o = (struct jit_out) { .start = c.start, .head = head, .segs = c.segs, .uops = done };
	return (jb->p - jit_free) * sizeof(jcode);
}

/* bk has code */
static void jit_install(struct pd_block *bk, int sp16, const struct jit_out *o, size_t bytes)
{
	bk->jit[sp16] = o->start;
	bk->jlink[sp16] = o->head;
	bk->jit_segs |= o->segs;
	bk->jit_gen = jit_gen;
	jit_st.blocks++;
	jit_st.uops += o->uops;
	jit_st.bytes += bytes;
}

#ifndef JIT_ASYNC
/* compile bk: its code, or bk->jit_done if not worth it */
static void jit_compile(CPUI386 *cpu, struct pd_block *bk, uword sp_mask, uintptr_t ipd, bool flat)
{
	const int sp16 = sp_mask != 0xffffffffu;
	struct jit_out o;
	bk->jit_done |= 1 << sp16;
	if (jit_failed) return;
	jit_room();
	const size_t bytes = jit_translate(cpu, bk, bk, sp_mask, ipd, flat, &o);
	if (!bytes) return;
	jit_code_sync(jit_free, bytes);
	jit_install(bk, sp16, &o, bytes);
	jit_free += bytes / sizeof(jcode);
}
#else
#include "fast_jit_async.h"
#endif

#ifdef JIT_EXIT_STATS
unsigned long jit_exit_uop[PD_N], jit_exit_steps, jit_exit_jump, jit_exit_why[9];
const int jit_pd_n = PD_N;
#endif

/* at a block's start: its code runs, if it has some (or is due some). r: what it leaves (struct jit_run); the
 * result as the code's (k >= 0: on from uop k of r->bk; k < 0: the jump to r->pc by r->lk) */
static inline int jit_enter(CPUI386 *cpu, struct pd_block *bk, struct jit_run *r)
{
#ifdef JIT_ASYNC
#ifdef JIT_ASYNC_TEST   /* (without another thread: the worker's turn at other moments with each build) */
	static u32 turn = JIT_ASYNC_TEST;
	turn = turn * 1664525 + 1013904223;
	if (turn >> 28 == 0) for (int i = turn >> 20 & 3; i >= 0 && jit_worker(); i--) { }
#endif
	jit_look();
#endif
	const int sp16 = r->sp_mask0 != 0xffffffffu;
	/* (the segments' bases change while the code runs only by a load that leaves s9's mask the same: jit_h_seg) */
	if (cpu->seg[SEG_ES].base | cpu->seg[SEG_SS].base | cpu->seg[SEG_DS].base) r->nullsegs |= JIT_FLAT;
	if (bk->jit_gen != jit_gen) {
		pd_nocode(bk);
		bk->jit_gen = jit_gen;
		bk->jit_hits = 0;
		bk->jit_done = 0;
		bk->jit_segs = 0;
	}
	if (!bk->jit[sp16]) {
		if ((bk->jit_done >> sp16 & 1) || ++bk->jit_hits < JIT_HOT) return 0;
#ifdef JIT_ASYNC
		if (!jit_asks()) {         /* (too many wait: at its next run) */
			bk->jit_hits--;
			return 0;
		}
#endif
		if (PD_NURSED(bk))   /* (now it stays when the nursery goes) */
			r->bk = bk = pd_tenure(bk);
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
	if (k >= 0) jit_exit_uop[r->bk->u[k].op]++;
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
