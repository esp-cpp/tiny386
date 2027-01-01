/*
 * Known code (included by fast_pd.h): small loops of Windows 95 and its programs that run for long, done natively.
 *
 * They are what Microsoft Golf 3.0 spent its time in, one sample, pixel or colour a turn:
 *  - AudioMan (AM16.DLL), the sound mixer of Microsoft's games of 1996, and the MS ADPCM decoder (MSADP32.ACM). Golf's
 *    birds and wind never end: these were two thirds of all instructions while nothing moved;
 *  - GDI's nearest colour of a palette, all of whose entries it compares, for each colour of a picture shown;
 *  - DIBENG's way through a run-length encoded picture to its first line drawn;
 *  - VMDISP9x's pointer: what is under it kept, drawn over, put back, for each picture drawn;
 *  - Golf's rows of a scaled picture (its trees) with a depth for each pixel, and its copy of the picture behind the
 *    golfer, a byte at a time by 20 instructions;
 *  - DIBENG's copy of a picture through a table of colours.
 * And SimCity 2000, whose every tile drawn has Windows look for the nearest colour of a palette (DIBENG's way to do it).
 *
 * pd_decode puts a PD_known uop before the uops of a block that starts such a loop (its bytes compared: length and
 * hash). It does whole turns of the loop, all but the last at most, and leaves the registers and memory as those turns
 * do; the block's own uops, which follow it, do the rest: the last turn, the turns at a page's end and any it can't
 * do (a page not in the TLB or not RAM, a line with blocks' code). So the flags and the loop's end are always theirs,
 * and doing no turn is always right. (rv32bench/gen_known32.py compares them with the loops themselves.)
 *
 * Some are no such loops. FK_SB_WAIT: the Sound Blaster driver counts to 65535 after halting the DSP; ours has halted,
 * so it counts from 65534. FK_AM_TIMER: AudioMan asks for a timer every 25 ms, to see whether a piece of its sound
 * (50 ms, 500 ms of them queued) was played. Each time costs Windows two switches between threads, a few thousand
 * instructions all over its memory. Here it gets 100 ms: it then fills two pieces a time (it does up to three). A sound
 * that starts doesn't wait for it: AudioMan mixes it into the pieces queued at once. (That code runs once: pd_get
 * makes its block the first time.)
 * FK_SC_DC, FK_SC_DC_END: SimCity 2000 selects its picture into a device context for each building it draws, and out of it again,
 * to draw the sign that nearly none has: two thirds of the time a map takes. See fk_sc_dc().
 * FK_SC_PIC and the seven after it: its pictures of buildings (fk_picture), most of what was left.
 */
#ifndef FAST_KNOWN
#define FAST_KNOWN 1
#endif
#define FK_AM_PERIOD 100   /* ms */
#define FK_AM_PERIOD_AT 15 /* where in FK_AM_TIMER's code the MOV ECX, 25 is */
#define FK_MOST 236        /* bytes, the longest */

enum { FK_AM_TIMER, FK_U8_S16, FK_S16_S32, FK_S16_ADD, FK_MONO2, FK_CLIP16, FK_TWICE8, FK_TWICE16, FK_ADPCM, FK_COLOR10,
       FK_COLOR4, FK_RLE_SKIP, FK_PTR_SAVE, FK_PTR_BACK, FK_PTR_DRAW, FK_SPRITE, FK_SB_WAIT,
       FK_COPY8, FK_XLAT8, FK_COLORDIB, FK_SC_DC, FK_SC_DC_END,
       FK_SC_PIC, FK_SC_PIC_FLIP, FK_SC_PIC_CUT, FK_SC_PIC_FLIP_CUT, FK_SC_OVER, FK_SC_OVER_CUT, FK_SC_OVER_FLIP, FK_SC_OVER_FLIP_CUT, FK_N };
/* the first 4 bytes, the hash of all len; at skip (not 0): 4 bytes of an address, any */
static const struct { u32 first, hash; u8 len, code16, skip[2]; } fk_list[FK_N] = {
	[FK_AM_TIMER] = { 0x00bcab8d, 0x8906966e, 32, 0, { 0, 0 } },
	[FK_U8_S16] = { 0x02c28346, 0xb1bc725a, 28, 0, { 0, 0 } },
	[FK_S16_S32] = { 0x8302c683, 0xb3e8d237, 20, 0, { 0, 0 } },
	[FK_S16_ADD] = { 0x8302c683, 0x0634d41f, 20, 0, { 0, 0 } },
	[FK_MONO2] = { 0x83068b66, 0x14edada5, 25, 0, { 0, 0 } },
	[FK_CLIP16] = { 0xc6833e8b, 0x3dc05e05, 60, 0, { 0, 0 } },
	[FK_TWICE8] = { 0x244c8b66, 0xf5cbf9aa, 136, 0, { 0, 0 } },
	[FK_TWICE16] = { 0x833e8966, 0x5709b514, 49, 0, { 0, 0 } },
	[FK_ADPCM] = { 0x24244c8b, 0x2113652b, 234, 0, { 87, 192 } },
	[FK_COLOR10] = { 0xc32a048a, 0xc7a0a185, 59, 1, { 0, 0 } },
	[FK_COLOR4] = { 0x100344f6, 0xf4ab6bbb, 102, 1, { 0, 0 } },
	[FK_RLE_SKIP] = { 0xc00aad67, 0x7dd281ca, 69, 1, { 0, 0 } },
	[FK_PTR_SAVE] = { 0x4307148d, 0x96e32503, 15, 0, { 0, 0 } },
	[FK_PTR_BACK] = { 0x42280c8d, 0x3c437899, 17, 0, { 0, 0 } },
	[FK_PTR_DRAW] = { 0x1e7cc085, 0xdc301306, 42, 0, { 6, 0 } },
	[FK_SPRITE] = { 0x001d0366, 0x806ccc76, 147, 0, { 0, 0 } },
	[FK_SB_WAIT] = { 0x81f845ff, 0x1616eacf, 12, 0, { 0, 0 } },
	[FK_COPY8] = { 0x8be845ff, 0x99440187, 56, 0, { 0, 0 } },
	[FK_XLAT8] = { 0x8a068b65, 0x5470e16f, 67, 0, { 0, 0 } },
	[FK_COLORDIB] = { 0x83048b66, 0xb2d8111f, 92, 1, { 0, 0 } },
	[FK_SC_DC] = { 0x56018b53, 0xd5af9fe6, 72, 0, { 0, 0 } },
	[FK_SC_DC_END] = { 0x748b5653, 0x1a796bab, 69, 0, { 0, 0 } },
	[FK_SC_PIC] = { 0x488a188a, 0x2c4aeb75, 130, 0, { 0, 0 } },   /* (with their jump tables, but for SC_OVER_CUT's on the next page) */
	[FK_SC_PIC_FLIP] = { 0x5f8a0f8a, 0x13c05d7b, 92, 0, { 0, 0 } },
	[FK_SC_PIC_CUT] = { 0x8a004d8a, 0x097fa341, 153, 0, { 0, 0 } },
	[FK_SC_PIC_FLIP_CUT] = { 0x588a088a, 0x6c8da829, 153, 0, { 0, 0 } },
	[FK_SC_OVER] = { 0x5f8a0f8a, 0xe1ce1736, 100, 0, { 0, 0 } },
	[FK_SC_OVER_CUT] = { 0x8a004d8a, 0xe8e84934, 149, 0, { 0, 0 } },
	[FK_SC_OVER_FLIP] = { 0x588a088a, 0xabc53739, 98, 0, { 0, 0 } },
	[FK_SC_OVER_FLIP_CUT] = { 0x588a088a, 0x382124c1, 163, 0, { 0, 0 } },
};
static u8 fk_code[FK_N][FK_MOST];   /* a loop's bytes, once found */
static bool fk_have[FK_N];

/* the known code at host, -1: none (all of it in host's page) */
static int fk_find(const u8 *host, bool code16)
{
	const u32 first = *(const u32a *) host;
	for (int i = 0; i < FK_N; i++) {
		if (likely(fk_list[i].first != first) || fk_list[i].code16 != code16) continue;
		const int len = fk_list[i].len;
		if ((((uword) (host - pd_phys)) & 0xfff) + len > 0x1000) continue;
		u32 h = 0x811c9dc5;   /* (FNV-1a) */
		for (int k = 0; k < len; k++) {
			bool any = false;
			for (int s = 0; s < 2; s++) any |= fk_list[i].skip[s] && k >= fk_list[i].skip[s] && k < fk_list[i].skip[s] + 4;
			h = (h ^ (any ? 0 : host[k])) * 0x01000193;
		}
		if (h != fk_list[i].hash) continue;
		if (!fk_have[i]) {
			memcpy(fk_code[i], host, len);
			fk_have[i] = true;
		}
		return i;
	}
	return -1;
}

/* turns of n bytes from lin to its page's end */
static inline uword fk_fit(uword lin, int n) { return (0x1000 - (lin & 0xfff)) / n; }
static inline u32 fk_min(u32 a, u32 b) { return a < b ? a : b; }
/* n bytes at lin, in its page, to read; to write (no code in their lines); NULL: not now */
static inline u8 *fk_rd(CPUI386 *cpu, uword lin) { return fast_rep_ptr(cpu, lin, 1, 0); }
static inline u8 *fk_wr(CPUI386 *cpu, uword lin, uword n)
{
	u8 *const p = fast_rep_ptr(cpu, lin, 1, 1);
	return p && fast_rep_mark(cpu, p, n, NULL, NULL) ? p : NULL;
}
static inline bool fk_apart(const u8 *a, uword n, const u8 *b, uword m) { return a + n <= b || b + m <= a; }
static inline s32 fk_s16(s32 v) { return v < -0x8000 ? -0x8000 : v > 0x7fff ? 0x7fff : v; }

/* The registers, by name (the CPU's own: another write to memory can't change them) */
#define FK_REGS u32 *const eax = &cpu->gprx[0].r32, *const ecx = &cpu->gprx[1].r32, *const edx = &cpu->gprx[2].r32, \
		*const ebx = &cpu->gprx[3].r32, *const ebp = &cpu->gprx[5].r32, *const esi = &cpu->gprx[6].r32, \
		*const edi = &cpu->gprx[7].r32; \
	const uword ds = cpu->seg[SEG_DS].base, ss = cpu->seg[SEG_SS].base; \
	(void) eax, (void) ecx, (void) edx, (void) ebx, (void) ebp, (void) esi, (void) edi, (void) ds, (void) ss
#define FK_LOW(r, v) (*(r) = (*(r) & 0xffff0000) | (u16) (v))

/* ---- samples: from esi to edx, ecx + 1 turns to go (eax: the count, as the loops leave it) */
static void fk_samples(CPUI386 *cpu, int what)
{
	FK_REGS;
	static const u8 from[FK_N] = { [FK_U8_S16] = 1, [FK_S16_S32] = 2, [FK_S16_ADD] = 2, [FK_MONO2] = 2, [FK_CLIP16] = 4 };
	static const u8 to[FK_N] = { [FK_U8_S16] = 2, [FK_S16_S32] = 4, [FK_S16_ADD] = 4, [FK_MONO2] = 4, [FK_CLIP16] = 2 };
	const int ns = from[what], nd = to[what];
	const uword ls = ds + *esi, ld = ds + *edx;
	const u32 k = fk_min(*ecx, fk_min(fk_fit(ls, ns), fk_fit(ld, nd)));
	if (!k) return;
	const u8 *const s = fk_rd(cpu, ls);
	u8 *const d = s ? fk_wr(cpu, ld, nd * k) : NULL;
	if (!d) return;
	/* (one by one, as the loops: the two may overlap) */
	switch (what) {
	case FK_U8_S16:
		for (u32 i = 0; i < k; i++) ((u16a *) d)[i] = (s[i] + 0x80) << 8;
		break;
	case FK_S16_S32:
		for (u32 i = 0; i < k; i++) ((u32a *) d)[i] = (s32) (s16) ((const u16a *) s)[i];
		break;
	case FK_S16_ADD:
		for (u32 i = 0; i < k; i++) ((u32a *) d)[i] += (s32) (s16) ((const u16a *) s)[i];
		break;
	case FK_MONO2:
		for (u32 i = 0; i < k; i++) {
			const u16 v = ((const u16a *) s)[i];
			((u16a *) d)[2 * i] = v;
			((u16a *) d)[2 * i + 1] = v;
		}
		break;
	case FK_CLIP16: {
		s32 v = 0;
		for (u32 i = 0; i < k; i++) {
			v = (s32) ((const u32a *) s)[i];
			/* (as the loop tells: v + 0x8000 in 32 bits) */
			if ((u32) v + 0x8000u >> 16) v = fk_s16(v);
			((u16a *) d)[i] = v;
		}
		*edi = v;
		break;
	}
	}
	*esi += ns * k;
	*edx += nd * k;
	*ecx -= k;
	*eax = *ecx + 1;
}

/* 8-bit stereo to twice its rate: eax to esi; at esp + 0x10 the last frame (left, right), + 0x14 a value kept,
 * + 0x24 the count */
static void fk_twice8(CPUI386 *cpu)
{
	FK_REGS;
	const uword sp = ss + cpu->gprx[4].r32 + 0x10;
	u8 *const st = fk_fit(sp, 0x18) ? fk_wr(cpu, sp, 0x18) : NULL;
	if (!st) return;
	const u32 cnt = *(u32a *) (st + 0x14), k = fk_min(cnt, fk_min(fk_fit(ss + *eax, 2), fk_fit(ds + *esi, 4)));
	if (!k) return;
	const u8 *s = fk_rd(cpu, ss + *eax);   /* (by way of ebp) */
	u8 *d = s ? fk_wr(cpu, ds + *esi, 4 * k) : NULL;
	if (!d || !fk_apart(d, 4 * k, st, 0x18) || !fk_apart(s, 2 * k, st, 0x18)) return;
	s32 l = (s16) *(u16a *) st, r = (s16) *(u16a *) (st + 2), r0 = r, br = 0, h = 0;
	for (u32 i = 0; i < k; i++, s += 2, d += 4) {
		const s32 l1 = s[0] - 0x80, r1 = s[1] - 0x80;
		r0 = r;
		h = l1 >> 1;
		br = (r >> 1) + (r1 >> 1) + 0x80;
		d[0] = l + 0x80;
		d[1] = r + 0x80;
		d[2] = (l >> 1) + h + 0x80;
		d[3] = br;
		l = l1;
		r = r1;
	}
	*(u16a *) st = l;
	*(u16a *) (st + 2) = r;
	*(u16a *) (st + 4) = h;
	*(u32a *) (st + 0x14) = cnt - k;
	*ecx = cnt - k + 1;
	*edx = (((*ebx & 0xffff0000) + (u32) (u16) r0 + 0x80) & 0xffff0000) | (u16) l;
	*ebx = (*ebx & 0xffff0000) | ((r0 >> 1) & 0xff00) | (br & 0xff);
	*ebp = *eax + 2 * k - 1;
	*eax += 2 * k;
	*esi += 4 * k;
}

/* 16-bit mono to twice its rate: eax to esi, di the last sample; the count at esp + 0x24 */
static void fk_twice16(CPUI386 *cpu)
{
	FK_REGS;
	const uword sp = ss + cpu->gprx[4].r32 + 0x24;
	u8 *const st = fk_fit(sp, 4) ? fk_wr(cpu, sp, 4) : NULL;
	if (!st) return;
	const u32 cnt = *(u32a *) st, k = fk_min(cnt, fk_min(fk_fit(ds + *eax, 2), fk_fit(ds + *esi, 4)));
	if (!k) return;
	const u8 *s = fk_rd(cpu, ds + *eax);
	u8 *d = s ? fk_wr(cpu, ds + *esi, 4 * k) : NULL;
	if (!d || !fk_apart(d, 4 * k, st, 4) || !fk_apart(s, 2 * k, st, 4)) return;
	s32 v = (s16) *edi, m = 0;
	for (u32 i = 0; i < k; i++, s += 2, d += 4) {
		*(u16a *) d = v;
		const s32 v1 = (s16) *(const u16a *) s;
		m = (v >> 1) + (v1 >> 1);
		*(u16a *) (d + 2) = m;
		v = v1;
	}
	*(u32a *) st = cnt - k;
	FK_LOW(edi, v);
	FK_LOW(ecx, m);
	*edx = cnt - k + 1;
	*eax += 2 * k;
	*esi += 4 * k;
}

/* MS ADPCM, two samples a turn: at esp + 0x10 the count, + 0x14 and + 0x18 the coefficients, + 0x24 the source; to
 * eax; esi and ebx the last samples, edi the step; the steps' table where the code says */
static void fk_adpcm(CPUI386 *cpu, const u8 *code)
{
	FK_REGS;
	const uword sp = ss + cpu->gprx[4].r32 + 0x10;
	u8 *const st = fk_fit(sp, 0x18) ? fk_wr(cpu, sp, 0x18) : NULL;
	if (!st) return;
	const u32 cnt = *(u32a *) st, c2 = *(u32a *) (st + 4), c1 = *(u32a *) (st + 8), src = *(u32a *) (st + 0x14);
	const u32 k = fk_min(cnt, fk_min(fk_fit(ds + src, 1), fk_fit(ds + *eax, 4)));
	const u32 at = *(const u32a *) (code + fk_list[FK_ADPCM].skip[0]);
	if (!k || at != *(const u32a *) (code + fk_list[FK_ADPCM].skip[1]) || !fk_fit(ds + at, 64)) return;
	const u8 *s = fk_rd(cpu, ds + src);
	const u32a *const table = s ? (const u32a *) fk_rd(cpu, ds + at) : NULL;
	u8 *d = table ? fk_wr(cpu, ds + *eax, 4 * k) : NULL;
	if (!d || !fk_apart(d, 4 * k, st, 0x18) || !fk_apart(d, 4 * k, (const u8 *) table, 64)) return;
	u32 a = *esi, b = *ebx, step = *edi, step1 = 0, low = 0;   /* a the last sample, b the one before */
	for (u32 i = 0; i < k; i++, d += 4) {
		const u8 v = *s++;
		b = fk_s16(((s32) (c2 * b + c1 * a) >> 8) + (u32) ((s8) v >> 4) * step);
		s32 t = (s32) (table[v >> 4] * step) >> 8;
		step1 = t < 16 ? 16 : t;
		*(u16a *) d = b;
		a = fk_s16(((s32) (c1 * b + c2 * a) >> 8) + (u32) ((s8) (v << 4) >> 4) * step1);
		low = v & 15;
		t = (s32) (table[low] * step1) >> 8;
		step = t < 16 ? 16 : t;
		*(u16a *) (d + 2) = a;
	}
	*(u32a *) st = cnt - k;
	*(u32a *) (st + 0x14) = src + k;
	*eax += 4 * k;
	*ecx = cnt - k + 1;
	*edx = low;
	*ebx = b;
	*ebp = step1;
	*esi = a;
	*edi = step;
}

/* ---- the palette's entry nearest to a colour (bl, bh and a third): from ds:si, cx entries of 10 bytes, or of 4 with
 * flags; the least sum of squares so far and its cx */
static inline u32 fk_square(int a, int b) { return (a - b) * (a - b); }
static void fk_color10(CPUI386 *cpu)
{
	FK_REGS;   /* the least sum in edx, the third colour at bp + 0xc, its cx at bp - 2 */
	const u16 n = *ecx, si = *esi, bp = *ebp;
	const uword lin = ds + si, st = ss + (u16) (bp - 2);
	u32 k = fk_min((u16) (n - 1), fk_fit(lin, 10));
	k = fk_min(k, (0x10000u - si) / 10);
	if (!k || *eax >> 16 || (u16) (bp - 2) > 0xff00 || !fk_fit(st, 16)) return;
	const u8 *s = fk_rd(cpu, lin);
	u8 *const f = s ? fk_wr(cpu, st, 2) : NULL;
	if (!f || !fk_apart(s, 10 * k, f, 2)) return;
	const int r = *ebx & 0xff, g = *ebx >> 8 & 0xff, b = f[0xe];
	u32 best = *edx, sum = 0, last = 0;
	for (u32 i = 0; i < k; i++, s += 10) {
		last = fk_square(s[2], b);
		sum = fk_square(s[0], r) + fk_square(s[1], g) + last;
		if (sum < best) {
			best = sum;
			*(u16a *) f = n - i;
		}
	}
	*edx = best;
	*edi = sum;
	*eax = (u16) last;
	FK_LOW(esi, si + 10 * k);
	FK_LOW(ecx, n - k);
}
static void fk_color4(CPUI386 *cpu)
{
	FK_REGS;   /* the least sum (24 bits) at bp - 3 (its top byte) and bp - 2, its cx at bp - 6; the third colour in dl */
	const u16 n = *ecx, si = *esi, bp = *ebp;
	const uword lin = ds + si, st = ss + (u16) (bp - 6);
	u32 k = fk_min((u16) (n - 1), fk_fit(lin, 4));
	k = fk_min(k, (0x10000u - si) / 4);
	if (!k || (u16) (bp - 6) > 0xff00 || !fk_fit(st, 6)) return;
	const u8 *s = fk_rd(cpu, lin);
	u8 *const f = s ? fk_wr(cpu, st, 6) : NULL;
	if (!f || !fk_apart(s, 4 * k, f, 6)) return;
	const int r = *ebx & 0xff, g = *ebx >> 8 & 0xff, b = *edx & 0xff;
	u32 best = (u32) f[3] << 16 | *(u16a *) (f + 4), i;
	for (i = 0; i < k; i++, s += 4) {
		if ((s[3] & 0x11) != 0x10) continue;   /* (not in use) */
		const u32 last = fk_square(s[2], b), sum = fk_square(s[0], r) + fk_square(s[1], g) + last;
		if (!sum) break;   /* (the loop ends there: its own turn) */
		FK_LOW(eax, last);
		FK_LOW(edi, sum);
		FK_LOW(edx, (sum >> 16) << 8 | b);
		if (sum < best) {
			best = sum;
			f[3] = sum >> 16;
			*(u16a *) (f + 4) = sum;
			*(u16a *) f = n - i;
		}
	}
	FK_LOW(esi, si + 4 * i);
	FK_LOW(ecx, n - i);
}

/* DIBENG's: entries of 4 at ds:si (blue, green, red; not in use with bit 31), the colour in ebx (red, green, blue); the least
 * sum in edx, its cx in ecx's upper half */
static void fk_colordib(CPUI386 *cpu)
{
	FK_REGS;
	const u16 n = *ecx, si = *esi;
	const uword lin = ds + si;
	u32 k = fk_min((u16) (n - 1), fk_fit(lin, 4));
	k = fk_min(k, (0x10000u - si) / 4);
	if (!k) return;
	const u32a *const s = (const u32a *) fk_rd(cpu, lin);
	if (!s) return;
	const int r = *ebx & 0xff, g = *ebx >> 8 & 0xff, b = *ebx >> 16 & 0xff;
	u32 best = *edx, at = *ecx >> 16, a = *eax, i;
	for (i = 0; i < k; i++) {
		const u32 v = s[i];
		if ((s32) v < 0) {   /* (not in use) */
			a = v;
			continue;
		}
		const u32 last = fk_square(v & 0xff, b), sum = fk_square(v >> 16 & 0xff, r) + fk_square(v >> 8 & 0xff, g) + last;
		if (!sum) break;     /* (the loop ends there: its own turn) */
		a = last;
		*ebp = v;
		*edi = sum;
		if (sum < best) {
			best = sum;
			at = (u16) (n - i);
		}
	}
	*eax = a;
	*edx = best;
	FK_LOW(esi, si + 4 * i);
	*ecx = at << 16 | (u16) (n - i);
}

/* ---- a run-length encoded picture (ds:esi: a count and a colour a pair), to its next escape (a count of 0): the pixels
 * passed go to the word at bp - 0x98 */
static void fk_rle_skip(CPUI386 *cpu)
{
	FK_REGS;
	const uword lin = ds + *esi, st = ss + (u16) (*ebp - 0x98);
	const u32 most = fk_fit(lin, 2);
	if ((cpu->flags & DF) || (u16) (*ebp - 0x98) > 0xfffe || !fk_fit(st, 2)) return;
	const u8 *const s = fk_rd(cpu, lin);
	u8 *const f = s ? fk_wr(cpu, st, 2) : NULL;
	if (!f || !fk_apart(s, 2 * most, f, 2)) return;
	u32 k = 0, n = 0;
	while (k < most && s[2 * k]) n += s[2 * k++];
	if (!k) return;
	*(u16a *) f += n;
	FK_LOW(eax, *(const u16a *) (s + 2 * (k - 1)));
	FK_LOW(ecx, s[2 * (k - 1)]);
	*esi += 2 * k;
}

/* ---- the pointer, a row of it: what is under it kept (from ecx + edi + eax to ebx, until eax is esi), put back (from edx
 * to esi + ebp + eax, until eax is edi), drawn (its masks at ecx and edi, at edx = [esp + 0x10] + eax, until esi is ebp) */
static void fk_ptr_copy(CPUI386 *cpu, bool save)
{
	FK_REGS;
	const sword left = (sword) ((save ? *esi : *edi) - *eax) - 1;
	const uword ls = ds + (save ? *ecx + *edi + *eax : *edx), at = save ? *ebx : *esi + *ebp + *eax, ld = ds + at;
	if (left <= 0) return;
	const u32 k = fk_min(left, fk_min(fk_fit(ls, 1), fk_fit(ld, 1)));
	const u8 *const s = fk_rd(cpu, ls);
	u8 *const d = s ? fk_wr(cpu, ld, k) : NULL;
	if (!d) return;
	for (u32 i = 0; i < k; i++) d[i] = s[i];
	const u32 x = *eax + k - 1;
	*eax += k;
	if (save) {
		*ebx += k;
		*edx = ((*edi + x) & ~0xffu) | d[k - 1];
	} else {
		*edx += k;
		*ebx = at + k - 1;
		*ecx = ((x + *ebp) & ~0xffu) | d[k - 1];
	}
}
static void fk_ptr_draw(CPUI386 *cpu, const u8 *code)
{
	FK_REGS;
	const sword left = (sword) (*ebp - *esi) - 1;
	const uword sp = ss + cpu->gprx[4].r32 + 0x10, lm = ds + *(const u32a *) (code + fk_list[FK_PTR_DRAW].skip[0]);
	if (left <= 0 || !fk_fit(sp, 4) || !fk_fit(lm, 4)) return;
	const u8 *const st = fk_rd(cpu, sp), *const m = st ? fk_rd(cpu, lm) : NULL;
	if (!m) return;
	const u32 row = *(const u32a *) st, mode = *(const u32a *) m;
	const uword lw = ds + mode + 0xc, ld = ds + row + *eax, la = ds + *ecx, lx = ds + *edi;
	if (!fk_fit(lw, 4)) return;
	const u8 *const w = fk_rd(cpu, lw);
	if (!w) return;
	const u32 width = *(const u32a *) w;
	if ((sword) width <= 0 || *eax >= width) return;
	const u32 k = fk_min(fk_min(left, width - *eax), fk_min(fk_fit(ld, 1), fk_min(fk_fit(la, 1), fk_fit(lx, 1))));
	const u8 *const a = fk_rd(cpu, la), *const x = a ? fk_rd(cpu, lx) : NULL;
	u8 *const d = x ? fk_wr(cpu, ld, k) : NULL;
	if (!d || !fk_apart(d, k, a, k) || !fk_apart(d, k, x, k) || !fk_apart(d, k, w, 4) || !fk_apart(d, k, m, 4) ||
	    !fk_apart(d, k, st, 4))
		return;
	for (u32 i = 0; i < k; i++) d[i] = (d[i] & a[i]) ^ x[i];
	*edx = row;
	FK_LOW(ebx, d[k - 1] << 8 | a[k - 1]);
	*eax += k;
	*ecx += k;
	*esi += k;
	*edi += k;
}

/* ---- a row of a scaled picture: each pixel at esi (0: none) goes 0, 1 or more times to edi, where the depth at ebp is not
 * above cx. bx: the pixels due, in 256ths, to which the word at the first address in the code adds a step; dx and
 * the word at the second address count the source's pixels. */
static void fk_sprite(CPUI386 *cpu, const u8 *code)
{
	FK_REGS;
	const uword ls = ds + *(const u32a *) (code + 3), ln = ds + *(const u32a *) (code + 45);
	if ((cpu->flags & DF) || !fk_fit(ls, 2) || !fk_fit(ln, 2) || (fast_nullsegs(cpu) & 1u << SEG_ES)) return;
	const uword lin = ds + *esi, ld = cpu->seg[SEG_ES].base + *edi, lz = ss + *ebp;
	const u8 *const w = fk_rd(cpu, ls), *const s = w ? fk_rd(cpu, lin) : NULL;
	u8 *const c = s ? fk_wr(cpu, ln, 2) : NULL;
	/* (all of the pages' rest might be written) */
	const u32 fd = fk_fit(ld, 1), fz = fk_fit(lz, 2), fs = fk_fit(lin, 1);
	u8 *const d = c ? fk_wr(cpu, ld, fd) : NULL, *const z = d ? fk_wr(cpu, lz, 2 * fz) : NULL;
	if (!z || !fz || !fk_apart(d, fd, z, 2 * fz) || !fk_apart(d, fd, c, 2) || !fk_apart(z, 2 * fz, c, 2) || !fk_apart(d, fd, w, 2) ||
	    !fk_apart(z, 2 * fz, w, 2) || !fk_apart(d, fd, s, fs) || !fk_apart(z, 2 * fz, s, fs) || !fk_apart(c, 2, w, 2) ||
	    !fk_apart(c, 2, s, fs))
		return;
	const u16 step = *(const u16a *) w, cnt = *(u16a *) c, dx = *edx, depth = *ecx;
	/* (the row ends when either is 0: that turn is the loop's) */
	const u32 k = fk_min(fk_min((u16) (cnt - 1), (u16) (dx - 1)), fs);
	u16 b = *ebx;
	u32 i, o = 0, a = *eax;
	for (i = 0; i < k; i++) {
		const u16 b1 = b + step;
		const u32 n = b1 >> 8;
		if (n) {
			if (o + n > fd || o + n > fz) break;   /* (into the next page) */
			const u8 v = s[i];
			if (v) {
				for (u32 j = o; j < o + n; j++)
					if (((u16a *) z)[j] >= depth) {
						((u16a *) z)[j] = depth;
						d[j] = v;
					}
				a = (a & ~0xffu) | v;
			} else {
				a = 2 * n;
			}
			o += n;
		}
		b = n ? b1 & 0xff : b1;
	}
	*(u16a *) c = cnt - i;
	*eax = a;
	FK_LOW(ebx, b);
	FK_LOW(edx, dx - i);
	*esi += i;
	*edi += o;
	*ebp += 2 * o;
}

/* ---- a row of a picture copied, x at ebp - 0x18, to the width: the word at [ebp - 4] + 8 */
static void fk_copy8(CPUI386 *cpu)
{
	FK_REGS;
	const uword sp = ss + *ebp - 0x18;
	u8 *const f = fk_fit(sp, 0x44) ? fk_wr(cpu, sp, 4) : NULL;
	if (!f) return;
	const u32 pic = *(u32a *) (f + 0x14), x = *(u32a *) f + 1;
	const u8 *const h = fk_fit(ds + pic, 0x25) ? fk_rd(cpu, ds + pic) : NULL;
	if (!h) return;
	const sword left = (sword) (*(const u16a *) (h + 8) - x);
	if ((sword) x < 0 || left <= 0) return;
	const u32 from = *(u32a *) (f + 0x10) + *(u32a *) (f + 0x40) + x, to = *(u32a *) (f + 8) + x, base = *(const u32a *) (h + 0x21);
	const uword ls = ds + from + *(u32a *) (f + 0x24), ld = ds + to + base;
	const u32 k = fk_min(left, fk_min(fk_fit(ls, 1), fk_fit(ld, 1)));
	const u8 *const s = fk_rd(cpu, ls);
	u8 *const d = s ? fk_wr(cpu, ld, k) : NULL;
	if (!d || !fk_apart(d, k, f, 0x44) || !fk_apart(d, k, h, 0x25)) return;
	if (fk_apart(d, k, s, k)) memcpy(d, s, k);
	else for (u32 i = 0; i < k; i++) d[i] = s[i];
	*(u32a *) f = x + k - 1;
	*eax = ((from + k - 1) & ~0xffu) | d[k - 1];
	*ecx = to + k - 1;
	*edx = base;
}

/* ---- pixels at gs:esi, 8 a turn, through the 256 colours at ebx (edx: the same), to es:edi */
static void fk_xlat8(CPUI386 *cpu)
{
	FK_REGS;
	const uword ls = cpu->seg[SEG_GS].base + *esi, ld = cpu->seg[SEG_ES].base + *edi, lt = ds + (*ebx & ~0xffu);
	if ((*ebx ^ *edx) >> 8 || !fk_fit(lt, 256) || (fast_nullsegs(cpu) & (1u << SEG_ES | 1u << SEG_GS | 1u << SEG_DS))) return;
	const u32 k = fk_min(*ecx - 1, fk_min(fk_fit(ls, 8), fk_fit(ld, 8)));
	if (!k) return;
	const u8 *s = fk_rd(cpu, ls), *const t = s ? fk_rd(cpu, lt) : NULL;
	u8 *d = t ? fk_wr(cpu, ld, 8 * k) : NULL;
	if (!d || !fk_apart(d, 8 * k, s, 8 * k) || !fk_apart(d, 8 * k, t, 256)) return;
	for (u32 i = 0; i < 2 * k; i++, s += 4, d += 4) {
		const u32 a = t[s[0]], b = t[s[1]], c = t[s[2]], e = t[s[3]];
		*(u32a *) d = a | b << 8 | c << 16 | e << 24;
	}
	*eax = *(const u32a *) (d - 4);
	*ebx = (*ebx & ~0xffu) | s[-2];
	*edx = (*edx & ~0xffu) | s[-1];
	*esi += 8 * k;
	*edi += 8 * k;
	*ecx -= k;
}

/* ---- SimCity 2000 (the Windows 95 version of the Special Edition), before its picture's "get a DC" and "release the DC" (this in
 * ecx: a bitmap first). Both leave the bitmap as it is if there's none (0), and then the word at 0x4ea040, the bitmap that was in
 * the DC before, stays 0: it is 0 whenever no DC is out. So with ecx there, both do nothing in Windows. That's right when
 * nothing is drawn meanwhile: what a square has (a byte: map[x][y]) is looked at by the caller only after it got the DC, and
 * 0, 51 to 200 (a building's statistics) and 241 to 249 draw nothing. */
#define SC_OLD 0x4ea040u      /* the bitmap that was in the DC; 0: no DC is out */
#define SC_CALLER 0x44d9bdu   /* where the function that draws signs goes on with its DC */
static void fk_sc_dc(CPUI386 *cpu, bool end)
{
	FK_REGS;
	const u8 *const old = fk_rd(cpu, ds + SC_OLD);
	if (!old || *(const u32a *) old) return;
	if (end) {   /* (none was selected) */
		*ecx = SC_OLD;
		return;
	}
	const uword sp = ss + cpu->gprx[4].r32;
	const u8 *const st = fk_fit(sp, 0x50) ? fk_rd(cpu, sp) : NULL;
	if (!st || *(const u32a *) st != SC_CALLER) return;
	/* (its next code, for certain: mov edx, [eax * 4 + the columns]; movsx ecx, di; mov bl, [edx + ecx]) */
	const u8 *const code = fk_rd(cpu, cpu->seg[SEG_CS].base + SC_CALLER + 0x1f);
	if (!code || *(const u32a *) code != 0x0085148b || *(const u32a *) (code + 4) != 0x0f004ca6) return;
	const uword lc = ds + 0x4ca600 + 4 * (sword) (s16) *(const u16a *) (st + 0x48);
	const u8 *const col = fk_fit(lc, 4) ? fk_rd(cpu, lc) : NULL;
	const u8 *const sq = col ? fk_rd(cpu, ds + *(const u32a *) col + (sword) (s16) *(const u16a *) (st + 0x4c)) : NULL;
	if (sq && (!*sq || (*sq >= 51 && *sq <= 200) || (*sq >= 241 && *sq <= 249))) *ecx = SC_OLD;
}

/* ---- and its pictures. They are pairs of bytes, n and what: 1 the next row; 3 n pixels to leave as they are; 4 n pixels, which follow
 * (and a byte more, if n is odd); 0 nothing; any other the end. A loop for each way to draw them: from left to right or from right to
 * left (FLIP); all of it or what is in a window (CUT: how far its edges are is counted down in two 16-bit registers, the rows left in the stack);
 * any pixel, or those where the background (SC_BACK) is (OVER). Here whole pairs, until the end, the last row of a window, or anything
 * that isn't there. (The next turn, always the loop's own, sets bl, cl and edx.) */
#define SC_PITCH 0x4cde44u   /* from a row to the next */
#define SC_BACK 0xa1
static const struct { u8 src, dst, row, near, far, near_at, far_at; } fk_pics[] = {   /* registers; the edges' first values, from esp */
	{ 0, 7, 6 }, { 7, 6, 0 }, { 5, 0, 0, 6, 7, 0x16, 0x14 }, { 0, 6, 0, 5, 7, 0x14, 0x16 },
	{ 7, 6, 0 }, { 5, 0, 0, 6, 7, 0x16, 0x14 }, { 0, 7, 6 }, { 0, 6, 0, 5, 7, 0x14, 0x16 },
};
struct fk_to { uword page; u8 *host; const u8 *not[4]; };   /* the page drawn to; the pages that it must not be */
/* n pixels at lin, which are at s: the first first, or with flip the last; false: not all */
static inline bool fk_pixels(CPUI386 *cpu, struct fk_to *to, uword lin, const u8 *s, u32 n, bool flip, bool over)
{
	do {
		if (unlikely((lin & ~0xfffu) != to->page)) {
			u8 *const h = fk_wr(cpu, lin & ~0xfffu, 0x1000);
			if (!h || h == to->not[0] || h == to->not[1] || h == to->not[2] || h == to->not[3]) return false;
			to->page = lin & ~0xfffu;
			to->host = h;
		}
		u8 *d = to->host + (lin & 0xfff);
		const u32 k = fk_min(n, fk_fit(lin, 1));
		u8 *const e = d + k;
		if (!over && !flip) {
			for (; d + 4 <= e; d += 4, s += 4) *(u32a *) d = *(const u32a *) s;
			for (; d < e; d++) *d = *s++;
		} else if (!over) {
			const u8 *r = s + n;
			for (; d + 4 <= e; d += 4) {
				r -= 4;
				const u32 a = r[3], b = r[2], c = r[1], f = r[0];
				*(u32a *) d = a | b << 8 | c << 16 | f << 24;
			}
			for (; d < e; d++) *d = *--r;
		} else {
			for (const u8 *r = flip ? s + n - 1 : s; d < e; d++, r += flip ? -1 : 1)
				if (*d == SC_BACK) *d = *r;
			if (!flip) s += k;
		}
		lin += k;
		n -= k;
	} while (n);
	return true;
}
static void fk_picture(CPUI386 *cpu, int what)
{
	const int i = what - FK_SC_PIC;
	const bool over = what >= FK_SC_OVER, cut = over ? i & 1 : i >= 2, flip = over ? i >= 6 : i & 1;
	u32 *const esrc = &cpu->gprx[fk_pics[i].src].r32, *const edst = &cpu->gprx[fk_pics[i].dst].r32, *const ecx = &cpu->gprx[1].r32;
	const uword ds = cpu->seg[SEG_DS].base, ss = cpu->seg[SEG_SS].base, sp = ss + cpu->gprx[4].r32;
	const u8 *const w = fk_rd(cpu, ds + SC_PITCH);
	u8 *const st = !cut ? NULL : fk_fit(sp, 0x1c) ? fk_wr(cpu, sp, 0x1c) : NULL;
	if (!w || (cut && !st)) return;
	const u32 pitch = *(const u32a *) w;
	u32 *const erow = cut ? (u32 *) (st + 0x18) : &cpu->gprx[fk_pics[i].row].r32;
	uword src = (fk_pics[i].src == 5 ? ss : ds) + *esrc, dst = *edst, row = *(u32a *) erow, page = 1;
	s16 near = 0, far = 0;
	u16 rows = 0;
	if (cut) {
		near = cpu->gprx[fk_pics[i].near].r32;
		far = cpu->gprx[fk_pics[i].far].r32;
		rows = *(u16a *) (st + 0x12);
	}
	struct fk_to to = { .page = 1, .not = { (const u8 *) ((uintptr_t) w & ~0xfffu), (const u8 *) ((uintptr_t) st & ~0xfffu) } };
	const u8 *host = NULL;
	u32 c = *ecx;
	const uword from = src;
	for (int turns = 0; turns < 2000; turns++) {   /* (interrupts wait) */
		u8 both[2 + 255];   /* (a pair that goes on in the next page) */
		if (unlikely((src & ~0xfffu) != page)) {
			page = src & ~0xfffu;
			host = fk_rd(cpu, page);
			if (!host || (to.page != 1 && host == to.host)) break;
			to.not[2] = host;
		}
		const u8 *p = host + (src & 0xfff);
		const u32 left = fk_fit(src, 1);
		if (unlikely(left < 2 + 255) && (left < 2 || (p[1] == 4 && left < 2u + p[0]))) {
			const u8 *const next = fk_rd(cpu, page + 0x1000);
			if (!next || (to.page != 1 && next == to.host)) break;
			to.not[3] = next;
			memcpy(both, p, left);
			memcpy(both + left, next, sizeof(both) - left);
			p = both;
		}
		const u32 n = p[0], op = p[1];
		if (op == 4) {
			s32 a = 0, b = n;   /* (of them, those in the window) */
			if (cut) {
				if (near < 0xff - 0x8000 || far < 0xff - 0x8000) break;   /* (they might turn over) */
				if (near > 0) a = near;
				if (far < b) b = far;
			}
			if (a < b && !fk_pixels(cpu, &to, ds + (flip ? dst - b : dst + a), p + 2 + a, b - a, flip, over)) break;
			near -= n;
			far -= n;
			dst += flip ? -n : n;
			src += n + (n & 1);
			if (what == FK_SC_PIC) c = (c & 0xffff0000) | (n & 2 ? p[2 + (n & ~3u) + 1] << 8 : 0);
		} else if (op == 1) {
			if (cut) {
				if ((s16) (rows - 1) < 0) break;
				rows--;
				near = *(u16a *) (st + fk_pics[i].near_at);
				far = *(u16a *) (st + fk_pics[i].far_at);
			}
			dst = row += pitch;
			if (cut) c = flip ? pitch : row;
		} else if (op == 3) {
			dst += flip ? -n : n;
			near -= n;
			far -= n;
			if (cut) c &= 0xffff00ff;
			else if (what == FK_SC_PIC) c = 0;
		} else if (op) {
			break;
		}
		src += 2;
	}
	*esrc += src - from;
	*edst = dst;
	*(u32a *) erow = row;
	*ecx = (c & ~0xffu) | (u8) *ecx;
	if (cut) {
		FK_LOW(&cpu->gprx[fk_pics[i].near].r32, near);
		FK_LOW(&cpu->gprx[fk_pics[i].far].r32, far);
		*(u16a *) (st + 0x12) = rows;
	}
}

/* a PD_known uop: its code is at code */
static void fast_known(CPUI386 *cpu, u32 what, const u8 *code)
{
	/* (a loop may go on past its first block, whose bytes alone are watched) */
	if (what == FK_AM_TIMER || memcmp(code, fk_code[what], fk_list[what].len)) return;
	/* (a page looked for that isn't there: no fault yet, and maybe none) */
	const uword cr2 = cpu->cr2;
	const int excno = cpu->excno;
	const uword excerr = cpu->excerr;
	switch (what) {
	case FK_TWICE8: fk_twice8(cpu); break;
	case FK_TWICE16: fk_twice16(cpu); break;
	case FK_ADPCM: fk_adpcm(cpu, code); break;
	case FK_COLOR10: fk_color10(cpu); break;
	case FK_COLOR4: fk_color4(cpu); break;
	case FK_COLORDIB: fk_colordib(cpu); break;
	case FK_RLE_SKIP: fk_rle_skip(cpu); break;
	case FK_PTR_SAVE: fk_ptr_copy(cpu, true); break;
	case FK_PTR_BACK: fk_ptr_copy(cpu, false); break;
	case FK_PTR_DRAW: fk_ptr_draw(cpu, code); break;
	case FK_SPRITE: fk_sprite(cpu, code); break;
	case FK_COPY8: fk_copy8(cpu); break;
	case FK_XLAT8: fk_xlat8(cpu); break;
	case FK_SC_DC: fk_sc_dc(cpu, false); break;
	case FK_SC_DC_END: fk_sc_dc(cpu, true); break;
	case FK_SC_PIC ... FK_SC_OVER_FLIP_CUT: fk_picture(cpu, what); break;
	case FK_SB_WAIT: {
		const uword lin = cpu->seg[SEG_SS].base + cpu->gprx[5].r32 - 8;
		u8 *const p = fk_fit(lin, 4) ? fk_wr(cpu, lin, 4) : NULL;
		if (p && *(u32a *) p < 0xfffe) *(u32a *) p = 0xfffe;
		break;
	}
	default: fk_samples(cpu, what);
	}
	cpu->cr2 = cr2;
	cpu->excno = excno;
	cpu->excerr = excerr;
}
#undef FK_REGS
#undef FK_LOW
