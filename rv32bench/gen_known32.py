#!/usr/bin/env python3
"""gen_known32.py <loops.bin> <seed> <out.bin> [rounds]: runs the loops fast_known.h does natively on random data, counts and
places: at page ends, misaligned, source and target overlapping, into lines with code, into the VGA's memory. After each,
all registers and the flags go into a sum (DUMP=2228224). Run as gen_rand32.py's programs, with builds of -DFAST_KNOWN=0
and 1: RAM, frame and sum must be the same.
loops.bin: the loops, from your own copies of the programs (not here: they are theirs): for each a header (16s HBBII: its
name in fast_known.h, its length, 16 or 32 bits, 0, its address, 0), then its code."""
import random, struct, sys
data, seed, out = open(sys.argv[1], 'rb').read(), int(sys.argv[2]), sys.argv[3]
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 60
only = sys.argv[5].split(',') if len(sys.argv) > 5 else None
L, o = {}, 0
while o < len(data):
    n, ln, bits, _, at, _ = struct.unpack_from('<16sHBBII', data, o); o += 28
    L[n.rstrip(b'\0').decode()] = (bytearray(data[o:o + ln]), bits, at); o += ln
rnd = random.Random(seed)
BASE, RES, DATA = 0x100000, 0x220000, 0x240000
WORDS, TABLE = 0x231000, 0x232000                    # (the words and the table some loops have by address)
STACK16, DATA16 = 0x70000, 0x60000                   # (segments of 16-bit code)
img = bytearray(b'\xf4' * 0x110000)
pos = BASE
I = lambda v: struct.pack('<I', v & 0xffffffff)
H = lambda v: struct.pack('<H', v & 0xffff)
def e(b):
    global pos; b = bytes(b); img[pos - BASE:pos - BASE + len(b)] = b; pos += len(b)
def mov(r, v): e(bytes([0xb8 + r]) + I(v))
def st(a, v): e(b'\xc7\x05' + I(a) + I(v))
def stw(a, v): e(b'\x66\xc7\x05' + I(a) + H(v))
def call(t): e(b'\xe8' + I(t - (pos + 5)))
def jmp(t): e(b'\xe9' + I(t - (pos + 5)))
EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI = range(8)
STACK = 0x80000
def patch(name, at, v): L[name][0][at:at + 4] = I(v)
for a in (87, 192): patch('FK_ADPCM', a, TABLE)
patch('FK_PTR_DRAW', 6, WORDS + 0x100)

mov(ESP, STACK)
for p, v in ((0x21, 0xff), (0xa1, 0xff)): e(bytes([0xb0, v, 0xe6, p]))
# the text's cursor off (CRTC 0Ah), and no blinking characters (AR10h bit 3): they are as the run's length has them
e(b'\x66\xba\xd4\x03\x66\xb8\x0a\x20\x66\xef')
e(b'\x66\xba\xda\x03\xec\x66\xba\xc0\x03\xb0\x30\xee\xb0\x04\xee')
over = pos; e(b'\xe9' + I(0))
code, names = {}, [n for n in L if n != 'FK_AM_TIMER' and (not only or n in only)]
for i, n in enumerate(L):
    b, bits, _ = L[n]
    if n == 'FK_SC_PIC': continue                    # (at its own address: below)
    pos = BASE + 0x2000 + 0x200 * i + rnd.randrange(64)
    code[n] = pos
    if n == 'FK_SPRITE':                             # (its ways out: 0x453c94, past the end)
        end = pos + 0x198
        e(b); img[end - BASE] = 0xc3
    elif n == 'FK_COLORDIB':                         # (a colour that is there: 0x7d from its start)
        e(bytes(b) + b'\x66\xcb'); img[code[n] + 0x7d - BASE:code[n] + 0x7f - BASE] = b'\x66\xcb'
    elif n == 'FK_RLE_SKIP':                         # (its other ways out are past its end too: a count of 0 with colours 0, 1, 2)
        e(bytes(b) + b'\x66\xcb')
    else: e(bytes(b) + (b'\xc3' if bits == 32 else b'\x66\xcb'))   # RET, or a far one to 32-bit code
near = BASE + 0x7000 + rnd.randrange(0x800, 0x900)
patched = (near | 127) + 1 + 200                   # (code that is drawn over: mov eax, ...; ret)
pos = patched; e(b'\xb8\1\2\3\4\xc3')
pos = near; e(b'\x40\xc3')                                        # inc eax; ret
pos = BASE + 0x8000
start = pos; pos = over; jmp(start); pos = start
# paging, all in place but one page of the data: the VGA's text (accessed and dirty from the start: the native code may mark a page
# as written to that the loop then leaves as it is)
mov(EDI, 0x301000); mov(EAX, 0x63); mov(ECX, 4096)
e(b'\x89\x07\x05\x00\x10\x00\x00\x83\xc7\x04\xe2\xf4')
for i in range(4): st(0x300000 + 4 * i, 0x301003 + 0x1000 * i)
VGA = DATA + 0x9000
st(0x301000 + 4 * (VGA >> 12), 0xb8063)
# SimCity's eight functions (one entry, FK_SC_PIC: 0x4856e0 to 0x486254): at their own address, where their jump tables lead
PICS, PITCH, TOP = (0x4856e0, 0x4857b0, 0x485850, 0x4859e0, 0x485e20, 0x485ed0, 0x486060, 0x486110), 0x4cde44, 0x4cde48
if 'FK_SC_PIC' in L:
    b = L['FK_SC_PIC'][0]; at = 0x100000; img[at + 0x6e0:at + 0x6e0 + len(b)] = b
    for i in range(2): st(0x301000 + 4 * (0x485 + i), (BASE + at + 0x1000 * i) | 0x63)
for a, b in ((1, 3), (7, 0xb), (0xa, 0xd)):        # (neighbours there, but not in RAM)
    for u, v in ((a, b), (b, a)): st(0x301000 + 4 * ((DATA >> 12) + u), DATA + 0x1000 * v | 0x63)
mov(EAX, 0x300000); e(b'\x0f\x22\xd8\x0f\x20\xc0\x0d\x00\x00\x00\x80\x0f\x22\xc0\xeb\x00')
# segments: 8 data 16-bit (DATA16), 0x18 stack (STACK16), 0x20 code 16-bit (BASE), 0x10 and 0x28 flat code and data as now
GDT = 0x230000
e(b'\x0f\x01\x05' + I(GDT + 0x100))                                # sgdt
desc = lambda base, acc, fl: ((base & 0xffff) << 16 | 0xffff, (base >> 16 & 0xff) | acc << 8 | fl << 20 | (0xf << 16 if fl & 8 else 0) | (base & 0xff000000))
G = {0: (0, 0), 0x30: desc(0, 0x9b, 0xc), 0x38: desc(0, 0x93, 0xc), 0x08: desc(DATA16, 0x93, 0), 0x18: desc(STACK16, 0x93, 0), 0x20: desc(BASE, 0x9b, 0)}
for s, (a, b) in G.items(): st(GDT + s, a); st(GDT + s + 4, b)
st(GDT + 0x10, G[0x30][0]); st(GDT + 0x14, G[0x30][1]); st(GDT + 0x28, G[0x38][0]); st(GDT + 0x2c, G[0x38][1])
st(GDT + 0x110, 0x3f | (GDT & 0xffff) << 16); st(GDT + 0x114, GDT >> 16)
e(b'\x0f\x01\x15' + I(GDT + 0x110))                                # lgdt
e(b'\xea' + I(pos + 7) + b'\x30\x00')                              # jmp 30:next
FLAT = b'\x66\xb8\x38\x00\x8e\xd8\x8e\xc0'                         # ds es = 38
e(FLAT + b'\x8e\xd0\x8e\xe0\x8e\xe8')                                # (ss, fs, gs too)
# random data (32 bits: also some too large for 16, and small ones)
def fill(a, n, salt, sh):
    mov(EDI, a); mov(ECX, n); mov(EAX, (seed * 2654435761 ^ salt) | 1)
    e(b'\x69\xc0' + I(1664525) + b'\x05' + I(1013904223) + b'\x89\xc3\xc1\xfb' + bytes([sh]) + b'\x89\x1f\x83\xc7\x04\x49\x75\xe8')
fill(DATA, 0x4000, 0, 14)
fill(DATA16, 0x3000, 77, 3)
fill(TABLE, 16, 5, 22)
st(RES, 0); st(RES + 4, 0)
def place(ns, nd, n):
    src, dst = DATA + rnd.randrange(0x4000), DATA + 0x8000 + rnd.randrange(0x3000)
    c = rnd.random()
    if c < .12: dst = src + rnd.randrange(-64, 64)
    elif c < .3: src = DATA + 0x4000 - rnd.randrange(1, 40); dst = DATA + 0xb000 - rnd.randrange(1, 40)
    elif c < .4: n = min(n, 200); dst = near - nd * (n + 1) - rnd.randrange(3)
    src &= ~(rnd.choice([1, 1, 2, 4]) - 1)
    return src, dst, n
def s16(): return rnd.randrange(-32768, 32768) & 0xffff
for k in range(rounds):
    name = rnd.choice(names); b, bits, _ = L[name]
    n = rnd.choice([0, 1, 2, 3, rnd.randrange(4, 60), rnd.randrange(60, 3000)])
    regs = [rnd.getrandbits(32) for _ in range(8)]
    sp = STACK - 0x100 - 4 * rnd.randrange(64)
    call(near); call(near)
    pre = b''
    if name in ('FK_U8_S16', 'FK_S16_S32', 'FK_S16_ADD', 'FK_MONO2', 'FK_CLIP16'):
        ns, nd = {'FK_U8_S16': (1, 2), 'FK_S16_S32': (2, 4), 'FK_S16_ADD': (2, 4), 'FK_MONO2': (2, 4), 'FK_CLIP16': (4, 2)}[name]
        regs[ESI], regs[EDX], regs[ECX] = place(ns, nd, n)
    elif name in ('FK_TWICE8', 'FK_TWICE16'):
        regs[EAX], regs[ESI], n = place(2, 4, n)
        for a in (0x10, 0x14): st(sp - 4 + a, rnd.getrandbits(32) if rnd.random() < .3 else (rnd.randrange(-128, 128) & 0xffff) | (rnd.randrange(-128, 128) & 0xffff) << 16)
        st(sp - 4 + 0x24, n)
    elif name == 'FK_ADPCM':
        src, regs[EAX], n = place(1, 4, n)
        st(sp - 4 + 0x10, n); st(sp - 4 + 0x14, rnd.choice([0, -256, 64, -208, rnd.getrandbits(32)])); st(sp - 4 + 0x18, rnd.choice([256, 512, 192, 460, rnd.getrandbits(32)])); st(sp - 4 + 0x24, src)
        regs[ESI], regs[EBX], regs[EDI] = (rnd.randrange(-32768, 32768) for _ in range(3)); regs[EDI] = rnd.choice([16, abs(regs[EDI]), rnd.getrandbits(32)])
    elif name in ('FK_COLOR10', 'FK_COLOR4', 'FK_COLORDIB', 'FK_RLE_SKIP'):
        n = rnd.choice([1, 2, 5, rnd.randrange(1, 300)]); si = rnd.randrange(0x2000); bp = rnd.randrange(0x200, 0xf00) & ~1; sp = bp - 0x180
        regs[EBP] = regs[EBP] & 0xffff0000 | bp
        regs[ECX] = regs[ECX] & 0xffff0000 | n
        regs[ESI] = regs[ESI] & 0xffff0000 | si
        if name == 'FK_COLOR10': regs[EAX] &= rnd.choice([0xffff, 0xffff, 0xffffffff]); regs[EDX] = rnd.choice([0xffffffff, 3000, regs[EDX]])
        elif name == 'FK_COLOR4':
            st(STACK16 + bp - 6, 0); st(STACK16 + bp - 4, rnd.choice([0xffffff00, 0x0fff0000, 0]))
            for j in range(n):                       # (entries in use, one maybe the colour itself)
                if rnd.random() < .5: e(b'\xc6\x05' + I(DATA16 + si + 4 * j + 3) + bytes([rnd.choice([0x10, 0x10, 0x30, 0x11, 0])]))
            if rnd.random() < .3: st(DATA16 + si + 4 * rnd.randrange(n), (regs[EBX] & 0xffff) | (regs[EDX] & 0xff) << 16 | 0x10 << 24)
        elif name == 'FK_COLORDIB':
            regs[EDX] = rnd.choice([0xffffffff, 0xffffffff, 3000, regs[EDX]])
            for j in range(n):                       # (most entries in use, one maybe the colour itself)
                if rnd.random() < .8: e(b'\xc6\x05' + I(DATA16 + si + 4 * j + 3) + bytes([rnd.choice([0, 0, 0, 4, 0x80])]))
            c = regs[EBX]
            if rnd.random() < .3: st(DATA16 + si + 4 * rnd.randrange(n), (c & 0xff) << 16 | c & 0xff00 | c >> 16 & 0xff)
        else:
            regs[ESI] = si; n = rnd.randrange(1, 900)
            e(b'\xb9' + I(n) + b'\xbf' + I(DATA16 + si) + b'\x80\x0f\x01\x83\xc7\x02\xe2\xf8')   # the counts: not 0
            st(DATA16 + si + 2 * n, 0)               # end of line: a word 0, to 5042, past the end
    elif name in ('FK_PTR_SAVE', 'FK_PTR_BACK'):
        src, dst, n = place(1, 1, n); x = rnd.randrange(200)
        if name == 'FK_PTR_SAVE': regs[EAX], regs[ESI], regs[EBX], regs[EDI], regs[ECX] = x, x + n, dst, 77, src - x - 77
        else: regs[EAX], regs[EDI], regs[EDX], regs[EBP], regs[ESI] = x, x + n, src, 55, dst - x - 55
    elif name == 'FK_PTR_DRAW':
        src, dst, n = place(1, 1, min(n, 300)); x = rnd.randrange(-20, 100)
        st(WORDS + 0x100, WORDS + 0x200); st(WORDS + 0x20c, rnd.choice([640, x + n // 2, 800, 0]))
        regs[EAX], regs[ESI], regs[EBP], regs[ECX], regs[EDI] = x, 3, 3 + n, src, DATA + rnd.randrange(0x3000); st(sp - 4 + 0x10, dst - x)
    elif name == 'FK_SPRITE':
        src, dst, _ = place(1, 1, 100); n = rnd.randrange(1, 400)
        if dst < DATA: dst = DATA + 0xa000 + rnd.randrange(0x1000)
        w, c = (struct.unpack_from('<I', b, a)[0] for a in (3, 45))
        stw(w, rnd.choice([256, 100, 300, 700, 30, 2000])); stw(c, rnd.choice([n, 1, 2, rnd.randrange(1, 500)]))
        e(b'\xbf' + I(src) + b'\xb9' + I(n)); j = pos; e(b'\xf6\x07\x03\x75\x03\xc6\x07\x00\x47\x49\x75\xf4')   # every 4th none
        regs[ESI], regs[EDI], regs[EBP] = src, dst, (rnd.choice([DATA + 0xc000, dst + 0x3000]) + rnd.randrange(0x800)) & ~1
        regs[EDX] = regs[EDX] & 0xffff0000 | n; regs[ECX] = regs[ECX] & 0xffff0000 | rnd.choice([0, 0x4000, 0xffff, 0x8000]); regs[EBX] = 0xff
    elif name == 'FK_COPY8':
        src, dst, n = place(1, 1, min(n, 0xffff)); x = rnd.choice([0, 0, rnd.randrange(0, 40), n, n + 3, 0xfffffffe]); a, c, d0 = (rnd.randrange(0x5000) for _ in range(3))
        bp = regs[EBP] = STACK - 0x800 + 4 * rnd.randrange(64) if rnd.random() < .8 else STACK - 0x1000 + rnd.randrange(-0x40, 0x40)
        h = WORDS + 0x300 + rnd.randrange(64); sp = STACK - 0x1200
        for q, v in ((-0x18, x), (-0x10, a), (-8, c), (-4, h), (0xc, src - c - d0), (0x28, d0)): st(bp + q, v)
        stw(h + 8, n); st(h + 0x21, dst - a)
    elif name == 'FK_XLAT8':
        src, dst, n = place(8, 8, min(n, 400)); t = TABLE + 0x100 * rnd.randrange(1, 14); fill(t, 64, 99 + k, 0)
        if rnd.random() < .1: dst = t + rnd.randrange(-300, 300)
        regs[ESI], regs[EDI], regs[ECX], regs[EBX], regs[EDX] = src, dst, max(n, 1), t | rnd.randrange(256), (t if rnd.random() < .9 else t + 0x100) | rnd.randrange(256)
    elif name == 'FK_SB_WAIT':
        regs[EBP] = sp + 0x40; st(sp + 0x38, rnd.choice([0, 0xfffd, 0xfffe, 0xff00, 5]) if rnd.random() < .9 else 0xf000)
    elif name == 'FK_SC_PIC':
        f = rnd.randrange(8); cut, flip, over = f in (2, 3, 5, 7), f in (1, 3, 6, 7), f >= 4
        code[name] = PICS[f]
        # rows: their length and 1, then pairs: n and what (3: no pixels, 4: pixels, which follow), 2 or more than 4 the end
        h, w = rnd.choice([1, 3, rnd.randrange(1, 40)]), rnd.randrange(1, rnd.choice([8, 40, 400]))
        c = rnd.random(); at = 'itself' if c < .05 else 'its page' if c < .1 else 'code' if c < .15 else ''
        if at == 'code': h, w = min(h, 6), min(w, 40)
        over_code = at == 'code' and rnd.random() < .6
        pic = bytearray()
        for y in range(h):
            x, row = 0, bytearray()
            while x < w and len(pic) < 0xe00:
                n = min(rnd.choice([0, 1, 2, 3, 4, 5, rnd.randrange(30), rnd.randrange(256)]), 255, w - x)
                what = rnd.choice([0, 3, 4, 4, 4])
                if len(row) + 3 + n > 255: break
                row += bytes([n, what]); x += n if what else 1
                if what == 4: row += bytes(rnd.choice([0, 2] if at == 'itself' else [0xa1, rnd.randrange(256)]) for _ in range(n + (n & 1)))
            pic += bytes([len(row), 1]) + row
        if over_code: h, w, pic = 1, 4, bytearray([6, 1, 4, 4]) + bytes(rnd.randrange(256) for _ in range(4))
        if at == 'itself': h, w = 1, rnd.randrange(8, 60); pic = bytearray([w + (w & 1) + 2, 1, w, 4]) + bytes(rnd.choice([0, 2, 0xa1]) for _ in range(w + (w & 1)))
        pic += bytes([rnd.randrange(256), rnd.choice([2, 2, 2, 5, 255])])
        src = DATA + rnd.choice([rnd.randrange(0x3000), 0x1000 - rnd.randrange(min(len(pic), 0x1000)), 0x1000 - rnd.randrange(300) % len(pic)])
        if rnd.random() < .3:                                            # (a pair that ends where a page does, or nearly)
            o, ends = 0, []
            while o + 1 < len(pic): o += 2 + (pic[o] + (pic[o] & 1) if pic[o + 1] == 4 else 0); ends.append(o)
            src = DATA + 0x1000 * rnd.randrange(1, 4) - min(rnd.choice(ends) - rnd.choice([0, 0, 1, 1, 2, 3]), 0xfff)
        pitch = rnd.choice([640, 640, 600, 100, 1, 0, -100, -640, 4096, 77])
        top = DATA + (rnd.choice([0x6000, 0x8000, 0xa000]) if pitch >= 0 else 0xc000) + rnd.randrange(0x1000)
        if at == 'itself': top, pitch = src + 4 + rnd.randrange(-9, 9), rnd.choice([0, 1, 100])
        if at == 'its page': top, pitch = src + len(pic) + 50 + rnd.randrange(100), rnd.choice([0, 1, 100])
        if at == 'code': top, pitch = BASE + 0x7000 + rnd.randrange(100), rnd.choice([0, 1, 100])
        x, y = rnd.randrange(-50, 200), rnd.randrange(4)
        if at == 'code': x, y = rnd.randrange(-50, 50), 0
        if at == 'itself': x = 0
        if over_code:
            for _ in range(3): call(patched)
            top, pitch = patched + 1 - x - 100, 100
        e(b'\xe8' + I(len(pic))); e(pic)                                   # call over it; pop esi: where it is
        e(b'\x5e\xbf' + I(src) + b'\xb9' + I(len(pic)) + b'\xf3\xa4')
        if over and not at and rnd.random() < .8:                        # (much of what is there: the background)
            e(b'\xb0\xa1\xbf' + I(top + rnd.randrange(300)) + b'\xb9' + I(rnd.randrange(0x1800)) + b'\xf3\xaa')
        st(PITCH, pitch); st(TOP, top)
        # the window: left, top, right, bottom
        l, t = x + rnd.randrange(-20, w + 2), y + rnd.randrange(-5, h + 1); r, d = l + rnd.randrange(0, w + 9), t + rnd.randrange(0, h + 9)
        if rnd.random() < .05: l, r = rnd.randrange(-32768, 32768), rnd.randrange(-32768, 32768)
        if rnd.random() < .1: l = x - 32768 + rnd.randrange(300)        # (16 bits turn over in the row)
        if rnd.random() < .05: r = x - 32768 + rnd.randrange(300)
        if not cut or over_code: l, t, r, d = -1000, -1000, 1000, 1000
        if flip and cut and not over_code: l, r = (v if -32768 <= v < 32768 else 0 for v in (l, r))
        t = min(t, y + h - 1)                                            # (rows above it are gone through: no more than there are)
        for q, v in zip((0x4cde30, 0x4cde34, 0x4cde38, 0x4cde3c), (l, t, r, d)): st(q, v)
        if rnd.random() < .2: sp = STACK - 0x1000 + rnd.randrange(0, 0x40, 4)
        st(sp, src); st(sp + 4, x + (w if flip else 0) & 0xffff | rnd.getrandbits(16) << 16); st(sp + 8, y | rnd.getrandbits(16) << 16)
        if not rnd.randrange(3) and not over_code: st(sp + 4, x & 0xffff)
    if bits == 32:
        for r in range(8): mov(r, sp if r == ESP else regs[r])
        call(code[name])
        if name == 'FK_SC_PIC' and over_code: call(patched)
    else:                                            # by a far call to 16-bit code, its stack and data
        e(b'\x89\x25' + I(WORDS + 0x40))              # mov [], esp
        for r in range(8):
            if r != ESP: mov(r, regs[r])
        e(b'\x50\x66\xb8\x08\x00\x8e\xd8\x66\xb8\x18\x00\x58')     # ds = 8 (eax kept)
        e(b'\x68\x18\x00\x00\x00\x17')                # ss = 18 (push 18; pop ss), then esp
        mov(ESP, sp + 0x100 & ~3)
        e(b'\x9a' + I(code[name] - BASE) + b'\x20\x00')
        e(b'\x50\x9c\x66\xb8\x38\x00\x8e\xd8\x9d\x58')  # ds flat
        e(b'\x68\x38\x00\x00\x00\x17'); e(b'\x2e\x8b\x25' + I(WORDS + 0x40))
    e(b'\x9c')                                                    # pushfd
    e(b'\x01\x05' + I(RES + 4)); e(b'\x58')                        # (eax's sum); pop eax
    e(b'\x25' + I(0x8d5))
    for r in (EAX, ECX, EDX, EBX, EBP, ESI, EDI):
        e(b'\xc1\x05' + I(RES) + b'\x05'); e(bytes([0x01, 0x05 | r << 3]) + I(RES))   # rol [res], 5; add [res], r
mov(ECX, 1500000); e(b'\x49\x75\xfd')                             # (the last frame: with all that went to the VGA)
e(b'\xfa\xf4\xeb\xfd')
assert pos < BASE + 0x100000
open(out, 'wb').write(img)
