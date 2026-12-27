#!/usr/bin/env python3
"""gen_far32.py <seed> <out.bin> [rounds] [turns]: far CALL, JMP and RETF of all kinds (16 and 32 bits, direct and through memory,
RETF n, a RETF as a jump) in ring 0 and ring 3, to code segments of an LDT and the GDT that ring 3 can't read: 16 and 32-bit,
conforming or not, of both levels, not present, no code, null, past the table's end; descriptors change places meanwhile, the
LDT's page is mapped elsewhere (CR3 loaded again), stacks of 16 bits wrap around. A fault goes into the sum with its error
code, and the next round is on. After each round the registers go into it too (DUMP=2228224: sum, faults). Run as
gen_rand32.py's programs, with builds of -DPD_FAR=0 and 1."""
import random, struct, sys
seed, out = int(sys.argv[1]), sys.argv[2]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 60
turns = int(sys.argv[4]) if len(sys.argv) > 4 else 60
rnd = random.Random(seed)
BASE, RES = 0x100000, 0x220000
RESUME, RING, CNT, PTR, SAVE = 0x221000, 0x221004, 0x221008, 0x222000, 0x221080
GDT, IDT, TSS, LDT, LDT2 = 0x230000, 0x231000, 0x232000, 0x233000, 0x234000   # (supervisor's pages)
ALIAS = 0x235000                                                              # (LDT's page for ring 3)
FUN = 0x240000                                                                # 4 kinds of functions, 0x2000 each
KSTACK, USTACK, STACK16 = 0x7f000, 0x7e000, 0x60104   # (the last's end: inside a page)
img = bytearray(b'\xf4' * 0x40000)
pos = BASE
I = lambda v: struct.pack('<I', v & 0xffffffff)
H = lambda v: struct.pack('<H', v & 0xffff)
def e(b):
    global pos; b = bytes(b); img[pos - BASE:pos - BASE + len(b)] = b; pos += len(b)
def mov(r, v): e(bytes([0xb8 + r]) + I(v))
def st(a, v): e(b'\xc7\x05' + I(a) + I(v))
def jmp(t): e(b'\xe9' + I(t - (pos + 5)))
EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI = range(8)
desc = lambda base, acc, fl, limit=0xfffff: ((base & 0xffff) << 16 | limit & 0xffff, (base >> 16 & 0xff) | acc << 8 | fl << 20 | limit & 0xf0000 | (base & 0xff000000))
def put(a, d): st(a, d[0]); st(a + 4, d[1])

mov(ESP, KSTACK)
for p in (0x21, 0xa1): e(bytes([0xb0, 0xff, 0xe6, p]))
# paging: all in place, for all; the tables for the supervisor alone; ALIAS: the LDT
mov(EDI, 0x301000); mov(EAX, 7); mov(ECX, 4096)
e(b'\x89\x07\x05\x00\x10\x00\x00\x83\xc7\x04\xe2\xf4')
for i in range(4): st(0x300000 + 4 * i, 0x301007 + 0x1000 * i)
for p in (GDT, IDT, TSS, LDT, LDT2): st(0x301000 + 4 * (p >> 12), p | 3)
st(0x301000 + 4 * (ALIAS >> 12), LDT | 7)
mov(EAX, 0x300000); e(b'\x0f\x22\xd8\x0f\x20\xc0\x0d\x00\x00\x00\x80\x0f\x22\xc0\xeb\x00')
# GDT: 8 code (base BASE) 10 data, 18 1b.. the same for ring 3; 28 TSS, 30 LDT; 38, 40: stacks of 16 bits; 48..: as the LDT's
kinds = []                                           # (kind, base) by selector index of the LDT; kind: code32 | ret32 << 1
def fdesc():
    k = rnd.randrange(4); base = FUN + 0x2000 * k + 32 * rnd.randrange(64)
    c = rnd.random()
    acc = 0x9a | rnd.choice([0, 0x60]) | (4 if rnd.random() < .25 else 0) | rnd.randrange(2)
    if c < .06: acc &= 0x7f                          # not present
    elif c < .1: acc = 0xf2                          # data
    return k, desc(base, acc, 0xc if k & 1 else 0x8)
G = {0x08: desc(BASE, 0x9a, 0xc), 0x10: desc(0, 0x92, 0xc), 0x18: desc(BASE, 0xfa, 0xc), 0x20: desc(0, 0xf2, 0xc), 0x28: desc(TSS, 0x89, 0, 0x67),
     0x30: desc(LDT, 0x82, 0, 0x1ff), 0x38: desc(STACK16, 0x92, 0), 0x40: desc(STACK16, 0xf2, 0)}
gk = {}
for s in range(0x48, 0x80, 8): gk[s], G[s] = fdesc()
put(GDT, (0, 0))
for s, d in G.items(): put(GDT + s, d)
lk = {}
for i in range(64):
    lk[i], d = fdesc()
    put(LDT + 8 * i, d); put(LDT2 + 8 * i, d if rnd.random() < .5 else (d[0] ^ (rnd.randrange(64) * 32) << 16, d[1]))
# good ones just past the tables' ends
for a in (LDT + 0x200, LDT2 + 0x200, GDT + 0x80, GDT + 0x88): put(a, desc(FUN + 0x6000, 0x9e, 0xc))
st(TSS + 4, KSTACK); st(TSS + 8, 0x10)
st(SAVE, (GDT & 0xffff) << 16 | 0x7f); st(SAVE + 4, GDT >> 16); e(b'\x0f\x01\x15' + I(SAVE))    # lgdt
st(SAVE, (IDT & 0xffff) << 16 | 0xff); st(SAVE + 4, IDT >> 16); e(b'\x0f\x01\x1d' + I(SAVE))    # lidt
e(b'\xea' + I(pos + 7 - BASE) + b'\x08\x00')
DATA0, DATA3 = (b'\x66\xb8' + H(s) + b'\x8e\xd8\x8e\xc0' for s in (0x10, 0x23))
e(DATA0 + b'\x8e\xd0'); e(b'\x66\xb8\x30\x00\x0f\x00\xd0\x66\xb8\x28\x00\x0f\x00\xd8')            # lldt, ltr
st(RES, 0); st(RES + 4, 0); st(RING, 0); st(CNT, turns)
over = pos; e(b'\xe9' + I(0))
# the faults' handlers: the error code (or 0) and the vector into the sum, then the next round
common = pos + 0x100
for v in range(32):
    a = pos
    if v not in (8, 10, 11, 12, 13, 14, 17): e(b'\x6a\x00')
    e(bytes([0x6a, v])); jmp(common)
    st_ = (0x08 << 16 | (a - BASE) & 0xffff, (a - BASE) & 0xffff0000 | 0x8e00)
    G[('idt', v)] = st_
pos = common
e(DATA0)
e(b'\xc1\x05' + I(RES) + b'\x05\x58\x01\x05' + I(RES) + b'\xc1\x05' + I(RES) + b'\x05\x58\x01\x05' + I(RES))   # rol, pop eax, add; twice
e(b'\xff\x05' + I(RES + 4))
e(b'\x83\x3d' + I(RING) + b'\x00\x75\x0c')           # cmp [ring], 0; jne +12
mov(ESP, KSTACK); e(b'\x90\xff\x25' + I(RESUME))     # jmp [resume]
e(DATA3)
e(b'\x6a\x23\x68' + I(USTACK) + b'\x6a\x02\x6a\x1b\xff\x35' + I(RESUME) + b'\xcf')                # to ring 3: iretd
start = pos; pos = over; jmp(start); pos = start
for v in range(32): put(IDT + 8 * v, G[('idt', v)])
# the functions: every 32 bytes one: add edx, x; maybe a jump; RETF (n)
def functions():
    for k in range(4):
        for i in range(256):
            a = FUN + 0x2000 * k + 32 * i; b = b''
            pre = b'' if k & 1 else b'\x66'
            b += pre + b'\x81\xc2' + I(rnd.getrandbits(32))
            if rnd.random() < .3: b += b'\xeb\x02\xf4\xf4'
            c = rnd.random()
            if c < .5: b += pre + b'\x0e' + pre + b'\x58' + pre + b'\x01\xc6'   # its CS: push cs; pop eax; add esi, eax
            elif c < .7: b += pre + b'\x01\xd6'
            same = bool(k & 1) == bool(k & 2)
            b += (b'' if same else b'\x66') + (b'\xcb' if rnd.random() < .6 else b'\xca' + H(rnd.choice([2, 4, 8, 20])))
            for q in range(0, 32, 4): st(a + q, struct.unpack('<I', (b + b'\xf4' * 32)[q:q + 4])[0])
# (written by code past the rounds': their offsets fit 16 bits)
back = pos + 5; jmp(BASE + 0x10000); pos = BASE + 0x10000; functions(); jmp(back); pos = back
first = pos
names = []
for r in range(rounds):
    here = pos
    e(b'\xc7\x05' + I(RESUME)); fix = pos; e(I(0))
    def seg(ring3): return None
    # the stack: flat, or of 16 bits near its end
    e(b'\x8c\xc8\xa8\x03')                           # mov eax, cs; test al, 3
    s16 = rnd.random() < .3
    a, b = (0x38, 0x43) if s16 else (0x10, 0x23)
    e(b'\x66\xb8' + H(a) + b'\x74\x04\x66\xb8' + H(b) + b'\x8e\xd0')
    mov(ESP, (rnd.getrandbits(16) << 16 | rnd.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 0xffff, 0x1000, 0xffe, 0x1004, 0x2002])) if s16 else USTACK - rnd.choice([0, 4, 0x100, 0xffc, 0x1002]))
    for q in (ECX, EDX, EBX, EBP, ESI, EDI): mov(q, rnd.getrandbits(32))
    if rnd.random() < .25:                           # two descriptors of one kind change places
        i = rnd.randrange(64); j = rnd.choice([x for x in range(64) if lk[x] == lk[i]])
        for q in (0, 4): e(b'\xa1' + I(ALIAS + 8 * i + q) + b'\x87\x05' + I(ALIAS + 8 * j + q) + b'\xa3' + I(ALIAS + 8 * i + q))
    if rnd.random() < .06:                           # the LDT's page elsewhere and back (ring 3: a fault)
        e(b'\x81\x35' + I(0x301000 + 4 * (LDT >> 12)) + I(LDT ^ LDT2) + b'\x0f\x20\xd8\x0f\x22\xd8')
    if rnd.random() < .85: i = rnd.randrange(64); sel, k = i * 8 | 4 | rnd.choice([0, 0, 3, 3, 1]), lk[i]
    elif rnd.random() < .7: s = rnd.choice(list(gk)); sel, k = s | rnd.choice([0, 3]), gk[s]
    else: sel, k = rnd.choice([0, 3, 0x204, 0x207, 0x80, 0x88, 0x8b, 0x10, 0x23, 0x1000]), 3
    off, w = 32 * rnd.randrange(64), 4 if k & 2 else 2
    o = b'' if w == 4 else b'\x66'
    far = (I(off) if w == 4 else H(off)) + H(sel)
    how = rnd.randrange(6)
    if how == 0: e(o + b'\x9a' + far)
    elif how == 1:
        at = PTR + rnd.choice([0, 1, 2, -6, -3])         # (across pages)
        e(b'\xc7\x05' + I(at) + (far + b'\0\0')[:4] + b'\x66\xc7\x05' + I(at + 4) + (far + b'\0\0')[4:6])
        e(o + b'\xff\x1d' + I(at))
    else:                                            # CS and the return's place pushed; JMP there, by memory, or RETF
        e(o + b'\x0e'); e(b'\x68' if w == 4 else b'\x66\x68'); back = pos; e(I(0) if w == 4 else H(0))
        if how in (2, 3): e(o + b'\xea' + far)
        elif how == 4: e(b'\xc7\x05' + I(PTR) + (far + b'\0\0')[:4] + b'\x66\xc7\x05' + I(PTR + 4) + (far + b'\0\0')[4:6]); e(o + b'\xff\x2d' + I(PTR))
        else: e((b'\x68' + I(sel) + b'\x68' + I(off)) if w == 4 else (b'\x66\x68' + H(sel) + b'\x66\x68' + H(off))); e(o + b'\xcb')
        v = pos - BASE; img[back - BASE:back - BASE + w] = I(v)[:w]
    e(b'\x89\x25' + I(SAVE + 0x10))                   # mov [], esp
    for q in (EAX, ECX, EDX, EBX, EBP, ESI, EDI): e(b'\xc1\x05' + I(RES) + b'\x05'); e(bytes([0x01, 0x05 | q << 3]) + I(RES))
    e(b'\xa1' + I(SAVE + 0x10) + b'\x01\x05' + I(RES))
    img[fix - BASE:fix - BASE + 4] = I(pos - BASE)
# again; half of the turns in ring 3
last = pos
e(b'\xff\x0d' + I(CNT)); j = pos; e(b'\x0f\x84' + I(0))
e(b'\x81\x3d' + I(CNT) + I(turns // 2)); e(b'\x0f\x85' + I(first - (pos + 6)))
st(RING, 1); mov(ESP, KSTACK); e(b'\x66\xb8\x10\x00\x8e\xd0'); mov(ESP, KSTACK); e(DATA3)
e(b'\x6a\x23\x68' + I(USTACK) + b'\x6a\x02\x6a\x1b\x68' + I(first - BASE) + b'\xcf')
img[j + 2 - BASE:j + 6 - BASE] = I(pos - (j + 6))
st(RING, 0)
end = pos + 11                                       # the end: by a fault (HLT in ring 3) to ring 0
st(RESUME, end - BASE); e(b'\xf4')
assert pos == end
e(b'\xfa\xf4\xeb\xfd')
assert pos < BASE + 0xffff, hex(pos)
open(out, 'wb').write(img)
