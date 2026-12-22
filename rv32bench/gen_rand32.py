#!/usr/bin/env python3
"""gen_rand32.py <seed> <out.bin> [iterations] [body length]: a random 32-bit x86 program for differential tests.

The program runs as a "kernel" through linuxstart (protected mode, flat segments, interrupts off, at
0x100000): it loops over a random body of the instructions the recompiler knows (MOV, the ALU ops, INC DEC,
PUSH POP, LEA, MOVZX MOVSX, Jcc forward, CALL RET, LODS STOS MOVS) mixed with ones it doesn't (shifts, SETcc, ADC SBB, XCHG,
NOT NEG): every register but ESP and EBP, 8 16 and 32-bit forms, memory through EBP (a buffer at 2 MB),
[EBP + ESI*4 + d] with ESI masked first. At the end it stores the registers and flags at 0x220000 and halts.
Runs with and without the recompiler must leave the same RAM.
"""
import random
import struct
import sys

seed = int(sys.argv[1])
out = sys.argv[2]
iterations = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
body_len = int(sys.argv[4]) if len(sys.argv) > 4 else 300
env = sys.argv[5] if len(sys.argv) > 5 else 'random'
rnd = random.Random(seed)
# the machine the body runs in (by the seed, or named: flat, or any of seg stack16 paging joined by +):
#  seg: its own GDT, DS ES based at 0x1000, SS at 0x2000, FS GS null; segment overrides on memory operands
#  stack16: SS a 16-bit stack (SP), based at 0x70000
#  paging: 4 KB pages, the data buffer's linear pages on other physical pages (0x500000); with codemap (even
#     seeds, or named) the program's pages after its first too (0x600000, in reverse order), the originals HLT
#  code16: the body is 16-bit code (CS based at the program), SS and ES a 16-bit segment at the buffer (BP 0),
#     16-bit addressing ([bp+d], [bp+si+d]), 16-bit pushes, CALL RET LOOP JCXZ (code16 leaves out seg, stack16)
if env == 'random':
    ENV = {e for e in ('seg', 'stack16', 'paging', 'code16') if rnd.random() < 0.5}
else:
    ENV = set(env.split('+')) - {'flat'}
if 'code16' in ENV:
    ENV -= {'seg', 'stack16'}
CODEMAP = 'paging' in ENV and ('codemap' in ENV if env != 'random' else seed % 2 == 0)
ENV.discard('codemap')
W16 = 'code16' in ENV

BASE = 0x100000
BUF = 0x200000       # EBP: the data buffer
COUNTER = 0x210000
RESULT = 0x220000
REGS = [0, 1, 2, 3, 6, 7]   # eax ecx edx ebx esi edi (not esp, ebp)
R8 = [0, 1, 2, 3, 4, 5, 6, 7]  # al cl dl bl ah ch dh bh

def modrm(mod, reg, rm):
    return bytes([(mod << 6) | (reg << 3) | rm])

def mem_operand(reg):
    """a memory operand through EBP: [ebp+d8], [ebp+d32], or [ebp+esi*4+d8] (esi masked before); with seg, an
    override (DS ES SS: the instruction then starts with it, so it goes before any prefix: returned in pre)"""
    k = rnd.randrange(3)
    if W16:
        # [bp+d8], [bp+d16], [bp+si+d8] (si masked first); SS by default, or ES (the same segment)
        over = rnd.choice([b'', b'', b'\x26', b'\x36'])
        if k == 0:
            return over, modrm(1, reg, 6) + bytes([rnd.randrange(0, 120)])
        if k == 1:
            return over, modrm(2, reg, 6) + struct.pack('<H', rnd.randrange(0, 0x1000))
        return b'\x83\xe6\x1f' + over, modrm(1, reg, 2) + bytes([rnd.randrange(0, 120)])
    over = b''
    if 'stack16' in ENV:
        over = rnd.choice([b'\x3e', b'\x26'])   # (SS's limit is 64K: the buffer through DS, ES)
    elif 'seg' in ENV and rnd.random() < 0.4:
        over = rnd.choice([b'\x3e', b'\x26', b'\x36'])
    if k == 0:
        return over, modrm(1, reg, 5) + bytes([rnd.randrange(0, 120)])
    if k == 1:
        return over, modrm(2, reg, 5) + struct.pack('<I', rnd.randrange(0, 0x1000))
    return b'\x83\xe6\x1f' + over, modrm(1, reg, 4) + bytes([(2 << 6) | (6 << 3) | 5, rnd.randrange(0, 120)])

def size_prefix(sz):
    if W16:
        return b'\x66' if sz == 4 else b''
    return b'\x66' if sz == 2 else b''

def imm(sz):
    return struct.pack('<B' if sz == 1 else '<H' if sz == 2 else '<I', rnd.getrandbits(8 * sz))

def reg_for(sz):
    return rnd.choice(R8) if sz == 1 else rnd.choice(REGS)

def one(depth):
    """one random instruction (bytes, stack change)"""
    sz = rnd.choice([1, 2, 4, 4, 4])
    p = size_prefix(sz)
    w = 0 if sz == 1 else 1
    k = rnd.randrange(40)
    if k == 0:   # mov r, imm
        r = reg_for(sz)
        return p + bytes([(0xb0 if sz == 1 else 0xb8) + r]) + imm(sz), 0
    if k == 1:   # mov r, r
        return p + bytes([0x88 + w]) + modrm(3, reg_for(sz), reg_for(sz)), 0
    if k == 2:   # mov r, [m] / mov [m], r
        pre, m = mem_operand(reg_for(sz))
        return pre + p + bytes([rnd.choice([0x88, 0x8a]) + w]) + m, 0
    if k == 3:   # mov [m], imm
        pre, m = mem_operand(0)
        return pre + p + bytes([0xc6 + w]) + m + imm(sz), 0
    if k in (4, 5, 6):   # ALU r,r / r,m / m,r
        op = rnd.choice([0x00, 0x08, 0x20, 0x28, 0x30, 0x38, 0x00, 0x28, 0x38, 0x10, 0x18])
        if k == 4:
            return p + bytes([op + rnd.choice([0, 2]) + w]) + modrm(3, reg_for(sz), reg_for(sz)), 0
        pre, m = mem_operand(reg_for(sz))
        return pre + p + bytes([op + (0 if k == 5 else 2) + w]) + m, 0
    if k == 7:   # ALU r/m, imm
        n = rnd.choice([0, 1, 4, 5, 6, 7, 7, 2, 3])
        if rnd.random() < 0.5:
            rm = modrm(3, n, reg_for(sz))
            pre = b''
        else:
            pre, rm = mem_operand(n)
        if sz != 1 and rnd.random() < 0.5:
            return pre + p + b'\x83' + rm + bytes([rnd.getrandbits(8)]), 0
        return pre + p + bytes([0x80 + w]) + rm + imm(sz), 0
    if k == 8:   # TEST
        if rnd.random() < 0.5:
            return p + bytes([0x84 + w]) + modrm(3, reg_for(sz), reg_for(sz)), 0
        return p + bytes([0xf6 + w]) + modrm(3, 0, reg_for(sz)) + imm(sz), 0
    if k == 9:   # INC DEC r/m
        if rnd.random() < 0.5:
            return p + bytes([0xfe + w]) + modrm(3, rnd.randrange(2), reg_for(sz)), 0
        pre, m = mem_operand(rnd.randrange(2))
        return pre + p + bytes([0xfe + w]) + m, 0
    if k == 10:  # INC DEC r32 (short)
        return bytes([rnd.choice([0x40, 0x48]) + rnd.choice(REGS)]), 0
    if k == 11:  # PUSH
        if depth > 12:
            return b'\x90', 0
        c = rnd.randrange(3)
        if c == 0:
            return bytes([0x50 + rnd.choice(REGS + [5])]), 1
        if c == 1:
            return b'\x68' + imm(2 if W16 else 4), 1
        return b'\x6a' + bytes([rnd.getrandbits(8)]), 1
    if k == 12:  # POP
        if depth <= 0:
            return b'\x90', 0
        return bytes([0x58 + rnd.choice(REGS)]), -1
    if k == 13:  # LEA
        r = rnd.choice(REGS)
        pre, m = mem_operand(r)
        return pre + b'\x8d' + m, 0
    if k == 14:  # MOVZX MOVSX
        op = rnd.choice([0xb6, 0xb7, 0xbe, 0xbf])
        r = rnd.choice(REGS)
        if rnd.random() < 0.5:
            src = rnd.choice(R8) if op in (0xb6, 0xbe) else rnd.choice(REGS)
            return b'\x0f' + bytes([op]) + modrm(3, r, src), 0
        pre, m = mem_operand(r)
        return pre + b'\x0f' + bytes([op]) + m, 0
    if k in (15, 21, 22):  # shifts, rotates: by an immediate (0-31), by 1, by CL; register or memory
        n = rnd.choice([0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31])
        o = rnd.choice([0, 1, 2, 3, 4, 5, 7, 4, 5, 7])
        if rnd.random() < 0.7:
            pre, rm = b'', modrm(3, o, reg_for(sz))
        else:
            pre, rm = mem_operand(o)
        form = rnd.randrange(3)
        if form == 0:
            return pre + p + bytes([0xc0 + w]) + rm + bytes([n]), 0
        if form == 1:
            return pre + p + bytes([0xd0 + w]) + rm, 0
        return pre + p + bytes([0xd2 + w]) + rm, 0
    if k == 16:  # SETcc
        if rnd.random() < 0.6:
            return b'\x0f' + bytes([0x90 + rnd.randrange(16)]) + modrm(3, 0, rnd.choice(R8)), 0
        pre, m = mem_operand(0)
        return pre + b'\x0f' + bytes([0x90 + rnd.randrange(16)]) + m, 0
    if k == 17:  # XCHG
        if rnd.random() < 0.6:
            return p + bytes([0x86 + w]) + modrm(3, reg_for(sz), reg_for(sz)), 0
        pre, m = mem_operand(reg_for(sz))
        return pre + p + bytes([0x86 + w]) + m, 0
    if k == 18:  # NOT NEG
        if rnd.random() < 0.6:
            return p + bytes([0xf6 + w]) + modrm(3, rnd.choice([2, 3]), reg_for(sz)), 0
        pre, m = mem_operand(rnd.choice([2, 3]))
        return pre + p + bytes([0xf6 + w]) + m, 0
    if k == 23:  # MUL IMUL (one operand)
        o = rnd.choice([4, 5])
        if rnd.random() < 0.6:
            return p + bytes([0xf6 + w]) + modrm(3, o, reg_for(sz)), 0
        pre, m = mem_operand(o)
        return pre + p + bytes([0xf6 + w]) + m, 0
    if k == 24:  # IMUL r, r/m; IMUL r, r/m, imm
        p = rnd.choice([b'', b'', b'\x66'])
        wide = (p == b'') != W16   # (32-bit operands)
        r = rnd.choice(REGS)
        if rnd.random() < 0.5:
            pre, m = b'', modrm(3, r, rnd.choice(REGS))
        else:
            pre, m = mem_operand(r)
        c = rnd.randrange(3)
        if c == 0:
            return pre + p + b'\x0f\xaf' + m, 0
        if c == 1:
            return pre + p + b'\x6b' + m + bytes([rnd.getrandbits(8)]), 0
        return pre + p + b'\x69' + m + (imm(4) if wide else imm(2)), 0
    if k == 25:  # CLC STC CMC CLD STD
        return bytes([rnd.choice([0xf8, 0xf9, 0xf5, 0xfc, 0xfd])]), 0
    if k == 26:  # CBW CWDE CWD CDQ
        return rnd.choice([b'\x66\x98', b'\x98', b'\x66\x99', b'\x99']), 0
    if k == 27:  # PUSH m
        if depth > 12:
            return b'\x90', 0
        pre, m = mem_operand(6)
        if rnd.random() < 0.2:
            return b'', 0   # (16-bit: below, as a pair)
        return pre + b'\xff' + m, 1
    if k == 30:  # SHLD SHRD by an immediate (16 and 32 bits)
        if sz == 1:
            sz, p = 4, size_prefix(4)
        r = rnd.choice(REGS)
        if rnd.random() < 0.6:
            pre, m = b'', modrm(3, r, rnd.choice(REGS))
        else:
            pre, m = mem_operand(r)
        return pre + p + b'\x0f' + rnd.choice([b'\xa4', b'\xac']) + m + bytes([rnd.choice([0, 1, 2, 7, 15, 16, 17, 31])]), 0
    if k in (31, 32):  # x87, the stack as it was after it
        def m(g):
            pre, mm = mem_operand(g)
            return pre, mm
        c = rnd.randrange(8)
        if c == 0:   # FLD m64; FSTP m64
            p1, m1 = m(0); p2, m2 = m(3)
            return p1 + b'\xdd' + m1 + p2 + b'\xdd' + m2, 0
        if c == 1:   # FILD m32; FMUL st0, st0; FISTP m32
            p1, m1 = m(0); p2, m2 = m(3)
            return p1 + b'\xdb' + m1 + b'\xd8\xc8' + p2 + b'\xdb' + m2, 0
        if c == 2:   # FLD1; FLDPI; FADDP st1; FSTP m32
            p2, m2 = m(3)
            return b'\xd9\xe8\xd9\xeb\xde\xc1' + p2 + b'\xd9' + m2, 0
        if c == 3:   # FLD m32; FSQRT; FCHS; FST m64; FSTP st0
            p1, m1 = m(0); p2, m2 = m(2)
            return p1 + b'\xd9' + m1 + b'\xd9\xfa\xd9\xe0' + p2 + b'\xdd' + m2 + b'\xdd\xd8', 0
        if c == 4:   # FLDZ; FCOMP st0; FSTSW AX
            return b'\xd9\xee\xd8\xd8\xdf\xe0', 0
        if c == 5:   # FLD m64; FLD st0; FXCH st1; FSUBP st1; FDIVR m64?; FSTP m64
            p1, m1 = m(0); p2, m2 = m(7); p3, m3 = m(3)
            return p1 + b'\xdd' + m1 + b'\xd9\xc0\xd9\xc9\xde\xe9' + p2 + b'\xdc' + m2 + p3 + b'\xdd' + m3, 0
        if c == 6:   # FNSTCW m16; FLDCW m16
            p1, m1 = m(7); p2, m2 = m(5)
            return p1 + b'\xd9' + m1 + p2 + b'\xd9' + m2, 0
        p1, m1 = m(7)   # FNSTSW m16
        return p1 + b'\xdd' + m1, 0
    if k in (28, 29):  # ALU with the carry (more of them)
        op = rnd.choice([0x10, 0x18])
        if rnd.random() < 0.5:
            return p + bytes([op + rnd.choice([0, 2]) + w]) + modrm(3, reg_for(sz), reg_for(sz)), 0
        if rnd.random() < 0.5:
            return p + bytes([0x80 + w]) + modrm(3, rnd.choice([2, 3]), reg_for(sz)) + imm(sz), 0
        pre, m = mem_operand(reg_for(sz))
        return pre + p + bytes([op + rnd.choice([0, 2]) + w]) + m, 0
    if k == 19:  # CMP r, imm (for the Jcc after)
        return p + bytes([0x80 + w]) + modrm(3, 7, reg_for(sz)) + imm(sz), 0
    if k == 20:  # MOV r32 from the stack / to it (through ESP, as compilers do)
        if depth <= 0:
            return b'\x90', 0
        r = rnd.choice(REGS)
        if W16:   # (32-bit addressing: [esp+d8], SP's slots of 2 bytes)
            return b'\x67' + rnd.choice([b'\x8b', b'\x89']) + modrm(1, r, 4) + b'\x24' + bytes([2 * rnd.randrange(depth)]), 0
        return rnd.choice([b'\x8b', b'\x89']) + modrm(1, r, 4) + b'\x24' + bytes([4 * rnd.randrange(depth)]), 0
    if k == 38:  # BT BTS BTR BTC: r,r; r,imm8; [m],r (the offset set first: within 64 bytes); [m],imm8
        sz = rnd.choice([2, 4])
        p = size_prefix(sz)
        op = rnd.choice([0xa3, 0xab, 0xb3, 0xbb])
        f = rnd.randrange(4)
        if f == 0:
            return p + b'\x0f' + bytes([op]) + modrm(3, reg_for(sz), reg_for(sz)), 0
        if f == 1:
            return p + b'\x0f\xba' + modrm(3, 4 + (op >> 3 & 3), reg_for(sz)) + bytes([rnd.getrandbits(8)]), 0
        if f == 2:
            r = rnd.choice([0, 1, 2, 3, 7])   # (not ESI: memory operands mask it)
            pre, m = mem_operand(r)
            return (b'\x66' if W16 else b'') + bytes([0xb8 + r]) + struct.pack('<I', rnd.randrange(0, 0x200)) + \
                pre + p + b'\x0f' + bytes([op]) + m, 0
        pre, m = mem_operand(4 + (op >> 3 & 3))
        return pre + p + b'\x0f\xba' + m + bytes([rnd.getrandbits(8)]), 0
    if k == 39:  # POPF of the flags as they are, CF PF AF ZF SF DF OF changed (IF TF clear); STI; CLI (the PICs
        # masked: nothing comes in)
        if rnd.random() < 0.25:
            return b'\xfb\xfa', 0
        q = rnd.choice([b'', b'\x66'])
        n = 2 if (q == b'') == W16 else 4
        r = rnd.choice([0, 1, 2, 3, 7])   # (not ESI: memory operands mask it; not ESP EBP)
        im = lambda v: struct.pack('<I' if n == 4 else '<H', v & (0xffffffff if n == 4 else 0xffff))
        return (q + b'\x9c' + q + bytes([0x58 + r]) + q + b'\x81' + modrm(3, 6, r) + im(rnd.getrandbits(32) & 0xcd5) +
                q + b'\x81' + modrm(3, 4, r) + im(~0x300) + q + bytes([0x50 + r]) + q + b'\x9d'), 0
    if k == 33:  # LODS STOS MOVS: SI and DI set into the buffer first (DF as it is); REP STOS MOVS (half of
        # them) with ECX up to 40, SI and DI then near the buffer's first page's end too (its part in each page)
        rep = rnd.random() < 0.5
        op = rnd.choice([0xaa, 0xa4] if rep else [0xac, 0xaa, 0xa4]) + w
        far = rep and rnd.random() < 0.5
        so, do = [rnd.randrange(0xf40, 0x1040) if far else rnd.randrange(0x100, 0x800) for _ in range(2)]
        cnt = (b'\xb9' + struct.pack('<H' if W16 else '<I', rnd.randrange(0, 41)) + b'\xf3') if rep else b''
        if W16:   # (ES is the buffer's segment: the source through it too)
            return b'\xbe' + struct.pack('<H', so) + b'\xbf' + struct.pack('<H', do) + cnt + \
                (b'\x26' if op < 0xaa or op >= 0xac else b'') + p + bytes([op]), 0
        base = BUF - (0x1000 if 'seg' in ENV else 0)   # (DS ES based at 0x1000 with seg)
        over = rnd.choice([b'', b'\x26', b'\x3e']) if op < 0xaa or op >= 0xac else b''
        return b'\xbe' + struct.pack('<I', base + so) + b'\xbf' + struct.pack('<I', base + do) + cnt + over + p + \
            bytes([op]), 0
    if k == 37:  # segment registers (each loaded with its own selector), PUSHF, CLI
        sreg = rnd.choice([0, 3, 4, 5])   # ES DS FS GS
        f = rnd.randrange(8)
        if f == 0:   # push sreg; pop sreg
            push = {0: b'\x06', 3: b'\x1e', 4: b'\x0f\xa0', 5: b'\x0f\xa8'}[sreg]
            pop = {0: b'\x07', 3: b'\x1f', 4: b'\x0f\xa1', 5: b'\x0f\xa9'}[sreg]
            return push + pop, 0
        if f == 1:   # mov r, sreg; mov sreg, r
            r = reg_for(4)
            return rnd.choice([b'', b'\x66']) + b'\x8c' + modrm(3, sreg, r) + b'\x8e' + modrm(3, sreg, r), 0
        if f == 2:   # mov [m], sreg; mov sreg, [m]
            pre, m = mem_operand(sreg)
            return pre + b'\x8c' + m + pre + b'\x8e' + m, 0
        if f == 3:   # pushf; pop r
            return b'\x9c' + bytes([0x58 + reg_for(4)]), 0
        if f == 4:
            return b'\xfa', 0
        if f == 5:   # PUSHA; POPA
            q = rnd.choice([b'', b'\x66'])
            return q + b'\x60' + q + b'\x61', 0
        if f == 6:   # ENTER n, 0; LEAVE
            q = rnd.choice([b'', b'\x66'])
            return q + b'\xc8' + struct.pack('<H', rnd.randrange(0, 0x40)) + b'\x00' + q + b'\xc9', 0
        # DIV IDIV by 2..127 (in ECX EBX EDI, or memory), the dividend fitting: EDX 0 or the sign of EAX
        sgn = rnd.random() < 0.5
        r = rnd.choice([1, 3] if sz == 1 else [1, 3, 7])   # (not ESI: memory operands mask it)
        pq = size_prefix(4 if sz == 1 else sz)
        prep = pq + b'\x83' + modrm(3, 4, r) + b'\x7f' + pq + b'\x83' + modrm(3, 1, r) + b'\x02'   # and r, 7f; or r, 2
        if sz == 1:
            prep += (size_prefix(2) + b'\x98') if sgn else b'\xb4\x00'   # CBW, or AH := 0
        else:
            prep += (p + b'\x99') if sgn else (p + b'\x31\xd2')         # CWD/CDQ, or DX := 0
        o = 7 if sgn else 6
        if rnd.random() < 0.5:
            return prep + p + bytes([0xf6 + w]) + modrm(3, o, r), 0
        pre, m = mem_operand(r)
        mdiv = bytes([(m[0] & 0xc7) | (o << 3)]) + m[1:]
        return prep + pre + p + bytes([0x88 + w]) + m + pre + p + bytes([0xf6 + w]) + mdiv, 0
    return b'\x90', 0

def body():
    code = []   # list of (bytes, is_jcc_placeholder)
    depth = 0
    i = 0
    while i < body_len:
        r = rnd.random()
        if r < 0.10 and i < body_len - 4:
            # Jcc forward over the next 1-4 instructions
            skip = rnd.randrange(1, 5)
            cc = rnd.randrange(16)
            seq = []
            d = depth
            for _ in range(skip):
                b, dd = one(d)
                if dd:   # (keep the stack the same on both paths)
                    b, dd = b'\x90', 0
                seq.append(b)
            blob = b''.join(seq)
            if len(blob) < 128:
                code.append(bytes([0x70 + cc, len(blob)]) + blob)
            elif W16:
                code.append(b'\x0f' + bytes([0x80 + cc]) + struct.pack('<h', len(blob)) + blob)
            else:
                code.append(b'\x0f' + bytes([0x80 + cc]) + struct.pack('<i', len(blob)) + blob)
            i += skip + 1
            continue
        if r < 0.13:
            code.append((rnd.choice(['call', 'call', 'calli_r', 'calli_m', 'callf']),))   # patched later
            i += 1
            continue
        if r < 0.15:
            code.append(('jmpi',))
            i += 1
            continue
        if r < 0.17 and i < body_len - 4:
            # LOOP / LOOPE / LOOPNE back over a few ALU instructions (not on ECX), JECXZ forward
            c = rnd.randrange(4)
            if c < 3:
                inner = b''.join(b'\x83' + modrm(3, rnd.choice([0, 5, 6]), rnd.choice([0, 2, 3, 6, 7])) +
                                 bytes([rnd.getrandbits(8)]) for _ in range(rnd.randrange(1, 3)))
                loop = inner + bytes([[0xe2, 0xe1, 0xe0][c]])
                code.append(b'\xb9' + struct.pack('<H' if W16 else '<I', rnd.randrange(1, 5)) + loop +
                            bytes([(-(len(loop) + 1)) & 0xff]))
            else:
                b, dd = one(depth)
                if dd:
                    b = b'\x90'
                code.append(b'\xe3' + bytes([len(b)]) + b)
            i += 2
            continue
        b, dd = one(depth)
        depth += dd
        code.append(b)
        i += 1
    for _ in range(depth):
        code.append(bytes([0x58 + rnd.choice(REGS)]))
    return code

prog = bytearray()
def emit(b):
    prog.extend(b)

def mov_mem_imm(addr, v):
    emit(b'\xc7\x05' + struct.pack('<II', addr, v))   # mov dword [addr], v

def desc(base, limit, access, flags):
    return struct.pack('<HHBBBB', limit & 0xffff, base & 0xffff, (base >> 16) & 0xff, access,
                       (flags & 0xf0) | ((limit >> 16) & 0xf), base >> 24)

emit(b'\xb0\xff\xe6\x21\xe6\xa1')   # mov al, 0xff; out 0x21, al; out 0xa1, al (the PICs masked: STI lets in nothing)

GDT = 0x230000
if 'paging' in ENV:
    # page tables at 0x300000 (directory), 0x301000-0x304fff (16 MB, identity), the buffer's 16 pages moved
    emit(b'\xbf' + struct.pack('<I', 0x301000))     # mov edi, 0x301000
    emit(b'\xb8\x03\x00\x00\x00')                  # mov eax, 3 (present, writable)
    emit(b'\xb9' + struct.pack('<I', 4096))         # mov ecx, 4096
    emit(b'\x89\x07\x05\x00\x10\x00\x00\x83\xc7\x04\xe2\xf4')   # l: mov [edi], eax; add eax, 4096; add edi, 4; loop l
    for i in range(4):
        mov_mem_imm(0x300000 + 4 * i, 0x301003 + 0x1000 * i)
    for i in range(16):
        mov_mem_imm(0x301000 + 4 * (0x200 + i), 0x500003 + 0x1000 * i)
    if CODEMAP:
        # (this runs in the program's first page, which stays where it is)
        for i in range(16):
            emit(b'\xbe' + struct.pack('<I', BASE + 0x1000 * (i + 1)))      # mov esi, page i + 1
            emit(b'\xbf' + struct.pack('<I', 0x600000 + 0x1000 * (15 - i)))  # mov edi, its copy
            emit(b'\xb9' + struct.pack('<I', 1024) + b'\xfc\xf3\xa5')       # mov ecx, 1024; cld; rep movsd
            mov_mem_imm(0x301000 + 4 * ((BASE >> 12) + 1 + i), 0x600003 + 0x1000 * (15 - i))
        emit(b'\xbf' + struct.pack('<I', BASE + 0x1000) + b'\xb8' + struct.pack('<I', 0xf4f4f4f4) +
             b'\xb9' + struct.pack('<I', 16 * 1024) + b'\xf3\xab')        # the originals: HLT (rep stosd)
    emit(b'\xb8' + struct.pack('<I', 0x300000) + b'\x0f\x22\xd8')   # mov eax, 0x300000; mov cr3, eax
    emit(b'\x0f\x20\xc0\x0d\x00\x00\x00\x80\x0f\x22\xc0')     # mov eax, cr0; or eax, 0x80000000; mov cr0, eax
    emit(b'\xeb\x00')                                # jmp $+2
if 'seg' in ENV or 'stack16' in ENV or W16:
    # a GDT: 0x08 code, 0x10 data (flat), 0x18 data at 0x1000, 0x20 stack at 0x2000, 0x28 a 16-bit stack,
    # 0x30 16-bit code at the program, 0x38 a 16-bit segment at the buffer
    table = (bytes(8) + desc(0, 0xfffff, 0x9a, 0xc0) + desc(0, 0xfffff, 0x92, 0xc0) +
             desc(0x1000, 0xfffff, 0x92, 0xc0) + desc(0x2000, 0xfffff, 0x92, 0xc0) + desc(0x70000, 0xffff, 0x92, 0x00) +
             desc(BASE, 0xffff, 0x9a, 0x00) + desc(BUF, 0xffff, 0x92, 0x00))
    for i in range(0, len(table), 4):
        mov_mem_imm(GDT + 0x10 + i, struct.unpack_from('<I', table, i)[0])
    mov_mem_imm(GDT, (len(table) - 1) | ((GDT + 0x10) & 0xffff) << 16)
    mov_mem_imm(GDT + 4, (GDT + 0x10) >> 16)
    emit(b'\x0f\x01\x15' + struct.pack('<I', GDT))   # lgdt [GDT]
    at = len(prog)
    emit(b'\xea' + struct.pack('<IH', BASE + at + 7, 0x08))   # jmp 0x08:next
# segments, stack, the buffer, the registers
DS = 0x18 if 'seg' in ENV else 0x10 if ('stack16' in ENV or W16) else 0x18
SS = 0x38 if W16 else 0x28 if 'stack16' in ENV else 0x20 if 'seg' in ENV else DS
SS_BASE = BUF if W16 else 0x70000 if 'stack16' in ENV else 0x2000 if 'seg' in ENV else 0
DS_BASE = 0x1000 if 'seg' in ENV else 0
emit(b'\xb8' + struct.pack('<I', DS))             # mov eax, DS
for sreg in (0, 3):
    emit(b'\x8e' + modrm(3, sreg, 0))              # mov es/ds, ax
if W16:
    emit(b'\xb8' + struct.pack('<I', 0x38) + b'\x8e\xc0')   # mov eax, 0x38; mov es, ax
emit(b'\xb8' + struct.pack('<I', SS) + b'\x8e\xd0')   # mov eax, SS; mov ss, ax
emit(b'\xb8' + struct.pack('<I', 0 if 'seg' in ENV else DS))
for sreg in (4, 5):
    emit(b'\x8e' + modrm(3, sreg, 0))              # mov fs/gs, ax (null with seg)
emit(b'\xbc' + struct.pack('<I', 0xfff0 if ('stack16' in ENV or W16) else 0x80000 - SS_BASE))   # mov esp, ...
# EBP: the buffer through SS (EBP's default), or through DS ES with a 16-bit stack
EBP_SEG = b'\x3e' if 'stack16' in ENV else b''
emit(b'\xbd' + struct.pack('<I', 0 if W16 else BUF - (DS_BASE if 'stack16' in ENV else SS_BASE)))   # mov ebp, ...
for r in REGS:
    emit(bytes([0xb8 + r]) + struct.pack('<I', rnd.getrandbits(32)))
emit(b'\xdb\xe3')                                  # fninit
emit(b'\xc7\x05' + struct.pack('<II', COUNTER, iterations))   # mov dword [COUNTER], n
if W16:
    slot_at = len(prog) + 7
    emit(b'\x66\xc7\x05' + struct.pack('<IH', BUF + 0x2000, 0))   # mov word [BUF + 0x2000], sub (patched)
    emit(b'\xea' + struct.pack('<IH', len(prog) + 7, 0x30))     # jmp 0x30:top (16-bit code from here)
else:
    slot_at = len(prog) + len(EBP_SEG) + 6
    emit(EBP_SEG + b'\xc7\x85' + struct.pack('<II', 0x2000, 0))   # mov dword [ebp + 0x2000], sub (patched)
top = len(prog)
calls, abs_calls, slot_inits = [], [], []
SLOT = BUF + 0x2000      # the subroutine's address, for CALL [m] (beyond what the random stores reach)
for item in body():
    if isinstance(item, tuple):
        kind = item[0]
        if kind == 'call' or kind == 'callf':
            calls.append((len(prog), 'sub' if kind == 'call' else 'fsub'))
            emit(b'\xe8\x00\x00' if W16 else b'\xe8\x00\x00\x00\x00')
        elif kind == 'calli_r':
            abs_calls.append(len(prog) + 1)
            emit(b'\xba\x00\x00\xff\xd2' if W16 else b'\xba\x00\x00\x00\x00\xff\xd2')   # mov edx, sub; call edx
        elif kind == 'calli_m':
            if W16:
                emit(b'\xff\x96' + struct.pack('<H', 0x2000))   # call [bp + 0x2000]
            else:
                emit(EBP_SEG + b'\xff\x95' + struct.pack('<I', 0x2000))   # call [ebp + 0x2000]
        else:
            at = len(prog)
            if W16:
                emit(b'\xba' + struct.pack('<H', at + 5) + b'\xff\xe2')   # mov dx, next; jmp dx
            else:
                emit(b'\xba' + struct.pack('<I', BASE + at + 7) + b'\xff\xe2')   # mov edx, next; jmp edx
    else:
        emit(item)
A32 = b'\x66\x67' if W16 else b''   # (16-bit code: 32-bit operands and addresses for these)
emit(A32 + b'\xff\x0d' + struct.pack('<I', COUNTER))     # dec dword [COUNTER]
if W16:
    emit(b'\x0f\x85' + struct.pack('<h', top - (len(prog) + 4)))   # jnz top
else:
    emit(b'\x0f\x85' + struct.pack('<i', top - (len(prog) + 6)))   # jnz top
# the registers and flags into RESULT (through a flat DS)
if 'seg' in ENV or 'stack16' in ENV:
    emit(b'\x50\xb8\x10\x00\x00\x00\x8e\xd8\x58')   # push eax; mov eax, 0x10; mov ds, ax; pop eax
for i, r in enumerate(REGS + [4, 5]):
    emit(A32 + b'\x89' + modrm(0, r, 5) + struct.pack('<I', RESULT + 4 * i))
emit((b'\x66' if W16 else b'') + b'\x9c')                # pushfd
emit(A32 + b'\x8f\x05' + struct.pack('<I', RESULT + 32))   # pop dword [RESULT+32]
emit(b'\xfa\xf4\xeb\xfd')                          # cli; hlt; jmp hlt
# the subroutine: a few instructions, no stack change
sub = len(prog)
for _ in range(rnd.randrange(3, 12)):
    b, dd = one(0)
    emit(b if not dd else b'\x90')
emit(b'\xc3')
# a subroutine with a frame: ENTER's work by hand, locals through EBP, LEAVE
fsub = len(prog)
emit(b'\x55\x89\xe5\x83\xec\x08')                     # push ebp; mov ebp, esp; sub esp, 8
for _ in range(rnd.randrange(2, 6)):
    if W16:   # ([bp-d]: 16-bit addressing)
        emit(rnd.choice([b'\x89\x46\xfe', b'\x89\x7e\xfc', b'\x03\x7e\xfe', b'\x2b\x4e\xfc', b'\x31\xcb',
                         b'\x05' + imm(2), b'\x69\xd1' + imm(2), b'\xd3\xe6', b'\x8b\x5e\xfe', b'\x66\x89\x46\xf8']))
        continue
    emit(rnd.choice([b'\x89\x45\xfc', b'\x89\x7d\xf8', b'\x03\x7d\xfc', b'\x2b\x4d\xf8', b'\x31\xcb',
                     b'\x05' + imm(4), b'\x69\xd1' + imm(4), b'\xd3\xe6', b'\x8b\x5d\xfc', b'\x66\x89\x45\xfa']))
emit(rnd.choice([b'\xc9', b'\x66\xc9']) if False else b'\xc9')   # leave
emit(b'\xc3')
for at, which in calls:
    if W16:
        struct.pack_into('<h', prog, at + 1, (sub if which == 'sub' else fsub) - (at + 3))
    else:
        struct.pack_into('<i', prog, at + 1, (sub if which == 'sub' else fsub) - (at + 5))
for at in abs_calls:
    if W16:
        struct.pack_into('<H', prog, at, sub)
    else:
        struct.pack_into('<I', prog, at, BASE + sub)
if W16:
    struct.pack_into('<H', prog, slot_at, sub)
else:
    struct.pack_into('<I', prog, slot_at, BASE + sub)
open(out, 'wb').write(prog)
assert not CODEMAP or len(prog) <= 17 * 0x1000
print(f"{out}: {len(prog)} bytes, seed {seed}, {iterations} iterations of {body_len}, "
      f"{'+'.join(sorted(ENV | ({'codemap'} if CODEMAP else set()))) or 'flat'}")
