#!/usr/bin/env python3
"""gen_cases32.py <case> <out.bin>: small x86 programs for cases gen_rand32.py doesn't make (run as its programs are).
Each stores its result and halts; run.sh's EXTRA=DUMP=<address> prints it:
  smc    an instruction in a page's last 15 bytes changed by the one before it:   DUMP=2228224  0001e814
  cr2    code there, the next page not present (never touched): CR2 as it was:    DUMP=2228224  12345678
  repio  an overlapping REP MOVSD's element half in RAM, half not (the half):     DUMP=753664   00009090
  sti    STI last in its block, then HLT, one-shot interrupts (a lost one hangs): DUMP=2228224  0000600d
  jumps  jumps alone in their blocks (after a JECXZ, chained, through a table, a RET): DUMP=2228224  0000ac00 00001388
  rom    stores of all kinds to the VGA BIOS with paging on, which go nowhere (across its ends: the bytes outside): DUMP=2228224  00000000 44bb6655
  overlay other code over a function's and back, its first instruction as long as before: DUMP=2228224  00004330 00001770
"""
import struct, sys
BASE, RES = 0x100000, 0x220000
test, out = sys.argv[1], sys.argv[2]
img = bytearray(b'\xf4' * 0x8000)
pos = BASE
I = lambda v: struct.pack('<I', v & 0xffffffff)
def at(a):
    global pos; pos = a
def e(b):
    global pos; b = bytes(b); img[pos - BASE:pos - BASE + len(b)] = b; pos += len(b)
def jmp(t): e(b'\xe9' + I(t - (pos + 5)))
def call(t): e(b'\xe8' + I(t - (pos + 5)))
def jcc(cc, t): e(bytes([0x0f, 0x80 + cc]) + I(t - (pos + 6)))
def mov(r, v): e(bytes([0xb8 + r]) + I(v))
def st(a, v): e(b'\xc7\x05' + I(a) + I(v))
def outb(p, v): e(bytes([0xb0, v, 0xe6, p]))
EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI = range(8)
def done(regs):
    for k, r in enumerate(regs):
        e(bytes([0x89, 0x05 | r << 3]) + I(RES + 4 * k))
    e(b'\xfa\xf4\xeb\xfd')
def paging(absent=(), at_=()):
    mov(EDI, 0x301000); mov(EAX, 3); mov(ECX, 4096)
    e(b'\x89\x07\x05\x00\x10\x00\x00\x83\xc7\x04\xe2\xf4')
    for i in range(4): st(0x300000 + 4 * i, 0x301003 + 0x1000 * i)
    for a in absent: st(0x301000 + 4 * (a >> 12), 0)
    for a, p in at_: st(0x301000 + 4 * (a >> 12), p | 3)
    mov(EAX, 0x300000); e(b'\x0f\x22\xd8\x0f\x20\xc0\x0d\x00\x00\x00\x80\x0f\x22\xc0\xeb\x00')
mov(ESP, 0x80000)
outb(0x21, 0xff); outb(0xa1, 0xff)
st(RES, 0xdead); st(RES + 4, 0)
if test == 'smc':          # EDX = 1 + ... + 1000's low bytes: each MOV BL,imm8 runs with the immediate just stored
    paging()
    mov(EDX, 0); mov(EBX, 0); mov(ECX, 1000)
    loop = pos
    e(b'\x88\xc8'); jmp(BASE + 0x2ff2)
    back = pos
    e(b'\x49'); jcc(5, loop)
    done([EDX])
    at(BASE + 0x2ff2)
    e(b'\xa2' + I(BASE + 0x2ff8)); e(b'\xb3\x00\x01\xda')    # mov [imm], al; mov bl, imm; add edx, ebx
    assert pos == BASE + 0x2ffb
    jmp(back)
elif test == 'jumps':      # EDX: 8 a turn, and the last of a list's 100 elements; EBX: the turns
    paging()
    LIST, TABLE = 0x240000, 0x230000
    order = [(i * 37) % 100 for i in range(100)]
    for i in range(100): st(LIST + 64 * order[i], LIST + 64 * order[i + 1] if i < 99 else 0)
    mov(EDX, 0); mov(ESI, 5000); mov(EBX, 0)
    over = pos; e(b'\xe9' + I(0))
    # F (called through T, a JMP [TABLE] alone): add edx, 3; ret.  P: push R; ret -> R: add edx, 5; jmp out
    F = pos; e(b'\x83\xc2\x03\xc3')
    T = pos; e(b'\xff\x25' + I(TABLE))
    C3 = pos; hole = pos + 1; e(b'\xe9' + I(0))
    C2 = pos; jmp(C3)
    C1 = pos; jmp(C2)
    here = pos; at(over); jmp(here); at(here)
    st(TABLE, F)
    turn = pos
    call(T)
    push = pos; e(b'\x68' + I(0)); e(b'\xc3')
    R = pos; at(push); e(b'\x68' + I(R)); at(R)
    e(b'\x83\xc2\x05'); jmp(C1)
    land = pos; at(hole - 1); jmp(land); at(land)
    mov(ECX, LIST + 64 * order[0]); e(b'\x55')          # (push ebp)
    L = pos
    e(b'\x89\xcd\x8b\x09')                             # mov ebp, ecx; mov ecx, [ecx]
    e(b'\xe3\x05'); jmp(L)                              # jecxz past the jmp
    e(b'\x89\xef\x5d')                                 # mov edi, ebp; pop ebp
    e(b'\x81\xe7' + I(0xffff)); e(b'\x43\x4e'); jcc(5, turn)   # and edi, 0xffff; inc ebx; dec esi
    e(b'\x01\xfa'); done([EDX, EBX])
elif test == 'rom':        # EAX: what changed in the VGA BIOS (but by the store before paging); EBX: the bytes beside it
    ROM, END, N, WAS = 0xc0000, 0xca000, 0x210000, 0x210004
    def total(r):          # the ROM's dwords added up
        mov(ESI, ROM); mov(ECX, (END - ROM) // 4); e(bytes([0x31, 0xc0 | r << 3 | r]))
        L = pos; e(bytes([0x03, r << 3 | 6])); e(b'\x83\xc6\x04\x49'); jcc(5, L)
    def rep(op, count, to, src=0x100000): mov(ESI, src); mov(EDI, to); mov(ECX, count); e(b'\xf3' + op)
    st(ROM + 16, 0x13572468)
    paging(at_=[(0x206000, 0xc9000)])
    total(EAX); e(b'\xa3' + I(WAS)); st(N, 300); mov(EBP, 0)
    loop = pos
    mov(EAX, 0x5a5aa5a5); mov(EBX, 0x01010101)
    e(b'\xc6\x05' + I(ROM) + b'\x99'); e(b'\x66\xc7\x05' + I(ROM + 2) + b'\x99\x88'); st(ROM + 0x1000, 0x99887766)
    e(b'\xa2' + I(ROM + 1)); e(b'\x66\xa3' + I(ROM + 0x2001)); e(b'\xa3' + I(ROM + 0x3003))
    e(b'\x01\x1d' + I(ROM)); e(b'\xff\x05' + I(ROM + 4)); e(b'\x89\xc1\x87\x0d' + I(ROM + 8))
    e(b'\x89\xe2\xbc' + I(ROM + 0x2000) + b'\x50\x60\x89\xd4')          # esp there: push eax, pushad
    e(b'\xd9\xe8\xdd\x1d' + I(ROM + 0x20))                              # fld1, fstp qword
    e(b'\xfc'); rep(b'\xab', (END - ROM) // 4, ROM); rep(b'\xaa', 4095, ROM + 0x3001); rep(b'\xa5', 1024, ROM + 0x4000)
    e(b'\xfd'); rep(b'\xab', 1024, ROM + 0x5ffc); e(b'\xfc')
    mov(ESI, 0x100000); mov(EDI, ROM + 0x40); e(b'\xab\xa4\x66\xa5')     # stosd, movsb, movsw
    st(END - 2, 0x44332211); e(b'\x66\xc7\x05' + I(END - 1) + b'\xaa\xbb'); st(0x205ffe, 0x88776655)
    e(b'\x8b\x0d' + I(ROM)); e(b'\x81\xf1' + I(0xe94daa55)); e(b'\x09\xcd')   # read again at once: as it was
    e(b'\xff\x0d' + I(N)); jcc(5, loop)
    total(EAX); e(b'\x33\x05' + I(WAS)); e(b'\x09\xe8')
    e(b'\x8b\x0d' + I(ROM + 16)); e(b'\x81\xf1' + I(0x13572468)); e(b'\x09\xc8')
    e(b'\x0f\xb7\x1d' + I(END)); e(b'\xc1\xe3\x10'); e(b'\x0f\xb7\x0d' + I(0x205ffe)); e(b'\x09\xcb')
    done([EAX, EBX])
elif test == 'cr2':        # CR2 as it was: the code before the page that isn't there never touches it
    paging([BASE + 0x4000])
    mov(EAX, 0x12345678); e(b'\x0f\x22\xd0')
    mov(ECX, 50)
    loop = pos
    jmp(BASE + 0x3ff4)
    back = pos
    e(b'\x49'); jcc(5, loop)
    e(b'\x0f\x20\xd0'); done([EAX])
    at(BASE + 0x3ff4); e(b'\x90\x90\x90'); jmp(back)
elif test == 'repio':      # MOVSD, EDI = ESI + 2, across into a page that isn't RAM (the VGA's text): what got there
    paging(at_=[(0x206000, 0xb8000)])
    mov(EBP, 200)
    loop = pos
    st(0x205ffc, 0x90902211)
    mov(ESI, 0x205ffc); mov(EDI, 0x205ffe); mov(ECX, 1)
    e(b'\xfc\xf3\xa5')
    e(b'\x4d'); jcc(5, loop)
    e(b'\x66\x8b\x1d' + I(0x205ffe)); e(b'\x31\xc0\x66\xa1' + I(0x206000)); e(b'\x81\xe3' + I(0xffff))
    done([EAX, EBX])
elif test == 'sti':        # one-shot PIT interrupts: STI last in its block, HLT after it; a lost one hangs
    FLAG = 0x210000
    paging()
    isr = BASE + 0x1000
    gate = (isr & 0xffff) | 0x10 << 16, (isr & 0xffff0000) | 0x8e00
    st(0x240000 + 8 * 0x20, gate[0]); st(0x240000 + 8 * 0x20 + 4, gate[1])
    st(0x241000, 0x07ff | (0x240000 & 0xffff) << 16); st(0x241004, 0x24)
    e(b'\x0f\x01\x1d' + I(0x241000))
    for p, v in ((0x20, 0x11), (0xa0, 0x11), (0x21, 0x20), (0xa1, 0x28), (0x21, 4), (0xa1, 2), (0x21, 1), (0xa1, 1),
                 (0x21, 0xfe), (0xa1, 0xff)): outb(p, v)
    mov(ECX, 30000)
    loop = pos
    e(b'\xfa'); st(FLAG, 0)
    outb(0x43, 0x30)
    e(b'\x89\xc8\x24\x7f\x0c\x01\xe6\x40\xb0\x00\xe6\x40')  # al = cl & 7f | 1: the count's low byte; high 0
    e(b'\x89\xcb\x81\xe3' + I(0xfff) + b'\x43')               # ebx = (ecx & fff) + 1
    d = pos
    e(b'\x4b'); jcc(5, d)
    jmp(BASE + 0x2fe3)
    woke = pos
    e(b'\x89\x0d' + I(RES + 4))
    e(b'\x49'); jcc(5, loop)
    mov(EAX, 0x600d); done([EAX, ECX])
    at(isr); e(b'\x50\xc6\x05' + I(FLAG) + b'\x01\xb0\x20\xe6\x20\x58\xcf')
    at(BASE + 0x2fe3)
    e(b'\x80\x3d' + I(FLAG) + b'\x00'); jcc(5, woke)
    assert pos == BASE + 0x2ff0
    e(b'\xfb\xf4'); jmp(woke)
elif test == 'overlay':    # 100 turns: EDX += 4 * 10 + 12 * 11, EBX += 12 * 5
    F = BASE + 0x1000
    mov(EDX, 0); mov(EBX, 0); mov(EBP, 100)
    over = pos; e(b'\xe9' + I(0))
    four = pos; mov(ESI, 4); again = pos; call(F); e(b'\x4e'); jcc(5, again); e(b'\xc3')
    here = pos; at(F)
    e(b'\xb8' + I(10) + b'\xb9' + I(1) + b'\x01\xc2\xc3')       # mov eax, 10; mov ecx, 1; add edx, eax; ret
    at(over); jmp(here); at(here)
    turn = pos
    call(four)
    st(F + 1, 11); st(F + 5, 0x43434343); e(b'\xc6\x05' + I(F + 9) + b'\x43')    # mov eax, 11; five inc ebx; ...
    call(four); call(four); call(four)
    st(F + 1, 10); st(F + 5, 0x000001b9); e(b'\xc6\x05' + I(F + 9) + b'\x00')
    e(b'\x4d'); jcc(5, turn)
    done([EDX, EBX])
else:
    sys.exit(f'no case {test}')
open(out, 'wb').write(img)
