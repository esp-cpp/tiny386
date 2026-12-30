#!/usr/bin/env python3
"""gen_ss16.py <out.img> [rounds] [mov|pop] [fixed]: a boot sector that changes between two stacks (MOV SS / POP SS, then
MOV SP) while the timer interrupts it 10,000 times a second; its handler looks whether SS and SP belong together. An
interrupt between the two instructions is not allowed (a real one waits for the second). mov, pop: only those.
At 0x500, 32 bits each: wrong ones, interrupts, rounds, 'DONE'; the last wrong one's difference, SP and IP (16 bits each);
at 0x518 the groups of instructions (bits 1 to 12) that interrupts came in, at 0x51c those with a wrong one: a run
only says something if the first is 1ffe. fixed: the handler always takes as long (it locks to few of the groups then)."""
import struct, sys
org, b = 0x7c00, bytearray()
W = lambda v: struct.pack('<H', v & 0xffff)
def e(x): b.extend(x)
def here(): return org + len(b)
def inc32(a): e(b'\x66\xff\x06' + W(a))                       # inc dword [a]
def sp(v): e(b'\xbc' + W(v))                                  # mov sp, v
KIND = next((a for a in sys.argv[3:] if a in ('mov', 'pop')), 'both')
FAIL, IRQS, ROUNDS, DONE, LAST, HIT, BAD = 0x500, 0x504, 0x508, 0x50c, 0x510, 0x518, 0x51c
e(b'\xfa\x31\xc0\x8e\xd8\x8e\xd0'); sp(0x7000)                # cli; ax = ds = ss = 0
e(b'\x8e\xc0\xfc\xbf' + W(FAIL) + b'\xb9\x10\x00\xf3\xab')            # es = 0; cld; di = FAIL; cx = 16; rep stosw
isr = len(b) + 2; e(b'\xc7\x06\x20\x00\0\0'); isr = len(b) - 2  # mov word [0x20], isr
e(b'\xc7\x06\x22\x00\0\0')                                    # mov word [0x22], 0
for p, v in ((0x43, 0x34), (0x40, 119), (0x40, 0), (0x21, 0xfe)): e(bytes([0xb0, v, 0xe6, p]))
e(b'\xb8\x00\x10\x8e\xd0'); sp(0x1000); e(b'\xfb')            # the first stack; sti
top = here()
for n in range(1, 13):                                        # between them 1 to 12 instructions, so blocks of all lengths
    seg, s = ((0x2000, 0x2000), (0x1000, 0x1000))[(n - 1) & 1]
    e(b'\xbe' + W(n) + b'\x43' * (n - 1))                     # mov si, n; inc bx ...
    if KIND == 'mov' or KIND == 'both' and n % 3: e(b'\xb8' + W(seg) + b'\x8e\xd0')               # mov ax, seg; mov ss, ax
    else: e(b'\x68' + W(seg) + b'\x17')                       # push seg; pop ss
    sp(s); e(b'\xeb\x00')                                     # jmp $+2: the next ones a block of their own again
inc32(ROUNDS)
e(b'\x66\x81\x3e' + W(ROUNDS) + struct.pack('<I', int(sys.argv[2]) if len(sys.argv) > 2 else 400000))
e(b'\x73\x03'); e(b'\xe9' + W(top - (here() + 3)))            # jae +3; jmp top
e(b'\xfa\x66\xc7\x06' + W(DONE) + b'DONE\xf4\xeb\xfd')         # cli; done; hlt
b[isr:isr + 2] = W(here())
e(b'\x50\x55\x89\xe5')                                        # push ax; push bp; mov bp, sp (10 bytes below the program's)
inc32(IRQS); e(b'\x0f\xab\x36' + W(HIT))                      # bts [HIT], si
wrong = bytearray(b'\x66\xff\x06' + W(FAIL))                 # inc dword [FAIL]; the last one's difference, SP and IP kept
wrong += b'\xa3' + W(LAST) + b'\x89\x2e' + W(LAST + 2) + b'\x8b\x46\x04\xa3' + W(LAST + 4) + b'\x0f\xab\x36' + W(BAD)
# mov ax, ss; sub ax, 10; sub ax, bp; test ax, ~2; je: SS = SP by choice (or SP 2 less: PUSH done, POP SS not yet)
e(b'\x8c\xd0\x2d\x0a\x00\x29\xe8\xa9\xfd\xff\x74' + bytes([len(wrong)]) + wrong)
if 'fixed' not in sys.argv:                                   # push cx; cx = ([IRQS] & 127) + 1; loop $; pop cx
    e(b'\x51\x8b\x0e' + W(IRQS) + b'\x83\xe1\x7f\x41\xe2\xfe\x59')
e(b'\xb0\x20\xe6\x20\x5d\x58\xcf')                            # eoi; pop bp; pop ax; iret
assert len(b) <= 446, len(b)
img = bytearray(1 << 20); img[:len(b)] = b; img[510:512] = b'\x55\xaa'
open(sys.argv[1], 'wb').write(img); print(len(b), 'bytes')
