#!/usr/bin/env python3
"""gen_ss16.py <out.img>: a boot sector that changes between two stacks (MOV SS / POP SS, then MOV SP) while the timer interrupts
it 10,000 times a second; its handler looks whether SS and SP belong together. An interrupt between the two instructions
is not allowed (a real one waits for the second). At 0x500: wrong ones, interrupts, rounds, 'DONE' (32 bits each), and
the last wrong one's difference, SP and IP (16 bits each)."""
import struct, sys
org, b = 0x7c00, bytearray()
W = lambda v: struct.pack('<H', v & 0xffff)
def e(x): b.extend(x)
def here(): return org + len(b)
def inc32(a): e(b'\x66\xff\x06' + W(a))                       # inc dword [a]
def sp(v): e(b'\xbc' + W(v))                                  # mov sp, v
FAIL, IRQS, ROUNDS, DONE, LAST = 0x500, 0x504, 0x508, 0x50c, 0x510
e(b'\xfa\x31\xc0\x8e\xd8\x8e\xd0'); sp(0x7000)                # cli; ax = ds = ss = 0
for a in (FAIL, IRQS, ROUNDS, DONE): e(b'\x66\xc7\x06' + W(a) + b'\0\0\0\0')
isr = len(b) + 2; e(b'\xc7\x06\x20\x00\0\0'); isr = len(b) - 2  # mov word [0x20], isr
e(b'\xc7\x06\x22\x00\0\0')                                    # mov word [0x22], 0
for p, v in ((0x43, 0x34), (0x40, 119), (0x40, 0), (0x21, 0xfe)): e(bytes([0xb0, v, 0xe6, p]))
e(b'\xb8\x00\x10\x8e\xd0'); sp(0x1000); e(b'\xfb')            # the first stack; sti
top = here()
for n in range(1, 13):                                        # between them 1 to 12 instructions, so blocks of all lengths
    seg, s = ((0x2000, 0x2000), (0x1000, 0x1000))[(n - 1) & 1]
    e(b'\x43' * n)                                            # inc bx
    if n % 3: e(b'\xb8' + W(seg) + b'\x8e\xd0')               # mov ax, seg; mov ss, ax
    else: e(b'\x68' + W(seg) + b'\x17')                       # push seg; pop ss
    sp(s)
inc32(ROUNDS)
e(b'\x66\x81\x3e' + W(ROUNDS) + struct.pack('<I', int(sys.argv[2]) if len(sys.argv) > 2 else 400000))
e(b'\x73\x03'); e(b'\xe9' + W(top - (here() + 3)))            # jae +3; jmp top
e(b'\xfa\x66\xc7\x06' + W(DONE) + b'DONE\xf4\xeb\xfd')         # cli; done; hlt
b[isr:isr + 2] = W(here())
e(b'\x50\x55\x89\xe5')                                        # push ax; push bp; mov bp, sp (10 bytes below the program's)
inc32(IRQS)
wrong = bytearray(b'\x66\xff\x06' + W(FAIL))                 # inc dword [FAIL]; the last one's difference, SP and IP kept
wrong += b'\xa3' + W(LAST) + b'\x89\x2e' + W(LAST + 2) + b'\x8b\x46\x04\xa3' + W(LAST + 4)
# mov ax, ss; sub ax, 10; sub ax, bp; test ax, ~2; je: SS = SP by choice (or SP 2 less: PUSH done, POP SS not yet)
e(b'\x8c\xd0\x2d\x0a\x00\x29\xe8\xa9\xfd\xff\x74' + bytes([len(wrong)]) + wrong)
e(b'\xb0\x20\xe6\x20\x5d\x58\xcf')                            # eoi; pop bp; pop ax; iret
assert len(b) <= 446, len(b)
img = bytearray(1 << 20); img[:len(b)] = b; img[510:512] = b'\x55\xaa'
open(sys.argv[1], 'wb').write(img); print(len(b), 'bytes')
