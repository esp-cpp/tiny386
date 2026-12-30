#!/usr/bin/env python3
"""gen_retrace16.py <out.img>: a boot sector that waits for the vertical retrace (port 3DAh, bit 3) as DOS games do, and counts it for
91 timer ticks (5 s): in text mode, in mode 13h, and in mode 13h with the whole screen filled after each. Prints the three counts (hex)
and halts: 0x15e (350) each is a VGA's 70 a second, 0x15c what
VGA_RETRACE_BY_CLOCK gives."""
import struct, sys
org, b = 0x7c00, bytearray(); W = lambda v: struct.pack('<H', v & 0xffff)
def e(x): b.extend(x)
def here(): return org + len(b)
fix = []
def call(l): e(b'\xe8'); fix.append((len(b), l)); e(b'\0\0')
lab = {}
RES = 0x500
e(b'\xfa\x31\xc0\x8e\xd8\x8e\xd0\xbc\x00\x7c\xfb\xfc')        # cli; ds = ss = 0; sp = 7c00; sti; cld
e(b'\xc6\x06' + W(RES + 8) + b'\x00')                         # fill: no
call('count'); e(b'\xa3' + W(RES))
e(b'\xb8\x13\x00\xcd\x10'); call('count'); e(b'\xa3' + W(RES + 2))
e(b'\xc6\x06' + W(RES + 8) + b'\x01'); call('count'); e(b'\xa3' + W(RES + 4))
e(b'\xb8\x03\x00\xcd\x10')                                    # text mode
for i in range(3): e(b'\xa1' + W(RES + 2 * i)); call('hex')
halt = here(); e(b'\xf4\xeb\xfd')
lab['count'] = here()                                         # ax = retraces in 91 ticks
e(b'\x31\xdb\xa1\x6c\x04')                                    # bx = 0; ax = [46c]
l = here(); e(b'\x3b\x06\x6c\x04'); e(b'\x74' + bytes([(l - (here() + 2)) & 255]))   # until it changes
e(b'\x8b\x0e\x6c\x04\x83\xc1\x5b')                            # cx = [46c] + 91
e(b'\xba\xda\x03')                                            # dx = 3da
nxt = here()
w1 = here(); e(b'\x39\x0e\x6c\x04'); j1 = len(b); e(b'\x74\x00'); e(b'\xec\xa8\x08'); e(b'\x75' + bytes([(w1 - (here() + 2)) & 255]))   # while in it
w2 = here(); e(b'\x39\x0e\x6c\x04'); j2 = len(b); e(b'\x74\x00'); e(b'\xec\xa8\x08'); e(b'\x74' + bytes([(w2 - (here() + 2)) & 255]))   # until the next
e(b'\x43')                                                    # inc bx
e(b'\x80\x3e' + W(RES + 8) + b'\x00'); e(b'\x74' + bytes([(nxt - (here() + 2)) & 255]))
e(b'\x51\xb8\x00\xa0\x8e\xc0\x31\xff\x88\xd8\x88\xdc\xb9\x00\x7d\xf3\xab\x59')      # push cx; es = a000; di = 0; al = ah = bl; cx = 32000; rep stosw; pop cx
e(b'\xeb' + bytes([(nxt - (here() + 2)) & 255]))
for j in (j1, j2): b[j + 1] = len(b) - (j + 2)
e(b'\x89\xd8\xc3')                                            # mov ax, bx; ret
lab['hex'] = here()                                           # ax in hex and a blank
e(b'\xb9\x04\x00'); h = here()
e(b'\xc1\xc0\x04\x50\x24\x0f\x04\x30\x3c\x3a\x72\x02\x04\x07\xb4\x0e\xbb\x07\x00\xcd\x10\x58')   # rol ax,4; push; and 0f; +'0'; <':' or +7; int 10h/0e; pop
e(b'\xe2' + bytes([(h - (here() + 2)) & 255])); e(b'\xb8\x20\x0e\xcd\x10\xc3')
for at, l in fix: b[at:at + 2] = W(lab[l] - (org + at + 2))
assert len(b) <= 446, len(b)
img = bytearray(1 << 20); img[:len(b)] = b; img[510:512] = b'\x55\xaa'; open(sys.argv[1], 'wb').write(img); print(len(b), 'bytes')
