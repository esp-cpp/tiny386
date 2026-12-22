import sys, struct, zlib
# fb2png.py <raw RGB565 800x600> <out.png> [w h]
raw = open(sys.argv[1], 'rb').read()
w, h = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (800, 600)
rows = []
for y in range(h):
    row = bytearray([0])
    for x in range(w):
        v = raw[2 * (y * w + x)] | raw[2 * (y * w + x) + 1] << 8
        row += bytes([(v >> 11) << 3, ((v >> 5) & 63) << 2, (v & 31) << 3])
    rows.append(bytes(row))
def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(b''.join(rows))) + chunk(b'IEND', b'')
open(sys.argv[2], 'wb').write(png)
