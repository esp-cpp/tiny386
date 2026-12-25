#!/bin/bash
# disktest.sh: disktest.c under QEMU, on images of random bytes: one that ends in a cache line, one with the old header
set -e
B=$(cd "$(dirname "$0")" && pwd)
T=${TMPDIR:-/tmp}/disktest.$$; mkdir -p $T; trap 'rm -rf $T' EXIT
ARCH="-march=rv32imafc_zicsr_zifencei -mabi=ilp32f"
${CC:-riscv32-esp-elf-gcc} $ARCH -O2 -g -std=gnu11 -w -ffunction-sections -fdata-sections -I$B/stub -I$B/.. -DBUILD_ESP32 -DIDE_ENABLE_WRITE_GATHER -DIDE_ENABLE_READ_GATHER \
  -DIDE_ENABLE_READ_HANDLE -DIDE_DISK_CACHE_KB=${KB:-1024} $* -nostartfiles -T $B/link.ld -specs=semihost.specs -Wl,--gc-sections \
  -o $T/disktest.elf $B/crt0.S $B/disktest.c $B/../pci.c -lm
cd $T
for old in 0 1; do
  python3 -c "
import random
random.seed($old); b=bytearray(random.randbytes(512*(20*1024+37)))
if $old: b[:8]=b'1DED15C0'
open('disktest.img','wb').write(b)"
  qemu-system-riscv32 -M virt -cpu rv32 -m 512M -bios none -kernel disktest.elf -semihosting-config enable=on,target=native -nographic -monitor none -serial none
done
