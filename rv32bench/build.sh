#!/bin/bash
# build.sh [extra cflags...]: tiny386 (the PC core's sources and defines) as a bare-metal RV32 program -> bench.elf
set -e
B=$(cd "$(dirname "$0")" && pwd)
T=${T:-$(cd "$B/.." && pwd)}
CC=${CC:-riscv32-esp-elf-gcc}
ARCH="-march=rv32imafc_zicsr_zifencei -mabi=ilp32f"
DEFS="${X87--DPD_X87_ENABLED} -DJIT_CHECK_IMM -DBUILD_ESP32 -DUSE_FAST -DFAST_PD -DBPP=16 -DFULL_UPDATE -DI386_ENABLE_FPU -DUSE_FMOPL -DMIXER_BUF_LEN=512 -DIRAM_ATTR_CPU_EXEC1="
CFLAGS="$ARCH -O2 -g -std=gnu11 -w -ffunction-sections -fdata-sections -I$B/stub -I$T $DEFS $*"
O=$B/obj-$(basename ${OUT:-bench.elf} .elf)
mkdir -p $O
objs=()
for f in pc.c fast/fast.c fpu.c i8042.c i8254.c i8259.c i8257.c ide.c ini.c misc.c pci.c vga.c vgafont.c ne2000.c sb16.c pcspk.c adlib.c fmopl.c diskundo.c; do
  o=$O/$(echo $f | tr / _).o
  extra=""
  case $f in fmopl.c|ne2000.c|i8042.c) extra="-UBUILD_ESP32";; esac
  case $f in fast/fast.c|vga.c|pc.c) extra="$extra -O3";; esac
  $CC $CFLAGS $extra -c $T/$f -o $o &
  objs+=($o)
done
$CC $CFLAGS -c $B/main.c -o $O/main.o &
wait
$CC $ARCH -nostartfiles -T $B/link.ld -specs=semihost.specs -Wl,--gc-sections -o $B/${OUT:-bench.elf} $B/crt0.S $O/main.o "${objs[@]}" -lm
echo "built $B/${OUT:-bench.elf}"
