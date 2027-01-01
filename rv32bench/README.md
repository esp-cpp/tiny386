# rv32bench: tiny386 under QEMU's RISC-V machine

The ESP32 build's machine (the fast path, its pre-decoded blocks, the recompiler with
`-DFAST_JIT`) as a bare-metal RV32 program for `qemu-system-riscv32 -M virt`, its files
through semihosting. The clock is made of instructions (and of idle steps), so a run is
the same every time: runs with and without the recompiler can be compared exactly.

    CC=riscv32-esp-elf-gcc ./build.sh                          # -> bench.elf
    OUT=bench-jit.elf ./build.sh -DFAST_JIT                    # with the recompiler
    ./run.sh machine.ini 60 frame.raw                          # 60 M instructions
    ELF=bench-jit.elf EXTRA="TRACE=5000000" ./run.sh machine.ini 60   # state every 5 M
    python3 fb2png.py frame.raw frame.png

Random programs: `gen_rand32.py` writes one (a "kernel" for linuxstart: it loops over random instructions,
stores its registers and flags and halts), `difftest.sh <seed> <count>` runs each with and without the
recompiler and compares RAM, frame and registers (`BIOS=` the folder with bios.bin, vgabios.bin and
linuxstart.bin from tiny386's release). `-DJIT_EXIT_STATS` counts why the compiled code returned, and
`JITDUMP=1` (in EXTRA) writes it to jit.bin (`riscv32-esp-elf-objdump -b binary -m riscv:rv32 -D jit.bin`).

The recompiler beside the CPU (`-DJIT_ASYNC`, fast_jit_async.h) has no other thread here: `-DJIT_ASYNC_TEST=<seed>` gives it
its turn at random moments instead. With `-DJIT_EVICT=32768 -DJIT_CODE_SIZE=180224 -DJIT_HOT=2` its memory for code goes round
all the time (Windows 95's start: 2,100 times). What two CPUs may do to each other only a board shows.

`gen_cases32.py <case>` writes single cases the random programs don't make (page ends, STI before HLT, a REP's
element across into something else than RAM), each with the result expected.

`gen_known32.py <loops.bin> <seed>` runs the loops of Windows and its programs that fast/fast_known.h does natively, on
random data, counts and places: a build with `-DFAST_KNOWN=0` and one without must end with the same RAM and registers.
The loops' code isn't here (it is theirs): loops.bin is made from your own copies.

`gen_far32.py <seed>` makes far calls, jumps and returns of all kinds in ring 0 and 3, to good and bad code segments that
change meanwhile: a build with `-DPD_FAR=0` and one without must end with the same RAM, sum and count of instructions.

`gen_ss16.py <out.img>` is a boot sector (`hda = ` in the ini) that changes between two stacks while the timer interrupts it
10,000 times a second: no interrupt may come between MOV SS or POP SS and the MOV SP after it. `EXTRA=DUMP=1280` prints
the wrong ones first: 0. The seventh number says which of its 12 places interrupts came in: 1ffe, or the run says little.

`gen_retrace16.py <out.img>` is a boot sector (`hda = ` in the ini), for a board rather than QEMU: it waits for the vertical
retrace as DOS games do and prints how often that came in 5 s, in text mode, in mode 13h, and in mode 13h with the screen
filled each time. A VGA's 70 a second are 15E each;
`-DVGA_RETRACE_BY_CLOCK` gives 15C (69.6 a second: its lines are 32 us, not 31.8).

Snapshots (`-DPC_SNAPSHOT`, snapshot.h): `EXTRA="SNAP_AT=<thousands of instructions>"` writes one into snap.bin and goes on,
`EXTRA=SNAP_LOAD=1` begins with it; both must end alike. `snaptest.sh <first seed> <count>` does that with random programs, each
at three places, or with a boot sector (`IMG=`).

`undotest.sh [seed] [count] [rounds]` tests the way back for a disk image (diskundo.c, `-DDISK_UNDO`): random writes, points, ways
back, with the power gone in the middle of any write; the image must be the one it was at each point.

It prints the RAM's and the frame's hashes at the end (the RAM without 0xa0000-0x100000,
where tiny386 keeps its own structures), and with -DFAST_JIT the recompiler's counts.
Timings under QEMU say little about a chip: its fence.i drops QEMU's translations.

The disk image: `disktest.sh` runs ide.c's reads and writes (its read handle and cache, `IDE_ENABLE_READ_HANDLE` and
`IDE_DISK_CACHE_KB`) against a plain copy of the image, 400,000 random ones on each of two images, some of which the
"card" fails. It prints how many gave wrong bytes: 0.

`behindtest.sh [seed] [count] [rounds]` tests the writes that wait in memory for another thread (`IDE_WRITE_BEHIND_KB`), with
the cache and the way back: the two threads have a stack each here, and change over at random places, also in the middle of
what they read from and write to the card. The power goes anywhere (the images must be what they were after the first n
writes, the next one half done at most), and the card fails for a while or for good. A bench built with `IDE_WRITE_BEHIND_KB`
gives the writes their turn some steps later; with `EXTRA=BEHIND_NOW=1` it writes each at once: both runs must end with the
same RAM, frame and disk.

`behindsmp.sh [seed] [count] [rounds]` is the same queue on two real harts (`-smp 2`, a thread of the host for each), without
power cuts and errors: what the two do to each other's memory at any moment.
