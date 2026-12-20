/* i386.c with a fast path in front of its interpreter (fast.h): build this instead of i386.c, with -DUSE_FAST
 * (make USE_FAST=y) */
#ifdef USE_FAST
#ifdef FAST_PD
#include <stdint.h>
static void fast_ram_written(uint32_t addr, uint32_t n);
#define I386_RAM_WRITTEN(addr, n) fast_ram_written((addr), (n))
#endif
#define cpui386_reset_pm tiny386_reset_pm
#define cpui386_step tiny386_step
#define cpui386_reset tiny386_reset
#include "../i386.c"
#undef cpui386_step
#undef cpui386_reset
#undef cpui386_reset_pm
#include "fast.h"
#endif
