// The files of undotest.c, and of whatever else is to live through power cuts and failing cards: included once, by the test
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint32_t rnd_state = 1;
static uint32_t rnd(uint32_t n) {
  rnd_state ^= rnd_state << 13;
  rnd_state ^= rnd_state >> 17;
  rnd_state ^= rnd_state << 5;
  return n ? rnd_state % n : rnd_state;
}

// ---- the files. The power goes after `cut` more writes and syncs (-1: it stays); the image's time changes when it's synced or
// closed; and all files but the image can fail: after `fail` more of their reads, writes and syncs, fail_more of them in a row, and a
// handle that had an error for good (as FatFs does it)
static jmp_buf power;
static long cut = -1, fail = -1;
static long fail_more, failing;   // (failing: how many more)
static int fds[16], fd_dirty[16], fd_image[16], fd_dead[16];
static long image_time = 1600000000, image2_time = 1600000000, clock_now = 1600000000;   // (FAT's times: 2 s)
time_t t_time(time_t *t) { return clock_now; }
static unsigned long writes, cuts, fails;
static void lights_out(void) {
  for (int i = 0; i < 16; i++)
    if (fds[i]) { close(fds[i] - 1); fds[i] = 0; }
  cut = -1;
  cuts++;
  longjmp(power, 1);
}
int t_open(const char *path, int flags, ...) {
  const int fd = open(path, flags, 0666);
  if (fd < 0) return fd;
  for (int i = 0; i < 16; i++)
    if (!fds[i]) {
      fds[i] = fd + 1;
      fd_dirty[i] = fd_dead[i] = 0;
      fd_image[i] = !strcmp(path, kImage) ? 1 : !strcmp(path, kImage2) ? 2 : 0;
      return fd;
    }
  printf("undotest: files left open\n");
  exit(1);
}
static int slot(int fd) {
  for (int i = 0; i < 16; i++)
    if (fds[i] == fd + 1) return i;
  printf("undotest: no such file\n");
  exit(1);
}
static int fails_now(int i) {
  if (fd_image[i]) return 0;
  if (fail >= 0 && fail-- == 0) {
    failing = 1 + fail_more;
    fails++;
  }
  if (failing > 0) {
    failing--;
    fd_dead[i] = 1;
  }
  return fd_dead[i];
}
ssize_t t_read(int fd, void *buf, size_t size) {
  if (fails_now(slot(fd))) {
    memset(buf, 0x55, size);
    return -1;
  }
  return read(fd, buf, size);
}
// a byte of a file is another one from now on
static void damage(const char *path, long from, long to) {
  FILE *f = fopen(path, "r+b");
  if (!f) return;
  fseek(f, 0, SEEK_END);
  const long size = ftell(f), at = from + (long)rnd((to < size ? to : size) - from);
  uint8_t b;
  if (at < size && fseek(f, at, SEEK_SET) == 0 && fread(&b, 1, 1, f) == 1) {
    b ^= 1 + rnd(255);
    fseek(f, at, SEEK_SET);
    fwrite(&b, 1, 1, f);
  }
  fclose(f);
}
ssize_t t_write(int fd, const void *buf, size_t size) {
  const int i = slot(fd);
  writes++;
  if (rnd(20) == 0) clock_now++;
  if (cut >= 0 && cut-- == 0) {
    const size_t part = rnd(size / 512 + 1) * 512;
    if (part && !fd_dead[i]) write(fd, buf, part);
    lights_out();
  }
  if (fails_now(i)) {
    const size_t part = rnd(size / 512 + 1) * 512;   // (some of it may be there)
    if (part && !fd_dead[i]) write(fd, buf, part);
    return -1;
  }
  fd_dirty[i] = 1;
  return write(fd, buf, size);
}
int t_fsync(int fd) {
  const int i = slot(fd);
  if (cut >= 0 && cut-- == 0) {
    if (rnd(2) && fd_dirty[i] && fd_image[i]) *(fd_image[i] == 2 ? &image2_time : &image_time) = clock_now & ~1;   // (just done)
    lights_out();
  }
  if (fails_now(i)) return -1;
  if (fd_dirty[i] && fd_image[i]) *(fd_image[i] == 2 ? &image2_time : &image_time) = clock_now & ~1;
  fd_dirty[i] = 0;
  return 0;
}
int t_close(int fd) {
  const int i = slot(fd);
  if (fd_dirty[i] && fd_image[i]) t_fsync(fd);
  fds[i] = 0;
  return close(fd);
}
int t_stat(const char *path, struct stat *st) {
  if (!strcmp(path, kImage) || !strcmp(path, kImage2)) ;
  else if (failing > 0 && failing--) { errno = EIO; return -1; }   // (the card doesn't answer)
  FILE *f = fopen(path, "rb");
  if (!f) { errno = ENOENT; return -1; }
  memset(st, 0, sizeof *st);
  fseek(f, 0, SEEK_END);
  st->st_size = ftell(f);
  st->st_mtime = !strcmp(path, kImage2) ? image2_time : image_time;
  fclose(f);
  return 0;
}

