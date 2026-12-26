/* disktest: ide.c's disk image with its read cache (IDE_ENABLE_READ_HANDLE, IDE_DISK_CACHE_KB) against a plain copy
 * of the image in memory: random reads and writes, some of which fail (disktest.sh) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint8_t *t_disk;            /* what the card has */
static long t_size, t_pos;
static int t_fail, t_reads, t_writes, t_short;
static off_t t_lseek(int fd, off_t pos, int whence) { (void)fd; (void)whence; return t_pos = pos; }
static ssize_t t_read(int fd, void *buf, size_t n)
{
    (void)fd;
    t_reads++;
    if (t_fail) return --t_fail, -1;
    if (t_pos >= t_size) return 0;
    if (n > (size_t)(t_size - t_pos)) n = t_size - t_pos;
    if (t_short && n > 512) n = 512 * (1 + rand() % (n / 512));   /* (less than asked for: read() may) */
    memcpy(buf, t_disk + t_pos, n);
    t_pos += n;
    return n;
}
static ssize_t t_write(int fd, const void *buf, size_t n)
{
    (void)fd;
    t_writes++;
    if (t_fail) {   /* (half of it is on the card when it fails) */
        t_fail--;
        memcpy(t_disk + t_pos, buf, n / 1024 * 512);
        return -1;
    }
    memcpy(t_disk + t_pos, buf, n);
    t_pos += n;
    return n;
}
#define lseek t_lseek
#define read t_read
#define write t_write
#include "../ide.c"

/* (what the rest of ide.c wants of the machine: not called) */
void *pcmalloc(long n) { return calloc(1, n); }
void *rawsd;

int main(void)
{
    const char *name = "disktest.img";
    static uint8_t buf[256 * 512], w[256 * 512];
    long ops = 0, bad = 0, errors = 0, bytes = 0;
    BlockDevice *bs = block_device_init(name, BF_MODE_RW);
    BlockDeviceFile *bf = bs->opaque;
    FILE *f = fopen(name, "rb");
    fseek(f, 0, SEEK_END);
    t_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    t_disk = malloc(t_size);
    fread(t_disk, 1, t_size, f);
    fclose(f);
    const long off = bf->start_offset, sectors = bf->nb_sectors;
    printf("disktest: %ld sectors, from byte %ld; cache %s, %d lines\n", sectors, off, bf->cache ? "on" : "OFF", DC_LINES);
    srand(1);
    long near = 0;
    for (; ops < 400000; ops++) {
        const int n = rand() % 4 ? 8 : 1 + rand() % 256;
        long s = rand() % 3 ? near + rand() % 512 - 128 : rand() % 50 ? (long)((unsigned)rand() % sectors) : sectors - n;
        if (s < 0) s = 0;
        if (s + n > sectors) s = sectors - n;
        near = s + n;
        t_short = rand() % 8 == 0;
        if (rand() % 200 == 0) t_fail = 1 + rand() % 3;
        if (rand() % 4 == 0) {
            for (int i = 0; i < n * 512; i += 4) *(uint32_t *)(w + i) = rand();
            if (bs->write_async(bs, s, w, n, NULL, NULL) < 0) errors++;
            else if (memcmp(t_disk + off + s * 512, w, n * 512)) bad++;
        } else {
            memset(buf, 0xee, n * 512);
            if (bs->read_async(bs, s, buf, n, NULL, NULL) < 0) errors++;
            else if (memcmp(t_disk + off + s * 512, buf, n * 512)) bad++;
            bytes += n * 512;
        }
        t_fail = 0;
    }
    printf("disktest: %ld operations, %ld MB read, %d reads and %d writes of the card, %ld failed as they should, %ld WRONG\n",
           ops, bytes >> 20, t_reads, t_writes, errors, bad);
    return bad != 0;
}
