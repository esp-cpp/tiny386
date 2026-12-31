#ifndef DISKUNDO_H
#define DISKUNDO_H

#include <stddef.h>
#include <stdint.h>

/* A way back for a disk image (DISK_UNDO). Before a piece of it (32 KB) is written for the first time since the last
 * point, what it had goes into <image>.old. So the image is always the newest one, whole, and as fast to read as ever,
 * and it can be put back to a point: to Windows' last shutdown, or to one of two snapshots of the machine, whose disk
 * must be the one they were made with.
 *
 * It holds whenever the power goes: a piece is in the file, with its checksum, before the image is written; the points
 * are in a header with two places, written in turn; a way back that was begun is finished at the next du_open().
 *
 * An image that was changed by others (its size or its time) has no way back: its file begins anew. */
typedef struct DiskUndo DiskUndo;

enum { DU_NEWEST, DU_OLDER, DU_SHUTDOWN, DU_POINTS };

/* sectors of the image, by whoever has it open: 0, else -1 */
typedef int DiskUndoRead(void *user, uint64_t sector, uint8_t *buf, int n);

/* The image's file, made if there's none. NULL: no memory, no such image, or no place for the file. random: any number
 * that is another one each time. most: bytes the file may have: with more, there's no way back until the next point; with more than half
 * of them at a snapshot, it begins anew, and only that point stays */
DiskUndo *du_open(const char *image, uint32_t random, uint64_t most);
/* How the last session ended: 1: with du_close(); 0: it was cut off, the image went on after the last point */
int du_was_closed(const DiskUndo *du);
/* The point's id (0: there's no such point), the pieces that go back for it */
uint32_t du_point(const DiskUndo *du, int point);
uint32_t du_pieces(const DiskUndo *du, int point);
/* The image as it was at the point (nobody else may write to it): 0. Later points are gone then. -1: it can't, all is
 * as it was; but if du_half_way(), it was begun and is to be tried again (the next du_open() does): no machine may run
 * from the image */
int du_go_back(DiskUndo *du, int point);
int du_half_way(const DiskUndo *du);

/* The session's reads of the image; then du_before_write() before each write to it (0; the write may go on in any case:
 * if the file can't be written, there's no way back any more) */
void du_reader(DiskUndo *du, DiskUndoRead *read, void *user);
int du_before_write(DiskUndo *du, uint64_t sector, int n);

/* The points: Windows was shut down (the others go); a snapshot with this id was written (the newest one becomes the
 * older one). du_point() says if it is there: not if the card failed */
void du_shut_down(DiskUndo *du);
void du_snapshot(DiskUndo *du, uint32_t id);
/* no snapshot counts any more (the machine was started without) */
void du_drop_snapshots(DiskUndo *du);
/* Before the image is synced or closed after writes, and after: its time changes, by us */
void du_syncing(DiskUndo *du);
void du_synced(DiskUndo *du);
/* The session's end, with the image synced */
void du_close(DiskUndo *du);
/* there was none after all: du_was_closed() is the same next time */
void du_leave(DiskUndo *du);

#endif
