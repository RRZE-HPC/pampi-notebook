#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filename = "data/io-consistency.dat";
    if (rank == 0)
        MPI_File_delete(filename, MPI_INFO_NULL);   // the error if the file doesn't exist is ignored
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_RDWR | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_INT, MPI_INT, "native", MPI_INFO_NULL);   // offsets in ints
    int flag;

    // 1. nonatomic mode (default): rank 0 writes 4 ints, rank 1 reads them - sync - barrier - sync
    int buf[4] = { -1, -1, -1, -1 };
    if (rank == 0) {
        for (int i = 0; i < 4; ++i)
            buf[i] = 10 + i;
        MPI_File_write_at(fh, 0, buf, 4, MPI_INT, MPI_STATUS_IGNORE);
    }
    MPI_File_sync(fh);                              // collective: rank 0 transfers its data to the file
    MPI_Barrier(MPI_COMM_WORLD);                    // rank 1 reads only after rank 0 has synced
    MPI_File_sync(fh);                              // rank 1 discards data it may have cached
    if (rank == 1) {
        MPI_File_read_at(fh, 0, buf, 4, MPI_INT, MPI_STATUS_IGNORE);
        printf("nonatomic: rank 1 read %d %d %d %d\n", buf[0], buf[1], buf[2], buf[3]);
    }

    // 2. atomic mode: rank 1 writes 4 ints, rank 0 reads them - the barrier suffices
    MPI_File_set_atomicity(fh, 1);                  // collective, same flag on all processes
    MPI_File_get_atomicity(fh, &flag);
    if (rank == 1) {
        for (int i = 0; i < 4; ++i)
            buf[i] = 20 + i;
        MPI_File_write_at(fh, 4, buf, 4, MPI_INT, MPI_STATUS_IGNORE);
    }
    MPI_Barrier(MPI_COMM_WORLD);                    // orders the write before the read, no sync
    if (rank == 0) {
        MPI_File_read_at(fh, 4, buf, 4, MPI_INT, MPI_STATUS_IGNORE);
        printf("atomic=%d:  rank 0 read %d %d %d %d\n", flag, buf[0], buf[1], buf[2], buf[3]);
    }

    // 3. still atomic: all processes write the same 4 MiB behind these ints at the same time
    const int N = 1 << 20;
    int *mine = malloc(N * sizeof(int));
    for (int i = 0; i < N; ++i)
        mine[i] = rank + 1;
    MPI_File_write_at(fh, 8, mine, N, MPI_INT, MPI_STATUS_IGNORE);
    free(mine);

    MPI_File_set_atomicity(fh, 0);                  // back to nonatomic mode
    MPI_File_get_atomicity(fh, &flag);
    if (rank == 0)
        printf("all %d processes wrote %d ints at offset 8; atomic=%d\n", size, N, flag);
    MPI_File_close(&fh);

    MPI_Finalize();
    return 0;
}
