#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filename = "data/io-size.dat";
    MPI_File fh;
    MPI_Offset fsize;

    // 1. truncate: MPI_MODE_CREATE keeps an existing file, MPI_File_set_size(fh, 0) empties it - collectively
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_RDWR | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);
    MPI_File_set_size(fh, 0);
    MPI_File_get_size(fh, &fsize);
    if (rank == 0) printf("after set_size(0):        %8lld bytes\n", (long long)fsize);

    // 2. every process writes 4 ints behind the blocks of the lower ranks
    int buf[4];
    for (int i = 0; i < 4; ++i)
        buf[i] = 100 * rank + i;
    MPI_File_write_at_all(fh, (MPI_Offset)rank * sizeof(buf), buf, 4, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_sync(fh);                              // make the writes of all processes visible
    MPI_Barrier(MPI_COMM_WORLD);                    // (see Consistency)
    MPI_File_sync(fh);
    MPI_File_get_size(fh, &fsize);
    if (rank == 0) printf("after writing:            %8lld bytes = %lld ints\n", (long long)fsize, (long long)(fsize / sizeof(int)));

    // 3. truncate and extend
    MPI_File_set_size(fh, 32);
    MPI_File_get_size(fh, &fsize);
    if (rank == 0) printf("after set_size(32):       %8lld bytes\n", (long long)fsize);
    MPI_File_set_size(fh, 48);
    MPI_File_get_size(fh, &fsize);
    if (rank == 0) printf("after set_size(48):       %8lld bytes\n", (long long)fsize);

    // 4. reserve storage
    MPI_File_preallocate(fh, 1 << 20);
    MPI_File_get_size(fh, &fsize);
    if (rank == 0) printf("after preallocate(1 MiB): %8lld bytes\n", (long long)fsize);

    // 5. what may be done with the file?
    int amode;
    MPI_File_get_amode(fh, &amode);
    if (rank == 0)
        printf("access mode: %s%s%s\n", amode & MPI_MODE_RDWR ? "read/write" : amode & MPI_MODE_WRONLY ? "write only" : "read only",
               amode & MPI_MODE_SEQUENTIAL ? ", sequential" : "", amode & MPI_MODE_APPEND ? ", append" : "");

    MPI_File_close(&fh);

    MPI_Finalize();
    return 0;
}
