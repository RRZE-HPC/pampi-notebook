#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filename = "data/io-blocks.dat";
    const int n = 4;                                // integers per process
    int buf[4];
    for (int i = 0; i < n; ++i)
        buf[i] = 100 * rank + i;

    // start from scratch: MPI_MODE_CREATE does not truncate an existing file
    if (rank == 0)
        MPI_File_delete(filename, MPI_INFO_NULL);   // the error if the file doesn't exist is ignored
    MPI_Barrier(MPI_COMM_WORLD);

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);

    // default view: a stream of bytes, so the offset is in bytes
    MPI_Offset offset = (MPI_Offset)rank * n * sizeof(int);
    MPI_File_write_at(fh, offset, buf, n, MPI_INT, MPI_STATUS_IGNORE);

    MPI_File_close(&fh);
    if (rank == 0)
        printf("wrote %zu bytes to %s\n", size * n * sizeof(int), filename);

    MPI_Finalize();
    return 0;
}
