#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filename = "data/io-log.txt";

    // start from scratch: MPI_MODE_CREATE does not truncate an existing file
    if (rank == 0)
        MPI_File_delete(filename, MPI_INFO_NULL);   // the error if the file doesn't exist is ignored
    MPI_Barrier(MPI_COMM_WORLD);

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);

    char line[64];
    int len = snprintf(line, sizeof(line), "rank %d: written with MPI_File_write_ordered\n", rank);
    MPI_File_write_ordered(fh, line, len, MPI_CHAR, MPI_STATUS_IGNORE);    // collective, in rank order

    len = snprintf(line, sizeof(line), "rank %d: written with MPI_File_write_shared\n", rank);
    MPI_File_write_shared(fh, line, len, MPI_CHAR, MPI_STATUS_IGNORE);     // independent, any order

    MPI_File_close(&fh);

    MPI_Finalize();
    return 0;
}
