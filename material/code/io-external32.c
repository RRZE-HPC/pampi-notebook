#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int value = 0x01020304 + rank;

    for (int r = 0; r < 2; ++r) {
        const char *datarep = r == 0 ? "native" : "external32";
        char filename[64];
        snprintf(filename, sizeof(filename), "data/io-%s.dat", datarep);

        // start from scratch: MPI_MODE_CREATE does not truncate an existing file
        if (rank == 0)
            MPI_File_delete(filename, MPI_INFO_NULL);   // the error if the file doesn't exist is ignored
        MPI_Barrier(MPI_COMM_WORLD);

        MPI_File fh;
        MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);

        MPI_File_set_view(fh, 0, MPI_INT, MPI_INT, datarep, MPI_INFO_NULL);
        MPI_File_write_at_all(fh, rank, &value, 1, MPI_INT, MPI_STATUS_IGNORE);
        MPI_File_close(&fh);
    }

    MPI_Finalize();
    return 0;
}
