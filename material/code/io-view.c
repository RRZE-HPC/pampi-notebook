#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 3) {
        if (rank == 0)
            fprintf(stderr, "This example requires exactly 3 processes, got %d\n", size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const char *filename = "data/io-view.dat";

    // the filetypes of the figure: process 0 owns int 0 of every group of 4, process 1 int 1, process 2 ints 2 and 3
    int group = 4, len[3] = { 1, 1, 2 }, first[3] = { 0, 1, 2 };
    MPI_Datatype filetype;
    MPI_Type_create_subarray(1, &group, &len[rank], &first[rank], MPI_ORDER_C, MPI_INT, &filetype);
    MPI_Type_commit(&filetype);

    // start from scratch: MPI_MODE_CREATE does not truncate an existing file
    if (rank == 0)
        MPI_File_delete(filename, MPI_INFO_NULL);   // the error if the file doesn't exist is ignored
    MPI_Barrier(MPI_COMM_WORLD);

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);

    const MPI_Offset disp = 16;                     // room for a 16-byte header
    MPI_File_set_view(fh, disp, MPI_INT, filetype, "native", MPI_INFO_NULL);

    // two repetitions of the filetype - the values of the figure
    int buf[4], n = 2 * len[rank];
    for (int k = 0; k < n; ++k)
        buf[k] = 4 * (k / len[rank]) + first[rank] + k % len[rank];
    MPI_File_write_all(fh, buf, n, MPI_INT, MPI_STATUS_IGNORE);

    MPI_File_close(&fh);
    MPI_Type_free(&filetype);

    printf("rank %d wrote", rank);
    for (int k = 0; k < n; ++k)
        printf(" %d", buf[k]);
    printf("\n");

    MPI_Finalize();
    return 0;
}
