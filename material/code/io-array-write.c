#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filename = "data/io-array.dat";
    const int NR = 6, NC = 8;                       // the global array: NR x NC ints, row by row in the file

    // 2D block decomposition: process (pr, pc) of a dims[0] x dims[1] grid, in row-major order
    int dims[2] = { 0, 0 };
    MPI_Dims_create(size, 2, dims);
    const int pr = rank / dims[1], pc = rank % dims[1];
    #define SIZE_OF(c, n, p)  ((n) / (p) + ((c) < (n) % (p) ? 1 : 0))
    #define START_OF(c, n, p) ((c) * ((n) / (p)) + ((c) < (n) % (p) ? (c) : (n) % (p)))
    int sizes[2]    = { NR, NC };
    int subsizes[2] = { SIZE_OF(pr, NR, dims[0]), SIZE_OF(pc, NC, dims[1]) };
    int starts[2]   = { START_OF(pr, NR, dims[0]), START_OF(pc, NC, dims[1]) };
    const int n = subsizes[0] * subsizes[1];
    int *block = malloc((n > 0 ? n : 1) * sizeof(int));

    // the filetype: the own block within the global array
    MPI_Datatype filetype;
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_INT, &filetype);
    MPI_Type_commit(&filetype);

    // the own block, with the global index as value
    for (int i = 0; i < subsizes[0]; ++i)
        for (int j = 0; j < subsizes[1]; ++j)
            block[i * subsizes[1] + j] = (starts[0] + i) * NC + starts[1] + j;

    // start from scratch: MPI_MODE_CREATE does not truncate an existing file
    if (rank == 0)
        MPI_File_delete(filename, MPI_INFO_NULL);   // the error if the file doesn't exist is ignored
    MPI_Barrier(MPI_COMM_WORLD);

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_INT, filetype, "native", MPI_INFO_NULL);
    MPI_File_write_all(fh, block, n, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);

    printf("rank %d: wrote a %d x %d block at (%d, %d)\n", rank, subsizes[0], subsizes[1], starts[0], starts[1]);
    MPI_Type_free(&filetype);
    free(block);

    MPI_Finalize();
    return 0;
}
