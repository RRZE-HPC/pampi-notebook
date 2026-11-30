#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int NR = 6, NC = 8;                       // the global domain: NR x NC ints, row by row

    // 2D block decomposition: process (pr, pc) of a dims[0] x dims[1] grid, in row-major order
    int dims[2] = { 0, 0 };
    MPI_Dims_create(size, 2, dims);
    #define SIZE_OF(c, n, p)  ((n) / (p) + ((c) < (n) % (p) ? 1 : 0))
    #define START_OF(c, n, p) ((c) * ((n) / (p)) + ((c) < (n) % (p) ? (c) : (n) % (p)))
    const int pr = rank / dims[1], pc = rank % dims[1];
    const int nr = SIZE_OF(pr, NR, dims[0]),  nc = SIZE_OF(pc, NC, dims[1]);    // the size of the own tile
    const int r0 = START_OF(pr, NR, dims[0]), c0 = START_OF(pc, NC, dims[1]);   // its position in the global domain

    // the local domain: the tile surrounded by one layer of ghost cells (-1), row by row
    int *local = malloc((nr + 2) * (nc + 2) * sizeof(int));
    for (int k = 0; k < (nr + 2) * (nc + 2); ++k)
        local[k] = -1;
    for (int i = 0; i < nr; ++i)
        for (int j = 0; j < nc; ++j)
            local[(i + 1) * (nc + 2) + j + 1] = (r0 + i) * NC + c0 + j;          // the global index

    // send type: the inner cells of the local domain, without the ghost layer
    int lsizes[2]    = { nr + 2, nc + 2 };          // C order: the slowest dimension first
    int lsubsizes[2] = { nr, nc };
    int lstarts[2]   = { 1, 1 };
    MPI_Datatype inner;
    MPI_Type_create_subarray(2, lsizes, lsubsizes, lstarts, MPI_ORDER_C, MPI_INT, &inner);
    MPI_Type_commit(&inner);

    // every rank sends its tile to rank 0 - nonblocking, since rank 0 also sends to itself
    MPI_Request request;
    MPI_Isend(local, 1, inner, 0, 0, MPI_COMM_WORLD, &request);

    if (rank == 0) {
        int global[6 * 8];
        for (int r = 0; r < size; ++r) {
            // the tile of rank r: size and position from its coordinates in the process grid
            const int rr = r / dims[1], rc = r % dims[1];
            int gsizes[2]    = { NR, NC };
            int gsubsizes[2] = { SIZE_OF(rr, NR, dims[0]),  SIZE_OF(rc, NC, dims[1]) };
            int gstarts[2]   = { START_OF(rr, NR, dims[0]), START_OF(rc, NC, dims[1]) };

            // receive type: the tile at its position in the global domain
            MPI_Datatype tile;
            MPI_Type_create_subarray(2, gsizes, gsubsizes, gstarts, MPI_ORDER_C, MPI_INT, &tile);
            MPI_Type_commit(&tile);

            // the buffer is the start of the full global array
            MPI_Recv(global, 1, tile, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            MPI_Aint lb, extent;
            MPI_Type_get_extent(tile, &lb, &extent);
            printf("tile of rank %d: %d x %d at (%d, %d), extent of the receive type %ld bytes\n",
                   r, gsubsizes[0], gsubsizes[1], gstarts[0], gstarts[1], (long)extent);
            MPI_Type_free(&tile);
        }

        printf("\nthe global domain on rank 0:\n");
        for (int i = 0; i < NR; ++i) {
            for (int j = 0; j < NC; ++j)
                printf(" %2d", global[i * NC + j]);
            printf("\n");
        }
    }

    MPI_Wait(&request, MPI_STATUS_IGNORE);
    MPI_Type_free(&inner);
    free(local);

    MPI_Finalize();
    return 0;
}
