#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // the window holds three ints per rank:
    // w[0] a value for others to read, w[1] written by the left neighbor, w[2] an accumulator
    int w[3] = { 100 + rank, -1, 0 };
    MPI_Win win;
    // expose all of w (3 ints); target_disp counts ints, since disp_unit = sizeof(int)
    MPI_Win_create(w, sizeof(w), sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);

    int right = (rank + 1) % size, left = (rank - 1 + size) % size;
    int got = -1;

    MPI_Win_fence(0, win);                                              // start the epoch
    MPI_Put(&rank, 1, MPI_INT, right, 1, 1, MPI_INT, win);              // my rank -> w[1] of my right neighbor
    MPI_Get(&got, 1, MPI_INT, left, 0, 1, MPI_INT, win);                // w[0] of my left neighbor -> got
    MPI_Accumulate(&rank, 1, MPI_INT, 0, 2, 1, MPI_INT, MPI_SUM, win);  // w[2] of rank 0 += my rank
    MPI_Win_fence(0, win);                                              // complete all operations

    int mine[4] = { got, w[0], w[1], w[2] };
    int *all = rank == 0 ? malloc(4 * size * sizeof(int)) : NULL;
    MPI_Gather(mine, 4, MPI_INT, all, 4, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r)
            printf("rank %d: got %d from its left neighbor, window = { %d, %d, %d }\n",
                   r, all[4 * r], all[4 * r + 1], all[4 * r + 2], all[4 * r + 3]);
        free(all);
    }

    MPI_Win_free(&win);

    MPI_Finalize();
    return 0;
}
