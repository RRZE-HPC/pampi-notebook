#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int color = rank == size - 1 ? MPI_UNDEFINED : rank % 3;     // the last rank does not take part
    int key   = -rank;                                           // reverses the order

    MPI_Comm newcomm;
    MPI_Comm_split(MPI_COMM_WORLD, color, key, &newcomm);

    int mine[3] = { color, -1, -1 };
    if (newcomm != MPI_COMM_NULL) {
        MPI_Comm_rank(newcomm, &mine[1]);
        MPI_Comm_size(newcomm, &mine[2]);
    }

    int *all = rank == 0 ? malloc(3 * size * sizeof(int)) : NULL;
    MPI_Gather(mine, 3, MPI_INT, all, 3, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            if (all[3 * r] == MPI_UNDEFINED)
                printf("world rank %d: color UNDEFINED -> MPI_COMM_NULL\n", r);
            else
                printf("world rank %d: color %d -> rank %d of %d\n", r, all[3 * r], all[3 * r + 1], all[3 * r + 2]);
        }
        free(all);
    }

    if (newcomm != MPI_COMM_NULL)
        MPI_Comm_free(&newcomm);

    MPI_Finalize();
    return 0;
}
