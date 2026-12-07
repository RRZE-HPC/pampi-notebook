#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    #define N 8
    MPI_Comm shmcomm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shmcomm);
    int noderank;
    MPI_Comm_rank(shmcomm, &noderank);

    // node rank 0 contributes the whole table, all others 0 bytes
    double *mybase;
    MPI_Win win;
    MPI_Win_allocate_shared(noderank == 0 ? N * sizeof(double) : 0, sizeof(double),
                            MPI_INFO_NULL, shmcomm, &mybase, &win);

    // where is the part of node rank 0 in MY address space?
    double *table;
    MPI_Aint segsize;
    int dispunit;
    MPI_Win_shared_query(win, 0, &segsize, &dispunit, &table);

    MPI_Win_fence(0, win);                              // open an epoch: the writer may start storing
    if (noderank == 0)
        for (int i = 0; i < N; ++i)
            table[i] = 10.0 * i;                        // plain stores - no MPI_Put()
    MPI_Win_fence(0, win);                              // stores complete and visible to all processes of the node

    unsigned long long mine[4] = { (uintptr_t)mybase, (uintptr_t)table, (unsigned long long)segsize,
                                   (unsigned long long)table[N - 1] };
    unsigned long long *all = rank == 0 ? malloc(4 * size * sizeof(unsigned long long)) : NULL;
    MPI_Gather(mine, 4, MPI_UNSIGNED_LONG_LONG, all, 4, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r)
            printf("rank %d: own baseptr %#14llx, table at %#14llx, %llu bytes, table[%d] = %llu\n",
                   r, all[4 * r], all[4 * r + 1], all[4 * r + 2], N - 1, all[4 * r + 3]);
        free(all);
    }

    MPI_Win_free(&win);
    MPI_Comm_free(&shmcomm);

    MPI_Finalize();
    return 0;
}
