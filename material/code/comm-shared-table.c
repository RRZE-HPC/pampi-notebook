#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const size_t n = (size_t)1 << 22;                   // 4 Mi doubles = 32 MiB

    MPI_Comm shmcomm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shmcomm);
    int noderank, nodesize;
    MPI_Comm_rank(shmcomm, &noderank);
    MPI_Comm_size(shmcomm, &nodesize);

    double *table;
    MPI_Win win;
    MPI_Win_allocate_shared(noderank == 0 ? n * sizeof(double) : 0, sizeof(double),
                            MPI_INFO_NULL, shmcomm, &table, &win);
    MPI_Aint segsize;
    int dispunit;
    MPI_Win_shared_query(win, 0, &segsize, &dispunit, &table);      // the table of node rank 0

    MPI_Win_lock_all(MPI_MODE_NOCHECK, win);

    if (noderank == 0)                                  // one writer fills the table
        for (size_t i = 0; i < n; ++i)
            table[i] = (double)(i % 1000);

    MPI_Win_sync(win);
    MPI_Barrier(shmcomm);
    MPI_Win_sync(win);

    double local = 0.0;                                 // all processes read
    for (size_t i = noderank; i < n; i += nodesize)
        local += table[i];

    MPI_Win_unlock_all(win);

    double total;
    MPI_Reduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, 0, shmcomm);
    if (noderank == 0) {
        double expected = 0.0;
        for (size_t i = 0; i < n; ++i)
            expected += (double)(i % 1000);
        printf("node of world rank %d: %d processes share one table of %ld MiB - sum %.0f, expected %.0f\n",
               rank, nodesize, (long)(segsize >> 20), total, expected);
    }

    MPI_Win_free(&win);
    MPI_Comm_free(&shmcomm);

    MPI_Finalize();
    return 0;
}
