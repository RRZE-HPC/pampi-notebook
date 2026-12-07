#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    #define NL 4                                        // doubles per process
    MPI_Comm shmcomm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shmcomm);
    int noderank, nodesize;
    MPI_Comm_rank(shmcomm, &noderank);
    MPI_Comm_size(shmcomm, &nodesize);

    for (int noncontig = 0; noncontig <= 1; ++noncontig) {
        MPI_Info info;
        MPI_Info_create(&info);
        if (noncontig)
            MPI_Info_set(info, "alloc_shared_noncontig", "true");

        double *mine;
        MPI_Win win;
        MPI_Win_allocate_shared(NL * sizeof(double), sizeof(double), info, shmcomm, &mine, &win);
        MPI_Info_free(&info);

        MPI_Win_fence(0, win);
        for (int i = 0; i < NL; ++i)                    // every process first-touches its own part
            mine[i] = 10 * noderank + i;
        MPI_Win_fence(0, win);

        if (noderank == 0) {
            printf("alloc_shared_noncontig = %s\n", noncontig ? "true" : "false");
            for (int r = 0; r < nodesize; ++r) {
                double *part;
                MPI_Aint partsize;
                int dispunit;
                MPI_Win_shared_query(win, r, &partsize, &dispunit, &part);
                printf("  part of node rank %d: %6lld bytes after mine, contains %g %g %g %g\n",
                       r, (long long)((uintptr_t)part - (uintptr_t)mine), part[0], part[1], part[2], part[3]);
            }
        }
        MPI_Win_free(&win);
    }
    MPI_Comm_free(&shmcomm);

    MPI_Finalize();
    return 0;
}
