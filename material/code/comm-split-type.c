#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Comm shmcomm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shmcomm);
    int noderank, nodesize;
    MPI_Comm_rank(shmcomm, &noderank);
    MPI_Comm_size(shmcomm, &nodesize);

    // one leader per node; all other processes get MPI_COMM_NULL
    MPI_Comm leaders;
    MPI_Comm_split(MPI_COMM_WORLD, noderank == 0 ? 0 : MPI_UNDEFINED, rank, &leaders);
    int node = 0, nnodes = 0;
    if (leaders != MPI_COMM_NULL) {
        MPI_Comm_rank(leaders, &node);
        MPI_Comm_size(leaders, &nnodes);
    }
    MPI_Bcast(&node, 1, MPI_INT, 0, shmcomm);           // the leader tells the processes of its node
    MPI_Bcast(&nnodes, 1, MPI_INT, 0, shmcomm);

    char name[MPI_MAX_PROCESSOR_NAME] = { 0 }, *names = NULL;
    int len, mine[4] = { node, nnodes, noderank, nodesize }, *all = NULL;
    MPI_Get_processor_name(name, &len);
    if (rank == 0) {
        all   = malloc(4 * size * sizeof(int));
        names = malloc(size * MPI_MAX_PROCESSOR_NAME);
    }
    MPI_Gather(mine, 4, MPI_INT, all, 4, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, names, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r)
            printf("world rank %d on %s: node %d of %d, node rank %d of %d\n",
                   r, &names[r * MPI_MAX_PROCESSOR_NAME], all[4 * r], all[4 * r + 1], all[4 * r + 2], all[4 * r + 3]);
        free(all);
        free(names);
    }

    if (leaders != MPI_COMM_NULL)
        MPI_Comm_free(&leaders);
    MPI_Comm_free(&shmcomm);

    MPI_Finalize();
    return 0;
}
