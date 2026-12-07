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
    int noderank, nodesize;
    MPI_Comm_rank(shmcomm, &noderank);
    MPI_Comm_size(shmcomm, &nodesize);

    // split the node further: one communicator per NUMA domain
    MPI_Info info;
    MPI_Info_create(&info);
    MPI_Info_set(info, "mpi_hw_resource_type", "NUMANode");  // implementation-defined name (hwloc)
    MPI_Comm numacomm;
    MPI_Comm_split_type(shmcomm, MPI_COMM_TYPE_HW_GUIDED, noderank, info, &numacomm);
    MPI_Info_free(&info);

    // MPI_COMM_NULL: the library does not know "NUMANode", or this process is not bound to one NUMA domain.
    // Then the whole node counts as one domain - decided together, since the following calls are collective
    int unknown = numacomm == MPI_COMM_NULL, anyunknown;
    MPI_Allreduce(&unknown, &anyunknown, 1, MPI_INT, MPI_LOR, shmcomm);
    if (anyunknown) {
        if (numacomm != MPI_COMM_NULL)
            MPI_Comm_free(&numacomm);
        MPI_Comm_dup(shmcomm, &numacomm);
        if (noderank == 0)
            printf("node of world rank %d: no split by NUMA domain - the whole node counts as one\n", rank);
    }
    int numarank, numasize;
    MPI_Comm_rank(numacomm, &numarank);
    MPI_Comm_size(numacomm, &numasize);

    // number the NUMA domains of the node: the same pattern as the node leaders in step 1
    MPI_Comm domleaders;
    MPI_Comm_split(shmcomm, numarank == 0 ? 0 : MPI_UNDEFINED, noderank, &domleaders);
    int dom[2] = { 0, 0 };                              // my domain, number of domains on the node
    if (domleaders != MPI_COMM_NULL) {
        MPI_Comm_rank(domleaders, &dom[0]);
        MPI_Comm_size(domleaders, &dom[1]);
        MPI_Comm_free(&domleaders);
    }
    MPI_Bcast(dom, 2, MPI_INT, 0, numacomm);

    // one copy of the table per NUMA domain: steps 2 and 3, on numacomm instead of shmcomm
    double *table;
    MPI_Win win;
    MPI_Win_allocate_shared(numarank == 0 ? N * sizeof(double) : 0, sizeof(double),
                            MPI_INFO_NULL, numacomm, &table, &win);
    MPI_Aint segsize;
    int dispunit;
    MPI_Win_shared_query(win, 0, &segsize, &dispunit, &table);

    MPI_Win_fence(0, win);
    if (numarank == 0)                                  // first touch: the pages go to my domain
        for (int i = 0; i < N; ++i)
            table[i] = 100.0 * dom[0] + i;              // the hundreds tell which copy it is
    MPI_Win_fence(0, win);

    char name[MPI_MAX_PROCESSOR_NAME] = { 0 }, *names = NULL;
    int len, mine[7] = { noderank, nodesize, dom[0], dom[1], numarank, numasize, (int)table[N - 1] }, *all = NULL;
    MPI_Get_processor_name(name, &len);
    if (rank == 0) {
        all   = malloc(7 * size * sizeof(int));
        names = malloc(size * MPI_MAX_PROCESSOR_NAME);
    }
    MPI_Gather(mine, 7, MPI_INT, all, 7, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, names, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            int *a = &all[7 * r];
            printf("world rank %d on %s: node rank %d of %d, NUMA domain %d of %d, NUMA rank %d of %d, table[%d] = %d\n",
                   r, &names[r * MPI_MAX_PROCESSOR_NAME], a[0], a[1], a[2], a[3], a[4], a[5], N - 1, a[6]);
        }
        free(all);
        free(names);
    }

    MPI_Win_free(&win);
    MPI_Comm_free(&numacomm);
    MPI_Comm_free(&shmcomm);

    MPI_Finalize();
    return 0;
}
