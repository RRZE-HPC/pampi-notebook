#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Group world, even, odd;
    MPI_Comm_group(MPI_COMM_WORLD, &world);

    int nevens = (size + 1) / 2, evens[nevens];
    for (int i = 0; i < nevens; ++i)
        evens[i] = 2 * i;
    MPI_Group_incl(world, nevens, evens, &even);
    MPI_Group_excl(world, nevens, evens, &odd);

    // collective over MPI_COMM_WORLD: every process calls it, the odd ones get MPI_COMM_NULL
    MPI_Comm evencomm;
    MPI_Comm_create(MPI_COMM_WORLD, even, &evencomm);

    // collective over the group only: only the odd processes call it
    MPI_Comm oddcomm = MPI_COMM_NULL;
    if (rank % 2 == 1)
        MPI_Comm_create_group(MPI_COMM_WORLD, odd, 0, &oddcomm);

    // every process is in exactly one of the two; sum the world ranks within it
    MPI_Comm mycomm = evencomm != MPI_COMM_NULL ? evencomm : oddcomm;
    int mine[3];
    MPI_Comm_rank(mycomm, &mine[0]);
    MPI_Comm_size(mycomm, &mine[1]);
    MPI_Allreduce(&rank, &mine[2], 1, MPI_INT, MPI_SUM, mycomm);

    int *all = rank == 0 ? malloc(3 * size * sizeof(int)) : NULL;
    MPI_Gather(mine, 3, MPI_INT, all, 3, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int r = 0; r < size; ++r)
            printf("world rank %d: rank %d of %d in %s, sum of its world ranks %d\n",
                   r, all[3 * r], all[3 * r + 1], r % 2 ? "oddcomm " : "evencomm", all[3 * r + 2]);
        free(all);
    }

    MPI_Comm_free(&mycomm);
    MPI_Group_free(&even);
    MPI_Group_free(&odd);
    MPI_Group_free(&world);

    MPI_Finalize();
    return 0;
}
