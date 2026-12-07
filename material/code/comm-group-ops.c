#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 6) {
        if (rank == 0)
            fprintf(stderr, "This example requires exactly 6 processes, got %d\n", size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Group world, even, low, uni, inter, diff;
    MPI_Comm_group(MPI_COMM_WORLD, &world);

    int evens[3] = { 0, 2, 4 }, lows[3] = { 0, 1, 2 };
    MPI_Group_incl(world, 3, evens, &even);
    MPI_Group_incl(world, 3, lows, &low);
    MPI_Group_union(even, low, &uni);
    MPI_Group_intersection(even, low, &inter);
    MPI_Group_difference(even, low, &diff);

    // my rank in every group, MPI_UNDEFINED if I am not a member - all local, no communication
    MPI_Group groups[5] = { even, low, uni, inter, diff };
    int mine[5];
    for (int g = 0; g < 5; ++g)
        MPI_Group_rank(groups[g], &mine[g]);

    int *all = rank == 0 ? malloc(5 * size * sizeof(int)) : NULL;
    MPI_Gather(mine, 5, MPI_INT, all, 5, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("world rank |  even   low union inter  diff\n");
        for (int r = 0; r < size; ++r) {
            printf("%10d |", r);
            for (int g = 0; g < 5; ++g) {
                if (all[5 * r + g] == MPI_UNDEFINED)
                    printf("     -");
                else
                    printf(" %5d", all[5 * r + g]);
            }
            printf("\n");
        }
        free(all);
    }

    for (int g = 0; g < 5; ++g)
        MPI_Group_free(&groups[g]);
    MPI_Group_free(&world);

    MPI_Finalize();
    return 0;
}
