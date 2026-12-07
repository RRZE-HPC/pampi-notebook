#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    #define NAME(r) ((r) == MPI_IDENT ? "MPI_IDENT" : (r) == MPI_CONGRUENT ? "MPI_CONGRUENT" : \
                     (r) == MPI_SIMILAR ? "MPI_SIMILAR" : "MPI_UNEQUAL")

    MPI_Group world, reversed, lower;
    MPI_Comm_group(MPI_COMM_WORLD, &world);
    int all_reversed[1][3] = { { size - 1, 0, -1 } };    // first, last, stride
    int lower_half[1][3]   = { { 0, size / 2 - 1, 1 } };
    MPI_Group_range_incl(world, 1, all_reversed, &reversed);
    MPI_Group_range_incl(world, 1, lower_half, &lower);

    MPI_Comm dup, rev, half;
    MPI_Comm_dup(MPI_COMM_WORLD, &dup);
    MPI_Comm_create(MPI_COMM_WORLD, reversed, &rev);
    MPI_Comm_create(MPI_COMM_WORLD, lower, &half);       // MPI_COMM_NULL on the upper half

    if (rank == 0) {
        int result;
        MPI_Comm_compare(MPI_COMM_WORLD, MPI_COMM_WORLD, &result);
        printf("WORLD vs. WORLD:     %s\n", NAME(result));
        MPI_Comm_compare(MPI_COMM_WORLD, dup, &result);
        printf("WORLD vs. duplicate: %s\n", NAME(result));
        MPI_Comm_compare(MPI_COMM_WORLD, rev, &result);
        printf("WORLD vs. reversed:  %s\n", NAME(result));
        MPI_Comm_compare(MPI_COMM_WORLD, half, &result);
        printf("WORLD vs. half:      %s\n", NAME(result));
    }

    MPI_Comm_free(&dup);
    MPI_Comm_free(&rev);
    if (half != MPI_COMM_NULL)
        MPI_Comm_free(&half);
    MPI_Group_free(&reversed);
    MPI_Group_free(&lower);
    MPI_Group_free(&world);

    MPI_Finalize();
    return 0;
}
