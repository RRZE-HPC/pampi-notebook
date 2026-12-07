#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Group world, even;
    MPI_Comm_group(MPI_COMM_WORLD, &world);
    int nevens = (size + 1) / 2, evens[nevens];
    for (int i = 0; i < nevens; ++i)
        evens[i] = 2 * i;
    MPI_Group_incl(world, nevens, evens, &even);
    MPI_Comm evencomm;
    MPI_Comm_create(MPI_COMM_WORLD, even, &evencomm);
    MPI_Group_free(&even);

    if (rank == 0) {
        // in a real code, only the communicators are at hand: get their groups
        MPI_Group g_world, g_even;
        MPI_Comm_group(MPI_COMM_WORLD, &g_world);
        MPI_Comm_group(evencomm, &g_even);

        int n_even = nevens, from_even[nevens], to_world[nevens];
        for (int i = 0; i < n_even; ++i)
            from_even[i] = i;
        MPI_Group_translate_ranks(g_even, n_even, from_even, g_world, to_world);
        for (int i = 0; i < n_even; ++i)
            printf("evencomm rank %d = world rank %d\n", from_even[i], to_world[i]);

        int from_world[size], to_even[size];
        for (int i = 0; i < size; ++i)
            from_world[i] = i;
        MPI_Group_translate_ranks(g_world, size, from_world, g_even, to_even);
        for (int i = 0; i < size; ++i) {
            if (to_even[i] == MPI_UNDEFINED)
                printf("world rank %d: not in evencomm\n", i);
            else
                printf("world rank %d = evencomm rank %d\n", i, to_even[i]);
        }

        MPI_Group_free(&g_world);
        MPI_Group_free(&g_even);
    }

    if (evencomm != MPI_COMM_NULL)
        MPI_Comm_free(&evencomm);
    MPI_Group_free(&world);

    MPI_Finalize();
    return 0;
}
