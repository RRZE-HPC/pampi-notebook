#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int reps = 1000;
    MPI_Comm c;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int k = 0; k < reps; ++k) {
        MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &c);
        MPI_Comm_free(&c);
    }
    double t1 = MPI_Wtime();
    int in = rank, out;
    for (int k = 0; k < reps; ++k)
        MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    double t[2] = { (t1 - t0) / reps, (t2 - t1) / reps }, tmax[2];
    MPI_Reduce(t, tmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        printf("MPI_Comm_split + MPI_Comm_free: %8.2f us\n", 1e6 * tmax[0]);
        printf("MPI_Allreduce of one int:       %8.2f us\n", 1e6 * tmax[1]);
        printf("ratio:                          %8.1f\n", tmax[0] / tmax[1]);
    }

    MPI_Finalize();
    return 0;
}
