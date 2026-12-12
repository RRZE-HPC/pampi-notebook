#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>
#include <graph-spmv.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int nx = 50, N = nx * 40;                 // test matrix: 2000 rows

    // partition: the same number of rows on every rank
    #define BLOCK_START(r) ((r) * (N / size) + ((r) < N % size ? (r) : N % size))
    const int start = BLOCK_START(rank), nrows = BLOCK_START(rank + 1) - start;

    LocalMatrix A;
    generate_matrix(&A, N, nx, start, nrows);       // the own rows, with global column indices

    Halo h;
    setup_halo(&A, MPI_COMM_WORLD, &h);             // steps 1 - 4
    print_halo(&A, &h, MPI_COMM_WORLD);             // the communication graph, in rank order

    // x: own entries followed by the externals; x_j = j for the global index j
    double *x = malloc(((size_t)A.nrows + A.next + 1) * sizeof(double));
    double *y = malloc(((size_t)A.nrows + 1) * sizeof(double));
    for (int i = 0; i < A.nrows; ++i) {
        x[i] = A.startRow + i;
    }

    // one halo exchange, then the SpMV with purely local indices
    halo_exchange(&h, A.nrows, x);
    spmv(&A, x, y);

    double maxerr = check_spmv(&A, nx, y, MPI_COMM_WORLD);    // compare with y from the definition of A
    if (rank == 0) {
        printf("%d processes: max. error of y = A x: %g\n", size, maxerr);
    }

    free(x);
    free(y);
    free_halo(&h);
    free_matrix(&A);

    MPI_Finalize();
    return 0;
}
