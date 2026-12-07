#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    #define P  4                    // rows of the process grid
    #define Q  3                    // columns of the process grid
    #define NB 2                    // every block of A is NB x NB
    if (size != P * Q) {
        if (rank == 0)
            fprintf(stderr, "This example requires exactly %d processes, got %d\n", P * Q, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const int row = rank / Q, col = rank % Q;
    MPI_Comm rowcomm, colcomm;
    MPI_Comm_split(MPI_COMM_WORLD, row, col, &rowcomm);     // the processes of my row, ordered by column
    MPI_Comm_split(MPI_COMM_WORLD, col, row, &colcomm);     // the processes of my column, ordered by row

    // my block of A and my part of x
    double A[NB][NB], x[NB], ypart[NB], y[NB];
    for (int i = 0; i < NB; ++i)
        for (int j = 0; j < NB; ++j)
            A[i][j] = (row * NB + i) + (col * NB + j);      // A(gi, gj) = gi + gj
    for (int j = 0; j < NB; ++j)
        x[j] = 1.0;

    // y = A x: partial product, then the sum along my row
    for (int i = 0; i < NB; ++i) {
        ypart[i] = 0.0;
        for (int j = 0; j < NB; ++j)
            ypart[i] += A[i][j] * x[j];
    }
    MPI_Allreduce(ypart, y, NB, MPI_DOUBLE, MPI_SUM, rowcomm);  // every process of row i holds y_i

    // z = A^T y: process (i, j) needs y_i for its part A_ij^T y_i -- and already has it
    double zpart[NB], z[NB];
    for (int j = 0; j < NB; ++j) {
        zpart[j] = 0.0;
        for (int i = 0; i < NB; ++i)
            zpart[j] += A[i][j] * y[i];
    }
    MPI_Allreduce(zpart, z, NB, MPI_DOUBLE, MPI_SUM, colcomm);  // every process of column j holds z_j

    // for printing only: rank 0 collects y from column 0 and z from row 0
    const int M = Q * NB, R = P * NB;                       // columns and rows of A
    double yall[R], zall[M];
    if (col == 0)
        MPI_Gather(y, NB, MPI_DOUBLE, yall, NB, MPI_DOUBLE, 0, colcomm);
    if (row == 0)
        MPI_Gather(z, NB, MPI_DOUBLE, zall, NB, MPI_DOUBLE, 0, rowcomm);
    if (rank == 0) {
        for (int gi = 0; gi < R; ++gi)
            printf("y[%d] = %4.0f   (expected %4d)\n", gi, yall[gi], M * gi + M * (M - 1) / 2);
        for (int gj = 0; gj < M; ++gj) {
            int expected = 0;
            for (int gi = 0; gi < R; ++gi)
                expected += (gi + gj) * (M * gi + M * (M - 1) / 2);
            printf("z[%d] = %5.0f   (expected %5d)\n", gj, zall[gj], expected);
        }
    }

    MPI_Comm_free(&rowcomm);
    MPI_Comm_free(&colcomm);

    MPI_Finalize();
    return 0;
}
