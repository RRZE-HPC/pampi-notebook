#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>
#include <graph-print.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 4) {
        if (rank == 0) {
            fprintf(stderr, "This example requires exactly 4 processes, got %d\n", size);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // the example of the MPI standard - every process passes the whole graph
    int index[4] = { 2, 3, 4, 6 };
    int edges[6] = { 1, 3, 0, 3, 0, 2 };
    MPI_Comm graph;
    MPI_Graph_create(MPI_COMM_WORLD, 4, index, edges, 0, &graph);

    int nneighbors, neighbors[4];
    MPI_Graph_neighbors_count(graph, rank, &nneighbors);
    MPI_Graph_neighbors(graph, rank, 4, neighbors);

    char line[LINE_LEN];
    int pos = 0;
    append(line, &pos, "rank %d has %d neighbor(s):", rank, nneighbors);
    for (int k = 0; k < nneighbors; ++k) {
        append(line, &pos, " %d", neighbors[k]);
    }
    print_ordered(graph, line);

    MPI_Comm_free(&graph);

    MPI_Finalize();
    return 0;
}
