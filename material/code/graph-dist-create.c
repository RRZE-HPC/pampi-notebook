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

    // the incoming edges of this rank: from rank + 1 and from 2 rank + 3, without duplicates and self
    int candidates[2] = { (rank + 1) % size, (2 * rank + 3) % size };
    int sources[2], degrees[2], destinations[2], weights[2], n = 0;
    for (int k = 0; k < 2; ++k) {
        int s = candidates[k];
        if (s != rank && (n == 0 || sources[0] != s)) {
            sources[n]      = s;                    // the edge s -> rank
            degrees[n]      = 1;
            destinations[n] = rank;
            weights[n++]    = 1 + (s + rank) % 4;   // e.g. the number of elements to transfer
        }
    }

    MPI_Comm graph;
    MPI_Dist_graph_create(MPI_COMM_WORLD, n, sources, degrees, destinations, weights, MPI_INFO_NULL, 0, &graph);

    int topo, indegree, outdegree, weighted;
    MPI_Topo_test(graph, &topo);
    MPI_Dist_graph_neighbors_count(graph, &indegree, &outdegree, &weighted);

    int *in  = malloc((indegree  + 1) * sizeof(int)), *inw  = malloc((indegree  + 1) * sizeof(int));
    int *out = malloc((outdegree + 1) * sizeof(int)), *outw = malloc((outdegree + 1) * sizeof(int));
    MPI_Dist_graph_neighbors(graph, indegree, in, inw, outdegree, out, outw);

    char line[LINE_LEN];
    int pos = 0;
    append(line, &pos, "rank %d (%s): receives from", rank, topo == MPI_DIST_GRAPH ? "MPI_DIST_GRAPH" : "?");
    for (int k = 0; k < indegree; ++k) {
        append(line, &pos, " %d(w=%d)", in[k], inw[k]);
    }
    append(line, &pos, ", sends to");
    for (int k = 0; k < outdegree; ++k) {
        append(line, &pos, " %d(w=%d)", out[k], outw[k]);
    }
    print_ordered(graph, line);

    free(in);
    free(inw);
    free(out);
    free(outw);
    MPI_Comm_free(&graph);

    MPI_Finalize();
    return 0;
}
