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

    // in-neighbors of process r: r + 1 and 2 r + 3 (mod size), without duplicates and self
    int in[2], nin = 0, out[64], nout = 0;
    for (int r = 0; r < size; ++r) {
        int candidates[2] = { (r + 1) % size, (2 * r + 3) % size }, list[2], n = 0;
        for (int k = 0; k < 2; ++k) {
            if (candidates[k] != r && (n == 0 || list[0] != candidates[k])) {
                list[n++] = candidates[k];
            }
        }
        for (int k = 0; k < n; ++k) {
            if (r == rank) {
                in[nin++] = list[k];                // r needs data from list[k]
            }
            if (list[k] == rank && nout < 64) {
                out[nout++] = r;                    // ... so list[k] sends to r
            }
        }
    }

    MPI_Comm graph;
    MPI_Dist_graph_create_adjacent(MPI_COMM_WORLD, nin, in, MPI_UNWEIGHTED, nout, out, MPI_UNWEIGHTED,
                                   MPI_INFO_NULL, 0, &graph);

    // send one value to every out-neighbor, receive one from every in-neighbor - in the order of in[]
    int value = 100 + rank, received[2] = { -1, -1 };
    MPI_Neighbor_allgather(&value, 1, MPI_INT, received, 1, MPI_INT, graph);

    char line[LINE_LEN];
    int pos = 0;
    append(line, &pos, "rank %d: sends %d to", rank, value);
    for (int k = 0; k < nout; ++k) {
        append(line, &pos, " %d", out[k]);
    }
    append(line, &pos, ", received");
    for (int k = 0; k < nin; ++k) {
        append(line, &pos, " %d from %d", received[k], in[k]);
    }
    print_ordered(graph, line);

    MPI_Comm_free(&graph);

    MPI_Finalize();
    return 0;
}
