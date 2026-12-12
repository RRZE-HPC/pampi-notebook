// Renumbering the rows and columns of a matrix that is given row by row (RowFn of graph-spmv.h).
// Every process computes the same permutation of the global matrix - fine for small N only.
#pragma once
#include "graph-spmv.h"

// the pure 5-point stencil (the test matrix without the couplings to rows far away)
static inline int stencil_row(int i, int N, int nx, int *cols, double *vals, const void *ctx) {
    (void)ctx;
    return stencil_entries(i, N, nx, 4.0, cols, vals);
}

// the matrix fn with rows and columns renumbered: new row i is old row newToOld[i], and
// old column c becomes new column oldToNew[c]
typedef struct {
    RowFn fn;                   // the original matrix ...
    const void *ctx;            // ... and its context
    const int *newToOld, *oldToNew;
} Permuted;

static inline int permuted_row(int i, int N, int nx, int *cols, double *vals, const void *ctx) {
    const Permuted *p = ctx;
    int n = p->fn(p->newToOld[i], N, nx, cols, vals, p->ctx);
    for (int k = 0; k < n; ++k) {
        cols[k] = p->oldToNew[cols[k]];
    }
    return n;
}

static inline void invert(int N, const int *newToOld, int *oldToNew) {
    for (int i = 0; i < N; ++i) {
        oldToNew[newToOld[i]] = i;
    }
}

// a random numbering (Fisher-Yates shuffle with a simple generator: the same on every process)
static inline void scramble(int N, unsigned seed, int *newToOld) {
    for (int i = 0; i < N; ++i) {
        newToOld[i] = i;
    }
    for (int i = N - 1; i > 0; --i) {
        seed = seed * 1103515245u + 12345u;
        int j = (int)((seed >> 8) % (unsigned)(i + 1)), t = newToOld[i];
        newToOld[i] = newToOld[j];
        newToOld[j] = t;
    }
}

// Reverse Cuthill-McKee on the graph of A + A^T: a breadth-first search that starts at a node of
// minimum degree and visits the neighbors of each node in the order of increasing degree; the
// reversed order is the new numbering. Neighbors end up close to each other in the numbering.
static inline void rcm(int N, int nx, RowFn fn, const void *ctx, int *newToOld) {
    int cols[MAX_ROW];
    double vals[MAX_ROW];
    // the symmetric adjacency structure in CRS format (duplicate edges do no harm)
    int *deg = calloc((size_t)N + 1, sizeof(int));
    for (int i = 0; i < N; ++i) {
        int n = fn(i, N, nx, cols, vals, ctx);
        for (int k = 0; k < n; ++k) {
            if (cols[k] != i) {
                ++deg[i];
                ++deg[cols[k]];
            }
        }
    }
    int *ptr = malloc(((size_t)N + 1) * sizeof(int)), *fill = malloc(((size_t)N + 1) * sizeof(int));
    ptr[0] = 0;
    for (int i = 0; i < N; ++i) {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    int *adj = malloc(((size_t)ptr[N] + 1) * sizeof(int));
    for (int i = 0; i < N; ++i) {
        fill[i] = ptr[i];
    }
    for (int i = 0; i < N; ++i) {
        int n = fn(i, N, nx, cols, vals, ctx);
        for (int k = 0; k < n; ++k) {
            if (cols[k] != i) {
                adj[fill[i]++] = cols[k];
                adj[fill[cols[k]]++] = i;
            }
        }
    }

    // Cuthill-McKee: breadth-first search, one connected component after the other
    char *visited = calloc((size_t)N + 1, 1);
    int count = 0;
    while (count < N) {
        int start = -1;                         // an unvisited node of minimum degree
        for (int i = 0; i < N; ++i) {
            if (!visited[i] && (start < 0 || deg[i] < deg[start])) {
                start = i;
            }
        }
        visited[start] = 1;
        newToOld[count++] = start;
        for (int head = count - 1; head < count; ++head) {
            int node = newToOld[head], first = count;
            for (int k = ptr[node]; k < ptr[node + 1]; ++k) {
                if (!visited[adj[k]]) {
                    visited[adj[k]] = 1;
                    newToOld[count++] = adj[k];
                }
            }
            for (int a = first + 1; a < count; ++a) {   // insertion sort by degree
                for (int b = a; b > first && deg[newToOld[b]] < deg[newToOld[b - 1]]; --b) {
                    int t = newToOld[b];
                    newToOld[b] = newToOld[b - 1];
                    newToOld[b - 1] = t;
                }
            }
        }
    }
    for (int i = 0; i < N / 2; ++i) {                   // reverse
        int t = newToOld[i];
        newToOld[i] = newToOld[N - 1 - i];
        newToOld[N - 1 - i] = t;
    }
    free(deg);
    free(ptr);
    free(fill);
    free(adj);
    free(visited);
}
