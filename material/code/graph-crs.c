#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

int main(int argc, char *argv[]) {
    // the matrix of the figure in CRS format
    double val[10]   = { 4, 1, 4, 2, 3, 4, 1, 4, 5, 4 };
    int    colInd[10] = { 0, 3, 1, 2, 0, 2, 4, 3, 1, 4 };
    int    rowPtr[6]  = { 0, 2, 4, 7, 8, 10 };
    double x[5] = { 1, 2, 3, 4, 5 }, y[5];

    for (int row = 0; row < 5; ++row) {
        double tmp = 0.0;
        for (int k = rowPtr[row]; k < rowPtr[row + 1]; ++k) {   // loop over the nonzeros of the row
            tmp += val[k] * x[colInd[k]];                       // indirect access to x
        }
        y[row] = tmp;
    }

    for (int row = 0; row < 5; ++row) {
        printf("y[%d] = %g\n", row, y[row]);
    }
    return 0;
}
