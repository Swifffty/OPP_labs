#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>
#include <iomanip>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const int N = 8500;
    const double eps = 1e-5;
    const double tau = 0.00001;

    int rows_proc = N / size;
    int rows_ost = N % size;

    int start_row = rank < rows_ost ? rank * rows_proc + rank : rank * rows_proc + rows_ost;
    int local_rows = rank < rows_ost ? rows_proc + 1 : rows_proc;

    std::vector<double> local_A(local_rows * N);
    std::vector<double> b(N, (double)N + 1.0);
    std::vector<double> x(N, 0.0);
    std::vector<double> local_r(local_rows);

    for (int i = 0; i < local_rows; ++i) {
        int global_i = start_row + i;
        for (int j = 0; j < N; ++j) {
            local_A[i * N + j] = (global_i == j) ? 2.0 : 1.0;
        }
    }

    double local_norm_b_sq = 0;
    for (int i = start_row; i < start_row + local_rows; ++i) {
        local_norm_b_sq += b[i] * b[i];
    }
    double global_norm_b_sq = 0;
    MPI_Allreduce(&local_norm_b_sq, &global_norm_b_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double norm_b = std::sqrt(global_norm_b_sq);

    double current_rel_residual = 1.0;
    int iteration = 0;

    std::vector<int> recvcounts(size);
    std::vector<int> displs(size);
    for (int i = 0; i < size; i++) {
        recvcounts[i] = (i < rows_ost) ? (rows_proc + 1) : rows_proc;
        displs[i] = (i < rows_ost) ? (i * rows_proc + i) : (i * rows_proc + rows_ost);
    }

    std::vector<double> local_x_next(local_rows);
    double start_time = MPI_Wtime();

    while (current_rel_residual > eps) {
        iteration++;
        double local_r_norm_sq = 0.0;

        for (int i = 0; i < local_rows; ++i) {
            double ax_i = 0.0;
            for (int j = 0; j < N; ++j) {
                ax_i += local_A[i * N + j] * x[j];
            }
            local_r[i] = ax_i - b[start_row + i];
            local_r_norm_sq += local_r[i] * local_r[i];
        }

        for (int i = 0; i < local_rows; ++i) {
            local_x_next[i] = x[start_row + i] - tau * local_r[i];
        }

        MPI_Allgatherv(local_x_next.data(), local_rows, MPI_DOUBLE,
                       x.data(), recvcounts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

        double global_r_norm_sq = 0.0;
        MPI_Allreduce(&local_r_norm_sq, &global_r_norm_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        current_rel_residual = std::sqrt(global_r_norm_sq) / norm_b;

        if (rank == 0 && iteration % 1000 == 0) {
            std::cout << "Iteration: " << iteration << ", Error: " << current_rel_residual << std::endl;
        }

        if (std::isnan(current_rel_residual) || iteration > 100000) break;
    }

    double end_time = MPI_Wtime();

    double local_max_diff = 0.0;
    for (int i = start_row; i < start_row + local_rows; ++i) {
        double diff = std::abs(x[i] - 1.0);
        if (diff > local_max_diff) {
            local_max_diff = diff;
        }
    }

    double global_max_diff = 0.0;
    MPI_Reduce(&local_max_diff, &global_max_diff, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "------------------------------------------" << std::endl;
        std::cout << "Solved in " << iteration << " iterations." << std::endl;
        std::cout << "Time elapsed: " << std::fixed << std::setprecision(4) << end_time - start_time << " sec." << std::endl;
        std::cout << "Max deviation from 1.0: " << global_max_diff << std::endl;

        if (global_max_diff < 0.1) {
            std::cout << "VERDICT: SUCCESS" << std::endl;
        } else {
            std::cout << "VERDICT: FAILED" << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}