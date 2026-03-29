#include <iostream>
#include <mpi.h>
#include <cmath>
#include <vector>
#include <iomanip>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const int N = 27000;
    const double eps = 1e-5;
    const double tau = 0.00001;

    int rows_proc = N / size;
    int rows_ost = N % size;
    int i_begin = rank < rows_ost ? rank * rows_proc + rank : rank * rows_proc + rows_ost;
    int rows_cur_proc = rank < rows_ost ? rows_proc + 1 : rows_proc;

    std::vector<double> A(rows_cur_proc * N);
    std::vector<double> local_x(rows_cur_proc, 0.0);
    std::vector<double> b(rows_cur_proc, (double)N + 1.0);
    std::vector<double> r(rows_cur_proc);

    for (int i = 0; i < rows_cur_proc; i++) {
        int global_i = i_begin + i;
        for (int j = 0; j < N; j++) {
            A[N * i + j] = (global_i == j) ? 2.0 : 1.0;
        }
    }

    double norm_b_local = 0.0;
    for (int i = 0; i < rows_cur_proc; i++) {
        norm_b_local += b[i] * b[i];
    }
    double norm_b_global = 0.0;
    MPI_Allreduce(&norm_b_local, &norm_b_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double norm_b = sqrt(norm_b_global);

    std::vector<int> recvcounts(size);
    std::vector<int> displs(size);
    for (int i = 0; i < size; i++) {
        recvcounts[i] = i < rows_ost ? rows_proc + 1 : rows_proc;
        displs[i] = i < rows_ost ? i * rows_proc + i : i * rows_proc + rows_ost;
    }

    double start_time = MPI_Wtime();
    double current_rel_residual = 1.0;
    int iteration = 0;
    MPI_Status mpi_status;

    while (current_rel_residual > eps) {
        iteration++;
        std::fill(r.begin(), r.end(), 0.0);

        std::vector<double> x_part(rows_proc + 1, 0.0);
        std::copy(local_x.begin(), local_x.end(), x_part.begin());

        int current_block_owner = rank;

        for (int step = 0; step < size; step++) {
            int offset = displs[current_block_owner];
            int size_of_part = recvcounts[current_block_owner];

            for (int i = 0; i < rows_cur_proc; i++) {
                for (int j = 0; j < size_of_part; j++) {
                    r[i] += A[i * N + offset + j] * x_part[j];
                }
            }

            int next = (rank + 1) % size;
            int prev = (rank - 1 + size) % size;

            MPI_Sendrecv_replace(x_part.data(), rows_proc + 1, MPI_DOUBLE,
                                 next, 123, prev, 123, MPI_COMM_WORLD, &mpi_status);

            current_block_owner = (current_block_owner - 1 + size) % size;
        }

        double norm_r_local = 0.0;
        for (int i = 0; i < rows_cur_proc; i++) {
            r[i] -= b[i];
            norm_r_local += r[i] * r[i];
            local_x[i] = local_x[i] - tau * r[i];
        }

        double norm_r_global = 0.0;
        MPI_Allreduce(&norm_r_local, &norm_r_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        current_rel_residual = std::sqrt(norm_r_global) / norm_b;

        if (rank == 0 && iteration % 1000 == 0) {
            std::cout << "Iteration: " << iteration << " Error: " << current_rel_residual << std::endl;
        }
        if (std::isnan(current_rel_residual) || iteration > 100000) break;
    }

    double end_time = MPI_Wtime();

    double local_max_diff = 0.0;
    for (int i = 0; i < rows_cur_proc; i++) {
        double diff = std::abs(local_x[i] - 1.0);
        if (diff > local_max_diff) local_max_diff = diff;
    }

    double global_max_diff = 0.0;
    MPI_Reduce(&local_max_diff, &global_max_diff, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "------------------------------------------" << std::endl;
        std::cout << "Solved in " << iteration << " iterations." << std::endl;
        std::cout << "Time: " << std::fixed << std::setprecision(4) << end_time - start_time << " s" << std::endl;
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