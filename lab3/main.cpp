#include <iostream>
#include <vector>
#include <cmath>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int M = 1500, K = 1500, N = 1500;
    if (argc > 3) {
        M = std::atoi(argv[1]);
        K = std::atoi(argv[2]);
        N = std::atoi(argv[3]);
    }

    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    int p1 = dims[0];
    int p2 = dims[1];

    int M1 = M / p1;
    int M2 = N / p2;

    int periods[2] = {0, 0};
    MPI_Comm comm2d;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm2d);

    int coords[2];
    MPI_Cart_coords(comm2d, rank, 2, coords);

    int remain_dims_row[2] = {0, 1};
    MPI_Comm comm_row;
    MPI_Cart_sub(comm2d, remain_dims_row, &comm_row);

    int remain_dims_col[2] = {1, 0};
    MPI_Comm comm_col;
    MPI_Cart_sub(comm2d, remain_dims_col, &comm_col);

    std::vector<double> A, B, C;
    if (rank == 0) {
        A.resize(M * K, 1.0);
        B.resize(K * N, 2.0);
        C.resize(M * N, 0.0);
    }

    std::vector<double> local_A(M1 * K);
    std::vector<double> local_B(K * M2);
    std::vector<double> local_C(M1 * M2, 0.0);

    double start_time = MPI_Wtime();

    if (coords[1] == 0) {
        MPI_Scatter(A.data(), M1 * K, MPI_DOUBLE,
                    local_A.data(), M1 * K, MPI_DOUBLE,
                    0, comm_col);
    }
    MPI_Bcast(local_A.data(), M1 * K, MPI_DOUBLE, 0, comm_row);

    MPI_Datatype col_type, col_type_resized;
    MPI_Type_vector(K, M2, N, MPI_DOUBLE, &col_type);
    MPI_Type_create_resized(col_ty/home/denis/OPP_labs/lab4pe, 0, M2 * sizeof(double), &col_type_resized);
    MPI_Type_commit(&col_type_resized);

    if (coords[0] == 0) {
        MPI_Scatter(B.data(), 1, col_type_resized,
                    local_B.data(), K * M2, MPI_DOUBLE,
                    0, comm_row);
    }
    MPI_Bcast(local_B.data(), K * M2, MPI_DOUBLE, 0, comm_col);

    for (int i = 0; i < M1; ++i) {
        for (int j = 0; j < M2; ++j) {
            double sum = 0.0;
            for (int k = 0; k < K; ++k) {
                sum += local_A[i * K + k] * local_B[k * M2 + j];
            }
            local_C[i * M2 + j] = sum;
        }
    }

    MPI_Datatype submat_type, submat_type_resized;
    MPI_Type_vector(M1, M2, N, MPI_DOUBLE, &submat_type);
    MPI_Type_create_resized(submat_type, 0, M2 * sizeof(double), &submat_type_resized);
    MPI_Type_commit(&submat_type_resized);

    std::vector<int> recvcounts(size, 1);
    std::vector<int> displs(size, 0);

    if (rank == 0) {
        for (int i = 0; i < p1; ++i) {
            for (int j = 0; j < p2; ++j) {
                int proc_rank;
                int c[2] = {i, j};
                MPI_Cart_rank(comm2d, c, &proc_rank);
                displs[proc_rank] = i * p2 * M1 + j;
            }
        }
    }

    MPI_Gatherv(local_C.data(), M1 * M2, MPI_DOUBLE,
                C.data(), recvcounts.data(), displs.data(), submat_type_resized,
                0, comm2d);

    double end_time = MPI_Wtime();

    if (rank == 0) {
        std::cout << "Умножение [" << M << "x" << K << "] * [" << K << "x" << N << "] завершено." << std::endl;
        std::cout << "Время: " << end_time - start_time << " сек." << std::endl;
if (rank == 0) {
        std::cout << "Умножение [" << M << "x" << K << "] * [" << K << "x" << N << "] завершено." << std::endl;
        std::cout << "Время: " << end_time - start_time << " сек." << std::endl;

        // --- БЛОК ПРОВЕРКИ ---
        double expected_value = 2.0 * K;
        bool is_correct = true;
        int error_count = 0;
        double epsilon = 1e-9; // Для корректного сравнения double

        for (int i = 0; i < M * N; ++i) {
            if (std::abs(C[i] - expected_value) > epsilon) {
                is_correct = false;
                error_count++;
                // Выведем только первые несколько ошибок, чтобы не спамить в консоль
                if (error_count < 5) {
                    std::cout << "Ошибка в элементе " << i << ": ожидалось " 
                              << expected_value << ", получено " << C[i] << std::endl;
                }
            }
        }

        if (is_correct) {
            std::cout << "ПРОВЕРКА ПРОЙДЕНА: Все элементы матрицы верны." << std::endl;
        } else {
            std::cout << "ПРОВЕРКА НЕ ПРОЙДЕНА: Найдено ошибок: " << error_count << std::endl;
        }
        // ---------------------
    }

    MPI_Type_free(&col_type_resized);
    MPI_Type_free(&submat_type_resized);
    MPI_Comm_free(&comm_col);
    MPI_Comm_free(&comm_row);
    MPI_Comm_free(&comm2d);

    MPI_Finalize();
    return 0;
}
