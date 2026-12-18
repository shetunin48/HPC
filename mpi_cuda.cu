
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#include <chrono>
#include <ctime>
#include <sys/stat.h>
#include <sys/types.h>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <utility>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <mpi.h>
#include <cuda_runtime.h>

const double PI = 3.141592653589793238463;

static double wtime() {
#ifdef _WIN32
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

struct PinnedBuffer {
    double* ptr = nullptr;
    size_t n = 0;

    PinnedBuffer() = default;
    ~PinnedBuffer() { if (ptr) cudaFreeHost(ptr); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFreeHost(ptr);
            ptr = o.ptr; n = o.n;
            o.ptr = nullptr; o.n = 0;
        }
        return *this;
    }

    void resize(size_t sz) {
        if (ptr) { cudaFreeHost(ptr); ptr = nullptr; }
        n = sz;
        if (sz == 0) return;
        cudaError_t e = cudaHostAlloc((void**)&ptr, sz * sizeof(double), cudaHostAllocDefault);
        if (e != cudaSuccess) {
            std::cerr << "cudaHostAlloc failed: " << cudaGetErrorString(e) << "\n";
            std::exit(1);
        }
        std::memset(ptr, 0, sz * sizeof(double));
    }
    void assign(size_t sz, double val) { resize(sz); std::fill(ptr, ptr + n, val); }

    double* data()               { return ptr; }
    const double* data() const   { return ptr; }
    double* begin()              { return ptr; }
    double* end()                { return ptr + n; }
    const double* begin() const  { return ptr; }
    const double* end() const    { return ptr + n; }
    size_t size() const          { return n; }
    double& operator[](size_t i)             { return ptr[i]; }
    const double& operator[](size_t i) const { return ptr[i]; }
};

struct FlatGrid {
    PinnedBuffer data;
    double* d_data = nullptr;
    uint32_t lx = 0, ly = 0, lz = 0;
    uint32_t gx0 = 0, gy0 = 0, gz0 = 0;

    FlatGrid() = default;
    ~FlatGrid() { if (d_data) cudaFree(d_data); }
    FlatGrid(const FlatGrid&) = delete;
    FlatGrid& operator=(const FlatGrid&) = delete;
    FlatGrid(FlatGrid&& o) noexcept
        : data(std::move(o.data)), d_data(o.d_data),
          lx(o.lx), ly(o.ly), lz(o.lz),
          gx0(o.gx0), gy0(o.gy0), gz0(o.gz0) {
        o.d_data = nullptr;
    }
    FlatGrid& operator=(FlatGrid&& o) noexcept {
        if (this != &o) {
            if (d_data) cudaFree(d_data);
            data = std::move(o.data);
            d_data = o.d_data;
            lx = o.lx; ly = o.ly; lz = o.lz;
            gx0 = o.gx0; gy0 = o.gy0; gz0 = o.gz0;
            o.d_data = nullptr;
        }
        return *this;
    }

    void alloc(uint32_t _lx, uint32_t _ly, uint32_t _lz,
               uint32_t _gx0, uint32_t _gy0, uint32_t _gz0) {
        lx = _lx; ly = _ly; lz = _lz;
        gx0 = _gx0; gy0 = _gy0; gz0 = _gz0;
        size_t sz = (size_t)(lx + 2) * (ly + 2) * (lz + 2);
        data.assign(sz, 0.0);
        if (d_data) { cudaFree(d_data); d_data = nullptr; }
        cudaError_t e = cudaMalloc((void**)&d_data, sz * sizeof(double));
        if (e != cudaSuccess) {
            std::cerr << "cudaMalloc failed: " << cudaGetErrorString(e) << "\n";
            std::exit(1);
        }
    }
    void alloc_host(uint32_t _lx, uint32_t _ly, uint32_t _lz,
                    uint32_t _gx0, uint32_t _gy0, uint32_t _gz0) {
        lx = _lx; ly = _ly; lz = _lz;
        gx0 = _gx0; gy0 = _gy0; gz0 = _gz0;
        size_t sz = (size_t)(lx + 2) * (ly + 2) * (lz + 2);
        data.assign(sz, 0.0);
    }

    inline size_t idx(uint32_t i, uint32_t j, uint32_t k) const {
        return ((size_t)i * (ly + 2) + j) * (lz + 2) + k;
    }
    inline size_t size() const {
        return (size_t)(lx + 2) * (ly + 2) * (lz + 2);
    }
    inline double& operator[](size_t n) { return data[n]; }
    inline double  operator[](size_t n) const { return data[n]; }

    void sync_to_gpu() const {
        cudaError_t e = cudaMemcpy(d_data, data.data(),
            data.size() * sizeof(double), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            std::cerr << "CUDA H2D error: " << cudaGetErrorString(e) << "\n";
            std::exit(1);
        }
    }
    void sync_from_gpu() {
        cudaError_t e = cudaMemcpy(data.data(), d_data,
            data.size() * sizeof(double), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            std::cerr << "CUDA D2H error: " << cudaGetErrorString(e) << "\n";
            std::exit(1);
        }
    }
};

__global__ void __launch_bounds__(512)
step_kernel_flat(
    double* __restrict__ out,
    const double* __restrict__ cur,
    const double* __restrict__ prev,
    int lx, int ly, int lz,
    double hx2i, double hy2i, double hz2i,
    double k_lap, double k_cur, double k_prev)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > lx || j > ly || k > lz) return;

    const int sy = ly + 2;
    const int sz = lz + 2;
    size_t idx = ((size_t)i * sy + j) * sz + k;

    double c = __ldg(&cur[idx]);
    double cxm = __ldg(&cur[idx - (size_t)sy * sz]);
    double cxp = __ldg(&cur[idx + (size_t)sy * sz]);
    double cym = __ldg(&cur[idx - sz]);
    double cyp = __ldg(&cur[idx + sz]);
    double czm = __ldg(&cur[idx - 1]);
    double czp = __ldg(&cur[idx + 1]);

    double lap = (cxm - 2.0 * c + cxp) * hx2i
               + (cym - 2.0 * c + cyp) * hy2i
               + (czm - 2.0 * c + czp) * hz2i;
    out[idx] = k_cur * c - k_prev * __ldg(&prev[idx]) + k_lap * lap;
}

class Solution {
public:
    Solution(uint32_t n_, double Lx_, double Ly_, double Lz_, double T_,
             uint32_t K_, const std::string& out_dir_, MPI_Comm comm_)
        : n(n_), LX(Lx_), LY(Ly_), LZ(Lz_), T(T_), tau(T_ / K_),
          K(K_), out_dir(out_dir_), comm(comm_)
    {
        const double t_ctor0 = wtime();

        AT = PI * std::sqrt(4.0 / (LX * LX) + 16.0 / (LY * LY) + 36.0 / (LZ * LZ));

        MPI_Comm_rank(comm, &rank);
        MPI_Comm_size(comm, &size);

        int dims[3] = { 0, 0, 0 };
        MPI_Dims_create(size, 3, dims);
        int periods[3] = { 1, 1, 1 };
        MPI_Cart_create(comm, 3, dims, periods, 0, &cart_comm);

        MPI_Comm_rank(cart_comm, &rank);
        int coords[3];
        MPI_Cart_coords(cart_comm, rank, 3, coords);
        px = coords[0]; py = coords[1]; pz = coords[2];

        MPI_Cart_shift(cart_comm, 0, 1, &nbrs[0], &nbrs[1]);
        MPI_Cart_shift(cart_comm, 1, 1, &nbrs[2], &nbrs[3]);
        MPI_Cart_shift(cart_comm, 2, 1, &nbrs[4], &nbrs[5]);

        Px = dims[0]; Py = dims[1]; Pz = dims[2];

        if (n % Px != 0 || n % Py != 0 || n % Pz != 0) {
            if (rank == 0) {
                std::cerr << "n (" << n << ") must be divisible by Px(" << Px
                          << "), Py(" << Py << "), Pz(" << Pz << ")\n";
            }
            MPI_Abort(cart_comm, 1);
        }

        lx = n / Px;
        ly = n / Py;
        lz = n / Pz;
        gx0 = px * lx;
        gy0 = py * ly;
        gz0 = pz * lz;

        init_flat_grid(vec_prev);
        init_flat_grid(vec_cur);
        init_flat_grid(vec_new);

        const double hx = LX / n;
        const double hy = LY / n;
        const double hz = LZ / n;
        tab_x.resize(n);
        tab_y.resize(n);
        tab_z.resize(n);
        for (uint32_t i = 0; i < n; ++i) tab_x[i] = std::sin(2.0 * PI / LX * (i * hx));
        for (uint32_t j = 0; j < n; ++j) tab_y[j] = std::sin(4.0 * PI / LY * (j * hy));
        for (uint32_t k = 0; k < n; ++k) tab_z[k] = std::sin(6.0 * PI / LZ * (k * hz));

        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_stop);

        t_constructor = wtime() - t_ctor0;
    }

    ~Solution() {
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
    }

    void solve_forward(bool write_flag = false) {
        const double t_solve0 = wtime();
        double t0;

        const double hx = LX / n;
        const double hy = LY / n;
        const double hz = LZ / n;
        const int n_int = (int)n;

        t0 = wtime();
        write_errors = write_flag;
        if (write_flag) {
            if (rank == 0) make_out_dir();
            MPI_Barrier(cart_comm);
            init_flat_grid_host(abs_err_grid);
            init_flat_grid_host(rel_err_grid);
        }
        t_init_aux += wtime() - t0;

        t0 = wtime();
        for (uint32_t i = 0; i <= lx + 1; ++i)
            for (uint32_t j = 0; j <= ly + 1; ++j)
                for (uint32_t k = 0; k <= lz + 1; ++k) {
                    int gx = ((int)gx0 + (int)i - 1);
                    int gy = ((int)gy0 + (int)j - 1);
                    int gz = ((int)gz0 + (int)k - 1);
                    gx = ((gx % n_int) + n_int) % n_int;
                    gy = ((gy % n_int) + n_int) % n_int;
                    gz = ((gz % n_int) + n_int) % n_int;
                    vec_prev[vec_prev.idx(i, j, k)] = analytical(gx * hx, gy * hy, gz * hz, 0.0);
                }
        t_init_data += wtime() - t0;

        t0 = wtime();
        vec_prev.sync_to_gpu();
        t_init_h2d += wtime() - t0;

        exchange_halos(vec_prev);

        step(vec_cur, vec_prev, vec_prev, true);
        report(1, tau, vec_cur, -1.0, write_flag);
        if (write_flag) save_flat(vec_cur, out_dir + "/out_1");

        const double t_loop0 = wtime();
        for (uint32_t t = 1; t < K; ++t) {
            const double t_step0 = wtime();

            exchange_halos(vec_cur);
            step(vec_new, vec_cur, vec_prev, false);

            const double step_time = wtime() - t_step0;

            std::swap(vec_prev, vec_cur);
            std::swap(vec_cur, vec_new);

            if (write_flag) save_flat(vec_cur, out_dir + "/out_" + std::to_string(t + 1));
            report(t + 1, (double)(t + 1) * tau, vec_cur, step_time, write_flag);
        }
        t_step_loop = wtime() - t_loop0;

        t_solve_total = wtime() - t_solve0;

        if (rank == 0) std::cout << "\nTOTAL COMPUTATION TIME: " << t_solve_total << " s\n";
    }

    void print_timings() {
        double loc[18], glob[18];
        loc[0]  = t_constructor;
        loc[1]  = t_init_aux;
        loc[2]  = t_init_data;
        loc[3]  = t_init_h2d;
        loc[4]  = t_halo_pack;
        loc[5]  = t_halo_issue;
        loc[6]  = t_halo_wait;
        loc[7]  = t_halo_unpack;
        loc[8]  = t_step_h2d;
        loc[9]  = t_kernel_launch;
        loc[10] = t_kernel_exec;
        loc[11] = t_step_d2h;
        loc[12] = t_error_cpu;
        loc[13] = t_error_comm;
        loc[14] = t_report_reduce;
        loc[15] = t_save;
        loc[16] = t_step_loop;
        loc[17] = t_solve_total;

        MPI_Reduce(loc, glob, 18, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

        if (rank == 0) {
            std::cout << "\n===== TIMINGS (MAX across ranks, seconds) =====\n";
            std::cout << std::left << std::setw(34) << "Constructor (MPI + cudaMalloc)"      << glob[0]  << "\n";
            std::cout << std::left << std::setw(34) << "Init: aux (out dir + err grids)"     << glob[1]  << "\n";
            std::cout << std::left << std::setw(34) << "Init: analytical fill (CPU)"         << glob[2]  << "\n";
            std::cout << std::left << std::setw(34) << "Init: initial H2D"                   << glob[3]  << "\n";
            std::cout << std::left << std::setw(34) << "Halo: pack (CPU)"                    << glob[4]  << "\n";
            std::cout << std::left << std::setw(34) << "Halo: MPI_Isend/Irecv issue"         << glob[5]  << "\n";
            std::cout << std::left << std::setw(34) << "Halo: MPI_Waitall (blocking)"        << glob[6]  << "\n";
            std::cout << std::left << std::setw(34) << "Halo: unpack (CPU)"                  << glob[7]  << "\n";
            std::cout << std::left << std::setw(34) << "Step: H2D (every step)"              << glob[8]  << "\n";
            std::cout << std::left << std::setw(34) << "Step: kernel launch (CPU)"           << glob[9]  << "\n";
            std::cout << std::left << std::setw(34) << "Step: kernel execution (GPU)"        << glob[10] << "\n";
            std::cout << std::left << std::setw(34) << "Step: D2H (every step)"              << glob[11] << "\n";
            std::cout << std::left << std::setw(34) << "Report: error CPU loop"              << glob[12] << "\n";
            std::cout << std::left << std::setw(34) << "Report: error MPI_Allreduce"         << glob[13] << "\n";
            std::cout << std::left << std::setw(34) << "Report: step_time MPI_Reduce"        << glob[14] << "\n";
            std::cout << std::left << std::setw(34) << "Save: file I/O"                      << glob[15] << "\n";
            std::cout << std::left << std::setw(34) << "Loop total (wall)"                   << glob[16] << "\n";
            std::cout << std::left << std::setw(34) << "Solve total (wall)"                  << glob[17] << "\n";
            std::cout << "===============================================\n";
        }
    }

private:
    uint32_t n;
    uint32_t lx, ly, lz;
    uint32_t gx0, gy0, gz0;
    uint32_t K;
    double LX, LY, LZ, T, tau, AT;
    std::string out_dir;
    bool write_errors = false;
    std::vector<double> tab_x, tab_y, tab_z;

    MPI_Comm comm, cart_comm;
    int rank, size;
    int px, py, pz, Px, Py, Pz;
    int nbrs[6];

    FlatGrid vec_prev, vec_cur, vec_new;
    FlatGrid abs_err_grid, rel_err_grid;

    cudaEvent_t ev_start, ev_stop;

    double t_constructor = 0;
    double t_init_aux = 0, t_init_data = 0, t_init_h2d = 0;
    double t_halo_pack = 0, t_halo_issue = 0, t_halo_wait = 0, t_halo_unpack = 0;
    double t_step_h2d = 0, t_kernel_launch = 0, t_kernel_exec = 0, t_step_d2h = 0;
    double t_error_cpu = 0, t_error_comm = 0, t_report_reduce = 0;
    double t_save = 0;
    double t_step_loop = 0, t_solve_total = 0;

    void make_out_dir() {
#ifdef _WIN32
        if (_mkdir(out_dir.c_str()) != 0 && errno != EEXIST) {
            std::cerr << "cannot create directory " << out_dir << "\n";
            std::exit(1);
        }
#else
        if (mkdir(out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
            std::cerr << "cannot create directory " << out_dir << "\n";
            std::exit(1);
        }
#endif
    }

    void init_flat_grid(FlatGrid& g) {
        g.alloc(lx, ly, lz, gx0, gy0, gz0);
    }
    void init_flat_grid_host(FlatGrid& g) {
        g.alloc_host(lx, ly, lz, gx0, gy0, gz0);
    }

    double analytical(double x, double y, double z, double t) const {
        return std::sin(2.0 * PI / LX * x) * std::sin(4.0 * PI / LY * y)
             * std::sin(6.0 * PI / LZ * z) * std::cos(AT * t);
    }

    void exchange_halos(FlatGrid& g) {
        double t0;

        const size_t face_x = (size_t)(ly + 2) * (lz + 2);
        const size_t face_y = (size_t)(lx + 2) * (lz + 2);
        const size_t face_z = (size_t)(lx + 2) * (ly + 2);

        std::vector<double> send_xm(face_x), send_xp(face_x);
        std::vector<double> recv_xm(face_x), recv_xp(face_x);
        std::vector<double> send_ym(face_y), send_yp(face_y);
        std::vector<double> recv_ym(face_y), recv_yp(face_y);
        std::vector<double> send_zm(face_z), send_zp(face_z);
        std::vector<double> recv_zm(face_z), recv_zp(face_z);

        t0 = wtime();
        std::copy_n(&g[g.idx(1, 0, 0)], face_x, send_xm.begin());
        std::copy_n(&g[g.idx(lx, 0, 0)], face_x, send_xp.begin());
        for (uint32_t i = 0; i < lx + 2; ++i) {
            std::copy_n(&g[g.idx(i, 1, 0)], lz + 2, send_ym.begin() + (size_t)i * (lz + 2));
            std::copy_n(&g[g.idx(i, ly, 0)], lz + 2, send_yp.begin() + (size_t)i * (lz + 2));
        }
        for (uint32_t i = 0; i < lx + 2; ++i)
            for (uint32_t j = 0; j < ly + 2; ++j) {
                send_zm[(size_t)i * (ly + 2) + j] = g[g.idx(i, j, 1)];
                send_zp[(size_t)i * (ly + 2) + j] = g[g.idx(i, j, lz)];
            }
        t_halo_pack += wtime() - t0;

        MPI_Request req[12];
        int r_idx = 0;
        t0 = wtime();
        MPI_Irecv(recv_xm.data(), (int)face_x, MPI_DOUBLE, nbrs[0], 1, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_xp.data(), (int)face_x, MPI_DOUBLE, nbrs[1], 0, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_ym.data(), (int)face_y, MPI_DOUBLE, nbrs[2], 3, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_yp.data(), (int)face_y, MPI_DOUBLE, nbrs[3], 2, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_zm.data(), (int)face_z, MPI_DOUBLE, nbrs[4], 5, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_zp.data(), (int)face_z, MPI_DOUBLE, nbrs[5], 4, cart_comm, &req[r_idx++]);
        MPI_Isend(send_xm.data(), (int)face_x, MPI_DOUBLE, nbrs[0], 0, cart_comm, &req[r_idx++]);
        MPI_Isend(send_xp.data(), (int)face_x, MPI_DOUBLE, nbrs[1], 1, cart_comm, &req[r_idx++]);
        MPI_Isend(send_ym.data(), (int)face_y, MPI_DOUBLE, nbrs[2], 2, cart_comm, &req[r_idx++]);
        MPI_Isend(send_yp.data(), (int)face_y, MPI_DOUBLE, nbrs[3], 3, cart_comm, &req[r_idx++]);
        MPI_Isend(send_zm.data(), (int)face_z, MPI_DOUBLE, nbrs[4], 4, cart_comm, &req[r_idx++]);
        MPI_Isend(send_zp.data(), (int)face_z, MPI_DOUBLE, nbrs[5], 5, cart_comm, &req[r_idx++]);
        t_halo_issue += wtime() - t0;

        t0 = wtime();
        MPI_Waitall(12, req, MPI_STATUSES_IGNORE);
        t_halo_wait += wtime() - t0;

        t0 = wtime();
        std::copy(recv_xm.begin(), recv_xm.end(), &g[g.idx(0, 0, 0)]);
        std::copy(recv_xp.begin(), recv_xp.end(), &g[g.idx(lx + 1, 0, 0)]);
        for (uint32_t i = 0; i < lx + 2; ++i) {
            std::copy(recv_ym.begin() + (size_t)i * (lz + 2),
                      recv_ym.begin() + (size_t)i * (lz + 2) + (lz + 2),
                      &g[g.idx(i, 0, 0)]);
            std::copy(recv_yp.begin() + (size_t)i * (lz + 2),
                      recv_yp.begin() + (size_t)i * (lz + 2) + (lz + 2),
                      &g[g.idx(i, ly + 1, 0)]);
        }
        for (uint32_t i = 0; i < lx + 2; ++i)
            for (uint32_t j = 0; j < ly + 2; ++j) {
                g[g.idx(i, j, 0)] = recv_zm[(size_t)i * (ly + 2) + j];
                g[g.idx(i, j, lz + 1)] = recv_zp[(size_t)i * (ly + 2) + j];
            }
        t_halo_unpack += wtime() - t0;
    }

    std::pair<double, double> compute_error_grids(const FlatGrid& g, double t_phys) {
        const double ct = std::cos(AT * t_phys);
        double local_abs = 0.0, local_rel = 0.0;
        double t0 = wtime();

        for (uint32_t i = 1; i <= lx; ++i)
            for (uint32_t j = 1; j <= ly; ++j)
                for (uint32_t k = 1; k <= lz; ++k) {
                    const double a = tab_x[gx0 + i - 1] * tab_y[gy0 + j - 1]
                                   * tab_z[gz0 + k - 1] * ct;
                    const double v = g[g.idx(i, j, k)];
                    const double e = std::fabs(v - a);
                    const double denom = std::fabs(a);
                    const double re = (denom > 1e-12) ? e / denom : 0.0;
                    if (write_errors) {
                        abs_err_grid[abs_err_grid.idx(i, j, k)] = e;
                        rel_err_grid[rel_err_grid.idx(i, j, k)] = re;
                    }
                    if (e > local_abs) local_abs = e;
                    if (re > local_rel) local_rel = re;
                }
        t_error_cpu += wtime() - t0;

        double global_abs = 0.0, global_rel = 0.0;
        t0 = wtime();
        MPI_Allreduce(&local_abs, &global_abs, 1, MPI_DOUBLE, MPI_MAX, cart_comm);
        MPI_Allreduce(&local_rel, &global_rel, 1, MPI_DOUBLE, MPI_MAX, cart_comm);
        t_error_comm += wtime() - t0;

        return std::make_pair(global_abs, global_rel);
    }

    void report(uint32_t layer, double t_phys, const FlatGrid& g,
                double step_time = -1.0, bool write_flag = false) {
        const std::pair<double, double> st = compute_error_grids(g, t_phys);

        double max_step_time = 0.0;
        double t0 = wtime();
        MPI_Reduce(&step_time, &max_step_time, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
        t_report_reduce += wtime() - t0;

        if (rank == 0) {
            std::cout << "layer t = " << layer << ", time = " << t_phys
                << ", max_err = " << st.first << ", max_rel_err = " << st.second
                << ", step_time = " << max_step_time << " s\n";
        }

        if (write_flag) {
            save_flat(abs_err_grid, out_dir + "/abs_error_" + std::to_string(layer));
            save_flat(rel_err_grid, out_dir + "/rel_error_" + std::to_string(layer));
        }
    }

    void step(FlatGrid& out, const FlatGrid& cur, const FlatGrid& prev, bool first_step) {
        double t0 = wtime();
        cur.sync_to_gpu();
        prev.sync_to_gpu();
        t_step_h2d += wtime() - t0;

        const double hx = LX / n;
        const double hy = LY / n;
        const double hz = LZ / n;
        const double hx2i = 1.0 / (hx * hx);
        const double hy2i = 1.0 / (hy * hy);
        const double hz2i = 1.0 / (hz * hz);
        const double k_lap = first_step ? 0.5 * tau * tau : tau * tau;
        const double k_cur = first_step ? 1.0 : 2.0;
        const double k_prev = first_step ? 0.0 : 1.0;

        t0 = wtime();
        dim3 block(32, 8, 2);
        dim3 grid(
            (lz + block.x - 1) / block.x,
            (ly + block.y - 1) / block.y,
            (lx + block.z - 1) / block.z
        );
        cudaEventRecord(ev_start);
        step_kernel_flat<<<grid, block>>>(
            out.d_data, cur.d_data, prev.d_data,
            (int)lx, (int)ly, (int)lz,
            hx2i, hy2i, hz2i, k_lap, k_cur, k_prev);
        cudaEventRecord(ev_stop);
        t_kernel_launch += wtime() - t0;

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "CUDA error in step: " << cudaGetErrorString(err) << "\n";
            MPI_Abort(cart_comm, 1);
        }

        cudaEventSynchronize(ev_stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        t_kernel_exec += ms / 1000.0;

        t0 = wtime();
        out.sync_from_gpu();
        t_step_d2h += wtime() - t0;
    }

    void save_flat(const FlatGrid& g, const std::string& fname) {
        if (g.lx == 0) return;
        double t0 = wtime();
        std::ostringstream ss;
        ss << fname << ".rank" << rank;
        std::ofstream out(ss.str(), std::ios::binary);
        out.write(reinterpret_cast<const char*>(&g.lx), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&g.ly), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&g.lz), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&g.gx0), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&g.gy0), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&g.gz0), sizeof(uint32_t));
        for (uint32_t i = 1; i <= g.lx; ++i)
            for (uint32_t j = 1; j <= g.ly; ++j)
                out.write(reinterpret_cast<const char*>(&g.data[g.idx(i, j, 1)]),
                          g.lz * sizeof(double));
        out.close();
        t_save += wtime() - t0;
    }
};

static std::string make_out_dir_name(int mpi_size, uint32_t n, double L, uint32_t K) {
    std::ostringstream ss;
    ss << "results_" << mpi_size << "_" << n << "_";
    if (std::fabs(L - PI) < 1e-6) ss << "pi";
    else ss << L;
    ss << "_" << K;
    return ss.str();
}

int main(int argc, char** argv) {
    double t_main_start = wtime();

    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED)
        std::cerr << "Warning: MPI does not provide MPI_THREAD_FUNNELED\n";

    std::cout << std::fixed << std::setprecision(9);

    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    if (dev_count > 0) cudaSetDevice(rank % dev_count);

    uint32_t n = 128, K = 20;
    double L = 1, T = 0.08;
    bool write_results = false;

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--write_results") { write_results = true; continue; }
        if (i + 1 >= argc) break;
        const char* val = argv[++i];
        if (key == "-n") { n = std::atoi(val); }
        else if (key == "-K") { K = std::atoi(val); }
        else if (key == "-L") { L = std::atof(val); }
        else if (key == "-T") { T = std::atof(val); }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const std::string out_dir = make_out_dir_name(size, n, L, K);

    {
        Solution s(n, L, L, L, T, K, out_dir, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        s.solve_forward(write_results);

        s.print_timings();
    }

    double t_before_fin = wtime();
    if (rank == 0) {
        std::cout << "\nMAIN TOTAL (before MPI_Finalize): "
                  << (t_before_fin - t_main_start) << " s\n";
    }

    MPI_Finalize();
    return 0;
}