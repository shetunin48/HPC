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
#include <omp.h>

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

struct Block {
    std::vector<double> data;
    uint32_t sx = 0, sy = 0, sz = 0;

    void alloc(uint32_t _sx, uint32_t _sy, uint32_t _sz) {
        sx = _sx; sy = _sy; sz = _sz;
        data.assign((size_t)sx * sy * sz, 0.0);
    }
    inline size_t idx(uint32_t i, uint32_t j, uint32_t k) const {
        return ((size_t)i * sy + j) * sz + k;
    }
    inline double& operator[](size_t n) { return data[n]; }
    inline double  operator[](size_t n) const { return data[n]; }

    int write_to(std::ostream& out) const {
        out.write(reinterpret_cast<const char*>(&sx), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&sy), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&sz), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
        return 0;
    }
};

using BlockGrid = std::vector<std::vector<std::vector<Block>>>;

class Solution {
public:
    Solution(uint32_t gx, uint32_t gy, uint32_t gz,
        double Lx_, double Ly_, double Lz_, double T_,
        uint32_t nbx, uint32_t nby, uint32_t nbz, uint32_t K_,
        const std::string& out_dir_, MPI_Comm comm)
        : grid_size_x(gx), grid_size_y(gy), grid_size_z(gz),
        n_block_x(nbx), n_block_y(nby), n_block_z(nbz),
        block_size_x(gx / nbx), block_size_y(gy / nby), block_size_z(gz / nbz),
        K(K_), LX(Lx_), LY(Ly_), LZ(Lz_), T(T_), tau(T_ / K_), out_dir(out_dir_), comm(comm)
    {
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

        local_nbx = n_block_x / Px + (px < n_block_x % Px ? 1 : 0);
        local_nby = n_block_y / Py + (py < n_block_y % Py ? 1 : 0);
        local_nbz = n_block_z / Pz + (pz < n_block_z % Pz ? 1 : 0);

        bx_start = px * (n_block_x / Px) + std::min((int)px, (int)(n_block_x % Px));
        by_start = py * (n_block_y / Py) + std::min((int)py, (int)(n_block_y % Py));
        bz_start = pz * (n_block_z / Pz) + std::min((int)pz, (int)(n_block_z % Pz));

        init_local_grid(vec_prev);
        init_local_grid(vec_cur);
        init_local_grid(vec_new);

        const double hx = LX / grid_size_x;
        const double hy = LY / grid_size_y;
        const double hz = LZ / grid_size_z;
        tab_x.resize(grid_size_x);
        tab_y.resize(grid_size_y);
        tab_z.resize(grid_size_z);
        for (uint32_t i = 0; i < grid_size_x; ++i) tab_x[i] = std::sin(2.0 * PI / LX * (i * hx));
        for (uint32_t j = 0; j < grid_size_y; ++j) tab_y[j] = std::sin(4.0 * PI / LY * (j * hy));
        for (uint32_t k = 0; k < grid_size_z; ++k) tab_z[k] = std::sin(6.0 * PI / LZ * (k * hz));
    }

    void solve_forward(bool write_flag = false) {
        const double hx = LX / grid_size_x;
        const double hy = LY / grid_size_y;
        const double hz = LZ / grid_size_z;

        write_errors = write_flag;
        if (write_flag) {
            if (rank == 0) make_out_dir();
            MPI_Barrier(cart_comm);
            init_local_grid(abs_err_grid);
            init_local_grid(rel_err_grid);
        }

        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    Block& b = vec_prev[bx][by][bz];
                    const uint32_t ox = gx0(bx_start + bx - 1);
                    const uint32_t oy = gy0(by_start + by - 1);
                    const uint32_t oz = gz0(bz_start + bz - 1);
#pragma omp parallel for collapse(3)
                    for (uint32_t i = 0; i < b.sx; ++i) {
                        for (uint32_t j = 0; j < b.sy; ++j) {
                            for (uint32_t k = 0; k < b.sz; ++k) {
                                b[b.idx(i, j, k)] = analytical((ox + i) * hx, (oy + j) * hy, (oz + k) * hz, 0.0);
                            }
                        }
                    }
                }
            }
        }

        exchange_halos(vec_prev);

        step(vec_cur, vec_prev, vec_prev, true);
        report(1, tau, vec_cur, -1.0, write_flag);
        if (write_flag) save_block_grid(vec_cur, (out_dir + "/out_1.bin").c_str());

        double total_time = 0;
        for (uint32_t t = 1; t < K; ++t) {
            const double t0 = wtime();

            exchange_halos(vec_cur);
            step(vec_new, vec_cur, vec_prev, false);

            const double step_time = wtime() - t0;

            total_time += step_time;
            std::swap(vec_prev, vec_cur);
            std::swap(vec_cur, vec_new);

            if (write_flag) save_block_grid(vec_cur, (out_dir + "/out_" + std::to_string(t + 1) + ".bin").c_str());
            report(t + 1, (double)(t + 1) * tau, vec_cur, step_time, write_flag);
        }

        if (rank == 0) std::cout << "\nTOTAL COMPUTATION TIME: " << total_time << " s\n";
    }

private:
    uint32_t grid_size_x, grid_size_y, grid_size_z;
    uint32_t n_block_x, n_block_y, n_block_z;
    uint32_t block_size_x, block_size_y, block_size_z;
    uint32_t K;
    double LX, LY, LZ, T, tau, AT;
    std::string out_dir;
    bool write_errors = false;
    std::vector<double> tab_x, tab_y, tab_z;

    MPI_Comm comm, cart_comm;
    int rank, size;
    int px, py, pz, Px, Py, Pz;
    int nbrs[6];
    int local_nbx, local_nby, local_nbz;
    int bx_start, by_start, bz_start;

    BlockGrid vec_prev, vec_cur, vec_new;
    BlockGrid abs_err_grid, rel_err_grid;

    uint32_t bsx(int b) { return block_size_x + (b == 0 ? grid_size_x % n_block_x : 0); }
    uint32_t bsy(int b) { return block_size_y + (b == 0 ? grid_size_y % n_block_y : 0); }
    uint32_t bsz(int b) { return block_size_z + (b == 0 ? grid_size_z % n_block_z : 0); }

    uint32_t gx0(int b) { return b * block_size_x + (b > 0 ? grid_size_x % n_block_x : 0); }
    uint32_t gy0(int b) { return b * block_size_y + (b > 0 ? grid_size_y % n_block_y : 0); }
    uint32_t gz0(int b) { return b * block_size_z + (b > 0 ? grid_size_z % n_block_z : 0); }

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

    void init_local_grid(BlockGrid& g) {
        g.assign(local_nbx + 2, std::vector<std::vector<Block>>(local_nby + 2, std::vector<Block>(local_nbz + 2)));
        for (int bx = 0; bx < local_nbx + 2; ++bx) {
            for (int by = 0; by < local_nby + 2; ++by) {
                for (int bz = 0; bz < local_nbz + 2; ++bz) {
                    int g_bx = (bx_start + bx - 1 + n_block_x) % n_block_x;
                    int g_by = (by_start + by - 1 + n_block_y) % n_block_y;
                    int g_bz = (bz_start + bz - 1 + n_block_z) % n_block_z;
                    g[bx][by][bz].alloc(bsx(g_bx), bsy(g_by), bsz(g_bz));
                }
            }
        }
    }

    double analytical(double x, double y, double z, double t) const {
        return std::sin(2.0 * PI / LX * x) * std::sin(4.0 * PI / LY * y) * std::sin(6.0 * PI / LZ * z) * std::cos(AT * t);
    }

    void exchange_halos(BlockGrid& g) {
        int sz_xm = 0, sz_xp = 0, sz_ym = 0, sz_yp = 0, sz_zm = 0, sz_zp = 0;

        for (int by = 1; by <= local_nby; ++by) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                sz_xm += g[1][by][bz].sy * g[1][by][bz].sz;
                sz_xp += g[local_nbx][by][bz].sy * g[local_nbx][by][bz].sz;
            }
        }
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                sz_ym += g[bx][1][bz].sx * g[bx][1][bz].sz;
                sz_yp += g[bx][local_nby][bz].sx * g[bx][local_nby][bz].sz;
            }
        }
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                sz_zm += g[bx][by][1].sx * g[bx][by][1].sy;
                sz_zp += g[bx][by][local_nbz].sx * g[bx][by][local_nbz].sy;
            }
        }

        std::vector<double> send_xm(sz_xm), send_xp(sz_xp), send_ym(sz_ym), send_yp(sz_yp), send_zm(sz_zm), send_zp(sz_zp);
        std::vector<double> recv_xm(sz_xm), recv_xp(sz_xp), recv_ym(sz_ym), recv_yp(sz_yp), recv_zm(sz_zm), recv_zp(sz_zp);

        const int nyz = local_nby * local_nbz;
        const int nxz = local_nbx * local_nbz;
        const int nxy = local_nbx * local_nby;
        std::vector<int> off_xm(nyz), off_xp(nyz), off_ym(nxz), off_yp(nxz), off_zm(nxy), off_zp(nxy);

        {
            int o = 0; int n = 0;
            for (int by = 1; by <= local_nby; ++by)
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    off_xm[n++] = o;
                    o += g[1][by][bz].sy * g[1][by][bz].sz;
                }
        }
        {
            int o = 0; int n = 0;
            for (int by = 1; by <= local_nby; ++by)
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    off_xp[n++] = o;
                    o += g[local_nbx][by][bz].sy * g[local_nbx][by][bz].sz;
                }
        }
        {
            int o = 0; int n = 0;
            for (int bx = 1; bx <= local_nbx; ++bx)
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    off_ym[n++] = o;
                    o += g[bx][1][bz].sx * g[bx][1][bz].sz;
                }
        }
        {
            int o = 0; int n = 0;
            for (int bx = 1; bx <= local_nbx; ++bx)
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    off_yp[n++] = o;
                    o += g[bx][local_nby][bz].sx * g[bx][local_nby][bz].sz;
                }
        }
        {
            int o = 0; int n = 0;
            for (int bx = 1; bx <= local_nbx; ++bx)
                for (int by = 1; by <= local_nby; ++by) {
                    off_zm[n++] = o;
                    o += g[bx][by][1].sx * g[bx][by][1].sy;
                }
        }
        {
            int o = 0; int n = 0;
            for (int bx = 1; bx <= local_nbx; ++bx)
                for (int by = 1; by <= local_nby; ++by) {
                    off_zp[n++] = o;
                    o += g[bx][by][local_nbz].sx * g[bx][by][local_nbz].sy;
                }
        }

#pragma omp parallel for collapse(2)
        for (int by = 1; by <= local_nby; ++by) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[1][by][bz];
                int cs = b.sy * b.sz;
                int off = off_xm[(by - 1) * local_nbz + (bz - 1)];
                std::copy_n(&b[b.idx(0, 0, 0)], cs, send_xm.begin() + off);
            }
        }
#pragma omp parallel for collapse(2)
        for (int by = 1; by <= local_nby; ++by) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[local_nbx][by][bz];
                int cs = b.sy * b.sz;
                int off = off_xp[(by - 1) * local_nbz + (bz - 1)];
                std::copy_n(&b[b.idx(b.sx - 1, 0, 0)], cs, send_xp.begin() + off);
            }
        }
#pragma omp parallel for collapse(2) schedule(static)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[bx][1][bz];
                int off = off_ym[(bx - 1) * local_nbz + (bz - 1)];
                for (int i = 0; i < (int)b.sx; ++i) {
                    std::copy_n(&b[b.idx(i, 0, 0)], b.sz, send_ym.begin() + off);
                    off += b.sz;
                }
            }
        }
#pragma omp parallel for collapse(2)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[bx][local_nby][bz];
                int off = off_yp[(bx - 1) * local_nbz + (bz - 1)];
                for (int i = 0; i < (int)b.sx; ++i) {
                    std::copy_n(&b[b.idx(i, b.sy - 1, 0)], b.sz, send_yp.begin() + off);
                    off += b.sz;
                }
            }
        }
#pragma omp parallel for collapse(2)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                Block& b = g[bx][by][1];
                int off = off_zm[(bx - 1) * local_nby + (by - 1)];
                for (int i = 0; i < (int)b.sx; ++i)
                    for (int j = 0; j < (int)b.sy; ++j)
                        send_zm[off++] = b[b.idx(i, j, 0)];
            }
        }
#pragma omp parallel for collapse(2)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                Block& b = g[bx][by][local_nbz];
                int off = off_zp[(bx - 1) * local_nby + (by - 1)];
                for (int i = 0; i < (int)b.sx; ++i)
                    for (int j = 0; j < (int)b.sy; ++j)
                        send_zp[off++] = b[b.idx(i, j, b.sz - 1)];
            }
        }

        MPI_Request req[12];
        int r_idx = 0;

        MPI_Irecv(recv_xm.data(), sz_xm, MPI_DOUBLE, nbrs[0], 1, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_xp.data(), sz_xp, MPI_DOUBLE, nbrs[1], 0, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_ym.data(), sz_ym, MPI_DOUBLE, nbrs[2], 3, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_yp.data(), sz_yp, MPI_DOUBLE, nbrs[3], 2, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_zm.data(), sz_zm, MPI_DOUBLE, nbrs[4], 5, cart_comm, &req[r_idx++]);
        MPI_Irecv(recv_zp.data(), sz_zp, MPI_DOUBLE, nbrs[5], 4, cart_comm, &req[r_idx++]);

        MPI_Isend(send_xm.data(), sz_xm, MPI_DOUBLE, nbrs[0], 0, cart_comm, &req[r_idx++]);
        MPI_Isend(send_xp.data(), sz_xp, MPI_DOUBLE, nbrs[1], 1, cart_comm, &req[r_idx++]);
        MPI_Isend(send_ym.data(), sz_ym, MPI_DOUBLE, nbrs[2], 2, cart_comm, &req[r_idx++]);
        MPI_Isend(send_yp.data(), sz_yp, MPI_DOUBLE, nbrs[3], 3, cart_comm, &req[r_idx++]);
        MPI_Isend(send_zm.data(), sz_zm, MPI_DOUBLE, nbrs[4], 4, cart_comm, &req[r_idx++]);
        MPI_Isend(send_zp.data(), sz_zp, MPI_DOUBLE, nbrs[5], 5, cart_comm, &req[r_idx++]);

        MPI_Waitall(12, req, MPI_STATUSES_IGNORE);

#pragma omp parallel for collapse(2)
        for (int by = 1; by <= local_nby; ++by) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[0][by][bz];
                int cr = b.sy * b.sz;
                int off = off_xm[(by - 1) * local_nbz + (bz - 1)];
                std::copy(recv_xm.begin() + off, recv_xm.begin() + off + cr, &b[b.idx(b.sx - 1, 0, 0)]);
            }
        }
#pragma omp parallel for collapse(2)
        for (int by = 1; by <= local_nby; ++by) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[local_nbx + 1][by][bz];
                int cr = b.sy * b.sz;
                int off = off_xp[(by - 1) * local_nbz + (bz - 1)];
                std::copy(recv_xp.begin() + off, recv_xp.begin() + off + cr, &b[b.idx(0, 0, 0)]);
            }
        }
#pragma omp parallel for collapse(2)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[bx][0][bz];
                int off = off_ym[(bx - 1) * local_nbz + (bz - 1)];
                for (int i = 0; i < (int)b.sx; ++i) {
                    std::copy(recv_ym.begin() + off, recv_ym.begin() + off + b.sz, &b[b.idx(i, b.sy - 1, 0)]);
                    off += b.sz;
                }
            }
        }
#pragma omp parallel for collapse(2)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int bz = 1; bz <= local_nbz; ++bz) {
                Block& b = g[bx][local_nby + 1][bz];
                int off = off_yp[(bx - 1) * local_nbz + (bz - 1)];
                for (int i = 0; i < (int)b.sx; ++i) {
                    std::copy(recv_yp.begin() + off, recv_yp.begin() + off + b.sz, &b[b.idx(i, 0, 0)]);
                    off += b.sz;
                }
            }
        }
#pragma omp parallel for collapse(2)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                Block& b = g[bx][by][0];
                int off = off_zm[(bx - 1) * local_nby + (by - 1)];
                for (int i = 0; i < (int)b.sx; ++i)
                    for (int j = 0; j < (int)b.sy; ++j)
                        b[b.idx(i, j, b.sz - 1)] = recv_zm[off++];
            }
        }
#pragma omp parallel for collapse(2)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                Block& b = g[bx][by][local_nbz + 1];
                int off = off_zp[(bx - 1) * local_nby + (by - 1)];
                for (int i = 0; i < (int)b.sx; ++i)
                    for (int j = 0; j < (int)b.sy; ++j)
                        b[b.idx(i, j, 0)] = recv_zp[off++];
            }
        }
    }

    std::pair<double, double> compute_error_grids(const BlockGrid& g, double t_phys) {
        const double ct = std::cos(AT * t_phys);
        double local_abs = 0.0, local_rel = 0.0;

#pragma omp parallel for collapse(3) reduction(max:local_abs, local_rel)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    const Block& b = g[bx][by][bz];
                    Block* ea = write_errors ? &abs_err_grid[bx][by][bz] : nullptr;
                    Block* er = write_errors ? &rel_err_grid[bx][by][bz] : nullptr;
                    const uint32_t ox = gx0(bx_start + bx - 1);
                    const uint32_t oy = gy0(by_start + by - 1);
                    const uint32_t oz = gz0(bz_start + bz - 1);

                    for (uint32_t i = 0; i < b.sx; ++i) {
                        for (uint32_t j = 0; j < b.sy; ++j) {
                            for (uint32_t k = 0; k < b.sz; ++k) {
                                const double a = tab_x[ox + i] * tab_y[oy + j] * tab_z[oz + k] * ct;
                                const double e = std::fabs(b[b.idx(i, j, k)] - a);
                                const double denom = std::fabs(a);
                                const double re = (denom > 1e-12) ? e / denom : 0.0;

                                if (ea) { (*ea)[ea->idx(i, j, k)] = e; (*er)[er->idx(i, j, k)] = re; }
                                if (e > local_abs)  local_abs = e;
                                if (re > local_rel) local_rel = re;
                            }
                        }
                    }
                }
            }
        }

        double global_abs = 0.0, global_rel = 0.0;
        MPI_Allreduce(&local_abs, &global_abs, 1, MPI_DOUBLE, MPI_MAX, cart_comm);
        MPI_Allreduce(&local_rel, &global_rel, 1, MPI_DOUBLE, MPI_MAX, cart_comm);
        return std::make_pair(global_abs, global_rel);
    }

    void report(uint32_t layer, double t_phys, const BlockGrid& g, double step_time = -1.0, bool write_flag = false) {
        const std::pair<double, double> st = compute_error_grids(g, t_phys);
        double max_step_time = 0.0;
        MPI_Reduce(&step_time, &max_step_time, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

        if (rank == 0) {
            std::cout << "layer t = " << layer << ", time = " << t_phys
                << ", max_err = " << st.first << ", max_rel_err = " << st.second
                << ", step_time = " << max_step_time << " s\n";
        }

        if (write_flag) {
            save_block_grid(abs_err_grid, (out_dir + "/abs_error_" + std::to_string(layer) + ".bin").c_str());
            save_block_grid(rel_err_grid, (out_dir + "/rel_error_" + std::to_string(layer) + ".bin").c_str());
        }
    }

    void step(BlockGrid& out, const BlockGrid& cur, const BlockGrid& prev, bool first_step) {
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    compute_step(out[bx][by][bz], cur[bx][by][bz], prev[bx][by][bz],
                        cur[bx - 1][by][bz], cur[bx + 1][by][bz],
                        cur[bx][by - 1][bz], cur[bx][by + 1][bz],
                        cur[bx][by][bz - 1], cur[bx][by][bz + 1],
                        first_step);
                }
            }
        }
    }

    void compute_step(Block& out, const Block& cur, const Block& prev,
        const Block& xm, const Block& xp, const Block& ym, const Block& yp,
        const Block& zm, const Block& zp, bool first_step)
    {
        const int sx = (int)cur.sx, sy = (int)cur.sy, sz = (int)cur.sz;
        const double hx = LX / grid_size_x, hy = LY / grid_size_y, hz = LZ / grid_size_z;
        const double hx2i = 1.0 / (hx * hx), hy2i = 1.0 / (hy * hy), hz2i = 1.0 / (hz * hz);
        const double k_lap = first_step ? 0.5 * tau * tau : tau * tau;
        const double k_cur = first_step ? 1.0 : 2.0;
        const double k_prev = first_step ? 0.0 : 1.0;

#pragma omp parallel for collapse(3)
        for (int i = 0; i < sx; ++i) {
            for (int j = 0; j < sy; ++j) {
                for (int k = 0; k < sz; ++k) {
                    const double c = cur[cur.idx(i, j, k)];
                    const double cxm = (i > 0) ? cur[cur.idx(i - 1, j, k)] : xm[xm.idx(xm.sx - 1, j, k)];
                    const double cxp = (i + 1 < sx) ? cur[cur.idx(i + 1, j, k)] : xp[xp.idx(0, j, k)];
                    const double cym = (j > 0) ? cur[cur.idx(i, j - 1, k)] : ym[ym.idx(i, ym.sy - 1, k)];
                    const double cyp = (j + 1 < sy) ? cur[cur.idx(i, j + 1, k)] : yp[yp.idx(i, 0, k)];
                    const double czm = (k > 0) ? cur[cur.idx(i, j, k - 1)] : zm[zm.idx(i, j, zm.sz - 1)];
                    const double czp = (k + 1 < sz) ? cur[cur.idx(i, j, k + 1)] : zp[zp.idx(i, j, 0)];

                    const double lap = (cxm - 2.0 * c + cxp) * hx2i
                        + (cym - 2.0 * c + cyp) * hy2i
                        + (czm - 2.0 * c + czp) * hz2i;
                    out[out.idx(i, j, k)] = k_cur * c - k_prev * prev[prev.idx(i, j, k)] + k_lap * lap;
                }
            }
        }
    }

    void save_block_grid(const BlockGrid& bg, const char* filename) {
        size_t total = 0;
        std::vector<size_t> offs((size_t)local_nbx * local_nby * local_nbz + 1);
        offs[0] = 0;
        size_t nb = 0;
        for (int bx = 1; bx <= local_nbx; ++bx)
            for (int by = 1; by <= local_nby; ++by)
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    offs[nb + 1] = offs[nb] + bg[bx][by][bz].data.size();
                    ++nb;
                }
        total = offs[nb];

        std::vector<double> flat_data(total);

#pragma omp parallel for collapse(3)
        for (int bx = 1; bx <= local_nbx; ++bx) {
            for (int by = 1; by <= local_nby; ++by) {
                for (int bz = 1; bz <= local_nbz; ++bz) {
                    const Block& b = bg[bx][by][bz];
                    size_t n = ((size_t)(bx - 1) * local_nby + (by - 1)) * local_nbz + (bz - 1);
                    std::copy(b.data.begin(), b.data.end(), flat_data.begin() + offs[n]);
                }
            }
        }

        if (rank == 0) {
            BlockGrid full_grid;
            full_grid.assign(n_block_x, std::vector<std::vector<Block>>(n_block_y, std::vector<Block>(n_block_z)));
            for (uint32_t bx = 0; bx < n_block_x; ++bx)
                for (uint32_t by = 0; by < n_block_y; ++by)
                    for (uint32_t bz = 0; bz < n_block_z; ++bz)
                        full_grid[bx][by][bz].alloc(bsx(bx), bsy(by), bsz(bz));

            int offset = 0;
            for (int bx = 1; bx <= local_nbx; ++bx) {
                for (int by = 1; by <= local_nby; ++by) {
                    for (int bz = 1; bz <= local_nbz; ++bz) {
                        Block& b = full_grid[bx_start + bx - 1][by_start + by - 1][bz_start + bz - 1];
                        std::copy(flat_data.begin() + offset, flat_data.begin() + offset + b.data.size(), b.data.begin());
                        offset += b.data.size();
                    }
                }
            }

            for (int r = 1; r < size; ++r) {
                int count;
                MPI_Recv(&count, 1, MPI_INT, r, 0, cart_comm, MPI_STATUS_IGNORE);
                std::vector<double> recv_buf(count);
                MPI_Recv(recv_buf.data(), count, MPI_DOUBLE, r, 1, cart_comm, MPI_STATUS_IGNORE);

                int r_coords[3];
                MPI_Cart_coords(cart_comm, r, 3, r_coords);
                int r_start_x = r_coords[0] * (n_block_x / Px) + std::min(r_coords[0], (int)(n_block_x % Px));
                int r_start_y = r_coords[1] * (n_block_y / Py) + std::min(r_coords[1], (int)(n_block_y % Py));
                int r_start_z = r_coords[2] * (n_block_z / Pz) + std::min(r_coords[2], (int)(n_block_z % Pz));
                int r_nbx = n_block_x / Px + (r_coords[0] < n_block_x % Px ? 1 : 0);
                int r_nby = n_block_y / Py + (r_coords[1] < n_block_y % Py ? 1 : 0);
                int r_nbz = n_block_z / Pz + (r_coords[2] < n_block_z % Pz ? 1 : 0);

                int r_offset = 0;
                for (int bx = 0; bx < r_nbx; ++bx) {
                    for (int by = 0; by < r_nby; ++by) {
                        for (int bz = 0; bz < r_nbz; ++bz) {
                            Block& b = full_grid[r_start_x + bx][r_start_y + by][r_start_z + bz];
                            std::copy(recv_buf.begin() + r_offset, recv_buf.begin() + r_offset + b.data.size(), b.data.begin());
                            r_offset += b.data.size();
                        }
                    }
                }
            }

            std::ofstream out(filename, std::ios::binary);
            for (uint32_t bx = 0; bx < n_block_x; ++bx)
                for (uint32_t by = 0; by < n_block_y; ++by)
                    for (uint32_t bz = 0; bz < n_block_z; ++bz)
                        full_grid[bx][by][bz].write_to(out);
            out.close();
        }
        else {
            int count = (int)flat_data.size();
            MPI_Send(&count, 1, MPI_INT, 0, 0, cart_comm);
            MPI_Send(flat_data.data(), count, MPI_DOUBLE, 0, 1, cart_comm);
        }
    }
};

static std::string make_out_dir_name(int mpi_size, uint32_t n, double L, uint32_t nb, uint32_t K) {
    std::ostringstream ss;
    ss << "results_" << mpi_size << "_" << n << "_";
    if (std::fabs(L - PI) < 1e-6) ss << "pi";
    else ss << L;
    ss << "_" << nb << "_" << K;
    return ss.str();
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "Warning: MPI does not provide MPI_THREAD_FUNNELED\n";
    }

    std::cout << std::fixed << std::setprecision(9);

    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    uint32_t n = 128, nb = 2, K = 20;
    double L = 1, T = 0.08;
    bool write_results = false;

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--write_results") { write_results = true; continue; }
        if (i + 1 >= argc) break;
        const char* val = argv[++i];
        if (key == "-n") { n = std::atoi(val); }
        else if (key == "-nb") { nb = std::atoi(val); }
        else if (key == "-K") { K = std::atoi(val); }
        else if (key == "-L") { L = std::atof(val); }
        else if (key == "-T") { T = std::atof(val); }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const std::string out_dir = make_out_dir_name(size, n, L, nb, K);
    const double t0 = wtime();

    Solution s(n, n, n, L, L, L, T, nb, nb, nb, K, out_dir, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    s.solve_forward(write_results);

    if (rank == 0) {
        std::cout << "REAL TIME: " << (wtime() - t0) << " s\n";
        fflush(stdout);
    }

    MPI_Finalize();
    return 0;
}