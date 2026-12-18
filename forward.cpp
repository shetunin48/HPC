#include <chrono>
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


const double PI = 3.141592653589793238463;

static double wtime() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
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
        out.write(reinterpret_cast<const char*>(data.data()),
            data.size() * sizeof(double));
        return 0;
    }
};

using BlockGrid = std::vector<std::vector<std::vector<Block>>>;

class Solution {
public:
    Solution(uint32_t gx, uint32_t gy, uint32_t gz,
        double Lx_, double Ly_, double Lz_, double T_,
        uint32_t nbx, uint32_t nby, uint32_t nbz, uint32_t K_,
        const std::string& out_dir_)
        : grid_size_x(gx), grid_size_y(gy), grid_size_z(gz),
        n_block_x(nbx), n_block_y(nby), n_block_z(nbz),
        block_size_x(gx / nbx), block_size_y(gy / nby), block_size_z(gz / nbz),
        K(K_), LX(Lx_), LY(Ly_), LZ(Lz_), T(T_), tau(T_ / K_), out_dir(out_dir_)
    {
        AT = PI * std::sqrt(4.0 / (LX * LX) + 16.0 / (LY * LY) + 36.0 / (LZ * LZ));
        init_grid(vec_prev);
        init_grid(vec_cur);
        init_grid(vec_new);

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
        const int nbx = (int)n_block_x, nby = (int)n_block_y, nbz = (int)n_block_z;

        write_errors = write_flag;
        if (write_flag) {
            make_out_dir();
            init_grid(abs_err_grid);
            init_grid(rel_err_grid);
        }

        for (int bx = 0; bx < nbx; ++bx) {
            for (int by = 0; by < nby; ++by) {
                for (int bz = 0; bz < nbz; ++bz) {
                    Block& b = vec_prev[bx][by][bz];
                    const uint32_t ox = gx0(bx), oy = gy0(by), oz = gz0(bz);
                    for (uint32_t i = 0; i < b.sx; ++i) {
                        for (uint32_t j = 0; j < b.sy; ++j) {
                            for (uint32_t k = 0; k < b.sz; ++k) {
                                b[b.idx(i, j, k)] =
                                    analytical((ox + i) * hx, (oy + j) * hy, (oz + k) * hz, 0.0);
                            }
                        }
                    }
                }
            }
        }

        step(vec_cur, vec_prev, vec_prev, true);
        report(1, tau, vec_cur, -1.0, write_flag);
        if (write_flag) {
            save_block_grid(vec_cur, (out_dir + "/out_1.bin").c_str());
        }

        double total_time = 0;
        for (uint32_t t = 1; t < K; ++t) {
            const double t0 = wtime();
            step(vec_new, vec_cur, vec_prev, false);
            const double step_time = wtime() - t0;

            total_time += step_time;
            std::swap(vec_prev, vec_cur);
            std::swap(vec_cur, vec_new);

            if (write_flag) {
                save_block_grid(vec_cur, (out_dir + "/out_" + std::to_string(t + 1) + ".bin").c_str());
            }
            report(t + 1, (double)(t + 1) * tau, vec_cur, step_time, write_flag);
        }

        std::cout << "\nTOTAL COMPUTATION TIME: " << total_time << " s\n";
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

    BlockGrid vec_prev, vec_cur, vec_new;
    BlockGrid abs_err_grid, rel_err_grid;

    uint32_t bsx(int b) { return block_size_x + (b == 0 ? grid_size_x % n_block_x : 0); }
    uint32_t bsy(int b) { return block_size_y + (b == 0 ? grid_size_y % n_block_y : 0); }
    uint32_t bsz(int b) { return block_size_z + (b == 0 ? grid_size_z % n_block_z : 0); }

    uint32_t gx0(int b) { return b * block_size_x + (b > 0 ? grid_size_x % n_block_x : 0); }
    uint32_t gy0(int b) { return b * block_size_y + (b > 0 ? grid_size_y % n_block_y : 0); }
    uint32_t gz0(int b) { return b * block_size_z + (b > 0 ? grid_size_z % n_block_z : 0); }

    void make_out_dir() {
        if (mkdir(out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
            std::cerr << "cannot create directory " << out_dir << "\n";
            std::exit(1);
        }
    }
    /*
    void make_out_dir() {
        if (_mkdir(out_dir.c_str()) != 0 && errno != EEXIST) {
            std::cerr << "cannot create directory " << out_dir << "\n";
            std::exit(1);
        }
    }
    */

    void save_block_grid(const BlockGrid& bg, const char* filename) {
        std::ofstream out(filename, std::ios::binary);
        const int nbx = (int)n_block_x, nby = (int)n_block_y, nbz = (int)n_block_z;
        for (int bx = 0; bx < nbx; ++bx) {
            for (int by = 0; by < nby; ++by) {
                for (int bz = 0; bz < nbz; ++bz) {
                    bg[bx][by][bz].write_to(out);
                }
            }
        }
        out.close();
    }

    void init_grid(BlockGrid& g) {
        g.assign(n_block_x, std::vector<std::vector<Block>>(n_block_y, std::vector<Block>(n_block_z)));
        for (uint32_t bx = 0; bx < n_block_x; ++bx) {
            for (uint32_t by = 0; by < n_block_y; ++by) {
                for (uint32_t bz = 0; bz < n_block_z; ++bz) {
                    g[bx][by][bz].alloc(bsx(bx), bsy(by), bsz(bz));
                }
            }
        }
    }

    static int wrap(int b, int n) {
        if (b < 0)  return b + n;
        if (b >= n) return b - n;
        return b;
    }

    const Block& neighbor(const BlockGrid& g, int bx, int by, int bz) {
        return g[wrap(bx, (int)n_block_x)][wrap(by, (int)n_block_y)][wrap(bz, (int)n_block_z)];
    }

    double analytical(double x, double y, double z, double t) const {
        return std::sin(2.0 * PI / LX * x)
            * std::sin(4.0 * PI / LY * y)
            * std::sin(6.0 * PI / LZ * z)
            * std::cos(AT * t);
    }

    std::pair<double, double> compute_error_grids(const BlockGrid& g, double t_phys) {
        const double ct = std::cos(AT * t_phys);
        const int nbx = (int)n_block_x, nby = (int)n_block_y, nbz = (int)n_block_z;

        std::vector<double> be_abs((size_t)nbx * nby * nbz, 0.0);
        std::vector<double> be_rel((size_t)nbx * nby * nbz, 0.0);

        for (int bx = 0; bx < nbx; ++bx) {
            for (int by = 0; by < nby; ++by) {
                for (int bz = 0; bz < nbz; ++bz) {
                    const Block& b = g[bx][by][bz];
                    Block* ea = write_errors ? &abs_err_grid[bx][by][bz] : nullptr;
                    Block* er = write_errors ? &rel_err_grid[bx][by][bz] : nullptr;
                    const uint32_t ox = gx0(bx), oy = gy0(by), oz = gz0(bz);
                    double local_abs = 0.0;
                    double local_rel = 0.0;

                    for (uint32_t i = 0; i < b.sx; ++i) {
                        for (uint32_t j = 0; j < b.sy; ++j) {
                            for (uint32_t k = 0; k < b.sz; ++k) {
                                const double a = tab_x[ox + i] * tab_y[oy + j] * tab_z[oz + k] * ct;
                                const double e = std::fabs(b[b.idx(i, j, k)] - a);
                                const double denom = std::fabs(a);
                                const double re = (denom > 1e-12) ? e / denom : 0.0;

                                if (ea) {
                                    (*ea)[ea->idx(i, j, k)] = e;
                                    (*er)[er->idx(i, j, k)] = re;
                                }

                                if (e > local_abs)  local_abs = e;
                                if (re > local_rel) local_rel = re;
                            }
                        }
                    }
                    be_abs[((size_t)bx * nby + by) * nbz + bz] = local_abs;
                    be_rel[((size_t)bx * nby + by) * nbz + bz] = local_rel;
                }
            }
        }

        double max_abs = 0.0;
        double max_rel = 0.0;
        for (size_t n = 0; n < be_abs.size(); ++n) {
            if (be_abs[n] > max_abs) max_abs = be_abs[n];
            if (be_rel[n] > max_rel) max_rel = be_rel[n];
        }
        return std::make_pair(max_abs, max_rel);
    }

    void report(uint32_t layer, double t_phys, const BlockGrid& g,
        double step_time = -1.0, bool write_flag = false) {
        const std::pair<double, double> st = compute_error_grids(g, t_phys);

        std::cout << "layer t = " << layer
            << ", time = " << t_phys
            << ", max_err = " << st.first
            << ", max_rel_err = " << st.second
            << ", step_time = " << step_time << " s\n";

        if (write_flag) {
            save_block_grid(abs_err_grid, (out_dir + "/abs_error_" + std::to_string(layer) + ".bin").c_str());
            save_block_grid(rel_err_grid, (out_dir + "/rel_error_" + std::to_string(layer) + ".bin").c_str());
        }
    }

    void step(BlockGrid& out, const BlockGrid& cur, const BlockGrid& prev, bool first_step) {
        const int nbx = (int)n_block_x, nby = (int)n_block_y, nbz = (int)n_block_z;

        for (int bx = 0; bx < nbx; ++bx) {
            for (int by = 0; by < nby; ++by) {
                for (int bz = 0; bz < nbz; ++bz) {
                    compute_step(out[bx][by][bz], cur[bx][by][bz], prev[bx][by][bz],
                        neighbor(cur, bx - 1, by, bz), neighbor(cur, bx + 1, by, bz),
                        neighbor(cur, bx, by - 1, bz), neighbor(cur, bx, by + 1, bz),
                        neighbor(cur, bx, by, bz - 1), neighbor(cur, bx, by, bz + 1),
                        first_step);
                }
            }
        }
    }

    void compute_step(Block& out, const Block& cur, const Block& prev,
        const Block& xm, const Block& xp,
        const Block& ym, const Block& yp,
        const Block& zm, const Block& zp, bool first_step)
    {
        const int sx = (int)cur.sx, sy = (int)cur.sy, sz = (int)cur.sz;

        const double hx = LX / grid_size_x;
        const double hy = LY / grid_size_y;
        const double hz = LZ / grid_size_z;
        const double hx2i = 1.0 / (hx * hx);
        const double hy2i = 1.0 / (hy * hy);
        const double hz2i = 1.0 / (hz * hz);

        const double k_lap = first_step ? 0.5 * tau * tau : tau * tau;
        const double k_cur = first_step ? 1.0 : 2.0;
        const double k_prev = first_step ? 0.0 : 1.0;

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
};

static std::string make_out_dir_name(int threads, uint32_t n, double L, uint32_t nb, uint32_t K) {
    std::ostringstream ss;
    ss << "results_" << threads << "_" << n << "_";
    if (std::fabs(L - PI) < 1e-6) ss << "pi";
    else ss << L;
    ss << "_" << nb << "_" << K;
    return ss.str();
}

int main(int argc, char** argv) {
    uint32_t n = 512, nb = 1, K = 20;
    double L = 1.0, T = 0.01;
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
        else if (key == "-threads") {  }
    }

    const int threads = 1;//omp_get_max_threads();
    const std::string out_dir = make_out_dir_name(threads, n, L, nb, K);

    const double t0 = wtime();
    Solution s(n, n, n, L, L, L, T, nb, nb, nb, K, out_dir);
    s.solve_forward(write_results);
    std::cout << "REAL TIME: " << (wtime() - t0) << " s\n";
    return 0;
}


//  bsub -n 1 -W 10 -q short -R "span[hosts=1]" -J fwd_n512_K10 -oo logs/fwd_n512_K10.out -eo logs/fwd_n512_K10.err ./solution_forward -n 512 -nb 1 -K 5 -L 1 -T 1 -threads 1