// A convex body turning over its corners: no slip, no bounce, never leaves the floor. The state is the
// down direction n and the turning rate w, both in the body frame. Unit mass, unit gravity.
//   about contact corner v:  J_v w' = (J_v w) x w - v x n,   n' = n x w,   J_v = I + |v|^2 - v v^T
//   contact moves u -> v:    J_v w+ = I w + v x (w x u)      (angular momentum about v is kept)
//   unless that pushes u into the floor; then both hold, and only the turning about the edge u-v is kept.
// An edge stays down until one of its corners would lift. If no corner or edge can turn, the body rests.
// Landings are located exactly, not at the end of a step: see "found by checking" in the plan.
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>
typedef double D;
struct V { D x, y, z; };
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V operator*(D s, V a) { return {s * a.x, s * a.y, s * a.z}; }
static D dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static V mulI(V I, V a) { return {I.x * a.x, I.y * a.y, I.z * a.z}; }
struct J {  // I + |v|^2 - v v^T, and its inverse by Sherman-Morrison
  V v, d;
  D k;
  J(V I, V v) : v(v) {
    D s = dot(v, v);
    d = {1 / (I.x + s), 1 / (I.y + s), 1 / (I.z + s)};
    k = 1 / (1 - (d.x * v.x * v.x + d.y * v.y * v.y + d.z * v.z * v.z));
  }
  V inv(V a) const { V b = mulI(d, a); return b + (k * dot(v, b)) * mulI(d, v); }
  V mul(V a) const { return V{a.x / d.x, a.y / d.y, a.z / d.z} - dot(v, a) * v; }
};
// n, w: in the start state, out the last one. Stops when nothing but `esc` of energy is left above rest.
extern "C" void pivot(int count, int nv, const D* verts, const D* inertia, D* n_, D* w_, D step, int maxstep,
                      int nf, const D* normals, const D* esc, int* landings, int threads) {
  const V* c = (const V*)verts;
  V I = {inertia[0], inertia[1], inertia[2]};
  std::vector<J> Js;
  for (int i = 0; i < nv; i++) Js.emplace_back(I, c[i]);
  std::atomic<int> next(0);
  auto work = [&] {
    for (int a; (a = next.fetch_add(64)) < count;)
      for (int r = a; r < count && r < a + 64; r++) {
        V n = ((V*)n_)[r], w = ((V*)w_)[r];
        int k = 0, k2 = -1, lands = 0;  // on corner k, or on the edge k-k2
        auto lowest = [&](V n) {
          int m = k2 == 0; D h = -1e300;
          for (int i = 0; i < nv; i++) {
            D t = i == k2 ? -1e300 : dot(c[i], n);
            if (t > h) { h = t; m = i; }
          }
          return m;
        };
        k = lowest(n);
        // turning acceleration about corner k alone
        auto free = [&](int k, V n, V w) { return Js[k].inv(cross(Js[k].mul(w), w) - cross(c[k], n)); };
        for (int s = 0; s < maxstep; s++) {
          if (k2 >= 0) {  // does the edge stay down, or does one of its corners lift?
            V e = c[k2] - c[k];
            if (dot(e, cross(n, free(k, n, w))) <= 0) k2 = -1;
            else if (dot(e, cross(n, free(k2, n, w))) >= 0) { k = k2; k2 = -1; }
          }
          D h = step / std::sqrt(dot(w, w) + 0.05);
          auto acc = [&](V n, V w) {
            if (k2 < 0) return free(k, n, w);
            V e = c[k2] - c[k];
            return -(dot(e, cross(c[k], n)) / dot(e, Js[k].mul(e))) * e;
          };
          auto go = [&](D t, V& n1, V& w1) {
            V a1 = acc(n, w), wm = w + (t / 2) * a1, nm = n + (t / 2) * cross(n, w);
            w1 = w + t * acc(nm, wm);
            n1 = n + t * cross(nm, wm);
            n1 = (1 / std::sqrt(dot(n1, n1))) * n1;
          };
          V n1, w1, n0 = n;
          go(h, n1, w1);
          int m = lowest(n1);
          bool land = m != k && dot(c[m] - c[k], n1) > 1e-10;
          if (land) {
            // Find the moment of landing. A landing noticed late starts from too high and gains energy.
            D lo = 0, hi = h;
            // A corner already on the floor may lift and come back within the step: halve until it is up.
            for (int it = 0; it < 24 && lo == 0 && dot(c[m] - c[k], n0) > -1e-10; it++) {
              V nt, wt;
              go(hi / 2, nt, wt);
              int mt = lowest(nt);
              if (mt == k) { lo = hi / 2; n0 = nt; }
              else { hi /= 2; n1 = nt; w1 = wt; m = mt; }
            }
            for (int it = 0; it < 12; it++) {
              V e = c[m] - c[k];
              D g0 = dot(e, n0), g1 = dot(e, n1);
              if (g0 > -1e-10 || g1 < 1e-10) break;  // already touching, or close enough
              D t = lo + (hi - lo) * std::fmin(0.95, std::fmax(0.05, g0 / (g0 - g1)));
              V nt, wt;
              go(t, nt, wt);
              int mt = lowest(nt);
              if (mt == k) { lo = t; n0 = nt; }
              else { hi = t; n1 = nt; w1 = wt; m = mt; }
            }
            V e = c[m] - c[k];
            n1 = n1 - ((dot(e, n1) - 1e-12) / dot(e, e)) * e;  // both on the floor, the new one by a hair
            n1 = (1 / std::sqrt(dot(n1, n1))) * n1;
          }
          n = n1;
          w = w1;
          if (land) {
            V L = mulI(I, w) + cross(c[m], cross(w, c[k]));
            // Corners that touch besides the new one. None may be pushed into the floor.
            int touch[8], nt = 0;
            for (int i = 0; i < nv && nt < 8; i++)
              if (i != m && (i == k || i == k2 || dot(c[i] - c[m], n) > -1e-8)) touch[nt++] = i;
            auto clear = [&](V q, int skip) {
              for (int a = 0; a < nt; a++)
                if (touch[a] != skip && dot(n, cross(q, c[touch[a]] - c[m])) > 1e-12) return false;
              return true;
            };
            V q = Js[m].inv(L);
            int edge = -1;
            if (!clear(q, -1)) {
              q = {0, 0, 0};  // held by three corners unless an edge can turn
              for (int a = 0; a < nt; a++) {
                V e = c[touch[a]] - c[m], u = (dot(e, L) / dot(e, Js[m].mul(e))) * e;
                bool holds = dot(Js[m].mul(u) - L, cross(n, e)) >= 0;  // the floor pushes, never pulls
                if (holds && clear(u, touch[a])) { q = u; edge = touch[a]; break; }
              }
            }
            if (edge < 0 && dot(q, q) > 0) {  // rocking on an edge dies out in endless tiny landings: cut it short
              V e = c[k] - c[m];
              V u = (dot(e, L) / dot(e, Js[m].mul(e))) * e;
              if (dot(q - u, q - u) < 1e-6 && clear(u, k)) { q = u; edge = k; }
            }
            w = q;
            k = m;
            k2 = edge;
            lands++;
            if (dot(w, w) == 0) break;
          }
          if (s % 8 == 0) {  // trapped: below the escape height of the well it is in
            D E = dot(c[k], n) + 0.5 * dot(w, Js[k].mul(w));
            int f = 0; D b = -2;
            for (int i = 0; i < nf; i++) { D t = dot(((const V*)normals)[i], n); if (t > b) { b = t; f = i; } }
            if (E < esc[f] || dot(w, w) < 1e-10) break;
          }
        }
        ((V*)n_)[r] = n; ((V*)w_)[r] = w; landings[r] = lands;
      }
  };
  std::vector<std::thread> pool;
  for (int i = 0; i < threads; i++) pool.emplace_back(work);
  for (auto& t : pool) t.join();
}
