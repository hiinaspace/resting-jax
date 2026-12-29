// A convex body turning over its corners: no slip, no bounce, never leaves the floor. The state is the
// down direction n and the turning rate w, both in the body frame. Unit mass, unit gravity.
//   about contact corner v:  J_v w' = (J_v w) x w - v x n,   n' = n x w,   J_v = I + |v|^2 - v v^T
//   contact moves u -> v:    J_v w+ = I w + v x (w x u)      (angular momentum about v is kept)
//   unless that pushes u into the floor; then both hold, and only the turning about the edge u-v is kept.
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
        auto lowest = [&](V n) {
          int k = 0; D h = -1e300;
          for (int i = 0; i < nv; i++) { D t = dot(c[i], n); if (t > h) { h = t; k = i; } }
          return k;
        };
        int k = lowest(n), lands = 0;
        for (int s = 0; s < maxstep; s++) {
          const J& j = Js[k];
          auto acc = [&](V n, V w) { return j.inv(cross(j.mul(w), w) - cross(c[k], n)); };
          D h = step / std::sqrt(dot(w, w) + 0.05);
          V a1 = acc(n, w), wm = w + (h / 2) * a1, nm = n + (h / 2) * cross(n, w);
          w = w + h * acc(nm, wm);
          n = n + h * cross(nm, wm);
          n = (1 / std::sqrt(dot(n, n))) * n;
          int m = lowest(n);
          if (m != k) {
            V L = mulI(I, w) + cross(c[m], cross(w, c[k])), q = Js[m].inv(L), e = c[k] - c[m];
            if (dot(n, cross(q, e)) > 0)  // the old corner would go through the floor: turn about the edge
              q = (dot(e, L) / dot(e, Js[m].mul(e))) * e;
            w = q;
            k = m;
            lands++;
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
