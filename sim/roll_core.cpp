// Rolls a convex body on a plane and records its state each time its energy falls through a
// given level. Two contact engines share launches, flight steps and recording:
//   engine 0: rigid impacts. Newton restitution + Coulomb friction, Moreau time stepping near
//             the floor, solved by Gauss-Seidel over contacts.
//   engine 1: MuJoCo's soft contact (mj_step near the floor).
// Everything is per unit mass, SI, in the body's principal frame. E = KE/m + g z.
//
// A roll stops at the "trap": the centre of mass is never lower than the support height h(n), so
// once E < g * (lowest saddle out of face f) inside f's well, the die must end on f.
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#include <mujoco/mujoco.h>

typedef double D;
struct V3 { D x, y, z; };
static inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V3 operator*(D s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
static inline D dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static const D G = 9.81;
enum { REC = 10, MAXV = 64, MAXC = 16 };

struct Params {
  int nv, nf, nl, engine, stop_at_trap;
  const D *verts, *normals, *offs, *esc, *levels;  // esc, levels in J/kg; levels descending
  D inertia[3];                                    // I/m, principal
  D mu, e, dt, tmax;
  const mjModel* model;
  // Edge rounding: the body is the hull of verts swept by a sphere of this radius (0 = sharp).
  // Heights of the centre all rise by it, so offs, esc and levels must include it.
  D radius;
  // If > 0, a step near the floor moves no point further than this fraction of the body's size.
  D cfl;
};

struct State { D p[3]; D q[4]; V3 v; V3 w; };  // v world, w body

struct Rot { D m[3][3]; };
static Rot rot(const D* q) {
  D w = q[0], x = q[1], y = q[2], z = q[3];
  return {{{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
           {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
           {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}}};
}
static inline V3 mul(const Rot& R, V3 a) {
  return {R.m[0][0] * a.x + R.m[0][1] * a.y + R.m[0][2] * a.z,
          R.m[1][0] * a.x + R.m[1][1] * a.y + R.m[1][2] * a.z,
          R.m[2][0] * a.x + R.m[2][1] * a.y + R.m[2][2] * a.z};
}
static inline V3 mulT(const Rot& R, V3 a) {
  return {R.m[0][0] * a.x + R.m[1][0] * a.y + R.m[2][0] * a.z,
          R.m[0][1] * a.x + R.m[1][1] * a.y + R.m[2][1] * a.z,
          R.m[0][2] * a.x + R.m[1][2] * a.y + R.m[2][2] * a.z};
}
static V3 wdot(const Params& P, V3 w) {
  const D* I = P.inertia;
  return {(I[1] - I[2]) / I[0] * w.y * w.z, (I[2] - I[0]) / I[1] * w.z * w.x,
          (I[0] - I[1]) / I[2] * w.x * w.y};
}
static void turn(D* q, V3 a) {  // q <- q * exp(a/2), a in the body frame
  D t = std::sqrt(dot(a, a)), s = t > 1e-9 ? std::sin(t / 2) / t : 0.5, c = std::cos(t / 2);
  D x = s * a.x, y = s * a.y, z = s * a.z;
  D r[4] = {q[0] * c - q[1] * x - q[2] * y - q[3] * z, q[0] * x + q[1] * c + q[2] * z - q[3] * y,
            q[0] * y - q[1] * z + q[2] * c + q[3] * x, q[0] * z + q[1] * y - q[2] * x + q[3] * c};
  D n = 1 / std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
  for (int i = 0; i < 4; i++) q[i] = r[i] * n;
}
// torque-free rotation over T: RK4 for w, 4th-order Magnus (Gauss points) for q
static void spin(const Params& P, State& s, D T) {
  auto rk = [&](V3 w, D h) {
    V3 a = wdot(P, w), b = wdot(P, w + (h / 2) * a), c = wdot(P, w + (h / 2) * b),
       d = wdot(P, w + h * c);
    return w + (h / 6) * (a + 2.0 * b + 2.0 * c + d);
  };
  D g = std::sqrt(3.0) / 6;
  V3 w1 = rk(s.w, (0.5 - g) * T), w2 = rk(s.w, (0.5 + g) * T);
  turn(s.q, (T / 2) * (w1 + w2) + (std::sqrt(3.0) / 12 * T * T) * cross(w1, w2));
  s.w = rk(s.w, T);
}
static void fly(const Params& P, State& s, D T) {
  s.p[0] += s.v.x * T; s.p[1] += s.v.y * T; s.p[2] += s.v.z * T - 0.5 * G * T * T;
  s.v.z -= G * T;
  spin(P, s, T);
}
static D lowest(const Params& P, const State& s, D* z) {
  D w = s.q[0], x = s.q[1], y = s.q[2], zz = s.q[3];
  D a = 2 * (x * zz - w * y), b = 2 * (y * zz + w * x), c = 1 - 2 * (x * x + y * y), lo = 1e9;
  for (int i = 0; i < P.nv; i++) {
    z[i] = s.p[2] - P.radius + a * P.verts[3 * i] + b * P.verts[3 * i + 1] + c * P.verts[3 * i + 2];
    lo = z[i] < lo ? z[i] : lo;
  }
  return lo;
}

// One contact: impulse p with the contact velocity u + W p obeying u_n >= target and Coulomb.
static V3 contact_impulse(const D W[3][3], V3 u, D target, D mu) {
  if (u.z >= target) return {0, 0, 0};
  V3 b = {-u.x, -u.y, target - u.z};
  V3 c0 = {W[0][0], W[1][0], W[2][0]}, c1 = {W[0][1], W[1][1], W[2][1]},
     c2 = {W[0][2], W[1][2], W[2][2]};
  D det = dot(c0, cross(c1, c2));
  V3 p = {dot(b, cross(c1, c2)) / det, dot(c0, cross(b, c2)) / det, dot(c0, cross(c1, b)) / det};
  if (p.z > 0 && p.x * p.x + p.y * p.y <= mu * mu * p.z * p.z) return p;
  // sliding along d with impulse pn (-mu d, 1); find d parallel to the final sliding velocity
  D n = std::hypot(u.x, u.y), dx = n > 1e-15 ? u.x / n : 1, dy = n > 1e-15 ? u.y / n : 0, pn = 0;
  for (int k = 0; k < 100; k++) {
    D den = W[2][2] - mu * (W[2][0] * dx + W[2][1] * dy);
    pn = (target - u.z) / (den > 1e-3 * W[2][2] ? den : 1e-3 * W[2][2]);
    D sx = u.x + pn * (W[0][2] - mu * (W[0][0] * dx + W[0][1] * dy));
    D sy = u.y + pn * (W[1][2] - mu * (W[1][0] * dx + W[1][1] * dy));
    // step d along the sliding velocity, scaled like an impulse (projected iteration)
    D r = 1 / (W[0][0] + W[1][1]);
    D ex = mu * pn * dx + r * sx, ey = mu * pn * dy + r * sy, m = std::hypot(ex, ey);
    if (m < 1e-300) break;
    ex /= m; ey /= m;
    D ch = std::fabs(ex - dx) + std::fabs(ey - dy);
    dx = ex; dy = ey;
    if (ch < 1e-10) break;
  }
  return {-mu * pn * dx, -mu * pn * dy, pn};
}

// Moreau step: half drift, contact solve at the midpoint, half drift. Returns contact count.
static int rigid_step(const Params& P, State& s, D* z) {
  D h = P.dt;
  s.p[0] += s.v.x * h / 2; s.p[1] += s.v.y * h / 2; s.p[2] += s.v.z * h / 2;
  spin(P, s, h / 2);
  lowest(P, s, z);
  Rot R = rot(s.q);
  V3 r[MAXC], imp[MAXC];
  D target[MAXC], W[MAXC][3][3];
  int nc = 0;
  V3 w = mul(R, s.w), v = s.v;  // world
  D J[3][3];                    // world inverse inertia
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      J[i][j] = 0;
      for (int k = 0; k < 3; k++) J[i][j] += R.m[i][k] * R.m[j][k] / P.inertia[k];
    }
  auto app = [&](V3 t) {
    return V3{J[0][0] * t.x + J[0][1] * t.y + J[0][2] * t.z,
              J[1][0] * t.x + J[1][1] * t.y + J[1][2] * t.z,
              J[2][0] * t.x + J[2][1] * t.y + J[2][2] * t.z};
  };
  for (int i = 0; i < P.nv && nc < MAXC; i++) {
    if (z[i] > 0) continue;
    r[nc] = mul(R, {P.verts[3 * i], P.verts[3 * i + 1], P.verts[3 * i + 2]});
    r[nc].z -= P.radius;
    D un = (v + cross(w, r[nc])).z;
    target[nc] = un < 0 ? -P.e * un : 0;
    imp[nc] = {0, 0, 0};
    V3 ax[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int j = 0; j < 3; j++) {
      V3 c = ax[j] + cross(app(cross(r[nc], ax[j])), r[nc]);
      W[nc][0][j] = c.x; W[nc][1][j] = c.y; W[nc][2][j] = c.z;
    }
    nc++;
  }
  v.z -= G * h;
  if (nc) {
    for (int it = 0; it < 200; it++) {
      D change = 0;
      for (int c = 0; c < nc; c++) {
        v = v - imp[c];
        w = w - app(cross(r[c], imp[c]));
        V3 p = contact_impulse(W[c], v + cross(w, r[c]), target[c], P.mu);
        V3 dp = p - imp[c];
        change += std::fabs(dp.x) + std::fabs(dp.y) + std::fabs(dp.z);
        imp[c] = p;
        v = v + p;
        w = w + app(cross(r[c], p));
      }
      if (nc == 1 || change < 1e-9) break;
    }
    s.w = mulT(R, w);
  }
  s.v = v;
  s.p[0] += s.v.x * h / 2; s.p[1] += s.v.y * h / 2; s.p[2] += s.v.z * h / 2;
  spin(P, s, h / 2);
  return nc;
}

static D support(const Params& P, V3 n) {
  D h = -1e9;
  for (int i = 0; i < P.nv; i++)
    h = std::fmax(h, P.verts[3 * i] * n.x + P.verts[3 * i + 1] * n.y + P.verts[3 * i + 2] * n.z);
  return h + P.radius;
}
// face whose well holds down-direction n for good at energy E, or -1
static int trapped(const Params& P, V3 n, D E) {
  for (int f = 0; f < P.nf; f++) {
    if (E >= P.esc[f]) continue;
    V3 a = {P.normals[3 * f], P.normals[3 * f + 1], P.normals[3 * f + 2]};
    if (dot(n, a) < (P.offs[f] - P.radius) / (P.esc[f] / G - P.radius) - 1e-3) continue;  // outside the face's tilt margin
    bool in = true;  // h rises monotonically from the face to the saddle ridge
    for (int k = 0; k < 8 && in; k++) {
      V3 b = (k / 8.0) * a + (1 - k / 8.0) * n;
      in = support(P, (1 / std::sqrt(dot(b, b))) * b) * G < P.esc[f];
    }
    if (in) return f;
  }
  return -1;
}

static void roll(const Params& P0, mjData* d, const D* q0, const D* v0, int* face, int* fin,
                 float* info, float* rec) {
  Params P = P0;
  State s;
  std::memcpy(s.p, q0, 3 * sizeof(D)); std::memcpy(s.q, q0 + 3, 4 * sizeof(D));
  s.v = {v0[0], v0[1], v0[2]}; s.w = {v0[3], v0[4], v0[5]};
  const D rmax = [&] { D m = 0; for (int i = 0; i < P.nv; i++) {
    const D* v = P.verts + 3 * i; m = std::fmax(m, v[0]*v[0] + v[1]*v[1] + v[2]*v[2]); }
    return std::sqrt(m) + P.radius; }();
  D z[MAXV], t = 0, still = 0, touch = 0, Emin = 1e9, rise = 0;
  int level = 0, impacts = 0; bool was = false;
  *face = *fin = -1;
  info[0] = info[1] = info[2] = info[3] = NAN;
  if (d) mj_resetData(P.model, d);
  bool synced = false;
  while (t < P.tmax) {
    if (P0.cfl > 0 && P.engine == 0) {
      D u = std::sqrt(dot(s.v, s.v)) + rmax * std::sqrt(dot(s.w, s.w));
      P.dt = std::fmin(P0.dt, P0.cfl * rmax / std::fmax(u, 1e-9));
    }
    D lo = lowest(P, s, z), T = 0;
    int nc = 0;
    if (lo > 0) {  // time before any vertex can reach the floor
      D sp = std::fmax(0, -s.v.z) + rmax * std::sqrt(dot(s.w, s.w));
      T = (-sp + std::sqrt(sp * sp + 2 * G * lo)) / G;
    }
    if (T > 2 * P.dt) {
      T = std::fmin(T, 1e-3);
      fly(P, s, T);
      synced = false;
    } else {
      T = P.dt;
      if (P.engine == 0) {
        nc = rigid_step(P, s, z);
      } else {
        if (!synced) {
          std::memcpy(d->qpos, s.p, 3 * sizeof(D)); std::memcpy(d->qpos + 3, s.q, 4 * sizeof(D));
          D* q = d->qvel; q[0] = s.v.x; q[1] = s.v.y; q[2] = s.v.z;
          q[3] = s.w.x; q[4] = s.w.y; q[5] = s.w.z;
          synced = true;
        }
        mj_step(P.model, d);
        nc = d->ncon;
        std::memcpy(s.p, d->qpos, 3 * sizeof(D)); std::memcpy(s.q, d->qpos + 3, 4 * sizeof(D));
        const D* q = d->qvel; s.v = {q[0], q[1], q[2]}; s.w = {q[3], q[4], q[5]};
      }
    }
    t += T;
    if (nc && !was) impacts++;
    was = nc > 0;
    touch = nc ? touch + T : 0;
    // a compressed MuJoCo contact hides energy, so skip samples early in a touch
    if (P.engine == 1 && nc && touch < 0.01) continue;
    D kh = 0.5 * (s.v.x * s.v.x + s.v.y * s.v.y), kv = 0.5 * s.v.z * s.v.z,
      kr = 0.5 * (P.inertia[0] * s.w.x * s.w.x + P.inertia[1] * s.w.y * s.w.y +
                  P.inertia[2] * s.w.z * s.w.z),
      E = kh + kv + kr + G * s.p[2];
    rise = std::fmax(rise, E - Emin); Emin = std::fmin(Emin, E);
    int now = level;
    while (now < P.nl && E < P.levels[now]) now++;
    while (now > 0 && E >= P.levels[now - 1]) now--;
    bool check = *face < 0 && E < P.esc[P.nf];  // esc[nf] = highest escape energy
    if (now > level || check) {
      Rot R = rot(s.q);
      V3 n = {-R.m[2][0], -R.m[2][1], -R.m[2][2]};
      for (int l = level; l < now; l++) {
        float* o = rec + l * REC;
        o[0] = n.x; o[1] = n.y; o[2] = n.z; o[3] = kh; o[4] = kv; o[5] = kr;
        o[6] = R.m[2][0] * s.w.x + R.m[2][1] * s.w.y + R.m[2][2] * s.w.z;
        o[7] = s.p[2] - support(P, n); o[8] = t; o[9] = impacts;
      }
      if (check) {
        *face = trapped(P, n, E);
        if (*face >= 0) {
          info[0] = t; info[1] = impacts;
          if (P.stop_at_trap) break;
        }
      }
    }
    level = now;
    if (!P.stop_at_trap) {
      bool slow = 2 * (kh + kv) < 1e-4 && dot(s.w, s.w) < 0.09;
      still = slow ? still + T : 0;
      if (still > 0.3) {
        Rot R = rot(s.q);
        D best = 0;
        for (int f = 0; f < P.nf; f++) {
          D c = -(R.m[2][0] * P.normals[3 * f] + R.m[2][1] * P.normals[3 * f + 1] +
                  R.m[2][2] * P.normals[3 * f + 2]);
          if (c > best) { best = c; *fin = f; }
        }
        if (best < std::cos(3 * M_PI / 180)) *fin = -2;
        info[2] = t;
        break;
      }
    }
  }
  info[3] = rise;
}

extern "C" void run(int n, const D* q0, const D* v0, const Params* P, int nthread, int* face,
                    int* fin, float* info, float* rec) {
  std::atomic<int> next(0);
  std::vector<std::thread> pool;
  for (int k = 0; k < nthread; k++)
    pool.emplace_back([&] {
      mjData* d = P->engine == 1 ? mj_makeData(P->model) : nullptr;
      for (int a; (a = next.fetch_add(32)) < n;)
        for (int i = a; i < n && i < a + 32; i++)
          roll(*P, d, q0 + 7 * i, v0 + 6 * i, face + i, fin + i, info + 4 * i,
               rec + (size_t)i * P->nl * REC);
      if (d) mj_deleteData(d);
    });
  for (auto& th : pool) th.join();
}

// exposed for tests: one impact of a free body at rest-free state (returns new v, w body)
extern "C" int rigid_step_once(const Params* P, D* q, D* v) {
  State s; D z[MAXV];
  std::memcpy(s.p, q, 3 * sizeof(D)); std::memcpy(s.q, q + 3, 4 * sizeof(D));
  s.v = {v[0], v[1], v[2]}; s.w = {v[3], v[4], v[5]};
  int nc = rigid_step(*P, s, z);
  std::memcpy(q, s.p, 3 * sizeof(D)); std::memcpy(q + 3, s.q, 4 * sizeof(D));
  v[0] = s.v.x; v[1] = s.v.y; v[2] = s.v.z; v[3] = s.w.x; v[4] = s.w.y; v[5] = s.w.z;
  return nc;
}

// ---------------------------------------------------------------- momentum-free outcome
// Steepest descent of the support height, solved exactly: the direction x moves along -v, with v
// the contact point nearest the centre, until another vertex touches (see lean/README.md).
// Writes the contact point at rest for each start direction.
static V3 nearest(const V3* c, int n) {  // point of hull(c[0..n)) nearest the origin; c coplanar
  V3 best = c[0];
  D bd = dot(best, best);
  auto offer = [&](V3 p) { D d = dot(p, p); if (d < bd) { bd = d; best = p; } };
  for (int i = 0; i < n; i++) {
    offer(c[i]);
    for (int j = 0; j < i; j++) {
      V3 e = c[j] - c[i];
      D t = -dot(c[i], e) / dot(e, e);
      if (t > 0 && t < 1) offer(c[i] + t * e);
      for (int k = 0; k < j; k++) {
        V3 f = c[k] - c[i], m = cross(e, f);
        D mm = dot(m, m);
        if (mm < 1e-18 * dot(e, e) * dot(f, f)) continue;
        V3 p = (dot(c[i], m) / mm) * m, q = p - c[i];  // foot on the plane, if in the triangle
        D a = dot(cross(q, f), m) / mm, b = dot(cross(e, q), m) / mm;
        if (a >= 0 && b >= 0 && a + b <= 1) offer(p);
      }
    }
  }
  return best;
}
extern "C" void settle(int n, const D* u, int nv, const D* verts, D size, D* out, int* steps) {
  for (int s = 0; s < n; s++) {
    V3 x = {u[3 * s], u[3 * s + 1], u[3 * s + 2]}, v = {0, 0, 0};
    int k = 0;
    for (; k < 200; k++) {
      D h = -1e300, hv[MAXV];
      for (int i = 0; i < nv; i++) {
        hv[i] = verts[3 * i] * x.x + verts[3 * i + 1] * x.y + verts[3 * i + 2] * x.z;
        h = std::fmax(h, hv[i]);
      }
      V3 c[MAXV];
      int nc = 0;
      D tol = 1e-10 * size * std::sqrt(dot(x, x));
      for (int i = 0; i < nv; i++)
        if (hv[i] > h - tol) c[nc++] = {verts[3 * i], verts[3 * i + 1], verts[3 * i + 2]};
      v = nearest(c, nc);
      D T = h / dot(v, v);  // x would shrink to nothing at rate |v|^2 / |x|
      int hit = -1;
      for (int i = 0; i < nv; i++) {
        V3 w = {verts[3 * i], verts[3 * i + 1], verts[3 * i + 2]};
        D gap = h - hv[i], close = dot(v, v) - dot(v, w);  // gap shrinks at this rate
        if (gap > tol && close > 1e-14 * size * size && gap / close < T * (1 - 1e-9)) {
          T = gap / close;
          hit = i;
        }
      }
      if (hit < 0) break;
      x = x - T * v;
      D m = 1 / std::sqrt(dot(x, x));
      x = m * x;
    }
    out[3 * s] = v.x; out[3 * s + 1] = v.y; out[3 * s + 2] = v.z;
    steps[s] = k;
  }
}
