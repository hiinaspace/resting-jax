import Mathlib

/-!
# A rolling polygon never forgets how hard it was pushed

A polygon rolls corner to corner without slipping or bouncing. `x` is the kinetic energy it has
left when its centre passes over the corner it is pivoting on. Landing `k` turns `x` into
`c k * x + b k`: the impact keeps a share `c k` of the energy, and `b k < 0` collects the heights.
If the result is not positive the body cannot get over the next corner and stays on that face.
Faces repeat with period `n`, so landing `k` is on face `k % n`.
-/

open Filter MeasureTheory Set

/-- Energy bookkeeping of a rolling polygon with `n` faces. -/
structure Roller where
  n : ℕ
  c : ℕ → ℝ
  b : ℕ → ℝ
  n_pos : 0 < n
  c_pos : ∀ k, 0 < c k
  c_lt_one : ∀ k, c k < 1
  b_neg : ∀ k, b k < 0
  c_per : ∀ k, c (k + n) = c k
  b_per : ∀ k, b (k + n) = b k

namespace Roller
variable (r : Roller)

/-- Energy over the pivot after `k` landings, if nothing stops the body. -/
def energy (x : ℝ) : ℕ → ℝ
  | 0 => x
  | k + 1 => r.c k * energy x k + r.b k

/-- Launched with energy `x`, the body comes to rest on face `j`: it is still moving before some
landing `k` on that face, and cannot leave after it. -/
def RestsOn (x : ℝ) (j : ℕ) : Prop :=
  ∃ k, k % r.n = j ∧ 0 < r.energy x k ∧ r.energy x (k + 1) ≤ 0

/-- Share of energy kept over the first `k` landings. -/
def kept : ℕ → ℝ
  | 0 => 1
  | k + 1 => r.c k * kept k

/-- The least launch energy that survives the first `k` landings. -/
noncomputable def need (k : ℕ) : ℝ := -(r.energy 0 k) / r.kept k

/-- The (negative) energy that one whole turn would leave unchanged. -/
noncomputable def fixed : ℝ := r.energy 0 r.n / (1 - r.kept r.n)

lemma kept_pos (k : ℕ) : 0 < r.kept k := by
  induction k with
  | zero => simp [kept]
  | succ k ih => exact mul_pos (r.c_pos k) ih

lemma energy_eq (x : ℝ) (k : ℕ) : r.energy x k = r.kept k * x + r.energy 0 k := by
  induction k with
  | zero => simp [energy, kept]
  | succ k ih => simp only [energy, kept]; rw [ih]; ring

lemma energy_pos_of_succ {x : ℝ} {k : ℕ} (h : 0 < r.energy x (k + 1)) : 0 < r.energy x k := by
  simp only [energy] at h
  have := r.b_neg k
  exact (mul_pos_iff_of_pos_left (r.c_pos k)).1 (by linarith)

lemma energy_pos_of_le {x : ℝ} {i k : ℕ} (hik : i ≤ k) (h : 0 < r.energy x k) :
    0 < r.energy x i := by
  induction k, hik using Nat.le_induction with
  | base => exact h
  | succ k _ ih => exact ih (r.energy_pos_of_succ h)

lemma energy_pos_iff (x : ℝ) (k : ℕ) : 0 < r.energy x k ↔ r.need k < x := by
  rw [energy_eq, need, div_lt_iff₀ (r.kept_pos k)]
  constructor <;> intro h <;> nlinarith

lemma need_zero : r.need 0 = 0 := by simp [need, energy]

lemma need_lt (k : ℕ) : r.need k < r.need (k + 1) := by
  rw [← r.energy_pos_iff]
  have h : r.energy (r.need (k + 1)) (k + 1) = 0 := by
    rw [energy_eq, need]; field_simp [(r.kept_pos (k + 1)).ne']; ring
  simp only [energy] at h
  have := r.b_neg k
  exact (mul_pos_iff_of_pos_left (r.c_pos k)).1 (by linarith)

lemma energy_add (x : ℝ) (k : ℕ) : r.energy x (r.n + k) = r.energy (r.energy x r.n) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [← add_assoc]
    simp only [energy]
    rw [ih, add_comm r.n k, r.c_per, r.b_per]

/-- **A whole turn changes nothing.** If the body survives a turn, it ends on the same face as a
body launched with the energy it has left. -/
theorem restsOn_turn {x : ℝ} (hx : 0 < r.energy x r.n) (j : ℕ) :
    r.RestsOn (r.energy x r.n) j ↔ r.RestsOn x j := by
  constructor
  · rintro ⟨k, hk, h0, h1⟩
    refine ⟨r.n + k, by simpa using hk, by rwa [energy_add], ?_⟩
    rw [add_assoc, energy_add]; exact h1
  · rintro ⟨k, hk, h0, h1⟩
    have hle : r.n ≤ k := by
      by_contra h
      exact absurd (r.energy_pos_of_le (by omega : k + 1 ≤ r.n) hx) (not_lt.mpr h1)
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hle
    refine ⟨m, by simpa using hk, by rwa [← energy_add], ?_⟩
    rw [← energy_add, ← add_assoc]; exact h1

/-- Within the first turn, face `j` catches exactly the energies between two thresholds. -/
lemma restsOn_window {x : ℝ} {j : ℕ} (hj : j < r.n) (h0 : r.need j < x) (h1 : x ≤ r.need (j + 1)) :
    r.RestsOn x j :=
  ⟨j, Nat.mod_eq_of_lt hj, (r.energy_pos_iff _ _).2 h0,
    not_lt.1 fun h => absurd ((r.energy_pos_iff _ _).1 h) (not_lt.2 h1)⟩

/-- The body cannot rest on two faces. -/
theorem restsOn_unique {x : ℝ} {i j : ℕ} (hi : r.RestsOn x i) (hj : r.RestsOn x j) : i = j := by
  obtain ⟨k, rfl, h0, h1⟩ := hi
  obtain ⟨m, rfl, h2, h3⟩ := hj
  have : k = m := by
    rcases lt_trichotomy k m with h | h | h
    · exact absurd (r.energy_pos_of_le h h2) (not_lt.2 h1)
    · exact h
    · exact absurd (r.energy_pos_of_le h h0) (not_lt.2 h3)
  rw [this]

lemma kept_lt_one {k : ℕ} (hk : 0 < k) : r.kept k < 1 := by
  induction k with
  | zero => omega
  | succ k ih =>
    rcases Nat.eq_zero_or_pos k with rfl | h
    · simpa [kept] using r.c_lt_one 0
    · have := ih h
      have h1 := r.c_lt_one k
      have h2 := r.kept_pos k
      have h3 := r.c_pos k
      simp only [kept]; nlinarith

lemma energy_zero_neg {k : ℕ} (hk : 0 < k) : r.energy 0 k < 0 := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hk.ne'
  by_contra h
  have h0 : r.need 0 < r.need (m + 1) :=
    strictMono_nat_of_lt_succ r.need_lt (Nat.succ_pos m)
  rw [need_zero, need] at h0
  have := div_nonpos_of_nonpos_of_nonneg (neg_nonpos.2 (not_lt.1 h)) (r.kept_pos (m + 1)).le
  linarith

lemma fixed_neg : r.fixed < 0 :=
  div_neg_of_neg_of_pos (r.energy_zero_neg r.n_pos) (sub_pos.2 (r.kept_lt_one r.n_pos))

/-- Measured from `fixed`, a turn multiplies the energy by `kept n`. -/
lemma turn_sub_fixed (x : ℝ) :
    r.energy x r.n - r.fixed = r.kept r.n * (x - r.fixed) := by
  have h : 1 - r.kept r.n ≠ 0 := (sub_pos.2 (r.kept_lt_one r.n_pos)).ne'
  rw [energy_eq, fixed]; field_simp; ring

/-- Any number of extra turns: launching at `fixed + (x - fixed) / kept ^ m` ends like `x`. -/
theorem restsOn_turns {x : ℝ} (hx : 0 < x) (m j : ℕ) :
    r.RestsOn (r.fixed + (x - r.fixed) / r.kept r.n ^ m) j ↔ r.RestsOn x j := by
  have hA := r.kept_pos r.n
  have hA1 := r.kept_lt_one r.n_pos
  have hf := r.fixed_neg
  induction m with
  | zero => simp
  | succ m ih =>
    have key : r.energy (r.fixed + (x - r.fixed) / r.kept r.n ^ (m + 1)) r.n
        = r.fixed + (x - r.fixed) / r.kept r.n ^ m := by
      have := r.turn_sub_fixed (r.fixed + (x - r.fixed) / r.kept r.n ^ (m + 1))
      rw [add_sub_cancel_left] at this
      rw [← sub_eq_iff_eq_add', this, pow_succ]; field_simp
    have hpos : 0 < r.fixed + (x - r.fixed) / r.kept r.n ^ m := by
      have : x - r.fixed ≤ (x - r.fixed) / r.kept r.n ^ m :=
        le_div_self (by linarith) (pow_pos hA m) (pow_le_one₀ hA.le hA1.le)
      linarith
    have := r.restsOn_turn (by rw [key]; exact hpos) j
    rw [key] at this
    exact this.symm.trans ih

/-- **Pushing harder never makes it fair.** There is a relative precision `δ > 0` such that for
every face `j` there are arbitrarily high energies `s` at which every launch between `s` and
`(1 + δ) s` ends on `j`. -/
theorem never_settles :
    ∃ δ > 0, ∀ j < r.n, ∀ M : ℝ, ∃ s > M, ∀ x ∈ Icc s ((1 + δ) * s), r.RestsOn x j := by
  have hA := r.kept_pos r.n
  have hA1 := r.kept_lt_one r.n_pos
  have hf := r.fixed_neg
  -- one face at a time
  have one : ∀ j < r.n, ∃ δ > 0, ∀ M : ℝ, ∃ s > M, 0 < s ∧
      ∀ x ∈ Icc s ((1 + δ) * s), r.RestsOn x j := by
    intro j hj
    have hlt := r.need_lt j
    have h0 : 0 ≤ r.need j := by
      rw [← r.need_zero]; exact (strictMono_nat_of_lt_succ r.need_lt).monotone (Nat.zero_le j)
    set w := r.need (j + 1) with hw
    set u := (r.need j + w) / 2 with hu
    have hu0 : 0 < u - r.fixed := by linarith
    refine ⟨(w - u) / (u - r.fixed), div_pos (by linarith) hu0, fun M => ?_⟩
    have hlim : Tendsto (fun m : ℕ => (u - r.fixed) * (r.kept r.n)⁻¹ ^ m) atTop atTop :=
      (tendsto_pow_atTop_atTop_of_one_lt ((one_lt_inv₀ hA).2 hA1)).const_mul_atTop hu0
    obtain ⟨m, hm⟩ := (hlim.eventually_gt_atTop (max M 0 - r.fixed)).exists
    set q := (r.kept r.n)⁻¹ ^ m with hq
    have hq0 : 0 < q := pow_pos (inv_pos.2 hA) m
    have hsM : max M 0 < r.fixed + (u - r.fixed) * q := by linarith
    refine ⟨r.fixed + (u - r.fixed) * q, (le_max_left _ _).trans_lt hsM,
      (le_max_right _ _).trans_lt hsM, fun x hx => ?_⟩
    -- pull `x` back `m` turns
    set y := r.fixed + (x - r.fixed) / q with hy
    have hxy : x = r.fixed + (y - r.fixed) / r.kept r.n ^ m := by
      rw [hy, add_sub_cancel_left, hq, inv_pow]; field_simp; ring
    have hyu : u ≤ y := by
      have : u - r.fixed ≤ (x - r.fixed) / q := by rw [le_div_iff₀ hq0]; linarith [hx.1]
      linarith
    have hyw : y ≤ w := by
      have h1 : x - r.fixed ≤ (w - r.fixed) * q := by
        have h2 := hx.2
        have h3 : (1 + (w - u) / (u - r.fixed)) * (r.fixed + (u - r.fixed) * q)
            = r.fixed * (1 + (w - u) / (u - r.fixed)) + (w - r.fixed) * q := by
          field_simp; ring
        have h4 : r.fixed * ((w - u) / (u - r.fixed)) ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg hf.le (div_nonneg (by linarith) hu0.le)
        rw [h3] at h2; linarith
      have : (x - r.fixed) / q ≤ w - r.fixed := by rwa [div_le_iff₀ hq0]
      linarith
    rw [hxy, r.restsOn_turns (by linarith)]
    exact r.restsOn_window hj (by linarith) hyw
  -- a common precision
  choose! δ hδ h using one
  obtain ⟨j₀, hj₀, hmin⟩ :=
    Finset.exists_min_image (Finset.range r.n) δ ⟨0, Finset.mem_range.2 r.n_pos⟩
  refine ⟨δ j₀, hδ j₀ (Finset.mem_range.1 hj₀), fun j hj M => ?_⟩
  obtain ⟨s, hs, hs0, hx⟩ := h j hj M
  refine ⟨s, hs, fun x hxs => hx x ⟨hxs.1, hxs.2.trans ?_⟩⟩
  have := hmin j (Finset.mem_range.2 hj)
  nlinarith

/-- One turn, on the scale `log (energy - fixed)`. -/
noncomputable def period : ℝ := -Real.log (r.kept r.n)

lemma period_pos : 0 < r.period :=
  neg_pos.2 (Real.log_neg (r.kept_pos _) (r.kept_lt_one r.n_pos))

lemma need_sub_fixed_pos (k : ℕ) : 0 < r.need k - r.fixed := by
  have h0 : 0 ≤ r.need k := by
    rw [← r.need_zero]; exact (strictMono_nat_of_lt_succ r.need_lt).monotone (Nat.zero_le k)
  linarith [r.fixed_neg]

lemma log_need_n : Real.log (r.need r.n - r.fixed) = Real.log (-r.fixed) + r.period := by
  have hA := r.kept_pos r.n
  have h : r.need r.n - r.fixed = -r.fixed / r.kept r.n := by
    have h1 : 1 - r.kept r.n ≠ 0 := (sub_pos.2 (r.kept_lt_one r.n_pos)).ne'
    rw [need, fixed]; field_simp; ring
  rw [h, Real.log_div (neg_pos.2 r.fixed_neg).ne' hA.ne', period]; ring

/-- For energies above zero, whether the body rests on `j` depends only on where
`log (energy - fixed)` falls within one period. -/
lemma restsOn_iff_mod {j : ℕ} (hj : j < r.n) {u : ℝ} (hu : Real.log (-r.fixed) < u) :
    r.RestsOn (r.fixed + Real.exp u) j ↔
      toIocMod r.period_pos (Real.log (-r.fixed)) u ∈
        Ioc (Real.log (r.need j - r.fixed)) (Real.log (r.need (j + 1) - r.fixed)) := by
  set a := Real.log (-r.fixed) with ha
  set v := toIocMod r.period_pos a u with hv
  have hvm : v ∈ Ioc a (a + r.period) := toIocMod_mem_Ioc _ _ _
  have huv : u = v + toIocDiv r.period_pos a u • r.period :=
    (toIocMod_add_toIocDiv_zsmul r.period_pos a u).symm
  have hdiv : 0 ≤ toIocDiv r.period_pos a u := by
    by_contra h
    have h1 : (toIocDiv r.period_pos a u : ℝ) ≤ -1 := by
      exact_mod_cast (by omega : toIocDiv r.period_pos a u ≤ -1)
    rw [zsmul_eq_mul] at huv
    nlinarith [r.period_pos, hvm.2]
  obtain ⟨m, hm⟩ := Int.eq_ofNat_of_zero_le hdiv
  have hx : 0 < r.fixed + Real.exp v := by
    have := (Real.log_lt_iff_lt_exp (neg_pos.2 r.fixed_neg)).1 hvm.1
    linarith
  have hexp : Real.exp u = (r.fixed + Real.exp v - r.fixed) / r.kept r.n ^ m := by
    rw [huv, hm, zsmul_eq_mul, Real.exp_add, add_sub_cancel_left, Int.cast_natCast, period,
      mul_neg, Real.exp_neg, Real.exp_natCast_mul, Real.exp_log (r.kept_pos _), div_eq_mul_inv]
  rw [hexp, r.restsOn_turns hx]
  have window : ∀ i, (v ∈ Ioc (Real.log (r.need i - r.fixed)) (Real.log (r.need (i + 1) - r.fixed))
      ↔ r.need i < r.fixed + Real.exp v ∧ r.fixed + Real.exp v ≤ r.need (i + 1)) := by
    intro i
    rw [mem_Ioc, Real.log_lt_iff_lt_exp (r.need_sub_fixed_pos i),
      Real.le_log_iff_exp_le (r.need_sub_fixed_pos (i + 1))]
    constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  rw [window j]
  constructor
  · intro h
    -- `v` lies in the window of some face, which must be `j`
    have hn : r.fixed + Real.exp v ≤ r.need r.n := by
      have := hvm.2
      rw [ha, ← r.log_need_n, Real.le_log_iff_exp_le (r.need_sub_fixed_pos _)] at this
      linarith
    classical
    have hex : ∃ k, r.fixed + Real.exp v ≤ r.need k := ⟨_, hn⟩
    have hk0 : Nat.find hex ≠ 0 := by
      intro h0
      have := Nat.find_spec hex
      rw [h0, need_zero] at this
      linarith
    obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero hk0
    have hi1 : r.fixed + Real.exp v ≤ r.need (i + 1) := by
      have := Nat.find_spec hex; rwa [hi] at this
    have hi0 : r.need i < r.fixed + Real.exp v :=
      not_le.1 (Nat.find_min hex (by omega))
    have hin : i < r.n := by
      have := Nat.find_min' hex hn; omega
    obtain rfl := r.restsOn_unique h (r.restsOn_window hin hi0 hi1)
    exact ⟨hi0, hi1⟩
  · rintro ⟨h1, h2⟩
    exact r.restsOn_window hj h1 h2

/-- **The launch-free odds.** Averaged over any whole period of `u = log (energy - fixed)`, face `j`
gets the length of its own window on that scale. Divide by `period` for a probability. -/
theorem average_odds {j : ℕ} (hj : j < r.n) {T : ℝ} (hT : Real.log (-r.fixed) ≤ T) :
    ∫ u in T..T + r.period, {u | r.RestsOn (r.fixed + Real.exp u) j}.indicator (1 : ℝ → ℝ) u
      = Real.log ((r.need (j + 1) - r.fixed) / (r.need j - r.fixed)) := by
  set a := Real.log (-r.fixed) with ha
  set l := Real.log (r.need j - r.fixed) with hl
  set l' := Real.log (r.need (j + 1) - r.fixed) with hl'
  have hP := r.period_pos
  let g : ℝ → ℝ := fun u => (Ioc l l').indicator 1 (toIocMod hP a u)
  have hg : Function.Periodic g r.period := fun u => by
    simp only [g, toIocMod_add_right]
  have mono := (strictMono_nat_of_lt_succ r.need_lt)
  have hal : a ≤ l := by
    refine Real.log_le_log (neg_pos.2 r.fixed_neg) ?_
    have := mono.monotone (Nat.zero_le j); rw [need_zero] at this; linarith
  have hll : l ≤ l' := Real.log_le_log (r.need_sub_fixed_pos j) (by linarith [r.need_lt j])
  have hla : l' ≤ a + r.period := by
    rw [ha, ← r.log_need_n]
    exact Real.log_le_log (r.need_sub_fixed_pos _) (by linarith [mono.monotone (Nat.succ_le_of_lt hj)])
  calc _ = ∫ u in T..T + r.period, g u := by
        refine intervalIntegral.integral_congr_ae (Eventually.of_forall fun u hu => ?_)
        rw [uIoc_of_le (by linarith)] at hu
        have := r.restsOn_iff_mod hj (hT.trans_lt hu.1)
        by_cases h : r.RestsOn (r.fixed + Real.exp u) j
        · simp only [g]; rw [indicator_of_mem (this.1 h), indicator_of_mem (by exact h)]; rfl
        · simp only [g]
          rw [indicator_of_notMem (fun h' => h (this.2 h')), indicator_of_notMem (by exact h)]
    _ = ∫ u in a..a + r.period, g u := hg.intervalIntegral_add_eq T a
    _ = ∫ u in a..a + r.period, (Ioc l l').indicator (1 : ℝ → ℝ) u := by
        refine intervalIntegral.integral_congr_ae (Eventually.of_forall fun u hu => ?_)
        rw [uIoc_of_le (by linarith)] at hu
        simp only [g]; rw [(toIocMod_eq_self hP).2 hu]
    _ = l' - l := by
        rw [intervalIntegral.integral_of_le (by linarith), integral_indicator_one measurableSet_Ioc,
          Measure.real, Measure.restrict_apply measurableSet_Ioc,
          inter_eq_left.2 (Ioc_subset_Ioc hal hla), Real.volume_Ioc,
          ENNReal.toReal_ofReal (by linarith)]
    _ = _ := (Real.log_div (r.need_sub_fixed_pos _).ne' (r.need_sub_fixed_pos _).ne').symm

/-! ## The polygon behind the numbers -/

/-- A polygon with its corners on a circle of radius 1 round the centre of mass, uniform or not.
Face `k` spans the angle `2 * a k` seen from the centre, so its momentum-free odds are `a k / π`.
`I` is the moment of inertia about the centre per unit mass; energy is in units of `m g`.

Rolling onto face `k` moves the pivot between corners `2 * a k` apart. Angular momentum about the
new corner is conserved, so the turning rate drops by `(I + cos (2 a)) / (I + 1)` and the energy by
its square. The centre is `1` up over a corner and `cos a` up over a face. -/
noncomputable def cyclic (n : ℕ) (hn : 0 < n) (I : ℝ) (hI : 0 < I) (a : ℕ → ℝ)
    (ha : ∀ k, 0 < a k) (ha' : ∀ k, a k < Real.pi / 2) (hper : ∀ k, a (k + n) = a k)
    (hroll : ∀ k, 0 < I + Real.cos (2 * a k)) : Roller where
  n := n
  c k := ((I + Real.cos (2 * a k)) / (I + 1)) ^ 2
  b k := ((I + Real.cos (2 * a k)) / (I + 1)) ^ 2 * (1 - Real.cos (a k)) - (1 - Real.cos (a k))
  n_pos := hn
  c_pos k := pow_pos (div_pos (hroll k) (by linarith)) 2
  c_lt_one k := by
    have h := cos_two_lt (ha k) (ha' k)
    have h1 : 0 < (I + Real.cos (2 * a k)) / (I + 1) := div_pos (hroll k) (by linarith)
    exact pow_lt_one₀ h1.le ((div_lt_one (by linarith)).2 (by linarith)) two_ne_zero
  b_neg k := by
    have h := cos_two_lt (ha k) (ha' k)
    have h1 : 0 < (I + Real.cos (2 * a k)) / (I + 1) := div_pos (hroll k) (by linarith)
    have h2 := pow_lt_one₀ h1.le ((div_lt_one (by linarith)).2 (by linarith)) two_ne_zero
    have h3 : Real.cos (a k) < 1 := by
      rw [← Real.cos_zero]
      exact Real.cos_lt_cos_of_nonneg_of_le_pi_div_two le_rfl (ha' k).le (ha k)
    nlinarith
  c_per k := by simp only [hper]
  b_per k := by simp only [hper]
where
  cos_two_lt {t : ℝ} (h0 : 0 < t) (h1 : t < Real.pi / 2) : Real.cos (2 * t) < 1 := by
    rw [← Real.cos_zero]
    exact Real.cos_lt_cos_of_nonneg_of_le_pi le_rfl (by linarith) (by linarith)

/-- **Rare faces are caught as the fourth power.** A body that reaches the corner before a face of
half-angle `a` with energy `x` is caught by the face only if `x` is at most a multiple of `a ^ 4`. -/
theorem caught_le_fourth_power {I a x : ℝ} (hI : 0 < I) (hroll : 0 < I + Real.cos (2 * a))
    (hx : ((I + Real.cos (2 * a)) / (I + 1)) ^ 2 * (x + (1 - Real.cos a)) - (1 - Real.cos a) ≤ 0) :
    x ≤ 2 * (I + 1) / (I + Real.cos (2 * a)) ^ 2 * a ^ 4 := by
  have h1 : 1 - Real.cos a ≤ a ^ 2 / 2 := by linarith [Real.one_sub_sq_div_two_le_cos (x := a)]
  have h2 : 1 - Real.cos (2 * a) ≤ 2 * a ^ 2 := by
    linarith [Real.one_sub_sq_div_two_le_cos (x := 2 * a), mul_pow 2 a 2]
  have h0 : 0 ≤ 1 - Real.cos a := by linarith [Real.cos_le_one a]
  have h3 : 0 ≤ 1 - Real.cos (2 * a) := by linarith [Real.cos_le_one (2 * a)]
  set s := I + Real.cos (2 * a) with hs
  have hI1 : 0 < I + 1 := by linarith
  have key : s ^ 2 * x ≤ ((I + 1) ^ 2 - s ^ 2) * (1 - Real.cos a) := by
    have := mul_le_mul_of_nonneg_left hx (sq_nonneg (I + 1))
    have e : (I + 1) ^ 2 * ((s / (I + 1)) ^ 2 * (x + (1 - Real.cos a)) - (1 - Real.cos a))
        = s ^ 2 * (x + (1 - Real.cos a)) - (I + 1) ^ 2 * (1 - Real.cos a) := by
      field_simp
    rw [e, mul_zero] at this; linarith
  have h4 : (I + 1) ^ 2 - s ^ 2 ≤ 2 * (I + 1) * (2 * a ^ 2) := by
    have : (I + 1) ^ 2 - s ^ 2 = (1 - Real.cos (2 * a)) * (2 * (I + 1) - (1 - Real.cos (2 * a))) := by
      rw [hs]; ring
    rw [this]; nlinarith
  have h5 : s ^ 2 * x ≤ 2 * (I + 1) * a ^ 4 := by
    calc _ ≤ ((I + 1) ^ 2 - s ^ 2) * (1 - Real.cos a) := key
      _ ≤ 2 * (I + 1) * (2 * a ^ 2) * (a ^ 2 / 2) := mul_le_mul h4 h1 h0 (by positivity)
      _ = _ := by ring
  rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos hroll 2)]; linarith

end Roller

#print axioms Roller.never_settles
#print axioms Roller.average_odds
#print axioms Roller.caught_le_fourth_power
#print axioms Roller.cyclic
