import Init

/-!
A rational certificate for the square-patch Green difference.
Scale a dyadic interval by any common refinement k. Work with the resulting
numerators, clearing the reflection denominator b before each comparison.
All suffix values in a witness are nonnegative. The two signs of reflection
use the same step, with either p or m zero.
-/
namespace Kelvin

-- No constructor equality rewrites via propositional extensionality.
set_option genInjectivity false

theorem assoc (a b c : Nat) : (a*b)*c = a*(b*c) := by
  induction c with
  | zero => rfl
  | succ c ih => rw [Nat.mul_succ, Nat.mul_succ b, Nat.mul_add, ih]

theorem distribute (a b k : Nat) : (a+b)*k = a*k+b*k := by
  rw [Nat.mul_comm (a+b), Nat.mul_add, Nat.mul_comm k a, Nat.mul_comm k b]

theorem cancel {a b c : Nat} (h : a+c ≤ b+c) : a ≤ b := by
  induction c with
  | zero => exact h
  | succ _ ih => exact ih (Nat.le_of_succ_le_succ h)

theorem parts {a b : Bool} (h : (a && b) = true) : a = true ∧ b = true := by
  cases a <;> cases b <;> first | exact ⟨rfl,rfl⟩ | contradiction

structure Band where
  lo : Nat
  hi : Nat
  deriving DecidableEq

def InBand (k x : Nat) (s : Band) := s.lo*k ≤ x ∧ x ≤ s.hi*k

structure Weight where
  p : Nat
  m : Nat
  b : Nat

def twice (w : Weight) : Weight := ⟨2*w.p, 2*w.m, w.b⟩

/-- z = d + ((p-m)/b)y, no truncated subtraction. -/
def Link (w : Weight) (d y z : Nat) :=
  w.b*z + w.m*y = w.b*d + w.p*y

/-- Check lower and upper outward rounding by cross multiplication. -/
def stepOK (w : Weight) (d child out : Band) : Bool :=
  Nat.ble (w.b*out.lo + w.m*child.hi) (w.b*d.lo + w.p*child.lo) &&
  Nat.ble (w.b*d.hi + w.p*child.hi) (w.b*out.hi + w.m*child.lo)

theorem scalePair {a b c d x y z t : Nat} (k : Nat)
    (h : a*x + b*y ≤ c*z + d*t) :
    a*(x*k) + b*(y*k) ≤ c*(z*k) + d*(t*k) := by
  have r := Nat.mul_le_mul_right k h
  rw [distribute, distribute, assoc, assoc, assoc, assoc] at r
  exact r

/-- Signed output comparisons, before assuming the result fits in a Nat. -/
def Between (w : Weight) (k d y : Nat) (out : Band) : Prop :=
  w.b*(out.lo*k) + w.m*y ≤ w.b*d + w.p*y ∧
  w.b*d + w.p*y ≤ w.b*(out.hi*k) + w.m*y

theorem transport {w : Weight} {k d y : Nat} {u v out : Band}
    (ok : stepOK w u v out = true) (hd : InBand k d u) (hy : InBand k y v) :
    Between w k d y out := by
  have lo := scalePair k (Nat.le_of_ble_eq_true (parts ok).1)
  have hi := scalePair k (Nat.le_of_ble_eq_true (parts ok).2)
  constructor
  · exact Nat.le_trans (Nat.add_le_add (Nat.le_refl _) (Nat.mul_le_mul_left _ hy.2))
      (Nat.le_trans lo (Nat.add_le_add (Nat.mul_le_mul_left _ hd.1)
        (Nat.mul_le_mul_left _ hy.1)))
  · exact Nat.le_trans (Nat.add_le_add (Nat.mul_le_mul_left _ hd.2)
      (Nat.mul_le_mul_left _ hy.2)) (Nat.le_trans hi
        (Nat.add_le_add (Nat.le_refl _) (Nat.mul_le_mul_left _ hy.1)))

theorem step_sound {w : Weight} {k d y z : Nat} {u v out : Band}
    (hb : 0 < w.b) (ok : stepOK w u v out = true)
    (hd : InBand k d u) (hy : InBand k y v) (hz : Link w d y z) :
    InBand k z out := by
  have bounds := transport ok hd hy
  unfold Between at bounds
  rw [← show w.b*z + w.m*y = _ from hz] at bounds
  exact ⟨Nat.le_of_mul_le_mul_left (cancel bounds.1) hb,
         Nat.le_of_mul_le_mul_left (cancel bounds.2) hb⟩

/-- Any finite continuation of terms bounded by u, evaluated from the back.
There is no limit on how many images the continuation contains. -/
inductive Omitted (w : Weight) (k u : Nat) : Nat → Prop where
  | stop : Omitted w k u 0
  | more {d y z} : d ≤ u*k → Omitted w k u y → Link w d y z → Omitted w k u z

/-- A supersolution b*u+p*cap ≤ b*cap controls both signs, including p=0. -/
theorem tail_bound {w : Weight} {k u cap z : Nat}
    (hb : 0 < w.b) (budget : w.b*u + w.p*cap ≤ w.b*cap)
    (trace : Omitted w k u z) : InBand k z ⟨0,cap⟩ := by
  change 0*k ≤ z ∧ z ≤ cap*k
  rw [Nat.zero_mul]
  refine ⟨Nat.zero_le _, ?_⟩
  have bound := Nat.mul_le_mul_right k budget
  rw [distribute, assoc, assoc, assoc] at bound
  induction trace with
  | stop => exact Nat.zero_le _
  | @more d y z hd _ eq ih =>
    apply Nat.le_of_mul_le_mul_left _ hb
    apply Nat.le_trans (Nat.le_add_right _ (w.m*y))
    rw [show w.b*z + w.m*y = _ from eq]
    exact Nat.le_trans (Nat.add_le_add (Nat.mul_le_mul_left _ hd)
      (Nat.mul_le_mul_left _ ih)) bound

/-- Negative reflection -m/b. A decreasing image sequence supplies the
nonnegative suffixes used above, since m*y ≤ b*d whenever y ≤ d. -/
theorem alternating_budget {m b d y : Nat} (hm : m ≤ b) (hy : y ≤ d) :
    m*y ≤ b*d := Nat.mul_le_mul hm hy

theorem alternating_upper {m b d y z : Nat} (hb : 0 < b)
    (eq : b*z + m*y = b*d) : z ≤ d :=
  Nat.le_of_mul_le_mul_left (Nat.le_trans (Nat.le_add_right _ _) (Nat.le_of_eq eq)) hb

structure Report where
  band : Band
  ok : Bool
  deriving DecidableEq

def step (w : Weight) (d : Band) (child : Report) : Report :=
  let b := w.b
  let l := (b*d.lo + w.p*child.band.lo - w.m*child.band.hi) / b
  let r := (b*d.hi + w.p*child.band.hi + (b-1) - w.m*child.band.lo) / b
  let out := Band.mk l r
  ⟨out, stepOK w d child.band out && child.ok⟩

def scan (w : Weight) (f : Nat → Band) (cap : Nat) : Nat → Nat → Report
  | _, 0 => ⟨⟨0,cap⟩,true⟩
  | i, n+1 => step w (f i) (scan w f cap (i+1) n)

def Model (w : Weight) (k u : Nat) (f : Nat → Band) : Nat → Nat → Nat → Prop
  | _, 0, z => Omitted w k u z
  | i, n+1, z => ∃ d y, InBand k d (f i) ∧ Model w k u f (i+1) n y ∧ Link w d y z

theorem scan_sound {w : Weight} {k u cap i n z : Nat} {f : Nat → Band}
    (hb : 0 < w.b) (budget : w.b*u + w.p*cap ≤ w.b*cap)
    (valid : (scan w f cap i n).ok = true) (model : Model w k u f i n z) :
    InBand k z (scan w f cap i n).band := by
  induction n generalizing i z with
  | zero => exact tail_bound hb budget model
  | succ n ih =>
    obtain ⟨d,y,hd,rest,eq⟩ := model
    have checks := parts valid
    exact step_sound hb checks.1 hd (ih checks.2 rest) eq

def replay (w : Weight) (f : Nat → Band) (cap n : Nat) : Report :=
  step (twice w) (f 0) (scan w f cap 1 n)

theorem signed_enclosure {w : Weight} {k u cap n d y : Nat} {f : Nat → Band}
    (hb : 0 < w.b) (budget : w.b*u + w.p*cap ≤ w.b*cap)
    (valid : (replay w f cap n).ok = true) (direct : InBand k d (f 0))
    (images : Model w k u f 1 n y) :
    Between (twice w) k d y (replay w f cap n).band := by
  have checks := parts valid
  exact transport checks.1 direct (scan_sound hb budget checks.2 images)

/-- The direct term occurs once. The reflected pairs have twice the weight. -/
theorem kelvin_enclosure {w : Weight} {k u cap n d y z : Nat} {f : Nat → Band}
    (hb : 0 < w.b) (budget : w.b*u + w.p*cap ≤ w.b*cap)
    (valid : (replay w f cap n).ok = true) (direct : InBand k d (f 0))
    (images : Model w k u f 1 n y) (link : Link (twice w) d y z) :
    InBand k z (replay w f cap n).band := by
  have checks := parts valid
  exact step_sound (w := twice w) hb checks.1 direct (scan_sound hb budget checks.2 images) link


/-- Reciprocal-root bracket checked with integers. If a nonnegative rational
x/k lies in this squared cell it lies in the corresponding linear cell. -/
theorem square_reflect {x y : Nat} (h : x*x ≤ y*y) : x ≤ y := by
  apply Nat.le_of_not_lt
  intro lt
  have hx : 0 < x := Nat.lt_of_le_of_lt (Nat.zero_le y) lt
  have lower : y*y ≤ y*x := Nat.mul_le_mul_left _ (Nat.le_of_lt lt)
  exact Nat.not_lt_of_le h (Nat.lt_of_le_of_lt lower
    (Nat.mul_lt_mul_of_pos_right lt hx))

theorem root_bracket {k r x v : Nat} (hv : 0 < v)
    (lower : v*((r*k)*(r*k)) ≤ v*(x*x))
    (upper : v*(x*x) ≤ v*(((r+1)*k)*((r+1)*k))) :
    InBand k x ⟨r,r+1⟩ :=
  ⟨square_reflect (Nat.le_of_mul_le_mul_left lower hv),
   square_reflect (Nat.le_of_mul_le_mul_left upper hv)⟩

/-- An exact difference d = x - y loses at most one grid unit in either
direction. l+t+1 ≤ r and r+1 ≤ h+t are the two floor-gap checks. -/
theorem gap_bracket {k r t x y d l h : Nat}
    (left : l + (t+1) ≤ r) (right : r+1 ≤ h+t)
    (hx : InBand k x ⟨r,r+1⟩) (hy : InBand k y ⟨t,t+1⟩)
    (eq : d+y = x) : InBand k d ⟨l,h⟩ := by
  have low := Nat.mul_le_mul_right k left
  have high := Nat.mul_le_mul_right k right
  rw [distribute] at low
  rw [distribute h] at high
  constructor
  · apply cancel (c := y)
    rw [eq]
    exact Nat.le_trans (Nat.add_le_add (Nat.le_refl _) hy.2) (Nat.le_trans low hx.1)
  · apply cancel (c := y)
    rw [eq]
    exact Nat.le_trans hx.2 (Nat.le_trans high (Nat.add_le_add (Nat.le_refl _) hy.1))

/-- The K gate uses cross-products. Given a bound for the numerator A
(e.g. π a in common units), this proves L ≤ A/D ≤ H for every D > 0
in the certified band. The displayed inequalities also cover zero. -/
theorem calibration_gate {a d k l h : Nat} {num den : Band}
    (ha : InBand k a num) (hd : InBand k d den)
    (low : l*den.hi ≤ num.lo) (high : num.hi ≤ h*den.lo) :
    l*d ≤ a ∧ a ≤ h*d := by
  have lo := Nat.mul_le_mul_right k low
  have hi := Nat.mul_le_mul_right k high
  rw [assoc] at lo
  rw [assoc] at hi
  exact ⟨Nat.le_trans (Nat.mul_le_mul_left l hd.2) (Nat.le_trans lo ha.1),
         Nat.le_trans ha.2 (Nat.le_trans hi (Nat.mul_le_mul_left h hd.1))⟩

end Kelvin
