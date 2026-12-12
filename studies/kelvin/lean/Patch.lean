import Kelvin

/-! Replay the handoff geometry and both reflection signs with kernel reduction. -/
namespace Kelvin.Patch

def s : Nat := 2^128

-- 2h/a = 3/25, so 1 + (2nh/a)^2 = (625 + 9n²)/625.
def num := 625*s*s

def den (n : Nat) := 625 + 9*n*n

def gap (n : Nat) : Band :=
  let x := Nat.sqrt (num / den n)
  let y := Nat.sqrt (num / (den n + 625))
  ⟨x-y-1,x-y+1⟩

def down : Weight := ⟨0,1,2⟩
def up : Weight := ⟨1,0,2⟩
def u := (gap 161).hi

def negative : Band :=
  ⟨33462400737688082362712340587930603006, 33462400737688082362712340587930603013⟩

def positive : Band :=
  ⟨284010853760025071831510976815361668796, 284010853760025071831510976815361668803⟩

set_option maxRecDepth 4096
set_option maxHeartbeats 2000000

theorem down_replay : replay down gap u 160 = ⟨negative,true⟩ := by decide +kernel
theorem up_replay : replay up gap (2*u) 160 = ⟨positive,true⟩ := by decide +kernel

theorem handoff {k d y z : Nat}
    (source : InBand k d (gap 0)) (images : Model down k u gap 1 160 y)
    (balance : Link (twice down) d y z) : InBand k z negative := by
  have h := kelvin_enclosure (w := down) (cap := u) (by decide) (by decide +kernel)
    (congrArg Report.ok down_replay) source images balance
  rw [down_replay] at h
  exact h

/-- For q = -1/2 the signed output is d-y. This result does not require
a witness for a nonnegative difference. -/
theorem handoff_signed {k d y : Nat}
    (source : InBand k d (gap 0)) (images : Model down k u gap 1 160 y) :
    Between (twice down) k d y negative := by
  have h := signed_enclosure (w := down) (cap := u) (by decide) (by decide +kernel)
    (congrArg Report.ok down_replay) source images
  rw [down_replay] at h
  exact h

/-- Numerator bracket for 25 π times the common scale, in millimetres. -/
def mm : Band :=
  ⟨26725714601624168696492009329046769582516, 26725714601624168696492009329046769582517⟩

theorem calibration_mm {k d y z a : Nat}
    (source : InBand k d (gap 0)) (images : Model down k u gap 1 160 y)
    (balance : Link (twice down) d y z) (piBand : InBand k a mm) :
    798*z ≤ a ∧ a ≤ 799*z :=
  calibration_gate piBand (handoff source images balance) (by decide) (by decide)

-- Check every reciprocal distance by squaring, independent of how Nat.sqrt
-- finds a candidate. The final row supplies the first omitted term.
def rootOK (v r : Nat) : Bool :=
  Nat.ble (v*r*r) num && Nat.ble (num+1) (v*(r+1)*(r+1))

def rowOK (n : Nat) : Bool :=
  let x := Nat.sqrt (num / den n)
  let y := Nat.sqrt (num / (den n + 625))
  rootOK (den n) x && rootOK (den n + 625) y &&
    Nat.ble ((gap n).lo + (y+1)) x && Nat.ble (x+1) ((gap n).hi + y)

def rowsOK : Nat → Bool
  | 0 => rowOK 0
  | n+1 => rowOK (n+1) && rowsOK n

theorem all_roots : rowsOK 161 = true := by decide +kernel

end Kelvin.Patch
