-- Build-time tooling only. No imports from this file in the proof library.
import Patch
import Lean.Meta.Transform
import Lean.Util.CollectAxioms

open Lean Meta

private def checkParams (t : TheoremVal) : MetaM Nat :=
  forallTelescope t.type fun args _ => do
    let body ← Core.betaReduce (← zetaReduce (t.value.betaRev args.reverse true))
    let mut used : Nat := 0
    for a in args do
      if ← isProp (← inferType a) then
        unless body.containsFVar a.fvarId! do
          throwError "{t.name} ignores proof parameter {a}"
        used := used + 1
    return used

set_option maxHeartbeats 3000000 in
run_meta do
  let env ← getEnv
  let mut total : Nat := 0
  let mut binders : Nat := 0
  for mod in [`Kelvin, `Patch] do
    let some i := env.getModuleIdx? mod | throwError "missing {mod}"
    for name in env.header.moduleData[i]!.constNames.qsort Name.lt do
      let .thmInfo t ← getConstInfo name | continue
      if name.isInternal then continue
      let deps ← collectAxioms name
      unless deps.isEmpty do
        logError "{name} uses {deps.toList}"
        continue
      let n ← checkParams t
      logInfo m!"{name} [] Prop={n}"
      total := total + 1
      binders := binders + n
  if total == 0 then throwError "empty audit"
  logInfo m!"theorems={total} [] Prop={binders} unused=0"
