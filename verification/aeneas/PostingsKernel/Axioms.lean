import PostingsKernel.Registry
import PostingsKernel.Snapshot
import PostingsKernel.Source
import PostingsKernel.Varint
import PostingsKernel.Overlay
import PostingsKernel.Hits
import PostingsKernel.Regex
import PostingsKernel.TopK
import PostingsKernel.Phrase
import PostingsKernel.Query
import PostingsKernel.Discovery
import PostingsKernel.Comments
import PostingsKernel.RepeatPhrase
import PostingsKernel.EventRanges
import PostingsKernel.LiveRows
import PostingsKernel.BoundProximity
import PostingsKernel.Proofs

/-! Fails the build on `sorry` or any non-standard axiom. -/

open Lean Elab Command

run_cmd do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let ours := env.constants.map₁.toList.map (·.1) |>.filter fun decl =>
    (env.getModuleIdxFor? decl).any fun idx =>
      (`PostingsKernel).isPrefixOf env.header.moduleNames[idx]!
  if ours.isEmpty then throwError "found no declarations to check"
  ours.forM fun decl => do
    let extra := (← liftCoreM (collectAxioms decl)).filter (!allowed.contains ·)
    unless extra.isEmpty do throwError "{decl} depends on {extra}"
  logInfo m!"no unexpected axioms in {ours.length} declarations"

#print axioms repo_reaper_postings_kernel.intersect_spec
#print axioms repo_reaper_postings_kernel.union_spec
