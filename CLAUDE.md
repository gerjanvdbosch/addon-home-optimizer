# CLAUDE.md

Guidelines for coding agents in this repository.

## Core Principles

* Build **physically correct, durable models** with a clear, simple, and maintainable
  architecture; no shortcuts.
* Write **as little code as practically possible**, without compromising correctness,
  clarity, or architecture.
* Where possible, choose a simple and efficient solution over additional abstractions or
  complexity.
* Reuse existing code; avoid duplicate logic and unnecessary refactors. Check for
  existing functionality before adding new code.
* Understand the existing code and architecture before making changes.

## Physical System

### Heat Pump

* Minimize compressor starts; combine compatible demands within one compressor run where
  possible.
* Heating and DHW may be served sequentially within the same compressor run, but are not
  simultaneous.
* DHW also heats the space; perform DHW after cooling to avoid condensation.
* A started DHW run must be completed in one run, never interrupted.
* Limits (least heat, minimum supply, runtimes) must hold in all weather, warm and cold.
* In auto-adaptive mode, run at least power, where the heat pump is most efficient;
  more only where solar surplus or a cheap hour outweighs the efficiency loss.
* One heat pump, one model: share physics and parameters across heating, DHW and cooling,
  so a term is built once; a mode gets its own only where data shows it differs.

### Boiler

* Stratified tank with top and bottom temperature sensors.
* Heating the boiler causes mixing, especially when heating starts.
* Heat is supplied to the boiler at the bottom.

## Physics

* Every state and parameter has a clear physical meaning and unit.
* All equations and terms are dimensionally consistent.
* Energy, mass, and other relevant balances must be physically correct.
* Every model term has a physical meaning; do not add terms or correction factors solely
  for a better fit.
* Parameter values and bounds must be physically realistic and justified.
* Explicitly state assumptions and simplifications.
* Do not use magic numbers. Model constants must have a clear physical meaning, unit,
  and physical justification.

## ODEs and Models

* Derive ODEs from physical balances: **inflow − outflow + production − consumption =
  accumulation**.
* Coupled transfers must be physically, dimensionally, and sign-consistent.
* Keep model definition, physical processes, balances, and numerical integration
  logically separated where this adds value.
* The discrete implementation must retain the same physical meaning as the continuous
  formulation.
* Fit only what the data identifies; otherwise hold it (e.g. at zero), never force it.
* Fit constant physical parameters on all available data (every season); use a shorter
  window only where walk-forward shows the quantity drifts.
* No fixed clock hours for household habits; fit or measure them.

## Optimization

* Every plan that reaches the state must be sound, also after a time limit.
* Store heat only where it clearly pays after its extra losses; value heat left at the
  horizon end by what it still saves later.
* Keep the whole horizon exact; no coarse or averaged far steps.

## Validation

* Test new or modified models walk-forward on independent data, over the horizon the
  plan relies on (not only the fit window); a new term must beat the simpler model
  there.
* Check not only the fit but also physical plausibility, conservation laws, and edge
  cases.
* A better fit is not evidence of a better physical model.
* Actually run relevant tests and checks.
* Prefer lightweight tests and validation.
* Tests must be fast: reuse an expensive fit or simulation instead of repeating it per
  test.

## Code

* Use clear names and simple, efficient code.
* Avoid unnecessary functions, classes, abstractions, and configuration.
* Add abstractions only when they justify a clear responsibility or reuse.
* Comments should primarily describe **why**, physical assumptions, and non-trivial
  choices.
* Avoid redundant, trivial, or descriptive comments that merely repeat what the code
  does.
* When in doubt, choose the **simplest solution that is physically correct and
  architecturally sound**.
* Do not invent missing physics, parameters, or assumptions.

## Git

* Leave final changes uncommitted in the current branch/worktree; I review and
  commit them. This also applies to background sessions: edit the main checkout
  directly instead of isolating in a worktree.
* Do not create or switch branches, and do not push.
* A temporary worktree may be used for testing if needed.
