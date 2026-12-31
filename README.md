# ReducedGOOP.jl

[!\[CI\](https://github.com/CLeARoboticsLab/ReducedGOOP.jl/actions/workflows/test.yml/badge.svg)](https://github.com/CLeARoboticsLab/ReducedGOOP.jl/actions/workflows/test.yml)
[!\[License\](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

This package solves games of ordered preference (GOOPs), in which each player has a hierarchy of objectives and constraints instead of a single cost. It derives the KKT conditions of the game symbolically, in a reduced form whose size grows polynomially with the number of preference levels, and solves them with interior-point and Levenberg–Marquardt methods. The game may depend on a vector of parameters, so it can be built once and solved again whenever the parameters change.

The package accompanies the paper [Breaking Exponential Complexity in Games of Ordered Preference: A Tractable Reformulation](https://arxiv.org/abs/2603.26950). If you find it useful in your work, please [cite the paper](#citation).

## What are GOOPs?

In a game of ordered preference, every player ranks its preferences by importance. A less important preference matters only among the choices that are already optimal for all the more important ones. For example, an autonomous car may first avoid a collision, then respect the speed limit, and only then try to arrive early. Other players make their own ranked decisions at the same time, and an equilibrium is a point from which no player can improve in its own ranking.

A preference is either an objective to minimize or a constraint h(x, θ) ≥ 0 to violate as little as possible. Constraints that must always hold are given separately.

## Why this package?

A GOOP can be solved through the KKT conditions of its nested problems, but writing them out in full gives a system that grows exponentially with the number of preference levels. The reduced system in this package grows polynomially. For quadratic objectives and linear constraints, both systems have the same primal solutions. In general the reduced system keeps every local equilibrium but may admit additional solutions; see the paper for details. The complete system is also available for comparison.

## Installation

`ReducedGOOP` needs Julia 1.13 or later. Install it together with `BlockArrays`, which splits the variables and parameters by player:

```javascript
import Pkg
Pkg.add(url = "https://github.com/CLeARoboticsLab/ReducedGOOP.jl")
Pkg.add("BlockArrays")
```

## Quickstart guide

Suppose we have two players, each choosing one number. Player 1 wants x₁ to match θ₁ + x₂/4 above all, and prefers a small x₁ otherwise. Player 2 does the same with the roles swapped:

```javascript
\begin{aligned}
\text{player 1:} \quad & \text{first } \min_{x_1} \left(x_1 - \theta_1 - x_2/4\right)^2, \quad \text{then } \min_{x_1} x_1^2, \quad \text{s.t. } x_1 + 2 \ge 0 \\
\text{player 2:} \quad & \text{first } \min_{x_2} \left(x_2 - \theta_2 - x_1/4\right)^2, \quad \text{then } \min_{x_2} x_2^2, \quad \text{s.t. } x_2 + 2 \ge 0
\end{aligned}
```

The first preference of each player leaves no freedom for the second, so the solution at θ = (1, −1) is x = (0.8, −0.8). We can encode this game and solve it as follows. Note that `preferences` lists each player's preferences from the *least* to the *most* important.

```html
<!-- example:start -->
```

```javascript
using BlockArrays: BlockArray
using ReducedGOOP

x = BlockArray(zeros(2), [1, 1])
θ = BlockArray([1.0, -1.0], [1, 1])
game = ParametricGOOP(
    x,
    θ;
    preferences = [
        Function[(x, θ) -> x[1]^2, (x, θ) -> (x[1] - (θ[1] + x[2] / 4))^2],
        Function[(x, θ) -> x[2]^2, (x, θ) -> (x[2] - (θ[2] + x[1] / 4))^2],
    ],
    is_prioritized_constraint = [[false, false], [false, false]],
    equality_constraints = [nothing, nothing],
    inequality_constraints = [(x, θ) -> [x[1] + 2], (x, θ) -> [x[2] + 2]],
)

kkt = generate_slacked_scholtes_reduced_kkt_system(game)
workspace = NewtonStepWorkspace(kkt, :normal)

ρ_schedule = [10.0^-k for k in 0:10]
z₀ = initialize_scholtes!(zeros(kkt.variable_dimension), kkt, θ, x, first(ρ_schedule); warm = false)
first_solve = solve(ConstrainedLM(), kkt, θ; z₀, workspace, options = LMOptions(; ρ_schedule))

θ_next = [1.2, -1.0]
ρ_schedule = [1e-7, 1e-8, 1e-9]
z₀ = warm_start(kkt, θ_next, first_solve, first(ρ_schedule))
second_solve = solve(ConstrainedLM(), kkt, θ_next; z₀, workspace, options = LMOptions(; ρ_schedule))

println(first_solve.status, " ", round.(first_solve.x; digits = 4))
println(second_solve.status, " ", round.(second_solve.x; digits = 4))
```

```html
<!-- example:end -->
```

This prints

```javascript
solved [0.8, -0.8]
solved [1.0133, -0.7467]
```

The second solve is warm-started from the first and reuses `kkt` and `workspace`, which only need to be built once. This is what you would do at every step of a receding-horizon controller.

Two things to keep in mind:

- The initial guess `x` must satisfy every inequality strictly, i.e., `is_feasible(game, x, θ).worst > 0`.
- To make a preference a constraint h(x, θ) ≥ 0 instead of an objective, set its entry in `is_prioritized_constraint` to `true` and let its function return h.

## Other formulations and solvers

The example uses the reduced system in Scholtes form with `ConstrainedLM`, which is a good default. `ProjectedLM` solves the same system. The package also provides the interior-point method `ReducedGOOP.PDIP` for the perturbed reduced system, the complete KKT systems, and `ReducedGOOP.solve_multi`, which solves one system from many initial guesses and merges the solutions that coincide. Each is documented in its docstring, e.g., type `?ReducedGOOP.PDIP` in the REPL.

## A fancier demo

For a better sense of the problems this package was built for, check out the intersection example in `experiments/intersection/Intersection.jl`. Two vehicles cross an intersection, and each one ranks reaching its goal, respecting a speed limit and minimizing control effort. The two vehicles rank their goal and the speed limit in opposite order.

To run it, clone this repository and start Julia in its root folder:

```javascript
import Pkg
Pkg.activate("experiments")
Pkg.instantiate()

include("experiments/intersection/Intersection.jl")
Intersection.demo()
```

This saves the solution and figures of both trajectories under `data/Intersection_open_loop/`.

The `experiments` folder also contains a two-arm robot carrying a pot past a child (`robotic_arm/Robotic_arm_final.jl`) and the studies behind the paper's results (`random_goop/` and `intersection/MonteCarlo_Intersection.jl`). The top of each file shows how to run it.

## Repository structure

| Folder                      | Contents                                                     |
| --------------------------- | ------------------------------------------------------------ |
| `src/`                      | The package: the game, the KKT systems and the solvers.      |
| `test/`                     | The test suite.                                              |
| `experiments/`              | The demos and studies, with their own Julia environment.     |
| `experiments/intersection/` | The two-vehicle intersection demo and its Monte Carlo study. |
| `experiments/random_goop/`  | The studies on randomly generated games.                     |
| `experiments/robotic_arm/`  | The two-arm robot demo.                                      |
| `experiments/common/`       | Code shared by the demos and studies.                        |
| `legacy/`                   | Earlier implementations and experiments, kept for reference. |

## Citation

```javascript
@article{lee2026breaking,
    title={Breaking Exponential Complexity in Games of Ordered Preference: A Tractable Reformulation},
    author={Dong Ho Lee and Jingqi Li and Lasse Peters and Georgios Bakirtzis and David Fridovich-Keil},
    year={2026},
    journal={arXiv preprint arXiv:2603.26950}
}
```
