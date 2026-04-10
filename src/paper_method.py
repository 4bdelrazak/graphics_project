from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from simulate_compare import SceneConfig, SimulationResult


# Paper anchor:
# Lu & Zheng parameterize cloth with the same smooth basis for geometry and motion,
#   x(xi1, xi2) = sum_j N_j(xi1, xi2) q_j
# where N_j are smooth basis functions and q_j are control-point positions.
# In this project, build_spline_weights(...) and sample_surface(...) are the code
# locations where that paper idea becomes concrete.
SPLINE_CONTROL_GRID = (8, 12)
SPLINE_SAMPLE_GRID = (36, 54)


def build_spline_weights(sample_shape: tuple[int, int]) -> np.ndarray:
    rows, cols = sample_shape
    us = np.linspace(0.0, 1.0, cols)
    vs = np.linspace(0.0, 1.0, rows)
    bu = bspline_basis_matrix(SPLINE_CONTROL_GRID[1], 3, us)
    bv = bspline_basis_matrix(SPLINE_CONTROL_GRID[0], 3, vs)
    weights = np.einsum("va,ub->vuab", bv, bu)
    return weights.reshape(rows * cols, SPLINE_CONTROL_GRID[0] * SPLINE_CONTROL_GRID[1])


def open_uniform_knots(control_count: int, degree: int) -> np.ndarray:
    interior = control_count - degree - 1
    if interior <= 0:
        return np.concatenate([np.zeros(degree + 1), np.ones(degree + 1)])
    inner = np.linspace(0.0, 1.0, interior + 2)[1:-1]
    return np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])


def bspline_basis_matrix(control_count: int, degree: int, parameters: np.ndarray) -> np.ndarray:
    knots = open_uniform_knots(control_count, degree)
    params = np.where(parameters >= 1.0, 1.0 - 1e-9, parameters)

    basis = np.zeros((len(knots) - 1, len(params)), dtype=np.float64)
    for i in range(len(knots) - 1):
        left = knots[i]
        right = knots[i + 1]
        basis[i] = np.where((params >= left) & (params < right), 1.0, 0.0)

    for current_degree in range(1, degree + 1):
        next_basis = np.zeros((len(knots) - current_degree - 1, len(params)), dtype=np.float64)
        for i in range(next_basis.shape[0]):
            left_denom = knots[i + current_degree] - knots[i]
            right_denom = knots[i + current_degree + 1] - knots[i + 1]
            if left_denom > 1e-8:
                next_basis[i] += ((params - knots[i]) / left_denom) * basis[i]
            if right_denom > 1e-8:
                next_basis[i] += ((knots[i + current_degree + 1] - params) / right_denom) * basis[i + 1]
        basis = next_basis

    return basis[:control_count].T


def sample_surface(control_points: np.ndarray, weights_flat: np.ndarray, sample_shape: tuple[int, int]) -> np.ndarray:
    """Evaluate the smooth surface x(xi1, xi2) = sum_j N_j(xi1, xi2) q_j."""
    surface = weights_flat @ control_points.reshape(-1, 3)
    return surface.reshape(sample_shape[0], sample_shape[1], 3)


def simulate_spline_cloth(
    scene: "SceneConfig",
    *,
    simulate_mass_spring_grid: Callable[..., "SimulationResult"],
    simulation_result_type: type["SimulationResult"],
) -> "SimulationResult":
    """Project a proxy cloth motion into a smooth control lattice, then resample it."""
    proxy_shape = (20, 30)
    proxy_result = simulate_mass_spring_grid(
        scene,
        proxy_shape,
        stiffness_multiplier=0.08,
        wind_multiplier=1.0,
        drag=0.35,
        substeps=12,
        force_limit=30.0,
        velocity_limit=7.2,
        solver_name="paper_proxy",
        solver_note=(
            "Dense physical proxy cloth used only to supply a plausible target motion before fitting "
            "that motion into a reduced cubic B-spline surface."
        ),
    )

    fit_weights = build_spline_weights(proxy_shape)
    render_weights = build_spline_weights(SPLINE_SAMPLE_GRID)
    sample_to_control = np.linalg.pinv(fit_weights, rcond=1e-6)

    frames = np.zeros((proxy_result.frames.shape[0], SPLINE_SAMPLE_GRID[0], SPLINE_SAMPLE_GRID[1], 3), dtype=np.float64)
    for frame_index, proxy_frame in enumerate(proxy_result.frames):
        control = (sample_to_control @ proxy_frame.reshape(-1, 3)).reshape(SPLINE_CONTROL_GRID[0], SPLINE_CONTROL_GRID[1], 3)
        frames[frame_index] = sample_surface(control, render_weights, SPLINE_SAMPLE_GRID)

    rest_control = (sample_to_control @ proxy_result.rest_positions.reshape(-1, 3)).reshape(SPLINE_CONTROL_GRID[0], SPLINE_CONTROL_GRID[1], 3)
    rest_surface = sample_surface(rest_control, render_weights, SPLINE_SAMPLE_GRID)

    return simulation_result_type(
        solver="paper_spline",
        frames=frames,
        rest_positions=rest_surface,
        dof_count=SPLINE_CONTROL_GRID[0] * SPLINE_CONTROL_GRID[1] * 3,
        solver_note=(
            "Paper-inspired cubic B-spline cloth built by fitting a physically simulated cloth target "
            "into a smooth cubic control lattice and resampling that same basis."
        ),
    )
