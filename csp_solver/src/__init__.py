"""Runtime CSP layer for the GE2340 timetable project.

Public surface (also what ``load_external_csp_solver`` looks for):

    from csp_solver.src import CSPSolver, create_solver, solve, solve_crns
"""

from .model import Candidate, Problem, build_problem, combo_mask, describe
from .solver import CSPSolver, create_solver, solve, solve_crns

__all__ = [
    "CSPSolver",
    "Candidate",
    "Problem",
    "build_problem",
    "combo_mask",
    "create_solver",
    "describe",
    "solve",
    "solve_crns",
]
