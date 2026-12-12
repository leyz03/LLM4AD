# Reference solver for hoffman1993's generated instances (docs/frontieror/README.md §20). Not a contest program and
# never shown to the model: it decides which generated instances are kept (the organisers keep instances Gurobi can
# solve; this is the open-source stand-in) and its objective can tighten an instance's reference. A plain CP-SAT model:
# one Boolean per rotation, each flight leg covered exactly once, base constraints with hours scaled to integers.


def solve(instance: dict, time_limit_s: int) -> dict:
    import math
    import time
    from ortools.sat.python import cp_model

    start = time.time()
    rows = instance['dimensions']['num_rows']
    columns = instance['constraint_matrix_A']['columns']
    cost = instance['cost_vector']
    n = len(columns)
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f'x{j}') for j in range(n)]
    cover = [[] for _ in range(rows)]
    for j, col in enumerate(columns):
        for r in col:
            cover[r].append(x[j])
    for r in range(rows):
        model.AddExactlyOne(cover[r])
    base = instance.get('base_constraints') if instance.get('has_base_constraints') else None
    if base:
        scale = 1000  # hours with up to 3 decimals stay exact; the bounds are rounded inwards, so a solution is feasible
        for k in range(base['num_constraints']):
            row = base['D_matrix']['rows'][k]
            terms = [(round(v * scale), x[j]) for j, v in enumerate(row) if v]
            expr = sum(c * v for c, v in terms)
            model.Add(expr >= math.ceil(base['lower_bounds_d1'][k] * scale - 1e-9))
            model.Add(expr <= math.floor(base['upper_bounds_d2'][k] * scale + 1e-9))
    model.Minimize(sum(int(c) * v for c, v in zip(cost, x)))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 2
    solver.parameters.max_time_in_seconds = max(1.0, time_limit_s - (time.time() - start) - 3.0)
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {'objective_value': 0.0, 'selected_rotations': [], 'variable_values': {}}
    chosen = [j for j in range(n) if solver.Value(x[j])]
    picked = set(chosen)
    return {'objective_value': float(sum(cost[j] for j in chosen)), 'selected_rotations': chosen,
            'variable_values': {str(j): float(j in picked) for j in range(n)}}
