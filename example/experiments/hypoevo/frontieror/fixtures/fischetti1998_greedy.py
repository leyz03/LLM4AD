def solve(instance: dict, time_limit_s: int) -> dict:
    """PLUMBING FIXTURE for tests and --smoke runs only (test_frontieror.py, config_frontieror.json "smoke").
    Hand-written: never use it as a seed or submit it (the challenge allows no hand-edited algorithms).
    Greedy orienteering tour: from the current city, go to the reachable city with the best prize per unit of
    travel that still leaves time to return to the depot."""
    depot = int(instance['depot'])
    budget = instance['t0']
    prizes = {int(k): v for k, v in instance['prizes'].items()}
    travel = {}
    for key, value in instance['travel_times'].items():
        i, j = (int(x) for x in key.strip('()').split(','))
        travel[i, j] = travel[j, i] = value

    def dist(i, j):
        return travel[i, j]

    tour, used, current = [depot], 0, depot
    unvisited = set(prizes) - {depot}
    while True:
        best, best_ratio = None, -1.0
        for city in unvisited:
            step = dist(current, city)
            if used + step + dist(city, depot) <= budget:
                ratio = prizes[city] / (step + 1e-9)
                if ratio > best_ratio:
                    best, best_ratio = city, ratio
        if best is None:
            break
        used += dist(current, best)
        tour.append(best)
        unvisited.discard(best)
        current = best
    tour.append(depot)
    edges = [[min(a, b), max(a, b)] for a, b in zip(tour, tour[1:])]
    visited = tour[:-1]
    return {'objective_value': float(sum(prizes[v] for v in visited)), 'visited_nodes': visited,
            'edges': edges, 'tour': tour}
