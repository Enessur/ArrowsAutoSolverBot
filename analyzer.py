import json

from solver import (
    find_legal_moves,
    choose_move,
    simulate_move,
    build_dependency_graph,
)


def _max_dependency_depth(graph):
    memo = {}

    def depth(node, stack):
        if node in memo:
            return memo[node]
        if node in stack:
            return 0
        stack.add(node)
        best = 0
        for dep in graph.get(node, []):
            if dep in graph:
                best = max(best, 1 + depth(dep, stack))
        stack.discard(node)
        memo[node] = best
        return best

    if not graph:
        return 0
    return max(depth(n, set()) for n in graph.keys())


def analyze(board, mode="smart"):
    metrics = {
        "total_arrows": board.remaining_arrow_count(),
        "total_moves": 0,
        "legal_moves_per_step": [],
        "critical_move_count": 0,
        "tap_distances": [],
        "completed": False,
        "blocker_count": 0,
    }

    initial_graph = build_dependency_graph(board)
    metrics["max_dependency_depth"] = _max_dependency_depth(initial_graph)
    metrics["blocker_count"] = sum(1 for deps in initial_graph.values() if deps)

    sim = board.clone()
    prev_pos = None
    safety = sim.rows * sim.cols * 4

    while sim.remaining_arrow_count() > 0 and safety > 0:
        legal = find_legal_moves(sim)
        if not legal:
            break
        metrics["legal_moves_per_step"].append(len(legal))
        if len(legal) == 1:
            metrics["critical_move_count"] += 1
        move = choose_move(sim, legal, prev_pos, mode)
        x, y = sim.cell_center_to_screen_position(*move)
        if prev_pos is not None:
            d = ((x - prev_pos[0]) ** 2 + (y - prev_pos[1]) ** 2) ** 0.5
            metrics["tap_distances"].append(d)
        prev_pos = (x, y)
        sim = simulate_move(sim, move)
        metrics["total_moves"] += 1
        safety -= 1

    metrics["completed"] = sim.remaining_arrow_count() == 0

    legals = metrics["legal_moves_per_step"]
    metrics["average_legal_moves"] = round(sum(legals) / len(legals), 3) if legals else 0
    metrics["min_legal_moves"] = min(legals) if legals else 0
    metrics["average_branching_factor"] = metrics["average_legal_moves"]

    taps = metrics["tap_distances"]
    metrics["average_tap_distance"] = round(sum(taps) / len(taps), 2) if taps else 0
    metrics["max_tap_distance"] = round(max(taps), 2) if taps else 0

    metrics["difficulty_score"] = round(
        metrics["total_moves"] * 1.0
        + metrics["max_dependency_depth"] * 2.5
        + metrics["critical_move_count"] * 4.0
        - metrics["average_legal_moves"] * 1.5,
        2,
    )
    return metrics


def export_json(metrics, path):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
