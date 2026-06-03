def can_exit(board, r, c):
    if not board.is_arrow(r, c):
        return False
    dr, dc = board.get_direction(r, c)
    nr, nc = r + dr, c + dc
    while board.inside(nr, nc):
        if not board.is_empty(nr, nc):
            return False
        nr += dr
        nc += dc
    return True


def find_legal_moves(board):
    moves = []
    for r in range(board.rows):
        for c in range(board.cols):
            if board.is_arrow(r, c) and can_exit(board, r, c):
                moves.append((r, c))
    return moves


def simulate_move(board, move):
    new_board = board.clone()
    new_board.remove_arrow(*move)
    return new_board


def _count_blocked_by(board, r, c):
    count = 0
    for ar in range(board.rows):
        for ac in range(board.cols):
            if not board.is_arrow(ar, ac) or (ar, ac) == (r, c):
                continue
            dr, dc = board.get_direction(ar, ac)
            nr, nc = ar + dr, ac + dc
            while board.inside(nr, nc):
                if (nr, nc) == (r, c):
                    count += 1
                    break
                if not board.is_empty(nr, nc):
                    break
                nr += dr
                nc += dc
    return count


def _score_move(board, move, prev_tap):
    sim = simulate_move(board, move)
    legal_before = len(find_legal_moves(board))
    legal_after = len(find_legal_moves(sim))
    opened = legal_after - legal_before
    blockers_removed = _count_blocked_by(board, *move)
    tap_distance = 0.0
    if prev_tap is not None:
        x, y = board.cell_center_to_screen_position(*move)
        px, py = prev_tap
        tap_distance = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
    return opened * 100 + blockers_removed * 50 - tap_distance * 0.2


def choose_move(board, legal_moves, previous_tap_position=None, mode="smart"):
    if not legal_moves:
        return None
    if mode == "simple":
        return legal_moves[0]
    return max(
        legal_moves,
        key=lambda m: _score_move(board, m, previous_tap_position),
    )


def build_dependency_graph(board):
    graph = {}
    for r in range(board.rows):
        for c in range(board.cols):
            if not board.is_arrow(r, c):
                continue
            deps = []
            dr, dc = board.get_direction(r, c)
            nr, nc = r + dr, c + dc
            while board.inside(nr, nc):
                if not board.is_empty(nr, nc):
                    deps.append((nr, nc))
                    break
                nr += dr
                nc += dc
            graph[(r, c)] = deps
    return graph
