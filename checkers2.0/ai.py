"""AI components: A* Search (pathfinding/pursuit) + Minimax with Alpha-Beta Pruning."""

import heapq
import math
import time

from game import (
    RED,
    apply_move,
    get_legal_moves,
    in_bounds,
    piece_dirs,
    promotion_row,
)

WIN_SCORE = 10000


def _is_threatened(board, r, c, player, ignore_sq=None):
    """True if an adjacent enemy could jump over (r, c) into an empty square."""
    for dr in (-1, 1):
        for dc in (-1, 1):
            er, ec = r + dr, c + dc
            lr, lc = r - dr, c - dc
            if not (in_bounds(er, ec) and in_bounds(lr, lc)):
                continue
            enemy = board[er][ec]
            if enemy * player < 0 and (-dr, -dc) in piece_dirs(enemy):
                if board[lr][lc] == 0 or (lr, lc) == ignore_sq:
                    return True
    return False


def astar_path(board, start, player):
    """A* shortest safe path: to promotion row for men, to nearest enemy for kings.

    Returns (path, cost, nodes_expanded). Path is None if completely blocked.
    """
    sr, sc = start
    piece = board[sr][sc]
    if piece * player <= 0:
        return None, math.inf, 0

    is_king = abs(piece) == 2
    dirs = piece_dirs(piece)
    goal_row = promotion_row(player)

    if is_king:
        enemies = [
            (r, c)
            for r in range(8)
            for c in range(8)
            if board[r][c] * player < 0
        ]
        if not enemies:
            return [start], 0, 1

        def is_goal(r, c):
            return any(abs(r - er) == 1 and abs(c - ec) == 1 for er, ec in enemies)

        def heuristic(r, c):
            return min(max(abs(r - er), abs(c - ec)) - 1 for er, ec in enemies)
    else:
        def is_goal(r, c):
            return r == goal_row

        def heuristic(r, c):
            return abs(r - goal_row)

    # Admissible heuristic: each diagonal step costs >= 1 and reduces h by <= 1.
    heap = [(heuristic(sr, sc), 0, start)]
    best_g = {start: 0}
    parent = {}
    expanded = 0

    while heap:
        _, g, (r, c) = heapq.heappop(heap)
        if g > best_g.get((r, c), math.inf):
            continue
        expanded += 1
        if is_goal(r, c):
            path = [(r, c)]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.reverse()
            return path, g, expanded

        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if not in_bounds(nr, nc):
                continue
            occ = board[nr][nc]
            if (nr, nc) != start and occ != 0:
                if is_king or occ * player > 0:
                    continue  # Friendly pieces (and all pieces for kings) block the path.
                step_cost = 5  # Enemy piece on a pawn's lane adds breakthrough cost.
            else:
                step_cost = 3 if _is_threatened(board, nr, nc, player, start) else 1
            ng = g + step_cost
            if ng < best_g.get((nr, nc), math.inf):
                best_g[(nr, nc)] = ng
                parent[(nr, nc)] = (r, c)
                heapq.heappush(heap, (ng + heuristic(nr, nc), ng, (nr, nc)))

    return None, math.inf, expanded


def evaluate(board, use_astar=True):
    """Static board score from RED (+1) perspective; negative favors BLACK (-1)."""
    score = 0
    material = 0
    pieces = []

    for r in range(8):
        for c in range(8):
            p = board[r][c]
            if p == 0:
                continue
            sign = 1 if p > 0 else -1
            pieces.append((r, c, p, sign))
            center = 6 if (2 <= r <= 5 and 2 <= c <= 5) else 0
            if abs(p) == 2:
                material += sign * 180
                score += sign * (180 + center)
            else:
                advance = (7 - r) if sign == RED else r
                back_row = 12 if (r == 7 and sign == RED) or (r == 0 and sign == -1) else 0
                material += sign * 100
                score += sign * (100 + advance * 4 + center + back_row)

    # Integrate A* in endgames (<= 6 pieces) to guide promotion & king pursuit.
    # shortcut: skips A* inside deep midgame leaves for speed; upgrade with caching if depth > 6.
    if use_astar and len(pieces) <= 6:
        for r, c, p, sign in pieces:
            is_king = abs(p) == 2
            if is_king and material * sign < 0:
                continue  # Losing king should not run toward the opponent.
            _, cost, _ = astar_path(board, (r, c), sign)
            if cost < math.inf:
                score += sign * max(0, 14 - cost) * 3

    return score


def _order_moves(board, moves, player):
    """Order captures first, then moves minimizing A* path cost for better pruning."""
    scored = []
    for move in moves:
        path, captured = move
        if captured:
            scored.append((0, -len(captured), move))
            continue
        nxt = apply_move(board, move)
        _, cost, _ = astar_path(nxt, path[-1], player)
        scored.append((1, cost, move))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [m for _, _, m in scored]


def _minimax(board, depth, player, alpha, beta, use_alpha_beta, use_astar, stats):
    stats["nodes"] += 1
    moves = get_legal_moves(board, player)
    if not moves:
        return (-WIN_SCORE - depth) if player == RED else (WIN_SCORE + depth)
    if depth == 0:
        return evaluate(board, use_astar=use_astar)

    maximizing = player == RED
    best = -math.inf if maximizing else math.inf

    for move in moves:
        val = _minimax(
            apply_move(board, move),
            depth - 1,
            -player,
            alpha,
            beta,
            use_alpha_beta,
            use_astar,
            stats,
        )
        if maximizing:
            if val > best:
                best = val
            if use_alpha_beta:
                alpha = max(alpha, best)
                if beta <= alpha:
                    break
        else:
            if val < best:
                best = val
            if use_alpha_beta:
                beta = min(beta, best)
                if beta <= alpha:
                    break
    return best


def choose_move(board, player, depth=4, use_alpha_beta=True, use_astar=True):
    """Select best move using Minimax/Alpha-Beta with A* move ordering and evaluation."""
    t0 = time.perf_counter()
    moves = get_legal_moves(board, player)
    stats = {
        "score": 0,
        "nodes": 0,
        "elapsed_ms": 0.0,
        "astar_path": None,
        "astar_cost": math.inf,
        "astar_nodes": 0,
    }
    if not moves:
        return None, stats

    if use_astar and len(moves) > 1:
        moves = _order_moves(board, moves, player)

    maximizing = player == RED
    best_move = moves[0]
    best_score = -math.inf if maximizing else math.inf
    alpha, beta = -math.inf, math.inf

    for move in moves:
        val = _minimax(
            apply_move(board, move),
            depth - 1,
            -player,
            alpha,
            beta,
            use_alpha_beta,
            use_astar,
            stats,
        )
        if (maximizing and val > best_score) or (not maximizing and val < best_score):
            best_score = val
            best_move = move
        if use_alpha_beta:
            if maximizing:
                alpha = max(alpha, best_score)
            else:
                beta = min(beta, best_score)

    after = apply_move(board, best_move)
    path, cost, a_nodes = astar_path(after, best_move[0][-1], player)
    stats.update(
        score=best_score,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        astar_path=path,
        astar_cost=cost,
        astar_nodes=a_nodes,
    )
    return best_move, stats
