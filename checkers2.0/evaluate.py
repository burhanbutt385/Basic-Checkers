"""Self-checks and rubric evaluation benchmarks (Minimax vs Alpha-Beta, A*, W/L/D)."""

import math
import random
import time

from ai import astar_path, choose_move
from game import (
    BLACK,
    BLACK_KING,
    RED,
    RED_KING,
    apply_move,
    check_winner,
    count_pieces,
    get_legal_moves,
    initial_board,
)


def _empty_board():
    return [[0] * 8 for _ in range(8)]


def run_tests():
    # 1. Initial board & opening move count
    b = initial_board()
    assert count_pieces(b) == (12, 12)
    assert len(get_legal_moves(b, RED)) == 7

    # 2. Mandatory capture overrides normal moves
    b = _empty_board()
    b[5][2] = RED
    b[4][3] = BLACK
    b[5][6] = RED  # Has normal moves, must be ignored when capture exists
    moves = get_legal_moves(b, RED)
    assert len(moves) == 1 and moves[0] == (((5, 2), (3, 4)), ((4, 3),))

    # 3. DFS multi-jump capture chain
    b = _empty_board()
    b[6][1] = RED
    b[5][2] = BLACK
    b[3][4] = BLACK
    moves = get_legal_moves(b, RED)
    assert moves == [(((6, 1), (4, 3), (2, 5)), ((5, 2), (3, 4)))]

    # 4. Crowning on jump ends turn immediately (no second jump backwards)
    b = _empty_board()
    b[2][1] = RED
    b[1][2] = BLACK
    b[1][4] = BLACK
    moves = get_legal_moves(b, RED)
    assert moves == [(((2, 1), (0, 3)), ((1, 2),))]
    after = apply_move(b, moves[0])
    assert after[0][3] == RED_KING

    # 5. A* avoids threatened square and handles blocked piece
    b = _empty_board()
    b[3][2] = RED
    b[1][0] = BLACK  # Threatens (2, 1) via jump (1, 0) -> (3, 2) once RED leaves (3, 2)
    path, cost, expanded = astar_path(b, (3, 2), RED)
    assert path is not None and path[-1][0] == 0 and expanded > 0
    assert (2, 1) not in path and cost == 3

    b_blocked = _empty_board()
    b_blocked[2][1] = RED
    b_blocked[1][0] = RED
    b_blocked[1][2] = RED
    path, cost, _ = astar_path(b_blocked, (2, 1), RED)
    assert path is None and math.isinf(cost)

    # 6. A* king pursuit reaches adjacent square to opponent
    b_king = _empty_board()
    b_king[7][0] = RED_KING
    b_king[2][5] = BLACK_KING
    path, cost, _ = astar_path(b_king, (7, 0), RED)
    assert path is not None and abs(path[-1][0] - 2) == 1 and abs(path[-1][1] - 5) == 1

    # 7. Minimax and Alpha-Beta must produce identical optimal score with fewer nodes
    mid = initial_board()
    for p, idx in ((RED, 2), (BLACK, 3), (RED, 0), (BLACK, 1)):
        moves = get_legal_moves(mid, p)
        mid = apply_move(mid, moves[idx % len(moves)])
    _, s_mm = choose_move(mid, RED, depth=4, use_alpha_beta=False, use_astar=True)
    _, s_ab = choose_move(mid, RED, depth=4, use_alpha_beta=True, use_astar=True)
    assert s_mm["score"] == s_ab["score"], f"{s_mm['score']} != {s_ab['score']}"
    assert s_ab["nodes"] < s_mm["nodes"]

    print("[PASS] All 7 Checkers, A*, and Alpha-Beta self-checks passed.\n")


def _play_match(red_fn, black_fn, rng, random_opening_plies=2):
    board = initial_board()
    turn = RED
    quiet = 0
    plies = 0

    for _ in range(random_opening_plies):
        moves = get_legal_moves(board, turn)
        if not moves:
            break
        m = rng.choice(moves)
        piece = board[m[0][0][0]][m[0][0][1]]
        board = apply_move(board, m)
        quiet = 0 if (m[1] or abs(piece) == 1) else quiet + 1
        turn = -turn
        plies += 1

    while True:
        winner = check_winner(board, turn, quiet)
        if winner is not None:
            return winner, plies
        move = red_fn(board) if turn == RED else black_fn(board)
        piece = board[move[0][0][0]][move[0][0][1]]
        board = apply_move(board, move)
        quiet = 0 if (move[1] or abs(piece) == 1) else quiet + 1
        turn = -turn
        plies += 1


def run_benchmarks():
    print("=== 1. Minimax vs Alpha-Beta Pruning (Depth 5, Midgame Position) ===")
    mid = initial_board()
    for p, idx in ((RED, 2), (BLACK, 3), (RED, 0), (BLACK, 1), (RED, 3), (BLACK, 2)):
        moves = get_legal_moves(mid, p)
        mid = apply_move(mid, moves[idx % len(moves)])

    _, mm = choose_move(mid, RED, depth=5, use_alpha_beta=False, use_astar=False)
    _, ab_plain = choose_move(mid, RED, depth=5, use_alpha_beta=True, use_astar=False)
    _, ab_astar = choose_move(mid, RED, depth=5, use_alpha_beta=True, use_astar=True)

    for name, st in (
        ("Plain Minimax", mm),
        ("Alpha-Beta (no A* order)", ab_plain),
        ("Alpha-Beta + A* ordering", ab_astar),
    ):
        pruned = (1 - st["nodes"] / mm["nodes"]) * 100
        print(
            f"  {name:26s} | score={st['score']:5d} | nodes={st['nodes']:6d} "
            f"| pruned={pruned:5.1f}% | {st['elapsed_ms']:6.1f} ms"
        )

    print("\n=== 2. A* Pathfinding Metrics ===")
    cases = []

    b1 = _empty_board()
    b1[5][2] = RED
    cases.append(("Clear pawn -> king row", b1, (5, 2), RED))

    b2 = _empty_board()
    b2[4][3] = RED
    b2[2][1] = BLACK
    b2[2][5] = BLACK
    cases.append(("Pawn avoiding threats", b2, (4, 3), RED))

    b3 = _empty_board()
    b3[7][0] = RED_KING
    b3[2][5] = BLACK_KING
    b3[5][2] = RED
    cases.append(("King endgame pursuit", b3, (7, 0), RED))

    b4 = _empty_board()
    b4[2][1] = RED
    b4[1][0] = RED
    b4[1][2] = RED
    cases.append(("Blocked by own pieces", b4, (2, 1), RED))

    for label, b, start, player in cases:
        t0 = time.perf_counter()
        path, cost, expanded = astar_path(b, start, player)
        ms = (time.perf_counter() - t0) * 1000
        cost_str = "inf" if math.isinf(cost) else str(cost)
        plen = len(path) - 1 if path else 0
        print(f"  {label:24s} | steps={plen:2d} | cost={cost_str:4s} | nodes={expanded:2d} | {ms:.3f} ms")

    print("\n=== 3. Win / Loss / Draw Evaluation ===")
    rng = random.Random(42)

    def rand_agent(player):
        return lambda b: rng.choice(get_legal_moves(b, player))

    def ai_agent(player, depth, use_astar=True):
        return lambda b: choose_move(b, player, depth=depth, use_alpha_beta=True, use_astar=use_astar)[0]

    for label, n_games, r_fn, b_fn in (
        ("AI (AB+A* d=3) vs Random", 10, ai_agent(RED, 3, True), rand_agent(BLACK)),
        ("AI (AB+A* d=4) vs Shallow (d=2, no A*)", 6, ai_agent(RED, 4, True), ai_agent(BLACK, 2, False)),
    ):
        w = l = d = total_plies = 0
        for _ in range(n_games):
            res, plies = _play_match(r_fn, b_fn, rng)
            total_plies += plies
            if res == RED:
                w += 1
            elif res == BLACK:
                l += 1
            else:
                d += 1
        print(
            f"  {label:40s} | W={w} L={l} D={d} (avg {total_plies / n_games:.1f} plies)"
        )


if __name__ == "__main__":
    run_tests()
    run_benchmarks()
