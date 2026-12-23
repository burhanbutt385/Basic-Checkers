"""Core 8x8 Checkers (American Draughts) rules and board helpers."""

RED, BLACK = 1, -1  # Human = RED (moves up to row 0), AI = BLACK (moves down to row 7)
RED_KING, BLACK_KING = 2, -2
DRAW_PLY_LIMIT = 80  # 40 moves per side without a capture or pawn move


def initial_board():
    board = [[0] * 8 for _ in range(8)]
    for r in range(3):
        for c in range(8):
            if (r + c) % 2 == 1:
                board[r][c] = BLACK
    for r in range(5, 8):
        for c in range(8):
            if (r + c) % 2 == 1:
                board[r][c] = RED
    return board


def clone_board(board):
    return [row[:] for row in board]


def in_bounds(r, c):
    return 0 <= r < 8 and 0 <= c < 8


def piece_dirs(piece):
    if abs(piece) == 2:
        return ((-1, -1), (-1, 1), (1, -1), (1, 1))
    dr = -1 if piece > 0 else 1
    return ((dr, -1), (dr, 1))


def promotion_row(player):
    return 0 if player == RED else 7


def _jump_chains(board, r, c, piece, player):
    """DFS to enumerate all maximal capture chains starting from (r, c)."""
    chains = []
    for dr, dc in piece_dirs(piece):
        mr, mc = r + dr, c + dc
        lr, lc = r + 2 * dr, c + 2 * dc
        if in_bounds(lr, lc) and board[mr][mc] * player < 0 and board[lr][lc] == 0:
            nxt = clone_board(board)
            nxt[r][c] = 0
            nxt[mr][mc] = 0
            promoted = abs(piece) == 1 and lr == promotion_row(player)
            nxt[lr][lc] = player * 2 if promoted else piece
            # Standard draughts: crowning ends the turn immediately.
            sub = [] if promoted else _jump_chains(nxt, lr, lc, piece, player)
            if sub:
                for path, caps in sub:
                    chains.append((((r, c),) + path, ((mr, mc),) + caps))
            else:
                chains.append((((r, c), (lr, lc)), ((mr, mc),)))
    return chains


def get_legal_moves(board, player):
    """Return list of (path, captured) moves; captures are mandatory if available."""
    captures, steps = [], []
    for r in range(8):
        for c in range(8):
            piece = board[r][c]
            if piece * player <= 0:
                continue
            jumps = _jump_chains(board, r, c, piece, player)
            if jumps:
                captures.extend(jumps)
            elif not captures:
                for dr, dc in piece_dirs(piece):
                    nr, nc = r + dr, c + dc
                    if in_bounds(nr, nc) and board[nr][nc] == 0:
                        steps.append((((r, c), (nr, nc)), ()))
    return captures if captures else steps


def apply_move(board, move):
    """Return a new board after applying move = (path, captured)."""
    path, captured = move
    nxt = clone_board(board)
    sr, sc = path[0]
    er, ec = path[-1]
    piece = nxt[sr][sc]
    if piece == 0:
        raise ValueError(f"No piece at start square {(sr, sc)}")
    nxt[sr][sc] = 0
    for cr, cc in captured:
        nxt[cr][cc] = 0
    player = RED if piece > 0 else BLACK
    if abs(piece) == 1 and er == promotion_row(player):
        piece = player * 2
    nxt[er][ec] = piece
    return nxt


def count_pieces(board):
    red = sum(1 for row in board for p in row if p > 0)
    black = sum(1 for row in board for p in row if p < 0)
    return red, black


def check_winner(board, next_player, quiet_plies=0):
    """Return RED, BLACK, 0 (draw), or None (game ongoing)."""
    if quiet_plies >= DRAW_PLY_LIMIT:
        return 0
    if not get_legal_moves(board, next_player):
        return -next_player
    return None
