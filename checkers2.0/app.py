"""Tkinter GUI for Checkers AI (Minimax + Alpha-Beta Pruning + A* Search)."""

import math
import tkinter as tk

from ai import choose_move
from game import (
    BLACK,
    RED,
    apply_move,
    check_winner,
    count_pieces,
    get_legal_moves,
    initial_board,
)

CELL = 64
LIGHT, DARK = "#f0d9b5", "#b58863"
DEPTH_OPTIONS = {"Easy (Depth 2)": 2, "Medium (Depth 4)": 4, "Hard (Depth 5)": 5}


class CheckersApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Checkers AI — Alpha-Beta + A* Search")
        self.root.resizable(False, False)

        top = tk.Frame(root, padx=8, pady=6)
        top.pack(fill="x")

        self.depth_var = tk.StringVar(value="Medium (Depth 4)")
        tk.OptionMenu(top, self.depth_var, *DEPTH_OPTIONS).pack(side="left")
        tk.Button(top, text="Hint (A* + AB)", command=self.show_hint).pack(side="left", padx=6)
        tk.Button(top, text="New Game", command=self.reset).pack(side="right")

        self.canvas = tk.Canvas(root, width=CELL * 8, height=CELL * 8, highlightthickness=0)
        self.canvas.pack(padx=8)
        self.canvas.bind("<Button-1>", self.on_click)

        self.status_var = tk.StringVar()
        self.stats_var = tk.StringVar()
        tk.Label(root, textvariable=self.status_var, font=("Segoe UI", 11, "bold"), pady=4).pack()
        tk.Label(root, textvariable=self.stats_var, font=("Segoe UI", 9), fg="#444", pady=2).pack()

        self._pending_ai = None
        self.reset()

    def reset(self):
        if self._pending_ai is not None:
            self.root.after_cancel(self._pending_ai)
            self._pending_ai = None
        self.board = initial_board()
        self.turn = RED
        self.quiet_plies = 0
        self.selected = None
        self.last_move = None
        self.hint_move = None
        self.hint_astar = None
        self.busy = False
        self.game_over = False
        self.stats_var.set("Red = You | Black = AI  —  Click a Red piece or press Hint.")
        self._update_status()
        self._draw()

    def _depth(self):
        return DEPTH_OPTIONS[self.depth_var.get()]

    def _center(self, r, c):
        return c * CELL + CELL // 2, r * CELL + CELL // 2

    def _update_status(self):
        winner = check_winner(self.board, self.turn, self.quiet_plies)
        if winner is not None:
            self.game_over = True
            msg = "Draw (40-move rule)." if winner == 0 else ("You win!" if winner == RED else "AI wins!")
            self.status_var.set(f"Game Over — {msg}")
            return
        red, black = count_pieces(self.board)
        if self.turn == RED:
            moves = get_legal_moves(self.board, RED)
            cap = " (capture mandatory!)" if moves and moves[0][1] else ""
            self.status_var.set(f"Your turn{cap}  |  Red: {red}  Black: {black}")
        else:
            self.status_var.set(f"AI thinking...  |  Red: {red}  Black: {black}")

    def _draw(self):
        c = self.canvas
        c.delete("all")
        for r in range(8):
            for col in range(8):
                color = DARK if (r + col) % 2 else LIGHT
                c.create_rectangle(col * CELL, r * CELL, (col + 1) * CELL, (r + 1) * CELL, fill=color, outline="")

        if self.last_move:
            for r, col in (self.last_move[0][0], self.last_move[0][-1]):
                c.create_rectangle(col * CELL + 2, r * CELL + 2, (col + 1) * CELL - 2, (r + 1) * CELL - 2,
                                   outline="#2980b9", width=3)

        if self.selected:
            sr, sc = self.selected
            c.create_rectangle(sc * CELL + 2, sr * CELL + 2, (sc + 1) * CELL - 2, (sr + 1) * CELL - 2,
                               outline="#f1c40f", width=3)

        for r in range(8):
            for col in range(8):
                p = self.board[r][col]
                if p == 0:
                    continue
                x, y = self._center(r, col)
                fill = "#c0392b" if p > 0 else "#222222"
                rim = "#f5b7b1" if p > 0 else "#7f8c8d"
                rad = CELL // 2 - 8
                c.create_oval(x - rad, y - rad, x + rad, y + rad, fill=fill, outline=rim, width=2)
                if abs(p) == 2:
                    c.create_text(x, y, text="K", fill="#f1c40f", font=("Segoe UI", 16, "bold"))

        # Legal targets for selected piece.
        if self.selected and self.turn == RED and not self.game_over:
            for path, _ in get_legal_moves(self.board, RED):
                if path[0] == self.selected:
                    x, y = self._center(*path[-1])
                    c.create_oval(x - 8, y - 8, x + 8, y + 8, fill="#2ecc71", outline="#1e8449", width=2)

        # Hint overlay: Alpha-Beta move (gold arrow) + A* shortest safe path (green dashed line).
        if self.hint_move:
            pts = [coord for sq in self.hint_move[0] for coord in self._center(*sq)]
            c.create_line(*pts, fill="#f1c40f", width=4, arrow=tk.LAST)
        if self.hint_astar and len(self.hint_astar) >= 2:
            pts = [coord for sq in self.hint_astar for coord in self._center(*sq)]
            c.create_line(*pts, fill="#2ecc71", width=3, dash=(6, 4), arrow=tk.LAST)

    def _apply_and_advance(self, move):
        sr, sc = move[0][0]
        moved_piece = self.board[sr][sc]
        self.board = apply_move(self.board, move)
        self.quiet_plies = 0 if (move[1] or abs(moved_piece) == 1) else self.quiet_plies + 1
        self.last_move = move
        self.selected = None
        self.hint_move = None
        self.hint_astar = None
        self.turn = -self.turn
        self._update_status()
        self._draw()

    def on_click(self, event):
        if self.busy or self.game_over or self.turn != RED:
            return
        r, col = event.y // CELL, event.x // CELL
        if not (0 <= r < 8 and 0 <= col < 8):
            return

        legal = get_legal_moves(self.board, RED)
        if self.selected:
            matching = [m for m in legal if m[0][0] == self.selected and m[0][-1] == (r, col)]
            if matching:
                move = max(matching, key=lambda m: len(m[1]))
                self._apply_and_advance(move)
                if not self.game_over:
                    self.busy = True
                    self._pending_ai = self.root.after(120, self._ai_turn)
                return

        self.selected = (r, col) if any(m[0][0] == (r, col) for m in legal) else None
        self._draw()

    def _ai_turn(self):
        self._pending_ai = None
        move, stats = choose_move(self.board, BLACK, depth=self._depth())
        self.busy = False
        if move is None:
            self._update_status()
            return
        cost_txt = "blocked" if math.isinf(stats["astar_cost"]) else f"{stats['astar_cost']}"
        self.stats_var.set(
            f"AI: {stats['nodes']} nodes | {stats['elapsed_ms']:.0f} ms | "
            f"A* path cost: {cost_txt} ({stats['astar_nodes']} nodes)"
        )
        self._apply_and_advance(move)

    def show_hint(self):
        if self.busy or self.game_over or self.turn != RED:
            return
        move, stats = choose_move(self.board, RED, depth=self._depth())
        if move is None:
            return
        self.hint_move = move
        self.hint_astar = stats["astar_path"]
        cost_txt = "blocked" if math.isinf(stats["astar_cost"]) else f"{stats['astar_cost']}"
        self.stats_var.set(
            f"Hint (Gold=AB move, Green=A* path): {stats['nodes']} nodes | "
            f"{stats['elapsed_ms']:.0f} ms | A* cost: {cost_txt} ({stats['astar_nodes']} nodes)"
        )
        self._draw()


if __name__ == "__main__":
    root = tk.Tk()
    CheckersApp(root)
    root.mainloop()
