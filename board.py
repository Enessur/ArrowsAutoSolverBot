from enum import Enum


class Cell(str, Enum):
    EMPTY = "."
    UP = "^"
    DOWN = "v"
    LEFT = "<"
    RIGHT = ">"
    BLOCK = "#"


ARROW_CELLS = {Cell.UP, Cell.DOWN, Cell.LEFT, Cell.RIGHT}

DIRECTIONS = {
    Cell.UP: (-1, 0),
    Cell.DOWN: (1, 0),
    Cell.LEFT: (0, -1),
    Cell.RIGHT: (0, 1),
}


class Board:
    def __init__(self, rows, cols, top_left_x, top_left_y, cell_size):
        self.rows = rows
        self.cols = cols
        self.top_left_x = top_left_x
        self.top_left_y = top_left_y
        self.cell_size = cell_size
        self.grid = [[Cell.EMPTY for _ in range(cols)] for _ in range(rows)]

    def inside(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def get(self, r, c):
        return self.grid[r][c]

    def set(self, r, c, value):
        self.grid[r][c] = value

    def is_empty(self, r, c):
        return self.grid[r][c] == Cell.EMPTY

    def is_arrow(self, r, c):
        return self.grid[r][c] in ARROW_CELLS

    def is_block(self, r, c):
        return self.grid[r][c] == Cell.BLOCK

    def get_direction(self, r, c):
        return DIRECTIONS.get(self.grid[r][c])

    def remove_arrow(self, r, c):
        if self.is_arrow(r, c):
            self.grid[r][c] = Cell.EMPTY

    def remaining_arrow_count(self):
        return sum(1 for row in self.grid for cell in row if cell in ARROW_CELLS)

    def cell_center_to_screen_position(self, r, c):
        x = self.top_left_x + int((c + 0.5) * self.cell_size)
        y = self.top_left_y + int((r + 0.5) * self.cell_size)
        return x, y

    def clone(self):
        b = Board(self.rows, self.cols, self.top_left_x, self.top_left_y, self.cell_size)
        b.grid = [row[:] for row in self.grid]
        return b

    def print_ascii(self):
        for row in self.grid:
            print(" ".join(c.value for c in row))
