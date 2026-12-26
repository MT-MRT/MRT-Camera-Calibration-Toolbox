color_pattern_width = "#aaaaf2"
color_pattern_mix = "#cb83cb"
color_pattern_height = "#f57dac"


def chessboard_layout(p_width, p_height, w, h):
    """Return the size of the squares and the position of the first one, all are integers."""
    columns, rows = p_width + 1, p_height + 1
    step = min((w - 2) // columns, (h - 2) // rows)
    return step, (w - step * columns) // 2, (h - step * rows) // 2


def plot_chessboard(canvas, p_width, p_height, w, h, dots=(), rounded=False):
    """Draw a chessboard like the printed target.

    Circles show the features of the first row and column.

    Args:
        canvas: PatternCanvas.
        p_width, p_height: Number of features.
        w, h: Size of the canvas.
        dots: Squares (column, row) with a dot, (0, 0) is the first one surrounded by features.
        rounded: Whether the border is round like the one of a radon target.
    """
    step, left, top = chessboard_layout(p_width, p_height, w, h)
    # too many squares to draw them
    if step < 1:
        return

    for column in range(p_width + 1):
        for row in range(column % 2, p_height + 1, 2):
            # direction of the round side
            dx = (column == p_width) - (column == 0) if rounded else 0
            dy = (row == p_height) - (row == 0) if rounded else 0
            canvas.add_square(left + column * step, top + row * step, step, dx, dy)

    def plot_circle(x, y, radius, color):
        canvas.add_oval(x - radius, y - radius, x + radius, y + radius, color)

    for column in range(p_width):
        color = color_pattern_width if column else color_pattern_mix
        plot_circle(left + (column + 1) * step, top + step, step / 5, color)
    for row in range(1, p_height):
        plot_circle(left + step, top + (row + 1) * step, step / 5, color_pattern_height)

    for column, row in dots:
        color = "black" if (column + row) % 2 else "white"
        plot_circle(left + (column + 1.5) * step, top + (row + 1.5) * step, step / 5, color)


def find_square(p_width, p_height, w, h, x, y):
    """Return the square (column, row) at a position of plot_chessboard().

    None for the outer squares, as they are not surrounded by features.
    """
    step, left, top = chessboard_layout(p_width, p_height, w, h)
    if step < 1:
        return None
    column, row = int((x - left) // step) - 1, int((y - top) // step) - 1
    if 0 <= column < p_width - 1 and 0 <= row < p_height - 1:
        return column, row
    return None


def plot_circle_grid(canvas, p_width, p_height, w, h, symmetric=True):
    """Draw all circles of a grid, the first row and column are colored."""
    p_height += p_height * int(not symmetric)
    w_step, w_down, _, h_step, h_down, _ = pre_plot(p_width, p_height, w, h)
    # too many circles to draw them
    if w_step < 1 or h_step < 1:
        return

    for i in range(p_width):
        # only every second position of an asymmetric grid has a circle
        first = 0 if symmetric else i % 2
        for j in range(first, p_height, 1 if symmetric else 2):
            if j == first:
                color = color_pattern_mix if i == 0 else color_pattern_width
            else:
                color = color_pattern_height if i == 0 else "white"
            x = i * w_step + w_down
            y = j * h_step + h_down
            # the circles of a symmetric grid do not touch each other
            dx, dy = (w_step * 0.3, h_step * 0.3) if symmetric else (0, 0)
            canvas.add_oval(x + dx, y + dy, x + w_step - dx, y + h_step - dy, color)


def pre_plot(p_width, p_height, w, h):
    w -= 2
    h -= 2

    w_step = int(w / p_width)
    w_down = w % p_width
    w_limit = w_step * p_width
    if w_down % 2 == 0:
        w_down = int(w_down / 2)
        w_limit += w_down
    else:
        w_down = int((w_down + 1) / 2)
        w_limit += w_down + 1

    h_step = int(h / p_height)
    h_down = h % p_height
    h_limit = h_step * p_height
    if h_down % 2 == 0:
        h_down = int(h_down / 2)
        h_limit += h_down
    else:
        h_down = int((h_down + 1) / 2)
        h_limit += h_down + 1

    return w_step, w_down, w_limit, h_step, h_down, h_limit


def plot_points(canvas, points, w, h, border=10):
    """Draw 2D points with the same scale for both axes."""
    low = points.min(axis=0)
    extent = points.max(axis=0) - low
    scale = min(
        (size - 2 * border) / e if e > 0 else float("inf") for size, e in zip((w, h), extent)
    )
    if scale == float("inf"):
        scale = 1
    for x, y in (points - low - extent / 2) * scale:
        x, y = float(x) + w / 2, float(y) + h / 2
        canvas.add_oval(x - 2, y - 2, x + 2, y + 2, "red")
