color_pattern_width = "#aaaaf2"
color_pattern_mix = "#cb83cb"
color_pattern_height = "#f57dac"


def plot_chessboard(canvas, p_width, p_height, w, h, dots=()):
    """Draw a chessboard, the features of its first row and column and the dots."""
    p_width += 1
    p_height += 1
    w_step, w_down, w_limit, h_step, h_down, h_limit = pre_plot(p_width, p_height, w, h)
    # too many squares to draw them
    if w_step < 1 or h_step < 1:
        return

    def plot_feature(x, y, color):
        dx, dy = w_step / 5.0, h_step / 5.0
        canvas.add_oval(x - dx, y - dy, x + dx, y + dy, color)

    # vertical lines and the features of the first row
    for i in range(w_down, w_limit + 1, w_step):
        canvas.add_line(i, h_down, i, h_limit)
        if i == w_down:
            plot_feature(i + w_step, h_down + h_step, color_pattern_mix)
        elif w_down < i < w_limit - 1 - w_step:
            plot_feature(i + w_step, h_down + h_step, color_pattern_width)

    # horizontal lines and the features of the first column
    for i in range(h_down, h_limit + 1, h_step):
        canvas.add_line(w_down, i, w_limit, i)
        if h_down < i < h_limit - 1 - h_step:
            plot_feature(w_down + w_step, i + h_step, color_pattern_height)

    # dots in the center of the squares, the first square is not part of the features
    for column, row in dots:
        x = w_down + (column + 1.5) * w_step
        y = h_down + (row + 1.5) * h_step
        dx, dy = w_step / 4, h_step / 4
        canvas.add_oval(x - dx, y - dy, x + dx, y + dy, "black")


def find_square(p_width, p_height, w, h, x, y):
    """Return the square (column, row) at a position of plot_chessboard().

    None for the outer squares, as they are not surrounded by features.
    """
    w_step, w_down, _, h_step, h_down, _ = pre_plot(p_width + 1, p_height + 1, w, h)
    if w_step < 1 or h_step < 1:
        return None
    column, row = int((x - w_down) // w_step) - 1, int((y - h_down) // h_step) - 1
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
