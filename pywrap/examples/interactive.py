import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button
import pywrap.pynn.mlir as pynn
import pywrap.pynn as nn

# --- Configuration ---
N = 150
EPOCHS = 2500
UPDATE_EVERY = 25  # Redraw plot every N epochs
LEARNING_RATE = 0.02
MOMENTUM = 0.9
DEFAULT_EQ = "0.5 * x**3 - 1.5 * x + 0.5"

x_np = np.linspace(-2.0, 2.0, N).reshape(N, 1).astype(np.float32)

# Safe math namespace for evaluating user equations
SAFE_ENV = {
    "__builtins__": {},
    "np": np,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "pi": np.pi,
    "e": np.e,
}


def evaluate_equation(expr: str, x: np.ndarray) -> np.ndarray:
    """Parse and evaluate a user-typed equation over x."""
    cleaned = expr.strip().replace("^", "**")
    if not cleaned:
        raise ValueError("Equation cannot be empty.")

    env = {**SAFE_ENV, "x": x}
    raw = eval(cleaned, env)
    y = np.broadcast_to(np.asarray(raw, dtype=np.float32), x.shape).copy()

    if not np.all(np.isfinite(y)):
        raise ValueError("Equation produced NaN or Inf in [-2, 2].")
    return y


def build_model():
    """Create a fresh MLIRGraph MLP and optimizer for each run."""
    g = pynn.MLIRGraph(seed=42)

    x_id = g.input(nn.Shape(N, 1), label="x")
    target_id = g.input(nn.Shape(N, 1), label="target")

    h1 = pynn.linear(g, x_id, out=32, init=pynn.MLIRInit.He)
    h1_relu = pynn.relu(g, h1)
    pred_id = pynn.linear(g, h1_relu, out=1, init=pynn.MLIRInit.He)

    loss_id = pynn.mse_loss(g, pred_id, target_id)
    optimizer = pynn.SGD(lr=LEARNING_RATE, momentum=MOMENTUM)
    params = g.param_pairs()

    g.finalizeForward([pred_id, loss_id])
    g.compileBackward(loss_id)

    return g, x_id, target_id, pred_id, loss_id, optimizer, params


# --- Set up Interactive Matplotlib Figure ---
fig, ax = plt.subplots(figsize=(10, 6))
plt.subplots_adjust(bottom=0.22)  # Leave room for TextBox and Button

initial_y = evaluate_equation(DEFAULT_EQ, x_np)

(target_line,) = ax.plot(
    x_np, initial_y, "k--", label=f"Target: y = {DEFAULT_EQ}", linewidth=2.5
)
(pred_line,) = ax.plot(
    x_np, np.zeros_like(x_np), "r-", label="C++ Engine Prediction", linewidth=2
)
scatter_pts = ax.scatter(
    x_np, initial_y, color="blue", s=15, alpha=0.35, label="Training Samples"
)

title_obj = ax.set_title("Enter an equation below and click Calculate", fontsize=12)
ax.set_xlabel("x", fontsize=11)
ax.set_ylabel("y", fontsize=11)
ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")
ax.grid(True, linestyle=":", alpha=0.6)

# Track active training runs so clicking Calculate mid-run cleanly restarts
state = {"run_id": 0}


def update_y_limits(y_target: np.ndarray):
    y_min, y_max = float(np.min(y_target)), float(np.max(y_target))
    margin = max(0.5, 0.2 * (y_max - y_min))
    ax.set_ylim(y_min - margin, y_max + margin)


update_y_limits(initial_y)

# --- Widgets: Equation TextBox & Calculate Button ---
ax_box = plt.axes([0.14, 0.06, 0.62, 0.06])
text_box = TextBox(ax_box, "y = ", initial=DEFAULT_EQ)

ax_btn = plt.axes([0.78, 0.06, 0.14, 0.06])
calc_btn = Button(ax_btn, "Calculate", color="#e0e8ff", hovercolor="#b8ccff")


def run_training(_event=None):
    expr = text_box.text
    try:
        y_np = evaluate_equation(expr, x_np)
    except Exception as err:
        title_obj.set_text(f"Invalid equation: {err}")
        fig.canvas.draw_idle()
        return

    # Increment run_id to cancel any previous in-progress training loop
    state["run_id"] += 1
    current_run = state["run_id"]

    # Update target curve & scatter points
    target_line.set_ydata(y_np)
    target_line.set_label(f"Target: y = {expr.strip()}")
    scatter_pts.set_offsets(np.hstack([x_np, y_np]))
    update_y_limits(y_np)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    # Build fresh graph and load inputs
    g, x_id, target_id, pred_id, loss_id, optimizer, params = build_model()
    g.value(x_id).from_numpy(x_np)
    g.value(target_id).from_numpy(y_np)

    for epoch in range(EPOCHS):
        # Stop if window was closed or a new Calculate click started
        if not plt.fignum_exists(fig.number) or state["run_id"] != current_run:
            return

        g.forward()
        g.backward(loss_id)
        optimizer.step(params)

        if epoch % UPDATE_EVERY == 0 or epoch == EPOCHS - 1:
            loss_val = g.value(loss_id).to_numpy().item()
            if not np.isfinite(loss_val):
                title_obj.set_text(
                    f"Diverged at epoch {epoch} (NaN/Inf) — try a smaller scale or LR"
                )
                fig.canvas.draw_idle()
                return

            preds_np = g.value(pred_id).to_numpy()
            pred_line.set_ydata(preds_np)
            title_obj.set_text(
                f"Fitting: y = {expr.strip()}  |  Epoch: {epoch + 1}/{EPOCHS}  |  MSE Loss: {loss_val:.6f}"
            )
            fig.canvas.draw_idle()
            plt.pause(0.001)  # Yields to GUI event loop to render frame


calc_btn.on_clicked(run_training)
text_box.on_submit(run_training)  # Also triggers when pressing Enter

plt.show()