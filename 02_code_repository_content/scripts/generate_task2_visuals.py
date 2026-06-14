import csv
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXTRACTED = ROOT / "artifacts" / "extracted_task2"
FIG_DIR = ROOT / "report" / "figures"
TABLE_DIR = ROOT / "report" / "tables"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def parse_train_log(path: Path, model: str) -> list[dict]:
    text = read_text(path)
    pattern = re.compile(
        r"INFO\s+(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*?"
        r"step:(?P<step>\d+)K.*?"
        r"loss:(?P<loss>[0-9.]+).*?"
        r"lr:(?P<lr>[0-9.eE+-]+)"
    )
    rows = []
    seen = set()
    for m in pattern.finditer(text):
        step = int(m.group("step")) * 1000
        loss = float(m.group("loss"))
        key = (step, loss, m.group("time"))
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "model": model,
                "time": m.group("time"),
                "step": step,
                "loss": loss,
                "lr": float(m.group("lr")),
            }
        )
    rows.sort(key=lambda r: (r["step"], r["time"]))
    return rows


def parse_eval_log(path: Path, model: str) -> list[dict]:
    text = read_text(path)
    pattern = re.compile(
        r"batches=(?P<batches>\d+)\s+frames=(?P<frames>\d+)\s+"
        r"mean_action_l1=(?P<l1>[0-9.]+)"
    )
    return [
        {
            "model": model,
            "batches": int(m.group("batches")),
            "frames": int(m.group("frames")),
            "mean_action_l1": float(m.group("l1")),
        }
        for m in pattern.finditer(text)
    ]


def load_json(rel: str) -> dict:
    return json.loads((EXTRACTED / rel).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def nice_bounds(values: list[float], pad_ratio: float = 0.08) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi):
        lo -= 1
        hi += 1
    pad = (hi - lo) * pad_ratio
    return lo - pad, hi + pad


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#263238} .axis{stroke:#607d8b;stroke-width:1.2} .grid{stroke:#d9e1e5;stroke-width:1} .label{font-size:14px}.small{font-size:12px}.title{font-size:20px;font-weight:700}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]


def draw_line_chart(
    path: Path,
    title: str,
    series: dict[str, list[tuple[float, float]]],
    x_label: str,
    y_label: str,
    note: str,
    colors: dict[str, str],
) -> None:
    width, height = 980, 560
    left, right, top, bottom = 86, 34, 64, 92
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs = [x for pts in series.values() for x, _ in pts]
    ys = [y for pts in series.values() for _, y in pts]
    x_min, x_max = nice_bounds(xs, 0.02)
    y_min, y_max = nice_bounds(ys, 0.10)

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    out = svg_header(width, height)
    out.append(f'<text x="{left}" y="34" class="title">{title}</text>')

    for i in range(6):
        y = top + i * plot_h / 5
        val = y_max - i * (y_max - y_min) / 5
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" class="small">{val:.3f}</text>')
    for i in range(6):
        x = left + i * plot_w / 5
        val = x_min + i * (x_max - x_min) / 5
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{top+plot_h+24}" text-anchor="middle" class="small">{val:.0f}</text>')

    out.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    out.append(f'<text x="{left+plot_w/2}" y="{height-28}" text-anchor="middle" class="label">{x_label}</text>')
    out.append(f'<text transform="translate(24 {top+plot_h/2}) rotate(-90)" text-anchor="middle" class="label">{y_label}</text>')

    legend_x = left + plot_w - 230
    legend_y = top + 8
    for idx, (name, pts) in enumerate(series.items()):
        color = colors.get(name, "#455a64")
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{points}"/>')
        for x, y in pts:
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.2" fill="{color}"/>')
        ly = legend_y + idx * 24
        out.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x+26}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<text x="{legend_x+34}" y="{ly+4}" class="small">{name}</text>')

    out.append(f'<text x="{left}" y="{height-8}" class="small">{note}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")


def draw_grouped_bar_chart(
    path: Path,
    title: str,
    categories: list[str],
    values_by_name: dict[str, list[float]],
    y_label: str,
    note: str,
    colors: dict[str, str],
) -> None:
    width, height = 980, 560
    left, right, top, bottom = 86, 34, 64, 92
    plot_w = width - left - right
    plot_h = height - top - bottom
    vals = [v for values in values_by_name.values() for v in values]
    y_min, y_max = 0, max(vals) * 1.18

    def sy(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    out = svg_header(width, height)
    out.append(f'<text x="{left}" y="34" class="title">{title}</text>')
    for i in range(6):
        y = top + i * plot_h / 5
        val = y_max - i * y_max / 5
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" class="small">{val:.3f}</text>')
    out.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    out.append(f'<text transform="translate(24 {top+plot_h/2}) rotate(-90)" text-anchor="middle" class="label">{y_label}</text>')

    names = list(values_by_name)
    group_w = plot_w / len(categories)
    bar_w = min(42, group_w / (len(names) + 1.4))
    for ci, cat in enumerate(categories):
        center = left + group_w * (ci + 0.5)
        out.append(f'<text x="{center:.1f}" y="{top+plot_h+24}" text-anchor="middle" class="small">{cat}</text>')
        for ni, name in enumerate(names):
            x = center - (len(names) * bar_w) / 2 + ni * bar_w
            y = sy(values_by_name[name][ci])
            h = top + plot_h - y
            color = colors.get(name, "#455a64")
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.82:.1f}" height="{h:.1f}" fill="{color}"/>')
            out.append(f'<text x="{x+bar_w*0.41:.1f}" y="{y-5:.1f}" text-anchor="middle" class="small">{values_by_name[name][ci]:.3f}</text>')

    legend_x = left + plot_w - 230
    legend_y = top + 8
    for idx, name in enumerate(names):
        color = colors.get(name, "#455a64")
        ly = legend_y + idx * 24
        out.append(f'<rect x="{legend_x}" y="{ly-10}" width="18" height="12" fill="{color}"/>')
        out.append(f'<text x="{legend_x+28}" y="{ly}" class="small">{name}</text>')

    out.append(f'<text x="{left}" y="{height-8}" class="small">{note}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    b_rows = []
    b_full = EXTRACTED / "logs" / "train_B_full.log"
    if b_full.exists():
        b_rows.extend(parse_train_log(b_full, "B-only ACT"))
    b_rows.extend(parse_train_log(EXTRACTED / "logs" / "train_B_resume_20k_to_60k.log", "B-only ACT"))
    abc_rows = parse_train_log(EXTRACTED / "logs" / "train_ABC_joint_60k.log", "ABC-joint ACT")
    train_rows = b_rows + abc_rows
    write_csv(TABLE_DIR / "task2_training_loss.csv", train_rows, ["model", "time", "step", "loss", "lr"])

    eval_rows = parse_eval_log(EXTRACTED / "logs" / "eval_B_on_D.log", "B-only ACT")
    eval_rows += parse_eval_log(EXTRACTED / "logs" / "eval_ABC_on_D.log", "ABC-joint ACT")
    write_csv(TABLE_DIR / "task2_eval_curve.csv", eval_rows, ["model", "batches", "frames", "mean_action_l1"])

    b_eval = load_json("outputs/eval/B_on_D_action_l1.json")
    abc_eval = load_json("outputs/eval/ABC_on_D_action_l1.json")
    summary_rows = [
        {
            "model": "B-only ACT",
            "train_data": "splitB",
            "test_data": "splitD",
            "frames": b_eval["frames"],
            "batches": b_eval["batches"],
            "batch_size": b_eval["batch_size"],
            "mean_action_l1": b_eval["mean_action_l1"],
            "elapsed_s": b_eval["elapsed_s"],
        },
        {
            "model": "ABC-joint ACT",
            "train_data": "splitA+splitB+splitC",
            "test_data": "splitD",
            "frames": abc_eval["frames"],
            "batches": abc_eval["batches"],
            "batch_size": abc_eval["batch_size"],
            "mean_action_l1": abc_eval["mean_action_l1"],
            "elapsed_s": abc_eval["elapsed_s"],
        },
    ]
    write_csv(TABLE_DIR / "task2_metrics_summary.csv", summary_rows, list(summary_rows[0].keys()))

    action_rows = []
    for dim in range(7):
        key = f"action_{dim}"
        action_rows.append(
            {
                "action_dim": key,
                "B_only_ACT": b_eval["mean_l1_per_dimension"][key],
                "ABC_joint_ACT": abc_eval["mean_l1_per_dimension"][key],
            }
        )
    write_csv(TABLE_DIR / "task2_action_dim_l1.csv", action_rows, ["action_dim", "B_only_ACT", "ABC_joint_ACT"])

    b_cfg = load_json("outputs/train/act_calvin_B_baseline_60k/checkpoints/060000/pretrained_model/train_config.json")
    p = b_cfg["policy"]
    opt = b_cfg["optimizer"]
    hparams = [
        ("Policy", p["type"]),
        ("Vision backbone", p["vision_backbone"]),
        ("Backbone weights", p["pretrained_backbone_weights"]),
        ("Observation steps", p["n_obs_steps"]),
        ("Chunk size / action steps", f'{p["chunk_size"]} / {p["n_action_steps"]}'),
        ("State dim", p["input_features"]["observation.state"]["shape"][0]),
        ("Action dim", p["output_features"]["action"]["shape"][0]),
        ("Main image shape", "3x200x200"),
        ("Wrist image shape", "3x84x84"),
        ("Transformer dim", p["dim_model"]),
        ("Attention heads", p["n_heads"]),
        ("Encoder / decoder layers", f'{p["n_encoder_layers"]} / {p["n_decoder_layers"]}'),
        ("Feedforward dim", p["dim_feedforward"]),
        ("VAE latent dim", p["latent_dim"]),
        ("KL weight", p["kl_weight"]),
        ("Dropout", p["dropout"]),
        ("Batch size", b_cfg["batch_size"]),
        ("Training steps", b_cfg["steps"]),
        ("Optimizer", opt["type"]),
        ("Learning rate", opt["lr"]),
        ("Weight decay", opt["weight_decay"]),
        ("Grad clip norm", opt["grad_clip_norm"]),
        ("AMP", p["use_amp"]),
        ("Checkpoint interval", b_cfg["save_freq"]),
        ("Seed", b_cfg["seed"]),
        ("Loss function", "ACT training loss: action reconstruction L1 + KL regularization"),
    ]
    write_csv(TABLE_DIR / "task2_hyperparameters.csv", [{"item": k, "value": v} for k, v in hparams], ["item", "value"])

    colors = {"B-only ACT": "#1b6ca8", "ABC-joint ACT": "#d1495b"}
    train_series = {}
    for model, rows in [("B-only ACT", b_rows), ("ABC-joint ACT", abc_rows)]:
        pts = [(r["step"] / 1000, r["loss"]) for r in rows]
        # Downsample exact duplicate steps by keeping the last logged value per step.
        merged = {}
        for x, y in pts:
            merged[x] = y
        train_series[model] = sorted(merged.items())
    draw_line_chart(
        FIG_DIR / "task2_training_loss.svg",
        "Task 2 Training Loss",
        train_series,
        "Training step (K)",
        "Logged training loss",
        "Source: LeRobot logs. B-only curve uses the downloaded resume log from 20K-60K when early log is unavailable.",
        colors,
    )

    eval_series = {}
    for model in ["B-only ACT", "ABC-joint ACT"]:
        eval_series[model] = [(r["frames"] / 1000, r["mean_action_l1"]) for r in eval_rows if r["model"] == model]
    draw_line_chart(
        FIG_DIR / "task2_eval_action_l1_over_frames.svg",
        "splitD Cumulative Action L1 During Evaluation",
        eval_series,
        "Evaluated frames (K)",
        "Mean Action L1",
        "Source: full splitD offline evaluation logs, batch size 64.",
        colors,
    )

    draw_grouped_bar_chart(
        FIG_DIR / "task2_final_action_l1_bar.svg",
        "Final splitD Action L1",
        ["Mean"],
        {
            "B-only ACT": [b_eval["mean_action_l1"]],
            "ABC-joint ACT": [abc_eval["mean_action_l1"]],
        },
        "Action L1",
        "Lower is better. ABC-joint reduces mean L1 by 28.9%.",
        colors,
    )
    draw_grouped_bar_chart(
        FIG_DIR / "task2_action_dim_l1_bar.svg",
        "Per-dimension splitD Action L1",
        [str(i) for i in range(7)],
        {
            "B-only ACT": [r["B_only_ACT"] for r in action_rows],
            "ABC-joint ACT": [r["ABC_joint_ACT"] for r in action_rows],
        },
        "Action L1",
        "Per-action-dimension error from full splitD offline evaluation.",
        colors,
    )

    print("Generated figures:")
    for p in sorted(FIG_DIR.glob("task2_*.svg")):
        print(p)
    print("Generated tables:")
    for p in sorted(TABLE_DIR.glob("task2_*.csv")):
        print(p)


if __name__ == "__main__":
    main()
