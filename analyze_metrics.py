"""
analyze_metrics.py  —  Arrows Solver level-design dashboard

Reads levels.csv (or a path you pass), cleans the data, and produces:
  arrows_dashboard.html   interactive Plotly dashboard (open in browser)
  arrows_clean.csv        tidy CSV ready to paste into Google Sheets

Usage:
    python analyze_metrics.py
    python analyze_metrics.py --csv metrics/levels.csv
    python analyze_metrics.py --csv metrics2/levels.csv --out my_report
"""

import argparse
import re
import sys

try:
    import pandas as pd
except ImportError:
    sys.exit("pandas not found. Run: pip install pandas --break-system-packages")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
except ImportError:
    sys.exit("plotly not found. Run: pip install plotly --break-system-packages")


# ── helpers ──────────────────────────────────────────────────────────────────

def extract_level_num(text):
    """'Seviye 42 Zor' → 42, 'Seviye10 Zor' → 10"""
    if not isinstance(text, str):
        return None
    m = re.search(r'\d+', text)
    return int(m.group()) if m else None

def extract_difficulty(text):
    if not isinstance(text, str):
        return "Normal"
    t = text.lower()
    if "süper" in t or "super" in t:
        return "Süper Zor"
    if "zor" in t:
        return "Zor"
    return "Normal"


# ── load & clean ─────────────────────────────────────────────────────────────

def load(path):
    df = pd.read_csv(path)
    df["level_num"]    = df["level_text"].apply(extract_level_num)
    df["difficulty"]   = df["level_text"].apply(extract_difficulty)
    df["timestamp"]    = pd.to_datetime(df["timestamp"], errors="coerce")

    # Keep only success rows with a valid level number
    df = df[df["result"] == "success"].copy()
    df = df[df["level_num"].notna()].copy()
    df["level_num"] = df["level_num"].astype(int)

    # Drop exact duplicates (same level_num + arrow_count + graph_depth)
    df = df.sort_values("timestamp").drop_duplicates(
        subset=["level_num", "arrow_count", "graph_depth"], keep="first"
    )
    df = df.sort_values("level_num").reset_index(drop=True)
    return df


# ── dashboard ────────────────────────────────────────────────────────────────

DIFF_COLORS = {"Normal": "#4C9BE8", "Zor": "#F4A261", "Süper Zor": "#E63946"}

def build_dashboard(df, out_html):
    color_seq = [DIFF_COLORS[d] for d in df["difficulty"]]

    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=[
            "Ok Sayısı (arrow count)",
            "Çözüm Süresi — saniye (solve_time_s)",
            "Bağımlılık Derinliği (graph_depth)",
            "Maks Blokaj (max_out_degree)",
            "Serbest Başlangıç (free_starts)",
            "Ortalama Bağımlılık (avg_in_degree)",
            "Yön Dağılımı (direction mix)",
            "Seviye Zorluğu Dağılımı",
        ],
        vertical_spacing=0.1,
        horizontal_spacing=0.08,
    )

    hover = (
        "Level: %{x}<br>"
        "Değer: %{y}<br>"
        "OK sayısı: " + df["arrow_count"].astype(str) + "<br>"
        "Zorluk: " + df["difficulty"]
    )

    def scatter(row, col, y_col, name):
        fig.add_trace(go.Scatter(
            x=df["level_num"], y=df[y_col],
            mode="markers+lines",
            name=name,
            marker=dict(color=color_seq, size=7, line=dict(width=0.5, color="white")),
            line=dict(color="rgba(120,120,120,0.3)", width=1),
            hovertemplate=(
                "Level %{x}<br>"
                f"{name}: " + "%{y}<br>"
                "Zorluk: " + df["difficulty"] + "<extra></extra>"
            ),
            showlegend=False,
        ), row=row, col=col)

    scatter(1, 1, "arrow_count",    "Ok Sayısı")
    scatter(1, 2, "solve_time_s",   "Süre (s)")
    scatter(2, 1, "graph_depth",    "Graph Depth")
    scatter(2, 2, "max_out_degree", "Max Out Degree")
    scatter(3, 1, "free_starts",    "Free Starts")
    scatter(3, 2, "avg_in_degree",  "Avg In-Degree")

    # Direction stacked bar
    for direction, color in [
        ("dir_up",    "#2ECC71"),
        ("dir_down",  "#E74C3C"),
        ("dir_left",  "#3498DB"),
        ("dir_right", "#F39C12"),
    ]:
        fig.add_trace(go.Bar(
            x=df["level_num"], y=df[direction],
            name=direction.replace("dir_", "").capitalize(),
            marker_color=color,
        ), row=4, col=1)

    # Difficulty pie
    diff_counts = df["difficulty"].value_counts()
    fig.add_trace(go.Pie(
        labels=diff_counts.index,
        values=diff_counts.values,
        marker=dict(colors=[DIFF_COLORS[d] for d in diff_counts.index]),
        hole=0.35,
        textinfo="label+percent",
        showlegend=False,
    ), row=4, col=2)

    fig.update_layout(
        title=dict(
            text="Arrows Puzzle — Level Design Analizi",
            font=dict(size=22),
            x=0.5,
        ),
        barmode="stack",
        height=1800,
        template="plotly_dark",
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#16213e",
        font=dict(color="#e0e0e0"),
        legend=dict(
            title="Yön",
            bgcolor="rgba(0,0,0,0.4)",
            bordercolor="rgba(255,255,255,0.2)",
            borderwidth=1,
        ),
    )

    # Colour legend annotation (difficulty)
    for diff, col in DIFF_COLORS.items():
        fig.add_annotation(
            text=f"<span style='color:{col}'>■</span> {diff}",
            xref="paper", yref="paper",
            x=0.0, y=-0.04 - list(DIFF_COLORS).index(diff) * 0.015,
            showarrow=False, font=dict(size=11),
        )

    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"[dashboard] saved → {out_html}")


# ── correlation table ─────────────────────────────────────────────────────────

def print_correlations(df):
    cols = ["level_num", "arrow_count", "solve_time_s", "graph_depth",
            "max_in_degree", "max_out_degree", "free_starts",
            "avg_in_degree", "components"]
    corr = df[cols].corr()["level_num"].drop("level_num").sort_values(ascending=False)
    print("\n── Korelasyon (level_num ile) ──")
    for k, v in corr.items():
        bar = "█" * int(abs(v) * 20)
        sign = "+" if v >= 0 else "-"
        print(f"  {k:<22} {sign}{abs(v):.3f}  {bar}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="metrics/levels.csv",
                    help="Path to levels.csv")
    ap.add_argument("--out", default="arrows_dashboard",
                    help="Output filename prefix (no extension)")
    args = ap.parse_args()

    print(f"[analyze] loading {args.csv}")
    df = load(args.csv)
    print(f"[analyze] {len(df)} unique levels after dedup "
          f"(range: {df['level_num'].min()}–{df['level_num'].max()})")

    out_html = args.out + ".html"
    out_csv  = args.out + "_clean.csv"

    build_dashboard(df, out_html)

    # Clean CSV for Google Sheets
    export_cols = [
        "level_num", "level_text", "difficulty", "timestamp",
        "arrow_count", "view_count", "solve_time_s",
        "map_time_s", "main_solve_time_s", "cleanup_time_s",
        "dir_up", "dir_down", "dir_left", "dir_right",
        "max_in_degree", "max_out_degree", "graph_depth",
        "free_starts", "components", "avg_in_degree",
        "pans", "retries", "skips", "cleanup_taps",
    ]
    df[export_cols].to_csv(out_csv, index=False)
    print(f"[analyze] saved → {out_csv}  (Google Sheets'e import için)")

    print_correlations(df)

    print(f"\n[analyze] tarayıcıda aç: {out_html}")


if __name__ == "__main__":
    main()
