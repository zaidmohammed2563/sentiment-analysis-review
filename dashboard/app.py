"""
dashboard/app.py
----------------
Interactive Plotly Dash dashboard for sentiment analysis results.
- Upload a CSV → instant classification
- Pie chart, time-series trend, word cloud
- Filter by category / date range
- Export to CSV

Run:
    python dashboard/app.py
    Open http://localhost:8050
"""

import base64
import io
import logging

import dash
from dash import dcc, html, dash_table, Input, Output, State
import dash_bootstrap_components as dbc
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Local import — assumes running from repo root
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.predict import SentimentPredictor

log = logging.getLogger(__name__)

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
predictor = SentimentPredictor()

SENTIMENT_COLORS = {"POSITIVE": "#2ECC71", "NEUTRAL": "#F39C12", "NEGATIVE": "#E74C3C"}

# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("📊 Sentiment Analysis Dashboard", className="text-primary mt-4 mb-2"))
    ]),

    dbc.Row([
        dbc.Col([
            dcc.Upload(
                id="upload-data",
                children=html.Div(["Drag & Drop or ", html.A("Select a CSV file")]),
                style={"borderWidth": "1px", "borderStyle": "dashed", "borderRadius": "5px",
                       "textAlign": "center", "padding": "20px", "cursor": "pointer"},
                multiple=False
            ),
            html.Div(id="upload-status", className="mt-2 text-muted small"),
        ], width=12)
    ], className="mb-3"),

    dbc.Row([
        dbc.Col(dcc.Graph(id="pie-chart"), width=4),
        dbc.Col(dcc.Graph(id="trend-chart"), width=8),
    ]),

    dbc.Row([
        dbc.Col([
            html.H5("Results Table"),
            html.Div(id="table-container")
        ], width=12)
    ], className="mt-3"),

    dcc.Store(id="stored-data"),
], fluid=True)


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("stored-data",   "data"),
    Output("upload-status", "children"),
    Input("upload-data",    "contents"),
    State("upload-data",    "filename"),
)
def process_upload(contents, filename):
    if contents is None:
        return None, ""

    content_type, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)

    try:
        df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))
    except Exception as exc:
        return None, f"❌ Error reading file: {exc}"

    if "review_text" not in df.columns:
        return None, "❌ CSV must contain a 'review_text' column."

    preds = predictor.predict_batch(df["review_text"].fillna("").tolist())
    df["sentiment"]   = [p["label"]      for p in preds]
    df["confidence"]  = [p["confidence"] for p in preds]

    status = f"✅ Processed {len(df)} reviews from {filename}"
    return df.to_json(date_format="iso", orient="split"), status


@app.callback(
    Output("pie-chart",       "figure"),
    Output("trend-chart",     "figure"),
    Output("table-container", "children"),
    Input("stored-data",      "data"),
)
def update_charts(json_data):
    if json_data is None:
        empty = go.Figure()
        empty.update_layout(title="Upload a CSV to begin")
        return empty, empty, html.Div("No data yet.")

    df = pd.read_json(json_data, orient="split")

    # Pie chart
    counts = df["sentiment"].value_counts().reset_index()
    counts.columns = ["sentiment", "count"]
    pie = px.pie(counts, names="sentiment", values="count",
                 color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                 title="Sentiment Distribution")

    # Trend — if date column exists
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        trend_df = df.groupby([df["date"].dt.to_period("D").astype(str), "sentiment"]).size().reset_index(name="count")
        trend = px.line(trend_df, x="date", y="count", color="sentiment",
                        color_discrete_map=SENTIMENT_COLORS, title="Sentiment Trend Over Time")
    else:
        trend_df = df["sentiment"].value_counts().reset_index()
        trend_df.columns = ["sentiment", "count"]
        trend = px.bar(trend_df, x="sentiment", y="count",
                       color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                       title="Sentiment Counts")

    # Table
    display_cols = ["review_text", "sentiment", "confidence"]
    display_cols = [c for c in display_cols if c in df.columns]
    table = dash_table.DataTable(
        data=df[display_cols].head(100).to_dict("records"),
        columns=[{"name": c, "id": c} for c in display_cols],
        page_size=15,
        style_cell={"textAlign": "left", "padding": "6px", "maxWidth": "400px", "overflow": "hidden"},
        style_data_conditional=[
            {"if": {"filter_query": "{sentiment} = 'POSITIVE'"}, "backgroundColor": "#d4edda"},
            {"if": {"filter_query": "{sentiment} = 'NEGATIVE'"}, "backgroundColor": "#f8d7da"},
            {"if": {"filter_query": "{sentiment} = 'NEUTRAL'"},  "backgroundColor": "#fff3cd"},
        ]
    )

    return pie, trend, table


if __name__ == "__main__":
    app.run(debug=True, port=8050)
