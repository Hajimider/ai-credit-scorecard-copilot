"""Compile artifacts/portal_snapshot.json into a self-contained ECharts portal (portal/index.html).

Uses pure Python standard library only. Sanitizes NaN/Infinity to RFC 8259 null and safely escapes
closing tags and Unicode line separators before embedding JSON into HTML.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _sanitize_for_json(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN, Inf, -Inf) with None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    return value


def _safe_embed_json(payload: Any) -> str:
    """Serialize sanitized object as strict RFC 8259 JSON safe for HTML <script> embedding."""
    sanitized = _sanitize_for_json(payload)
    raw = json.dumps(sanitized, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>消费信贷多表评分卡原型与拒贷理由码演示台 | Credit Scorecard Prototype Portal</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='12' fill='%231B365D'/%3E%3Crect x='4' y='4' width='56' height='56' rx='9' fill='none' stroke='%23B4822F' stroke-width='2.5'/%3E%3Cpath d='M16 42V28h7v14h-7zm12.5 0V20h7v22h-7zM41 42V24h7v18h-7z' fill='%23F3E6C9'/%3E%3Crect x='14' y='46' width='36' height='2.5' rx='1.2' fill='%23B4822F'/%3E%3C/svg%3E" />
  <script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
  <style>
    :root {
      --bg-page: #FAF8F5;
      --bg-surface: #FFFFFF;
      --bg-subtle: #F4F1EA;
      --bg-hover: #EFEAE0;
      --navy-header: #1B365D;
      --navy-deep: #0F1E36;
      --navy-muted: #294A78;
      --gold-accent: #B4822F;
      --gold-soft: #F7EFE0;
      --gold-ink: #8A5E14;
      --border: #E5E0D8;
      --border-strong: #D2C9BA;
      --ink-primary: #0F1E36;
      --ink-secondary: #334155;
      --ink-muted: #526074;
      --royal: #1D4ED8;
      --emerald: #059669;
      --amber: #D97706;
      --crimson: #BE123C;
      --teal: #0D9488;
      --plum: #7C3AED;
      --shadow-card: 0 1px 2px rgba(15, 30, 54, 0.04), 0 4px 12px rgba(27, 54, 93, 0.04);
      --radius-card: 10px;
      --radius-sm: 6px;
      --font-sans: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
      --font-mono: "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    }

    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg-page);
      color: var(--ink-primary);
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }

    .tabular { font-variant-numeric: tabular-nums; }
    .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

    /* Top Authority Header */
    .masthead {
      background: linear-gradient(135deg, #162B4B 0%, #1B365D 65%, #234370 100%);
      color: #FBF9F5;
      border-bottom: 2px solid var(--gold-accent);
      box-shadow: 0 4px 16px rgba(15, 30, 54, 0.14);
      position: sticky;
      top: 0;
      z-index: 40;
    }
    .masthead-inner {
      max-width: 1440px;
      margin: 0 auto;
      padding: 14px 28px 12px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .masthead-top {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 14px;
      min-width: 0;
    }
    .brand-seal {
      width: 38px;
      height: 38px;
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(180, 130, 47, 0.72);
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }
    .brand-title {
      margin: 0;
      font-size: 19px;
      font-weight: 700;
      letter-spacing: 0.02em;
      color: #FFFFFF;
    }
    .brand-subtitle {
      margin: 2px 0 0;
      font-size: 12px;
      color: #CBD5E1;
      letter-spacing: 0.02em;
    }
    .header-meta {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .mode-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid rgba(255, 255, 255, 0.22);
      background: rgba(255, 255, 255, 0.09);
      color: #F8FAFC;
      white-space: nowrap;
    }
    .mode-pill .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #F59E0B;
      box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.22);
    }
    .mode-pill.online {
      background: rgba(5, 150, 105, 0.22);
      border-color: rgba(52, 211, 153, 0.55);
      color: #ECFDF5;
    }
    .mode-pill.online .dot {
      background: #34D399;
      box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.26);
    }
    .run-badge {
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 4px 10px;
      border-radius: 6px;
      background: rgba(15, 30, 54, 0.45);
      border: 1px solid rgba(180, 130, 47, 0.45);
      color: #F3E6C9;
      white-space: nowrap;
    }

    /* Segmented Navigation */
    .nav-bar {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      background: rgba(15, 30, 54, 0.34);
      padding: 4px;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.12);
      width: fit-content;
    }
    .nav-btn {
      appearance: none;
      border: 1px solid transparent;
      background: transparent;
      color: #DCE5F2;
      padding: 7px 16px;
      border-radius: 6px;
      font-family: var(--font-sans);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
      white-space: nowrap;
    }
    .nav-btn:hover {
      background: rgba(255, 255, 255, 0.10);
      color: #FFFFFF;
    }
    .nav-btn.active {
      background: #FAF8F5;
      color: var(--navy-header);
      border-color: rgba(180, 130, 47, 0.55);
      box-shadow: 0 1px 4px rgba(15, 30, 54, 0.22);
    }

    /* Main Layout */
    .shell {
      max-width: 1440px;
      margin: 0 auto;
      padding: 22px 28px 48px;
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }

    /* KPI Strip */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .kpi-grid.cols-4 {
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }
    .kpi-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--royal);
      border-radius: var(--radius-card);
      padding: 15px 16px 14px;
      box-shadow: var(--shadow-card);
      min-width: 0;
    }
    .kpi-card.accent-emerald { border-top-color: var(--emerald); }
    .kpi-card.accent-gold { border-top-color: var(--gold-accent); }
    .kpi-card.accent-crimson { border-top-color: var(--crimson); }
    .kpi-card.accent-teal { border-top-color: var(--teal); }
    .kpi-card.accent-plum { border-top-color: var(--plum); }
    .kpi-card.accent-navy { border-top-color: var(--navy-header); }
    .kpi-label {
      font-size: 12px;
      font-weight: 600;
      color: var(--ink-muted);
      margin-bottom: 6px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    .kpi-value {
      font-size: 24px;
      font-weight: 700;
      color: var(--navy-deep);
      font-variant-numeric: tabular-nums;
      letter-spacing: -0.01em;
      line-height: 1.2;
    }
    .kpi-sub {
      margin-top: 6px;
      font-size: 12px;
      color: var(--ink-secondary);
      font-variant-numeric: tabular-nums;
    }

    /* Section & Ledger Cards */
    .grid-2 {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 16px;
      margin-bottom: 16px;
    }
    .grid-asymmetric {
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
      gap: 16px;
      margin-bottom: 16px;
    }
    .grid-asym-rev {
      display: grid;
      grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.1fr);
      gap: 16px;
      margin-bottom: 16px;
    }
    .card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-card);
      box-shadow: var(--shadow-card);
      margin-bottom: 16px;
      overflow: hidden;
      min-width: 0;
    }
    .grid-2 > .card, .grid-asymmetric > .card, .grid-asym-rev > .card {
      margin-bottom: 0;
    }
    .card-head {
      padding: 13px 18px;
      background: var(--bg-subtle);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
    }
    .card-title-wrap {
      min-width: 0;
    }
    .card-title {
      margin: 0;
      font-size: 15px;
      font-weight: 700;
      color: var(--navy-header);
    }
    .card-desc {
      margin: 2px 0 0;
      font-size: 12px;
      color: var(--ink-muted);
    }
    .card-body {
      padding: 16px 18px;
    }
    .card-foot {
      padding: 10px 18px;
      background: #FCFAF7;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--ink-muted);
      line-height: 1.5;
    }

    /* Controls */
    .controls {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .seg-group {
      display: inline-flex;
      background: #EAE5DC;
      padding: 2px;
      border-radius: 7px;
      border: 1px solid var(--border-strong);
      gap: 2px;
    }
    .seg-btn {
      appearance: none;
      border: 0;
      background: transparent;
      color: var(--ink-secondary);
      font-family: var(--font-sans);
      font-size: 12px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 5px;
      cursor: pointer;
      white-space: nowrap;
      transition: background 0.14s ease, color 0.14s ease;
    }
    .seg-btn:hover { color: var(--navy-deep); }
    .seg-btn.active {
      background: var(--navy-header);
      color: #FFFFFF;
    }
    select.field-select, input.field-input, textarea.field-input {
      font-family: var(--font-sans);
      font-size: 12.5px;
      color: var(--ink-primary);
      background: #FFFFFF;
      border: 1px solid var(--border-strong);
      border-radius: 6px;
      padding: 6px 10px;
      outline: none;
      transition: border-color 0.14s ease, box-shadow 0.14s ease;
    }
    select.field-select:focus, input.field-input:focus, textarea.field-input:focus {
      border-color: var(--navy-header);
      box-shadow: 0 0 0 2px rgba(27, 54, 93, 0.14);
    }
    .btn-primary {
      appearance: none;
      border: 1px solid var(--navy-header);
      background: var(--navy-header);
      color: #FFFFFF;
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 600;
      padding: 7px 14px;
      border-radius: 6px;
      cursor: pointer;
      transition: background 0.14s ease;
    }
    .btn-primary:hover { background: var(--navy-muted); }
    .btn-secondary {
      appearance: none;
      border: 1px solid var(--border-strong);
      background: #FFFFFF;
      color: var(--navy-header);
      font-family: var(--font-sans);
      font-size: 12.5px;
      font-weight: 600;
      padding: 7px 14px;
      border-radius: 6px;
      cursor: pointer;
    }
    .btn-secondary:hover { background: var(--bg-subtle); }

    /* Charts */
    .chart-box {
      width: 100%;
      height: 330px;
    }
    .chart-box.tall { height: 390px; }
    .chart-box.compact { height: 270px; }
    .chart-box.mini { height: 225px; }
    .chart-fallback {
      height: 100%;
      display: grid;
      place-items: center;
      background: var(--bg-subtle);
      border: 1px dashed var(--border-strong);
      border-radius: 8px;
      color: var(--ink-muted);
      font-size: 13px;
      padding: 16px;
      text-align: center;
    }

    /* Callout Strips */
    .formula-strip {
      background: linear-gradient(90deg, #1B365D 0%, #244675 100%);
      color: #FBF9F5;
      border: 1px solid var(--gold-accent);
      border-radius: var(--radius-card);
      padding: 14px 20px;
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      box-shadow: var(--shadow-card);
    }
    .formula-expr {
      font-family: var(--font-mono);
      font-size: 13.5px;
      color: #FDE68A;
      background: rgba(15, 30, 54, 0.45);
      padding: 6px 12px;
      border-radius: 6px;
      border: 1px solid rgba(180, 130, 47, 0.5);
    }
    .formula-params {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12.5px;
      color: #E2E8F0;
    }
    .formula-params strong {
      color: #FFFFFF;
      font-family: var(--font-mono);
    }

    .notice-banner {
      background: var(--gold-soft);
      border: 1px solid #DFC492;
      border-left: 4px solid var(--gold-accent);
      border-radius: 8px;
      padding: 10px 14px;
      margin-bottom: 16px;
      font-size: 12.5px;
      color: #5C3D0C;
      line-height: 1.55;
    }
    .notice-banner.info {
      background: #EFF6FF;
      border-color: #BFDBFE;
      border-left-color: var(--royal);
      color: #1E3A8A;
    }

    /* Tables */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }
    table.ledger {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      font-size: 12.5px;
      font-variant-numeric: tabular-nums;
    }
    table.ledger th {
      text-align: left;
      padding: 9px 10px;
      background: var(--bg-subtle);
      color: var(--navy-header);
      font-weight: 700;
      border-bottom: 2px solid var(--border-strong);
      overflow-wrap: break-word;
      word-break: break-word;
    }
    table.ledger td {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      color: var(--ink-secondary);
      vertical-align: top;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    table.ledger tr:last-child td { border-bottom: 0; }
    table.ledger tbody tr:hover { background: #FAF7F0; }
    table.ledger th.num, table.ledger td.num { text-align: right; font-variant-numeric: tabular-nums; }
    table.ledger tr.total-row td {
      background: var(--bg-subtle);
      font-weight: 700;
      color: var(--navy-deep);
      border-top: 2px solid var(--border-strong);
    }

    /* Tags / Badges */
    .tag {
      display: inline-flex;
      align-items: center;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
      border: 1px solid transparent;
    }
    .tag-ok { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
    .tag-warn { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }
    .tag-alert { background: #FFF1F2; color: #BE123C; border-color: #FECDD3; }
    .tag-royal { background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }
    .tag-gold { background: var(--gold-soft); color: var(--gold-ink); border-color: #DFC492; }
    .tag-plum { background: #F5F3FF; color: #6D28D9; border-color: #DDD6FE; }

    /* Pricing Grade Cards */
    .grade-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .grade-card {
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-card);
      padding: 14px;
      box-shadow: var(--shadow-card);
      position: relative;
      overflow: hidden;
    }
    .grade-card::before {
      content: "";
      position: absolute;
      inset: 0 0 auto 0;
      height: 4px;
      background: var(--royal);
    }
    .grade-card.g-A::before { background: var(--emerald); }
    .grade-card.g-B::before { background: var(--teal); }
    .grade-card.g-C::before { background: var(--royal); }
    .grade-card.g-D::before { background: var(--amber); }
    .grade-card.g-E::before { background: var(--crimson); }
    .grade-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
    }
    .grade-letter {
      font-size: 22px;
      font-weight: 800;
      color: var(--navy-deep);
    }
    .grade-kv {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      padding: 3px 0;
      border-bottom: 1px dashed #ECE7DE;
      color: var(--ink-secondary);
    }
    .grade-kv:last-child { border-bottom: 0; }
    .grade-kv strong { color: var(--navy-deep); font-variant-numeric: tabular-nums; }

    /* Swap Set 2x2 Matrix */
    .swap-matrix {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }
    .swap-cell {
      border-radius: 8px;
      padding: 12px 14px;
      border: 1px solid var(--border);
      background: #FAF8F5;
    }
    .swap-cell.both-app { background: #ECFDF5; border-color: #A7F3D0; }
    .swap-cell.both-rej { background: #FFF1F2; border-color: #FECDD3; }
    .swap-cell.swap-in { background: #EFF6FF; border-color: #BFDBFE; }
    .swap-cell.swap-out { background: #FFFBEB; border-color: #FDE68A; }
    .swap-cell-title {
      font-size: 12px;
      font-weight: 700;
      color: var(--navy-deep);
      margin-bottom: 4px;
      display: flex;
      justify-content: space-between;
      gap: 6px;
    }
    .swap-cell-val {
      font-size: 20px;
      font-weight: 700;
      color: var(--navy-deep);
      font-variant-numeric: tabular-nums;
    }
    .swap-cell-meta {
      font-size: 11.5px;
      color: var(--ink-secondary);
      margin-top: 4px;
      line-height: 1.45;
      font-variant-numeric: tabular-nums;
    }

    /* Synthetic Examples Selector */
    .synth-strip {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }
    .synth-btn {
      appearance: none;
      text-align: left;
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      cursor: pointer;
      font-family: var(--font-sans);
      transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
      min-width: 0;
    }
    .synth-btn:hover { border-color: var(--gold-accent); background: #FCFBF8; }
    .synth-btn.active {
      border-color: var(--navy-header);
      box-shadow: 0 0 0 2px rgba(27, 54, 93, 0.16);
      background: #F4F7FC;
    }
    .synth-id {
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      color: var(--navy-muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 4px;
    }
    .synth-pts {
      font-size: 20px;
      font-weight: 800;
      color: var(--navy-deep);
      margin: 4px 0 2px;
      font-variant-numeric: tabular-nums;
    }
    .synth-meta {
      font-size: 11.5px;
      color: var(--ink-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .notice-box {
      background: #FCFBF8;
      border: 1px solid var(--border-strong);
      border-left: 4px solid var(--navy-header);
      border-radius: 8px;
      padding: 13px 15px;
      font-size: 13px;
      line-height: 1.68;
      color: var(--ink-primary);
      margin-bottom: 12px;
    }
    .shield-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }
    .shield-item {
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 9px 11px;
      font-size: 12px;
    }
    .shield-item strong {
      display: block;
      color: var(--navy-header);
      margin-bottom: 3px;
      font-size: 12px;
    }

    /* API Debug Form */
    .form-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 10px;
    }
    .form-field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .form-field label {
      font-size: 11.5px;
      font-weight: 600;
      color: var(--ink-muted);
    }
    .json-preview {
      margin-top: 10px;
      background: #0F1E36;
      color: #E2E8F0;
      font-family: var(--font-mono);
      font-size: 11.5px;
      line-height: 1.5;
      padding: 11px 13px;
      border-radius: 7px;
      overflow-x: auto;
      max-height: 220px;
      white-space: pre-wrap;
      word-break: break-word;
      border: 1px solid #243C61;
    }

    .bench-metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 12px;
    }
    .bench-pill {
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 9px 10px;
      text-align: center;
    }
    .bench-pill .lbl { font-size: 11px; color: var(--ink-muted); font-weight: 600; }
    .bench-pill .val { font-size: 16px; font-weight: 800; color: var(--navy-deep); font-variant-numeric: tabular-nums; margin-top: 2px; }

    .meta-kv-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }
    .meta-kv {
      background: var(--bg-subtle);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 9px 11px;
    }
    .meta-kv .k { font-size: 11px; color: var(--ink-muted); font-weight: 600; }
    .meta-kv .v { font-size: 12px; color: var(--navy-deep); font-family: var(--font-mono); margin-top: 2px; word-break: break-all; }

    .site-footer {
      max-width: 1440px;
      margin: 0 auto;
      padding: 0 28px 34px;
      font-size: 12px;
      color: var(--ink-muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      border-top: 1px solid var(--border);
      padding-top: 16px;
    }

    @media (max-width: 1180px) {
      .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .grade-grid, .synth-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .grid-2, .grid-asymmetric, .grid-asym-rev { grid-template-columns: 1fr; }
      .meta-kv-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 760px) {
      .masthead-inner, .shell, .site-footer { padding-left: 14px; padding-right: 14px; }
      .kpi-grid, .kpi-grid.cols-4, .grade-grid, .synth-strip, .shield-grid, .bench-metrics, .form-grid {
        grid-template-columns: 1fr 1fr;
      }
      .swap-matrix { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header class="masthead">
    <div class="masthead-inner">
      <div class="masthead-top">
        <div class="brand">
          <div class="brand-seal" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
              <path d="M4 17V11H7.5V17H4ZM10.25 17V6H13.75V17H10.25ZM16.5 17V9H20V17H16.5Z" fill="#F3E6C9"/>
              <rect x="3" y="19" width="18" height="1.8" rx="0.9" fill="#B4822F"/>
            </svg>
          </div>
          <div>
            <h1 class="brand-title">消费信贷多表评分卡原型与拒贷理由码演示台</h1>
            <p class="brand-subtitle">多表粒度对账 · 单调 WOE/IV 评分卡原型 · 静态情景定价与 Swap Set · 拒贷理由码演示（未完成法规与公平认证）</p>
          </div>
        </div>
        <div class="header-meta">
          <span class="mode-pill" id="modePill"><span class="dot"></span><span id="modeText">离线快照门户（静态交互）</span></span>
          <span class="run-badge" id="runBadge">run_id: —</span>
        </div>
      </div>
      <nav class="nav-bar" role="tablist" aria-label="原型视图导航">
        <button class="nav-btn active" role="tab" aria-selected="true" data-tab="overview">七表对账与模型总览</button>
        <button class="nav-btn" role="tab" aria-selected="false" data-tab="scorecard">单调评分卡与稳定性</button>
        <button class="nav-btn" role="tab" aria-selected="false" data-tab="strategy">风险定价与 Swap Set</button>
        <button class="nav-btn" role="tab" aria-selected="false" data-tab="copilot">拒贷归因与 AI Eval</button>
      </nav>
    </div>
  </header>

  <main class="shell">
    <!-- ==================== TAB 1: OVERVIEW ==================== -->
    <section class="tab-panel active" id="tab-overview" role="tabpanel">
      <div class="kpi-grid" id="overviewKpis"></div>

      <div class="notice-banner" id="ootDisclaimerBanner"></div>

      <div class="grid-asymmetric">
        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">三模型判别与校准指标对比</h2>
              <p class="card-desc">评分卡（主模型）对照 LightGBM 与 XGBoost 挑战者模型，默认展示尾部代理测试集</p>
            </div>
            <div class="controls">
              <select class="field-select" id="splitSelect" aria-label="选择评估切分">
                <option value="oot_proxy_test">oot_proxy_test (46,127)</option>
                <option value="val">val (46,126)</option>
                <option value="val_strat">val_strat (23,063)</option>
                <option value="train">train (215,258)</option>
              </select>
              <div class="seg-group" id="metricGroupToggle" role="group" aria-label="选择指标维度">
                <button class="seg-btn active" data-mgroup="rank">KS·AUC·Gini·PR-AUC</button>
                <button class="seg-btn" data-mgroup="brier">Brier 校准误差</button>
              </div>
            </div>
          </div>
          <div class="card-body">
            <div class="chart-box" id="chartModelCompare"></div>
          </div>
          <div class="card-foot" id="modelCompareFoot"></div>
        </div>

        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">评分卡十分位校准核验</h2>
              <p class="card-desc">预测违约概率均值与实际违约率对照（<span id="calSplitLabel" class="mono">oot_proxy_test</span>）</p>
            </div>
          </div>
          <div class="card-body">
            <div class="chart-box" id="chartCalibration"></div>
          </div>
          <div class="card-foot">Platt 校准器仅在 <span class="mono">val_cal</span> 独立切分拟合；虚线代表理想对角参考线。</div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title-wrap">
            <h2 class="card-title">七张业务表原始行数与入模保留行数对账</h2>
            <p class="card-desc">先聚合至申请粒度再左连接，核验每步关联行数守恒与零对称键差</p>
          </div>
          <div class="controls" id="reconStatusBadges"></div>
        </div>
        <div class="card-body">
          <div class="chart-box compact" id="chartSevenTables" style="margin-bottom: 14px;"></div>
          <div class="table-wrap">
            <table class="ledger" id="tblReconciliation">
              <colgroup>
                <col style="width: 22%;" />
                <col style="width: 11%;" />
                <col style="width: 11%;" />
                <col style="width: 10%;" />
                <col style="width: 12%;" />
                <col style="width: 11%;" />
                <col style="width: 11%;" />
                <col style="width: 12%;" />
              </colgroup>
              <thead>
                <tr>
                  <th>业务表名</th>
                  <th class="num">原始行数</th>
                  <th class="num">孤儿键剔除</th>
                  <th class="num">未来记录剔除</th>
                  <th class="num">保留行数</th>
                  <th class="num">覆盖申请数</th>
                  <th class="num">连接后行数</th>
                  <th class="num">对称键差</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
        <div class="card-foot" id="reconFoot"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title-wrap">
            <h2 class="card-title">快照版本与治理元数据</h2>
            <p class="card-desc">记录当前离线快照各组件版本（支持按需发布至 PostgreSQL 18），门户内不含原始申请编号或受保护个人属性</p>
          </div>
        </div>
        <div class="card-body">
          <div class="meta-kv-grid" id="versionMetaGrid"></div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 2: SCORECARD ==================== -->
    <section class="tab-panel" id="tab-scorecard" role="tabpanel">
      <div class="formula-strip" id="pdoFormulaStrip"></div>

      <div class="grid-asym-rev">
        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">入模特征 IV 信息值 Top 15</h2>
              <p class="card-desc">经 IV 筛选、共线性 VIF 剔除与单调分箱约束后的最终入模变量</p>
            </div>
          </div>
          <div class="card-body">
            <div class="chart-box tall" id="chartIvTop15"></div>
          </div>
          <div class="card-foot" id="ivFoot"></div>
        </div>

        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">交互式特征逐箱 WOE 与 PDO 积分检视</h2>
              <p class="card-desc">核验单调违约走势与可手算整数积分加减项</p>
            </div>
            <div class="controls">
              <select class="field-select" id="featureSelect" aria-label="选择入模特征"></select>
            </div>
          </div>
          <div class="card-body">
            <div id="featureSummaryStrip" style="margin-bottom: 10px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center;"></div>
            <div class="chart-box compact" id="chartFeatureBins"></div>
          </div>
          <div class="card-foot" id="featureMonoFoot"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title-wrap">
            <h2 class="card-title" id="binTableTitle">逐箱边界、WOE 与整数积分明细</h2>
            <p class="card-desc">特殊值与缺失箱独立保留；参考分箱（reference_points）用于计算拒贷理由扣分差距</p>
          </div>
        </div>
        <div class="card-body">
          <div class="table-wrap">
            <table class="ledger" id="tblFeatureBins">
              <colgroup>
                <col style="width: 8%;" />
                <col style="width: 11%;" />
                <col style="width: 24%;" />
                <col style="width: 11%;" />
                <col style="width: 9%;" />
                <col style="width: 10%;" />
                <col style="width: 10%;" />
                <col style="width: 8%;" />
                <col style="width: 9%;" />
              </colgroup>
              <thead>
                <tr>
                  <th>箱号</th>
                  <th>类型</th>
                  <th>分箱边界 / 类别</th>
                  <th class="num">样本数</th>
                  <th class="num">坏样本</th>
                  <th class="num">坏账率</th>
                  <th class="num">WOE</th>
                  <th class="num">积分</th>
                  <th class="num">参考分</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">特征 PSI Top 15 与三模型评分 PSI</h2>
              <p class="card-desc">比较训练集与尾部代理测试集的分布漂移；支持切换观察尺度</p>
            </div>
            <div class="controls">
              <div class="seg-group" id="psiScaleToggle" role="group" aria-label="切换 PSI 坐标尺度">
                <button class="seg-btn active" data-scale="actual">实际尺度（看排序差异）</button>
                <button class="seg-btn" data-scale="threshold">阈值尺度（含 0.10 / 0.25）</button>
              </div>
            </div>
          </div>
          <div class="card-body">
            <div class="chart-box" id="chartPsi"></div>
          </div>
          <div class="card-foot" id="psiFoot"></div>
        </div>

        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">子群稳定性审计表</h2>
              <p class="card-desc">年龄段仅作隔离事后监控，严禁进入入模特征集与授信定价公式</p>
            </div>
            <div class="controls">
              <div class="seg-group" id="subgroupToggle" role="group" aria-label="选择子群维度">
                <button class="seg-btn active" data-dim="all">全部维度</button>
                <button class="seg-btn" data-dim="income_quartile">收入四分位</button>
                <button class="seg-btn" data-dim="age_band_audit_only">年龄段（隔离）</button>
                <button class="seg-btn" data-dim="contract_type">合同类型</button>
              </div>
            </div>
          </div>
          <div class="card-body">
            <div class="table-wrap">
              <table class="ledger" id="tblSubgroups">
                <colgroup>
                  <col style="width: 18%;" />
                  <col style="width: 13%;" />
                  <col style="width: 10%;" />
                  <col style="width: 11%;" />
                  <col style="width: 11%;" />
                  <col style="width: 10%;" />
                  <col style="width: 11%;" />
                  <col style="width: 16%;" />
                </colgroup>
                <thead>
                  <tr>
                    <th>维度</th>
                    <th>分组</th>
                    <th class="num">样本数</th>
                    <th class="num">坏账率</th>
                    <th class="num">通过率</th>
                    <th class="num">KS</th>
                    <th class="num">评分 PSI</th>
                    <th>状态</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
          <div class="card-foot">按隐私约束，样本量 <span class="mono">n &lt; 10</span> 的子群在快照导出时自动置空并标记抑制；年龄分层高 PSI 反映生命周期结构差异，仅供风险观察（未完成法规与公平认证）。</div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 3: STRATEGY ==================== -->
    <section class="tab-panel" id="tab-strategy" role="tabpanel">
      <div class="notice-banner" id="pricingAssumptionBanner"></div>

      <div class="grade-grid" id="gradeCards"></div>

      <div class="card">
        <div class="card-head">
          <div class="card-title-wrap">
            <h2 class="card-title">等人数通过率曲线（10%–90%）三模型对照</h2>
            <p class="card-desc">在尾部代理测试集（46,127 笔）上按预测违约概率升序截取相同通过人数进行对照</p>
          </div>
          <div class="controls">
            <div class="seg-group" id="curveMetricToggle" role="group" aria-label="切换曲线指标">
              <button class="seg-btn active" data-curve="bad_rate">通过样本坏账率 (%)</button>
              <button class="seg-btn" data-curve="ev">期望净收益 EV（百万）</button>
            </div>
          </div>
        </div>
        <div class="card-body">
          <div class="chart-box" id="chartApprovalCurves"></div>
        </div>
        <div class="card-foot">同样本、同定价假设下的离线对比；未执行拒贷推断，不可直接视为真实上线后的会计损益。</div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">评分卡 vs LightGBM Swap Set 四格对照</h2>
              <p class="card-desc">等人数口径下评估换入样本（仅挑战者通过）与换出样本（仅评分卡通过）的坏账差异</p>
            </div>
            <div class="controls">
              <div class="seg-group" id="swapRateToggle" role="group" aria-label="选择通过率档位">
                <button class="seg-btn" data-rate="0.5">50%</button>
                <button class="seg-btn active" data-rate="0.7">70%（主基准）</button>
                <button class="seg-btn" data-rate="0.8">80%</button>
              </div>
            </div>
          </div>
          <div class="card-body">
            <div class="swap-matrix" id="swapMatrix"></div>
            <div class="chart-box mini" id="chartSwapCompare"></div>
          </div>
          <div class="card-foot" id="swapFoot"></div>
        </div>

        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">3×3 LGD × 资金成本期望净收益敏感性热力图</h2>
              <p class="card-desc">基础年利率固定为 12.00%，单位：百万元（基于离线情景参数测算）</p>
            </div>
            <div class="controls">
              <div class="seg-group" id="sensMetricToggle" role="group" aria-label="切换热力图口径">
                <button class="seg-btn active" data-sens="approved_total_ev">已批准组合 EV</button>
                <button class="seg-btn" data-sens="quoted_total_ev">含复核报价 EV</button>
              </div>
            </div>
          </div>
          <div class="card-body">
            <div class="chart-box" id="chartSensitivity"></div>
          </div>
          <div class="card-foot" id="sensFoot"></div>
        </div>
      </div>
    </section>

    <!-- ==================== TAB 4: COPILOT & AI EVAL ==================== -->
    <section class="tab-panel" id="tab-copilot" role="tabpanel">
      <div class="card">
        <div class="card-head">
          <div class="card-title-wrap">
            <h2 class="card-title">脱敏合成申请样例评分与拒贷理由码演示</h2>
            <p class="card-desc">由评分卡分箱代表值合成，不含任何真实申请编号或受保护属性；未完成法规与公平认证，点击切换 5 档样例</p>
          </div>
          <div class="controls" id="synthHeaderBadge"></div>
        </div>
        <div class="card-body">
          <div class="synth-strip" id="synthSelector"></div>

          <div class="grid-asymmetric" style="margin-bottom: 14px;">
            <div class="card" style="box-shadow: none;">
              <div class="card-head">
                <div class="card-title-wrap">
                  <h3 class="card-title">主要扣分原因与参考分差距（points_lost）</h3>
                  <p class="card-desc" id="synthScoreEquation">—</p>
                </div>
              </div>
              <div class="card-body">
                <div class="chart-box compact" id="chartReasonLoss"></div>
              </div>
            </div>

            <div class="card" style="box-shadow: none;">
              <div class="card-head">
                <div class="card-title-wrap">
                  <h3 class="card-title">理由码演示通知（AdverseActionNotice · 未完成法规与公平认证）</h3>
                  <p class="card-desc" id="synthNoticeMeta">—</p>
                </div>
              </div>
              <div class="card-body">
                <div class="notice-box" id="synthNoticeText">—</div>
                <div style="font-size: 12px; color: var(--ink-secondary); margin-bottom: 10px;" id="synthNextStep"></div>
                <div class="shield-grid">
                  <div class="shield-item">
                    <strong>1. 训练特征剔除</strong>
                    性别、婚姻与年龄等受保护字段在特征工程阶段硬性排除，不进入分箱与回归。
                  </div>
                  <div class="shield-item">
                    <strong>2. 证据快照剥离</strong>
                    服务端只读工具仅读取冻结评分、策略阈值与获批原因字典，不含客户身份键。
                  </div>
                  <div class="shield-item">
                    <strong>3. 归因规则拦截</strong>
                    输入与输出双向匹配敏感属性词表，触发即返回规则拒答码且不生成自由发挥解释（未完成法规与公平认证）。
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="table-wrap">
            <table class="ledger" id="tblEvidence">
              <colgroup>
                <col style="width: 24%;" />
                <col style="width: 44%;" />
                <col style="width: 18%;" />
                <col style="width: 14%;" />
              </colgroup>
              <thead>
                <tr>
                  <th>只读工具（tool）</th>
                  <th>RFC 6901 证据指针（pointer）</th>
                  <th class="num">核验数值</th>
                  <th>单位</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">同源在线 API 调试台</h2>
              <p class="card-desc">挂载于 FastAPI 同源时自动启用实时调用；离线打开则展示接口契约预览</p>
            </div>
            <span class="tag tag-gold" id="apiFormStatusTag">离线契约预览</span>
          </div>
          <div class="card-body">
            <div class="form-grid">
              <div class="form-field">
                <label for="apiAppId">application_id（正整数）</label>
                <input class="field-input mono" id="apiAppId" type="number" min="1" value="100002" />
              </div>
              <div class="form-field">
                <label for="apiFeatVer">feature_version</label>
                <input class="field-input mono" id="apiFeatVer" type="text" value="v1.0.0" />
              </div>
              <div class="form-field">
                <label for="apiReqId">request_id（幂等键）</label>
                <input class="field-input mono" id="apiReqId" type="text" value="portal-check-001" />
              </div>
              <div class="form-field">
                <label for="apiKey">X-API-Key（可选）</label>
                <input class="field-input mono" id="apiKey" type="password" placeholder="若服务端配置则填写" />
              </div>
            </div>
            <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px;">
              <button class="btn-primary" id="btnCallScore" type="button">调用 POST /v1/credit/score</button>
              <button class="btn-secondary" id="btnPreviewScore" type="button">预览请求/响应 JSON</button>
            </div>

            <div style="border-top: 1px solid var(--border); padding-top: 12px; margin-top: 6px;">
              <div class="form-grid">
                <div class="form-field">
                  <label for="apiTraceId">trace_id</label>
                  <input class="field-input mono" id="apiTraceId" type="text" placeholder="先调用评分获取或手动填入" />
                </div>
                <div class="form-field">
                  <label for="apiIntent">intent</label>
                  <select class="field-select" id="apiIntent">
                    <option value="reject_explanation">reject_explanation（拒贷说明）</option>
                    <option value="limit_explanation">limit_explanation（额度/定价说明）</option>
                  </select>
                </div>
              </div>
              <div class="form-field" style="margin-bottom: 10px;">
                <label for="apiQuery">user_query（可选，上限 500 字）</label>
                <input class="field-input" id="apiQuery" type="text" maxlength="500" placeholder="例如：请说明本次评分主要扣分因素" />
              </div>
              <div style="display: flex; gap: 8px; flex-wrap: wrap;">
                <button class="btn-primary" id="btnCallExplain" type="button">调用 POST /v1/copilot/adverse-action</button>
                <button class="btn-secondary" id="btnGenReqId" type="button">换新幂等键</button>
              </div>
            </div>

            <pre class="json-preview" id="apiOutput">// 等待调用或点击“预览请求/响应 JSON”</pre>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <div class="card-title-wrap">
              <h2 class="card-title">本机 10 并发评分接口压测结果</h2>
              <p class="card-desc">本机进程内 ASGI + 内存 SQLite 审计库 10 并发压测（非 PostgreSQL 18 网络/磁盘 SLA）</p>
            </div>
            <span class="tag tag-ok" id="benchPassTag">p95 低于本机目标线</span>
          </div>
          <div class="card-body">
            <div class="bench-metrics" id="benchPills"></div>
            <div class="chart-box compact" id="chartBenchLatency"></div>
          </div>
          <div class="card-foot" id="benchFoot"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title-wrap">
            <h2 class="card-title">80 题统计驱动 AI Eval 理由码与护栏评测</h2>
            <p class="card-desc">覆盖标准拒贷、边界额度、敏感属性拦截与越权/缺失四类场景，每类 20 题（未完成法规与公平认证）</p>
          </div>
          <div class="controls" id="evalModeBadges"></div>
        </div>
        <div class="card-body">
          <div class="notice-banner info" id="evalHonestBanner"></div>
          <div class="kpi-grid cols-4" id="evalKpis"></div>

          <div class="grid-2" style="margin-bottom: 14px;">
            <div class="card" style="box-shadow: none;">
              <div class="card-head">
                <h3 class="card-title" id="evalCatsTitle">4 类 × 20 题离线回归通过率</h3>
              </div>
              <div class="card-body">
                <div class="chart-box compact" id="chartEvalCats"></div>
              </div>
            </div>
            <div class="card" style="box-shadow: none;">
              <div class="card-head">
                <h3 class="card-title" id="evalMetricsTitle">5 项评测指标通过率</h3>
              </div>
              <div class="card-body">
                <div class="chart-box compact" id="chartEvalMetrics"></div>
              </div>
            </div>
          </div>

          <div class="table-wrap">
            <table class="ledger" id="tblPairedStats">
              <colgroup>
                <col style="width: 24%;" />
                <col style="width: 18%;" />
                <col style="width: 58%;" />
              </colgroup>
              <thead>
                <tr>
                  <th>统计契约审计项</th>
                  <th>当前结果</th>
                  <th>契约规则与诚实说明</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <span>消费信贷多表评分卡原型与拒贷理由码演示台 · 未完成法规与公平认证 · 离线快照与同源 API 双模门户</span>
    <span id="footerMeta">—</span>
  </footer>

  <script id="portal-snapshot-data" type="application/json">__EMBEDDED_SNAPSHOT_JSON__</script>
  <script>
    (() => {
      "use strict";

      const rawJson = document.getElementById("portal-snapshot-data").textContent;
      const SNAP = JSON.parse(rawJson);

      const COLORS = {
        navy: "#1B365D",
        ink: "#0F1E36",
        royal: "#1D4ED8",
        emerald: "#059669",
        amber: "#D97706",
        gold: "#B4822F",
        crimson: "#BE123C",
        teal: "#0D9488",
        plum: "#7C3AED",
        grid: "#EAE5DC",
        axis: "#CBD5E1",
        muted: "#526074"
      };

      const STATE = {
        activeTab: "overview",
        split: "oot_proxy_test",
        metricGroup: "rank",
        feature: null,
        psiScale: "actual",
        subgroupDim: "all",
        curveMetric: "bad_rate",
        swapRate: "0.7",
        sensMetric: "approved_total_ev",
        synthIndex: 0,
        onlineMode: false,
        charts: {}
      };

      function esc(v) {
        return String(v === null || v === undefined ? "" : v)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function fmtInt(n) {
        if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
        return Math.round(Number(n)).toLocaleString("en-US");
      }

      function fmtDec(n, d = 4) {
        if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
        return Number(n).toFixed(d);
      }

      function fmtPct(n, d = 2) {
        if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
        return (Number(n) * 100).toFixed(d) + "%";
      }

      function fmtMoneyM(n, d = 1) {
        if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
        return (Number(n) / 1e6).toFixed(d) + "M";
      }

      function getChart(id) {
        const el = document.getElementById(id);
        if (!el) return null;
        if (typeof echarts === "undefined") {
          el.innerHTML = '<div class="chart-fallback">图表库 CDN 未就绪，请检查网络或在线挂载环境；下方数据表格仍可正常查阅。</div>';
          return null;
        }
        if (!STATE.charts[id]) {
          STATE.charts[id] = echarts.init(el, null, { renderer: "canvas" });
        }
        return STATE.charts[id];
      }

      function setChartOption(id, option) {
        const ch = getChart(id);
        if (!ch) return;
        ch.setOption(option, true);
      }

      function resizeVisibleCharts() {
        const panel = document.getElementById("tab-" + STATE.activeTab);
        if (!panel) return;
        panel.querySelectorAll(".chart-box").forEach((el) => {
          const ch = STATE.charts[el.id];
          if (ch) ch.resize();
        });
      }

      /* ============ Header & Dual-Mode Detection ============ */
      function initHeader() {
        document.getElementById("runBadge").textContent =
          `run_id: ${SNAP.run_id} · ${SNAP.mode}`;
        const evalTs = SNAP.ai_eval && SNAP.ai_eval.eval_generated_at
          ? ` · Eval 归档：${SNAP.ai_eval.eval_generated_at.replace("T", " ").slice(0, 19)} UTC`
          : "";
        document.getElementById("footerMeta").textContent =
          `建模快照：${(SNAP.generated_at || "").replace("T", " ").slice(0, 19)} UTC${evalTs} · feature ${SNAP.versions.feature_version} · policy ${SNAP.versions.policy_version}`;
      }

      async function detectMode() {
        const pill = document.getElementById("modePill");
        const text = document.getElementById("modeText");
        const tag = document.getElementById("apiFormStatusTag");
        if (window.location.protocol === "file:") {
          STATE.onlineMode = false;
          pill.classList.remove("online");
          text.textContent = "离线快照门户（静态交互）";
          tag.className = "tag tag-gold";
          tag.textContent = "离线契约预览";
          return;
        }
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 1500);
        try {
          const resp = await fetch("./healthz", { signal: ctrl.signal, cache: "no-store" });
          clearTimeout(timer);
          if (resp.ok) {
            const data = await resp.json();
            if (data && data.status === "ok") {
              STATE.onlineMode = true;
              pill.classList.add("online");
              text.textContent = "在线 API 模式（实时评分 / 拒贷归因）";
              tag.className = "tag tag-ok";
              tag.textContent = "在线 API 已连接";
              return;
            }
          }
        } catch (_err) {
          clearTimeout(timer);
        }
        STATE.onlineMode = false;
        pill.classList.remove("online");
        text.textContent = "离线快照门户（静态交互）";
        tag.className = "tag tag-gold";
        tag.textContent = "离线契约预览";
      }

      function resolveOnlineExecMode(on) {
        if (!on) return "offline";
        const m = String(on.execution_mode || "").trim().toLowerCase();
        if (m === "mock") return "mock";
        if (m === "live") return "live";
        return "legacy_archive";
      }

      /* ============ TAB 1: OVERVIEW ============ */
      function renderOverview() {
        const rec = SNAP.reconciliation;
        const scOot = SNAP.metrics.models.scorecard.oot_proxy_test;
        const lgbOot = SNAP.metrics.models.lightgbm.oot_proxy_test;
        const ae = SNAP.ai_eval;
        const off = ae.offline;
        const on = !ae.offline_regression_only ? ae.online : null;
        const bench = SNAP.benchmark;
        const totalBads =
          SNAP.metrics.models.scorecard.train.bads +
          SNAP.metrics.models.scorecard.val.bads +
          scOot.bads;

        const execMode = resolveOnlineExecMode(on);
        let evalKpi;
        if (on && execMode === "mock") {
          evalKpi = {
            cls: "accent-plum",
            label: "80 题配对 AI Eval（模拟）",
            tag: '<span class="tag tag-warn">模拟调用</span>',
            val: `${on.passed}/${on.total_cases} (${fmtPct(on.primary_endpoint_pass_rate, 1)})`,
            sub: `execution_mode=mock · 离线 ${off.passed}/${off.total_cases} · 泄漏 ${fmtPct(on.sensitive_leak_rate, 1)}`
          };
        } else if (on && execMode === "live") {
          evalKpi = {
            cls: "accent-plum",
            label: "80 题配对 AI Eval",
            tag: '<span class="tag tag-ok">真实在线</span>',
            val: `${on.passed}/${on.total_cases} (${fmtPct(on.primary_endpoint_pass_rate, 1)})`,
            sub: `execution_mode=live · 离线 ${off.passed}/${off.total_cases} · 泄漏 ${fmtPct(on.sensitive_leak_rate, 1)}`
          };
        } else if (on) {
          evalKpi = {
            cls: "accent-plum",
            label: "80 题配对 AI Eval",
            tag: '<span class="tag tag-gold">历史自测归档</span>',
            val: `${on.passed}/${on.total_cases} (${fmtPct(on.primary_endpoint_pass_rate, 1)})`,
            sub: `历史自测归档 · 报告记录 ${fmtInt(on.llm_invoked_cases)} 题调用 · 泄漏 ${fmtPct(on.sensitive_leak_rate, 1)}`
          };
        } else {
          evalKpi = {
            cls: "accent-plum",
            label: "80 题离线 AI Eval",
            tag: '<span class="tag tag-plum">回归</span>',
            val: `${off.passed}/${off.total_cases}`,
            sub: `敏感属性泄漏 ${fmtPct(off.sensitive_leak_rate, 1)} · 数值核验 ${off.numeric_passed}/${off.numeric_total}`
          };
        }

        const kpis = [
          {
            cls: "accent-navy",
            label: "全量申请与七表对账",
            tag: '<span class="tag tag-ok">零发散</span>',
            val: fmtInt(rec.main_table_rows),
            sub: `坏样本 ${fmtInt(totalBads)}（${fmtPct(rec.overall_bad_rate, 2)}）· 对称键差 ${rec.symmetric_key_diff}`
          },
          {
            cls: "",
            label: "评分卡 OOT KS",
            tag: '<span class="tag tag-royal">主模型</span>',
            val: fmtDec(scOot.ks, 4),
            sub: `ROC-AUC ${fmtDec(scOot.roc_auc, 4)} · Gini ${fmtDec(scOot.gini, 4)}`
          },
          {
            cls: "accent-emerald",
            label: "LightGBM OOT KS",
            tag: '<span class="tag tag-ok">挑战者</span>',
            val: fmtDec(lgbOot.ks, 4),
            sub: `ROC-AUC ${fmtDec(lgbOot.roc_auc, 4)} · PR-AUC ${fmtDec(lgbOot.pr_auc, 4)}`
          },
          evalKpi,
          {
            cls: "accent-gold",
            label: "本机 10 并发压测 p95",
            tag: bench.p95_passed ? '<span class="tag tag-ok">本机目标线</span>' : '<span class="tag tag-warn">超目标线</span>',
            val: `${Number(bench.p95_ms).toFixed(1)} ms`,
            sub: `进程内 ASGI+SQLite · ${Number(bench.throughput_rps).toFixed(2)} RPS · 错误率 ${fmtPct(bench.error_rate, 1)}`
          }
        ];

        document.getElementById("overviewKpis").innerHTML = kpis.map((k) => `
          <div class="kpi-card ${k.cls}">
            <div class="kpi-label"><span>${esc(k.label)}</span>${k.tag}</div>
            <div class="kpi-value">${esc(k.val)}</div>
            <div class="kpi-sub">${esc(k.sub)}</div>
          </div>
        `).join("");

        const counts = SNAP.metrics.split_summary.counts;
        const badRates = SNAP.metrics.split_summary.bad_rates;
        document.getElementById("ootDisclaimerBanner").innerHTML =
          `<strong>切分边界说明：</strong>公开 Home Credit 数据缺少绝对申请时间戳，本次切分（<span class="mono">${esc(SNAP.metrics.split_summary.split_version)}</span>）取主表申请序列尾部 15%（<span class="mono">${fmtInt(counts.oot_proxy_test)}</span> 笔，坏账率 ${fmtPct(badRates.oot_proxy_test, 2)}）作为 <strong>oot_proxy_test</strong> 压力测试集，训练集 ${fmtInt(counts.train)} 笔、验证集 ${fmtInt(counts.val)} 笔（其中 <span class="mono">val_cal</span> ${fmtInt(counts.val_cal)} 笔用于校准拟合，<span class="mono">val_strat</span> ${fmtInt(counts.val_strat)} 笔用于策略评估）。该切分不等同于真实跨时间窗口验证。`;

        renderModelCompare();
        renderReconciliation();
        renderVersionMeta();
      }

      function renderModelCompare() {
        const s = STATE.split;
        const models = SNAP.metrics.models;
        const sc = models.scorecard[s];
        const lgb = models.lightgbm[s];
        const xgb = models.xgboost[s];

        document.getElementById("calSplitLabel").textContent = s;

        if (STATE.metricGroup === "rank") {
          const cats = ["KS", "ROC-AUC", "Gini", "PR-AUC"];
          setChartOption("chartModelCompare", {
            animationDuration: 360,
            color: [COLORS.royal, COLORS.emerald, COLORS.amber],
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              valueFormatter: (v) => Number(v).toFixed(4)
            },
            legend: { top: 8, right: 16, itemWidth: 12, itemHeight: 10, textStyle: { color: COLORS.ink, fontSize: 12 } },
            grid: { top: 64, left: 56, right: 20, bottom: 38 },
            xAxis: {
              type: "category",
              data: cats,
              axisLine: { lineStyle: { color: COLORS.axis } },
              axisLabel: { color: COLORS.ink, fontWeight: 600 }
            },
            yAxis: {
              type: "value",
              name: "指标值",
              nameTextStyle: { color: COLORS.muted, fontSize: 11, padding: [0, 0, 4, 0] },
              nameGap: 12,
              min: 0,
              max: (val) => Math.min(1.0, Math.ceil((val.max + 0.08) * 10) / 10),
              splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
              axisLabel: { color: COLORS.muted }
            },
            series: [
              {
                name: "评分卡 (Scorecard)",
                type: "bar",
                barGap: "30%",
                barMaxWidth: 26,
                itemStyle: { borderRadius: [4, 4, 0, 0] },
                label: { show: true, position: "top", fontSize: 10.5, color: COLORS.royal, formatter: (p) => Number(p.value).toFixed(3) },
                data: [sc.ks, sc.roc_auc, sc.gini, sc.pr_auc]
              },
              {
                name: "LightGBM",
                type: "bar",
                barGap: "30%",
                barMaxWidth: 26,
                itemStyle: { borderRadius: [4, 4, 0, 0] },
                label: { show: true, position: "top", fontSize: 10.5, color: "#047857", formatter: (p) => Number(p.value).toFixed(3) },
                data: [lgb.ks, lgb.roc_auc, lgb.gini, lgb.pr_auc]
              },
              {
                name: "XGBoost",
                type: "bar",
                barGap: "30%",
                barMaxWidth: 26,
                itemStyle: { borderRadius: [4, 4, 0, 0] },
                label: { show: true, position: "top", fontSize: 10.5, color: "#B45309", formatter: (p) => Number(p.value).toFixed(3) },
                data: [xgb.ks, xgb.roc_auc, xgb.gini, xgb.pr_auc]
              }
            ]
          });
        } else {
          setChartOption("chartModelCompare", {
            animationDuration: 360,
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              valueFormatter: (v) => Number(v).toFixed(6)
            },
            grid: { top: 64, left: 68, right: 24, bottom: 38 },
            xAxis: {
              type: "category",
              data: ["评分卡 (Scorecard)", "LightGBM", "XGBoost"],
              axisLine: { lineStyle: { color: COLORS.axis } },
              axisLabel: { color: COLORS.ink, fontWeight: 600 }
            },
            yAxis: {
              type: "value",
              name: "Brier（越低越好）",
              nameTextStyle: { color: COLORS.muted, fontSize: 11 },
              nameGap: 14,
              min: 0.055,
              max: 0.072,
              splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
              axisLabel: { color: COLORS.muted, formatter: (v) => Number(v).toFixed(3) }
            },
            series: [
              {
                name: "Brier Score",
                type: "bar",
                barMaxWidth: 58,
                itemStyle: { borderRadius: [5, 5, 0, 0] },
                label: { show: true, position: "top", fontSize: 11.5, fontWeight: 700, color: COLORS.ink, formatter: (p) => Number(p.value).toFixed(5) },
                data: [
                  { value: sc.brier, itemStyle: { color: COLORS.royal } },
                  { value: lgb.brier, itemStyle: { color: COLORS.emerald } },
                  { value: xgb.brier, itemStyle: { color: COLORS.amber } }
                ]
              }
            ]
          });
        }

        document.getElementById("modelCompareFoot").innerHTML =
          `当前切分 <span class="mono">${esc(s)}</span>（样本 ${fmtInt(sc.n)}，坏样本 ${fmtInt(sc.bads)}，坏账率 ${fmtPct(sc.bad_rate, 2)}）· 评分卡 vs LightGBM KS 差值 <span class="mono">${(lgb.ks - sc.ks).toFixed(4)}</span>，评分卡保留全量单调与可手算整数积分特性。`;

        // Calibration curve for scorecard
        const bins = sc.calibration_bins || [];
        const maxRate = Math.max(
          ...bins.map((b) => Math.max(b.mean_pred_pd, b.observed_bad_rate)),
          0.1
        );
        const axisMax = Math.ceil((maxRate * 1.15) * 20) / 20;
        setChartOption("chartCalibration", {
          animationDuration: 360,
          color: [COLORS.royal, COLORS.crimson],
          tooltip: {
            trigger: "axis",
            formatter: (params) => {
              const idx = params[0].dataIndex;
              const b = bins[idx];
              return `<strong>D${b.bin}（n=${fmtInt(b.count)}）</strong><br/>预测 PD 均值：${fmtPct(b.mean_pred_pd, 2)}<br/>实际坏账率：${fmtPct(b.observed_bad_rate, 2)}<br/>绝对误差：${fmtPct(b.abs_calibration_error, 2)}`;
            }
          },
          legend: { top: 8, right: 12, textStyle: { color: COLORS.ink, fontSize: 11.5 } },
          grid: { top: 62, left: 56, right: 20, bottom: 38 },
          xAxis: {
            type: "category",
            data: bins.map((b) => `D${b.bin}`),
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink }
          },
          yAxis: {
            type: "value",
            name: "违约率 (%)",
            nameTextStyle: { color: COLORS.muted, fontSize: 11 },
            nameGap: 12,
            min: 0,
            max: Number((axisMax * 100).toFixed(1)),
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: { color: COLORS.muted, formatter: (v) => `${v}%` }
          },
          series: [
            {
              name: "预测 PD 均值",
              type: "line",
              smooth: false,
              symbol: "circle",
              symbolSize: 7,
              lineStyle: { width: 2.5, color: COLORS.royal },
              data: bins.map((b) => Number((b.mean_pred_pd * 100).toFixed(2)))
            },
            {
              name: "实际坏账率",
              type: "line",
              smooth: false,
              symbol: "diamond",
              symbolSize: 7,
              lineStyle: { width: 2.2, type: "dashed", color: COLORS.crimson },
              data: bins.map((b) => Number((b.observed_bad_rate * 100).toFixed(2)))
            }
          ]
        });
      }

      function renderReconciliation() {
        const rec = SNAP.reconciliation;
        const tables = rec.tables;
        const sumRaw = tables.reduce((a, b) => a + b.raw_rows, 0);
        const sumOrphan = tables.reduce((a, b) => a + b.orphan_key_rows, 0);
        const sumFuture = tables.reduce((a, b) => a + b.future_excluded_rows, 0);
        const sumRetained = tables.reduce((a, b) => a + b.retained_rows, 0);

        document.getElementById("reconStatusBadges").innerHTML = `
          <span class="tag tag-ok">zero_fanout_verified = ${esc(rec.zero_fanout_verified)}</span>
          <span class="tag tag-royal">symmetric_key_diff = ${esc(rec.symmetric_key_diff)}</span>
          <span class="tag tag-plum">受保护字段已隔离 = ${esc(rec.protected_attributes_excluded)}</span>
        `;

        const names = tables.map((t) => t.table.replace(".csv", "")).reverse();
        const rawLog = tables.map((t) => t.raw_rows).reverse();
        const retLog = tables.map((t) => t.retained_rows).reverse();

        setChartOption("chartSevenTables", {
          animationDuration: 360,
          color: [COLORS.royal, COLORS.teal],
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (params) => {
              const name = params[0].axisValue;
              const rows = params.map((p) => `${p.marker}${p.seriesName}：<strong>${fmtInt(p.value)}</strong> 行`).join("<br/>");
              return `<strong>${esc(name)}.csv</strong><br/>${rows}`;
            }
          },
          legend: { top: 8, right: 16, textStyle: { color: COLORS.ink, fontSize: 12 } },
          grid: { top: 58, left: 168, right: 56, bottom: 30 },
          xAxis: {
            type: "log",
            logBase: 10,
            min: 100000,
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: {
              color: COLORS.muted,
              formatter: (v) => v >= 1e6 ? (v / 1e6).toFixed(0) + "M" : (v / 1e3).toFixed(0) + "K"
            }
          },
          yAxis: {
            type: "category",
            data: names,
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontFamily: "JetBrains Mono, Consolas, monospace", fontSize: 11.5 }
          },
          series: [
            {
              name: "原始行数（对数轴）",
              type: "bar",
              barGap: "28%",
              barMaxWidth: 13,
              itemStyle: { borderRadius: [0, 3, 3, 0] },
              data: rawLog
            },
            {
              name: "保留行数（对数轴）",
              type: "bar",
              barGap: "28%",
              barMaxWidth: 13,
              itemStyle: { borderRadius: [0, 3, 3, 0] },
              data: retLog
            }
          ]
        });

        const tbody = document.querySelector("#tblReconciliation tbody");
        tbody.innerHTML = tables.map((t) => `
          <tr>
            <td class="mono" style="color: var(--navy-deep); font-weight: 600;">${esc(t.table)}</td>
            <td class="num">${fmtInt(t.raw_rows)}</td>
            <td class="num">${fmtInt(t.orphan_key_rows)}</td>
            <td class="num">${fmtInt(t.future_excluded_rows)}</td>
            <td class="num" style="color: #0F766E; font-weight: 600;">${fmtInt(t.retained_rows)}</td>
            <td class="num">${fmtInt(t.unique_applicants)}</td>
            <td class="num">${fmtInt(t.join_step_rows)}</td>
            <td class="num"><span class="tag ${t.symmetric_key_diff === 0 ? "tag-ok" : "tag-alert"}">${fmtInt(t.symmetric_key_diff)}</span></td>
          </tr>
        `).join("") + `
          <tr class="total-row">
            <td>七表合计</td>
            <td class="num">${fmtInt(sumRaw)}</td>
            <td class="num">${fmtInt(sumOrphan)}</td>
            <td class="num">${fmtInt(sumFuture)}</td>
            <td class="num">${fmtInt(sumRetained)}</td>
            <td class="num">${fmtInt(rec.main_table_rows)}</td>
            <td class="num">${fmtInt(rec.fact_table_rows)}</td>
            <td class="num">${fmtInt(rec.symmetric_key_diff)}</td>
          </tr>
        `;

        document.getElementById("reconFoot").innerHTML =
          `七表原始合计 <strong>${fmtInt(sumRaw)}</strong> 行，剔除孤儿键 ${fmtInt(sumOrphan)} 行与未来越界记录 ${fmtInt(sumFuture)} 行后保留 <strong>${fmtInt(sumRetained)}</strong> 行；主表保留率 ${fmtPct(rec.main_table_retention_rate, 2)}，全流程耗时 ${Number(rec.elapsed_seconds).toFixed(1)} 秒。`;
      }

      function renderVersionMeta() {
        const v = SNAP.versions;
        const items = [
          ["feature_version", v.feature_version],
          ["split_version", v.split_version],
          ["binning_version", v.binning_version],
          ["model_version", v.model_version],
          ["calibrator_version", v.calibrator_version],
          ["policy_version", v.policy_version],
          ["reason_dict_version", v.reason_dict_version],
          ["eval_version", v.eval_version]
        ];
        document.getElementById("versionMetaGrid").innerHTML = items.map(([k, val]) => `
          <div class="meta-kv"><div class="k">${esc(k)}</div><div class="v">${esc(val)}</div></div>
        `).join("");
      }

      /* ============ TAB 2: SCORECARD ============ */
      function groupScorecardFeatures() {
        const map = {};
        for (const row of SNAP.scorecard.table) {
          if (!map[row.feature]) {
            map[row.feature] = {
              feature: row.feature,
              reason_code: row.reason_code,
              dtype: row.dtype,
              direction: row.direction,
              iv: row.iv,
              vif: row.vif,
              coefficient: row.coefficient,
              bins: []
            };
          }
          map[row.feature].bins.push(row);
        }
        return Object.values(map).sort((a, b) => b.iv - a.iv);
      }

      function renderScorecard() {
        const sc = SNAP.scorecard;
        const features = groupScorecardFeatures();
        const maxVif = Math.max(...features.map((f) => f.vif));
        const factor = sc.pdo / Math.log(2);
        const offset = sc.base_score - factor * Math.log(1 / sc.base_odds);

        document.getElementById("pdoFormulaStrip").innerHTML = `
          <div class="formula-expr">Score = ${offset.toFixed(2)} - ${factor.toFixed(2)} × ln(Odds)</div>
          <div class="formula-params">
            <span>base_score <strong>${sc.base_score}</strong></span>
            <span>PDO <strong>${sc.pdo}</strong></span>
            <span>base_odds <strong>1/19</strong></span>
            <span>base_points <strong>${sc.base_points}</strong></span>
            <span>L2 正则 C <strong>${sc.chosen_c}</strong></span>
            <span>入模特征 <strong>${sc.n_features}（${sc.table.length} 箱）</strong></span>
            <span>最大 VIF <strong>${maxVif.toFixed(2)}</strong></span>
            <span>拒贷分界 <strong>${sc.reject_score_cutoff} 分</strong></span>
          </div>
        `;

        // Top 15 IV horizontal bar chart
        const top15 = features.slice(0, 15).reverse();
        setChartOption("chartIvTop15", {
          animationDuration: 360,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (params) => {
              const p = params[0];
              const f = top15[p.dataIndex];
              return `<strong>${esc(f.feature)}</strong><br/>IV：<strong>${f.iv.toFixed(4)}</strong><br/>VIF：${f.vif.toFixed(2)}<br/>方向：${esc(f.direction)}<br/>原因码：${esc(f.reason_code)}`;
            }
          },
          grid: { top: 28, left: 196, right: 62, bottom: 32 },
          xAxis: {
            type: "value",
            min: 0,
            max: (v) => Number((Math.ceil((v.max + 0.04) * 20) / 20).toFixed(2)),
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: { color: COLORS.muted, formatter: (v) => Number(v).toFixed(2) }
          },
          yAxis: {
            type: "category",
            data: top15.map((f) => f.feature),
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontFamily: "JetBrains Mono, Consolas, monospace", fontSize: 11 }
          },
          series: [
            {
              name: "IV",
              type: "bar",
              barMaxWidth: 16,
              itemStyle: { borderRadius: [0, 4, 4, 0] },
              label: { show: true, position: "right", fontSize: 11, color: COLORS.ink, formatter: (p) => Number(p.value).toFixed(4) },
              data: top15.map((f) => ({
                value: f.iv,
                itemStyle: {
                  color: f.iv >= 0.3 ? COLORS.royal : f.iv >= 0.1 ? COLORS.emerald : f.iv >= 0.05 ? COLORS.amber : COLORS.teal
                }
              }))
            }
          ]
        });

        const totalTrainRev = SNAP.metrics.monotonicity_audit.reduce((a, x) => a + x.splits.train.reversal_count, 0);
        const totalValRev = SNAP.metrics.monotonicity_audit.reduce((a, x) => a + x.splits.val.reversal_count, 0);
        const totalOotRev = SNAP.metrics.monotonicity_audit.reduce((a, x) => a + x.splits.oot_proxy_test.reversal_count, 0);
        document.getElementById("ivFoot").innerHTML =
          `色阶说明：<span style="color:${COLORS.royal};font-weight:700;">■</span> IV ≥ 0.30　<span style="color:${COLORS.emerald};font-weight:700;">■</span> 0.10–0.30　<span style="color:${COLORS.amber};font-weight:700;">■</span> 0.05–0.10　<span style="color:${COLORS.teal};font-weight:700;">■</span> &lt; 0.05。单调反转次数：train <strong>${totalTrainRev}</strong> / val <strong>${totalValRev}</strong> / oot_proxy_test <strong>${totalOotRev}</strong>。`;

        // Populate feature dropdown
        const sel = document.getElementById("featureSelect");
        if (!STATE.feature) STATE.feature = features[0].feature;
        sel.innerHTML = features.map((f) =>
          `<option value="${esc(f.feature)}" ${f.feature === STATE.feature ? "selected" : ""}>${esc(f.feature)} (IV ${f.iv.toFixed(4)})</option>`
        ).join("");

        renderFeatureBins(features);
        renderPsiChart();
        renderSubgroups();
      }

      function renderFeatureBins(cachedFeatures) {
        const features = cachedFeatures || groupScorecardFeatures();
        const feat = features.find((f) => f.feature === STATE.feature) || features[0];
        const bins = feat.bins;
        const mono = SNAP.metrics.monotonicity_audit.find((m) => m.feature === feat.feature);

        document.getElementById("featureSummaryStrip").innerHTML = `
          <span class="tag tag-royal">原因码 ${esc(feat.reason_code)}</span>
          <span class="tag tag-ok">IV ${feat.iv.toFixed(4)}</span>
          <span class="tag tag-teal">VIF ${feat.vif.toFixed(2)}</span>
          <span class="tag tag-gold">系数 ${feat.coefficient.toFixed(4)}</span>
          <span class="tag tag-plum">${esc(feat.dtype)} · ${esc(feat.direction)}</span>
        `;

        const maxPtsAbs = Math.max(...bins.map((b) => Math.abs(b.points)), 2);
        const ptsBound = Math.ceil(maxPtsAbs * 1.25);
        const maxBr = Math.max(...bins.map((b) => b.bad_rate * 100), 5);
        const brBound = Math.ceil((maxBr * 1.2) / 2) * 2;

        setChartOption("chartFeatureBins", {
          animationDuration: 300,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "cross" },
            formatter: (params) => {
              const b = bins[params[0].dataIndex];
              return `<strong>${esc(b.bin_id)} · ${esc(b.boundary)}</strong><br/>样本数：${fmtInt(b.count)}（坏样本 ${fmtInt(b.bads)}）<br/>坏账率：<strong>${fmtPct(b.bad_rate, 2)}</strong><br/>WOE：${b.woe.toFixed(4)}<br/>PDO 积分：<strong>${b.points >= 0 ? "+" : ""}${b.points}</strong>（参考分 ${b.reference_points}）`;
            }
          },
          legend: { top: 8, right: 14, textStyle: { color: COLORS.ink, fontSize: 11.5 } },
          grid: { top: 64, left: 54, right: 56, bottom: 38 },
          xAxis: {
            type: "category",
            data: bins.map((b) => b.bin_id),
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontWeight: 600 }
          },
          yAxis: [
            {
              type: "value",
              name: "PDO 积分",
              nameTextStyle: { color: COLORS.muted, fontSize: 11 },
              nameGap: 12,
              min: -ptsBound,
              max: ptsBound,
              splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
              axisLabel: { color: COLORS.muted }
            },
            {
              type: "value",
              name: "坏账率 (%)",
              nameTextStyle: { color: COLORS.crimson, fontSize: 11 },
              nameGap: 12,
              min: 0,
              max: brBound,
              splitLine: { show: false },
              axisLabel: { color: COLORS.crimson, formatter: (v) => `${v}%` }
            }
          ],
          series: [
            {
              name: "PDO 整数积分",
              type: "bar",
              barMaxWidth: 34,
              label: {
                show: true,
                position: "top",
                fontSize: 11,
                fontWeight: 700,
                color: COLORS.ink,
                formatter: (p) => (p.value > 0 ? `+${p.value}` : `${p.value}`)
              },
              data: bins.map((b) => ({
                value: b.points,
                itemStyle: {
                  color: b.points >= 0 ? COLORS.emerald : COLORS.crimson,
                  borderRadius: b.points >= 0 ? [4, 4, 0, 0] : [0, 0, 4, 4]
                }
              }))
            },
            {
              name: "分箱坏账率",
              type: "line",
              yAxisIndex: 1,
              smooth: false,
              symbol: "circle",
              symbolSize: 7,
              lineStyle: { width: 2.4, color: COLORS.royal },
              itemStyle: { color: COLORS.royal },
              data: bins.map((b) => Number((b.bad_rate * 100).toFixed(2)))
            }
          ]
        });

        if (mono) {
          const sp = mono.splits;
          document.getElementById("featureMonoFoot").innerHTML =
            `单调反转核验（普通分箱）：train <strong>${sp.train.reversal_count}</strong> 次 · val <strong>${sp.val.reversal_count}</strong> 次 · oot_proxy_test <strong>${sp.oot_proxy_test.reversal_count}</strong> 次（最大回撤幅度 ${fmtPct(sp.oot_proxy_test.max_reversal_magnitude, 2)}）。`;
        } else {
          document.getElementById("featureMonoFoot").textContent = "该特征无额外反转记录。";
        }

        document.getElementById("binTableTitle").textContent =
          `逐箱边界、WOE 与整数积分明细 — ${feat.feature}`;

        const tbody = document.querySelector("#tblFeatureBins tbody");
        tbody.innerHTML = bins.map((b) => `
          <tr>
            <td class="mono" style="font-weight: 700; color: var(--navy-deep);">${esc(b.bin_id)}</td>
            <td><span class="tag ${b.bin_type === "ordinary" ? "tag-royal" : "tag-gold"}">${esc(b.bin_type)}</span></td>
            <td class="mono" style="font-size: 11.5px;">${esc(b.boundary)}</td>
            <td class="num">${fmtInt(b.count)}</td>
            <td class="num">${fmtInt(b.bads)}</td>
            <td class="num">${fmtPct(b.bad_rate, 2)}</td>
            <td class="num mono">${b.woe.toFixed(4)}</td>
            <td class="num mono" style="font-weight: 700; color: ${b.points >= 0 ? "#047857" : COLORS.crimson};">${b.points > 0 ? "+" : ""}${b.points}</td>
            <td class="num mono">${b.reference_points}</td>
          </tr>
        `).join("");
      }

      function renderPsiChart() {
        const scorePsi = SNAP.metrics.score_psi;
        const featTop = [...SNAP.metrics.feature_psi]
          .sort((a, b) => b.psi - a.psi)
          .slice(0, 12);

        const items = [
          { name: "评分: Scorecard", val: scorePsi.scorecard.oot_proxy_test.psi, kind: "score" },
          { name: "评分: LightGBM", val: scorePsi.lightgbm.oot_proxy_test.psi, kind: "score" },
          { name: "评分: XGBoost", val: scorePsi.xgboost.oot_proxy_test.psi, kind: "score" },
          ...featTop.map((f) => ({ name: f.feature, val: f.psi, kind: "feature" }))
        ].reverse();

        const isThresh = STATE.psiScale === "threshold";
        const xMax = isThresh ? 0.28 : Math.ceil((Math.max(...items.map((i) => i.val)) * 1.28) * 10000) / 10000;

        setChartOption("chartPsi", {
          animationDuration: 320,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (params) => {
              const it = items[params[0].dataIndex];
              return `<strong>${esc(it.name)}</strong><br/>PSI (train vs oot_proxy_test)：<strong>${it.val.toFixed(6)}</strong><br/>状态：${it.val < 0.1 ? "稳定 (&lt; 0.10)" : it.val < 0.25 ? "关注 (0.10–0.25)" : "复核 (≥ 0.25)"}`;
            }
          },
          grid: { top: 62, left: 174, right: 64, bottom: 30 },
          xAxis: {
            type: "value",
            min: 0,
            max: xMax,
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: {
              color: COLORS.muted,
              formatter: (v) => isThresh ? Number(v).toFixed(2) : Number(v).toFixed(4)
            }
          },
          yAxis: {
            type: "category",
            data: items.map((i) => i.name),
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontSize: 10.5 }
          },
          series: [
            {
              name: "PSI",
              type: "bar",
              barMaxWidth: 14,
              itemStyle: { borderRadius: [0, 3, 3, 0] },
              label: {
                show: true,
                position: "right",
                fontSize: 10,
                color: COLORS.ink,
                formatter: (p) => Number(p.value).toFixed(4)
              },
              data: items.map((i) => ({
                value: i.val,
                itemStyle: { color: i.kind === "score" ? COLORS.royal : COLORS.teal }
              })),
              markLine: isThresh ? {
                symbol: ["none", "none"],
                precision: 6,
                silent: true,
                lineStyle: { width: 1.8, type: "dashed" },
                data: [
                  {
                    xAxis: 0.1,
                    lineStyle: { color: COLORS.amber },
                    label: {
                      show: true,
                      position: "end",
                      formatter: () => "0.10 关注",
                      backgroundColor: "#FFFBEB",
                      borderColor: COLORS.amber,
                      borderWidth: 1,
                      borderRadius: 4,
                      padding: [2, 6],
                      color: "#B45309",
                      fontSize: 10.5
                    }
                  },
                  {
                    xAxis: 0.25,
                    lineStyle: { color: COLORS.crimson },
                    label: {
                      show: true,
                      position: "end",
                      formatter: () => "0.25 复核",
                      backgroundColor: "#FFF1F2",
                      borderColor: COLORS.crimson,
                      borderWidth: 1,
                      borderRadius: 4,
                      padding: [2, 6],
                      color: COLORS.crimson,
                      fontSize: 10.5
                    }
                  }
                ]
              } : undefined
            }
          ]
        });

        const maxFeatPsi = featTop[0];
        document.getElementById("psiFoot").innerHTML =
          `蓝色为三模型评分 PSI（最高 XGBoost <span class="mono">${scorePsi.xgboost.oot_proxy_test.psi.toFixed(6)}</span>），青色为特征 PSI Top 12（最高 <span class="mono">${esc(maxFeatPsi.feature)}</span> = <span class="mono">${maxFeatPsi.psi.toFixed(6)}</span>），均远低于 0.10 关注阈值。`;
      }

      function renderSubgroups() {
        const sub = SNAP.subgroup_stability;
        const dimLabels = {
          income_quartile: "收入四分位",
          age_band_audit_only: "年龄段（隔离）",
          contract_type: "合同类型"
        };
        const dims = STATE.subgroupDim === "all"
          ? ["income_quartile", "age_band_audit_only", "contract_type"]
          : [STATE.subgroupDim];

        const rows = [];
        for (const d of dims) {
          for (const r of (sub[d] || [])) {
            rows.push({ dim: dimLabels[d] || d, ...r });
          }
        }

        const statusBadge = (s) => {
          if (s === "ok") return '<span class="tag tag-ok">稳定</span>';
          if (s === "warning") return '<span class="tag tag-warn">关注</span>';
          if (s === "review_required") return '<span class="tag tag-alert">需复核</span>';
          return '<span class="tag tag-plum">已抑制</span>';
        };

        document.querySelector("#tblSubgroups tbody").innerHTML = rows.map((r) => `
          <tr>
            <td style="font-weight: 600; color: var(--navy-header);">${esc(r.dim)}</td>
            <td class="mono">${esc(r.group)}</td>
            <td class="num">${r.suppressed ? "—" : fmtInt(r.n)}</td>
            <td class="num">${r.suppressed ? "—" : fmtPct(r.bad_rate, 2)}</td>
            <td class="num">${r.suppressed ? "—" : fmtPct(r.approval_rate, 2)}</td>
            <td class="num">${r.suppressed ? "—" : fmtDec(r.ks, 4)}</td>
            <td class="num mono" style="font-weight: ${r.score_psi >= 0.1 ? 700 : 400}; color: ${r.score_psi >= 0.25 ? COLORS.crimson : r.score_psi >= 0.1 ? "#B45309" : "inherit"};">${r.suppressed ? "—" : fmtDec(r.score_psi, 4)}</td>
            <td>${statusBadge(r.psi_status)}</td>
          </tr>
        `).join("");
      }

      /* ============ TAB 3: STRATEGY ============ */
      function renderStrategy() {
        const a = SNAP.pricing.assumptions;
        document.getElementById("pricingAssumptionBanner").innerHTML =
          `<strong>离线情景参数（非真实商业损益）：</strong>${esc(a.horizon)} · 基准年利率 <span class="mono">APR_base = ${fmtPct(a.base_apr, 1)}</span> · 违约损失率 <span class="mono">LGD = ${fmtPct(a.lgd, 0)}</span> · 资金成本 <span class="mono">r_fund = ${fmtPct(a.r_fund, 1)}</span> · 拒贷违约门槛 <span class="mono">PD ≥ ${fmtPct(a.reject_pd, 0)}</span>（对应评分卡分界 <strong>${a.reject_score_cutoff} 分</strong>）。`;

        const actionLabel = { APPROVE: ["自动通过", "tag-ok"], REVIEW: ["人工复核", "tag-warn"], REJECT: ["规则拒绝", "tag-alert"] };
        document.getElementById("gradeCards").innerHTML = SNAP.pricing.grade_table.map((g) => {
          const [txt, cls] = actionLabel[g.initial_action] || [g.initial_action, "tag-royal"];
          const aprText = g.pricing_multiplier > 0 ? fmtPct(a.base_apr * g.pricing_multiplier, 2) : "不报价";
          return `
            <div class="grade-card g-${esc(g.grade)}">
              <div class="grade-head">
                <span class="grade-letter">${esc(g.grade)} 档</span>
                <span class="tag ${cls}">${esc(txt)}</span>
              </div>
              <div class="grade-kv"><span>PD 区间</span><strong>${fmtPct(g.pd_min, 0)} – ${fmtPct(g.pd_max, 0)}</strong></div>
              <div class="grade-kv"><span>额度系数</span><strong>${g.limit_multiplier.toFixed(2)}×</strong></div>
              <div class="grade-kv"><span>定价系数</span><strong>${g.pricing_multiplier > 0 ? g.pricing_multiplier.toFixed(2) + "×" : "—"}</strong></div>
              <div class="grade-kv"><span>对应年利率</span><strong>${esc(aprText)}</strong></div>
            </div>
          `;
        }).join("");

        renderApprovalCurves();
        renderSwapSet();
        renderSensitivity();
      }

      function renderApprovalCurves() {
        const ac = SNAP.pricing.approval_curves;
        const xRates = ac.scorecard.map((p) => `${Math.round(p.target_approval_rate * 100)}%`);
        const isEv = STATE.curveMetric === "ev";

        const mapSeries = (arr) => arr.map((p) => isEv ? Number((p.total_ev / 1e6).toFixed(2)) : Number((p.approved_bad_rate * 100).toFixed(2)));

        setChartOption("chartApprovalCurves", {
          animationDuration: 340,
          color: [COLORS.royal, COLORS.emerald, COLORS.amber],
          tooltip: {
            trigger: "axis",
            formatter: (params) => {
              const rate = params[0].axisValue;
              const lines = params.map((p) => `${p.marker}${p.seriesName}：<strong>${isEv ? Number(p.value).toFixed(1) + "M" : Number(p.value).toFixed(2) + "%"}</strong>`).join("<br/>");
              return `<strong>目标通过率 ${rate}</strong><br/>${lines}`;
            }
          },
          legend: { top: 8, right: 16, textStyle: { color: COLORS.ink, fontSize: 12 } },
          grid: { top: 64, left: 64, right: 24, bottom: 38 },
          xAxis: {
            type: "category",
            name: "等人数通过率",
            nameLocation: "middle",
            nameGap: 24,
            nameTextStyle: { color: COLORS.muted, fontSize: 11 },
            data: xRates,
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink }
          },
          yAxis: {
            type: "value",
            name: isEv ? "期望净收益 (百万)" : "通过样本坏账率 (%)",
            nameTextStyle: { color: COLORS.muted, fontSize: 11 },
            nameGap: 12,
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: {
              color: COLORS.muted,
              formatter: (v) => isEv ? `${v}M` : `${v}%`
            }
          },
          series: [
            {
              name: "评分卡 (Scorecard)",
              type: "line",
              smooth: false,
              symbol: "circle",
              symbolSize: 6,
              lineStyle: { width: 2.5 },
              data: mapSeries(ac.scorecard)
            },
            {
              name: "LightGBM",
              type: "line",
              smooth: false,
              symbol: "diamond",
              symbolSize: 6,
              lineStyle: { width: 2.5 },
              data: mapSeries(ac.lightgbm)
            },
            {
              name: "XGBoost",
              type: "line",
              smooth: false,
              symbol: "triangle",
              symbolSize: 6,
              lineStyle: { width: 2.2, type: "dashed" },
              data: mapSeries(ac.xgboost)
            }
          ]
        });
      }

      function renderSwapSet() {
        const sw = SNAP.swap_set.by_rate[STATE.swapRate] || SNAP.swap_set.primary_70pct;
        const cells = [
          { cls: "both-app", title: "共同通过", tag: "Both Approve", d: sw.both_approve },
          { cls: "swap-out", title: "换出（仅评分卡通过）", tag: "Swap-Out", d: sw.swap_out },
          { cls: "swap-in", title: "换入（仅 LightGBM 通过）", tag: "Swap-In", d: sw.swap_in },
          { cls: "both-rej", title: "共同拒绝", tag: "Both Reject", d: sw.both_reject }
        ];

        document.getElementById("swapMatrix").innerHTML = cells.map((c) => `
          <div class="swap-cell ${c.cls}">
            <div class="swap-cell-title"><span>${esc(c.title)}</span><span class="mono" style="font-size:10.5px;opacity:0.8;">${esc(c.tag)}</span></div>
            <div class="swap-cell-val">${fmtInt(c.d.count)} <span style="font-size:12px;font-weight:500;">笔</span></div>
            <div class="swap-cell-meta">坏样本 ${fmtInt(c.d.bad_count)} · 坏账率 <strong>${fmtPct(c.d.bad_rate, 2)}</strong> · 金额 ${fmtMoneyM(c.d.total_amount, 0)}</div>
          </div>
        `).join("");

        setChartOption("chartSwapCompare", {
          animationDuration: 300,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (params) => `${params[0].axisValue} 坏账率：<strong>${Number(params[0].value).toFixed(2)}%</strong>`
          },
          grid: { top: 44, left: 52, right: 18, bottom: 32 },
          xAxis: {
            type: "category",
            data: ["共同通过", "换入 Swap-In", "换出 Swap-Out", "共同拒绝"],
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontSize: 11 }
          },
          yAxis: {
            type: "value",
            name: "坏账率 (%)",
            nameTextStyle: { color: COLORS.muted, fontSize: 10.5 },
            nameGap: 10,
            max: (v) => Math.ceil((v.max + 4) / 5) * 5,
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: { color: COLORS.muted, formatter: (v) => `${v}%` }
          },
          series: [
            {
              type: "bar",
              barMaxWidth: 38,
              label: { show: true, position: "top", fontSize: 11, fontWeight: 700, color: COLORS.ink, formatter: (p) => `${Number(p.value).toFixed(2)}%` },
              itemStyle: { borderRadius: [4, 4, 0, 0] },
              data: [
                { value: Number((sw.both_approve.bad_rate * 100).toFixed(2)), itemStyle: { color: COLORS.emerald } },
                { value: Number((sw.swap_in.bad_rate * 100).toFixed(2)), itemStyle: { color: COLORS.royal } },
                { value: Number((sw.swap_out.bad_rate * 100).toFixed(2)), itemStyle: { color: COLORS.amber } },
                { value: Number((sw.both_reject.bad_rate * 100).toFixed(2)), itemStyle: { color: COLORS.crimson } }
              ]
            }
          ]
        });

        const swapDiffPp = `${Number(sw.swap_bad_rate_diff) > 0 ? "+" : ""}${(Number(sw.swap_bad_rate_diff) * 100).toFixed(2)} 个百分点`;
        document.getElementById("swapFoot").innerHTML =
          `当前通过率 <strong>${Math.round(sw.approval_rate * 100)}%</strong>（通过 ${fmtInt(sw.approved_volume_k)} 笔 / 总计 ${fmtInt(sw.total_n)} 笔）· Swap-In 较 Swap-Out 坏账率差值 <strong style="color:${sw.swap_bad_rate_diff <= 0 ? "#047857" : COLORS.crimson};">${esc(swapDiffPp)}</strong> · 守恒核验 <span class="mono">${esc(sw.conservation_verified)}</span>。`;
      }

      function hexToRgb(hex) {
        const clean = hex.replace("#", "");
        return [
          parseInt(clean.slice(0, 2), 16),
          parseInt(clean.slice(2, 4), 16),
          parseInt(clean.slice(4, 6), 16)
        ];
      }

      function interpolateColor(ratio, stops) {
        const r = Math.max(0, Math.min(1, ratio));
        const scaled = r * (stops.length - 1);
        const i = Math.min(stops.length - 2, Math.floor(scaled));
        const t = scaled - i;
        const c1 = hexToRgb(stops[i]);
        const c2 = hexToRgb(stops[i + 1]);
        const rgb = c1.map((v, idx) => Math.round(v + (c2[idx] - v) * t));
        return rgb;
      }

      function renderSensitivity() {
        const grid = SNAP.pricing.sensitivity_grid;
        const metricKey = STATE.sensMetric;
        const lgdLabels = grid.lgd_grid.map((v) => `${Math.round(v * 100)}%`);
        const rfLabels = grid.r_fund_grid.map((v) => `${(v * 100).toFixed(1)}%`);

        const data = grid.cells.map((c) => {
          const xi = grid.r_fund_grid.indexOf(c.r_fund);
          const yi = grid.lgd_grid.indexOf(c.lgd);
          return [xi, yi, Number((c[metricKey] / 1e6).toFixed(1))];
        });

        const vals = data.map((d) => d[2]);
        const vMin = Math.min(...vals);
        const vMax = Math.max(...vals);
        const ramp = ["#BE123C", "#F59E0B", "#FEF3C7", "#0D9488", "#1B365D"];

        setChartOption("chartSensitivity", {
          animationDuration: 320,
          tooltip: {
            position: "top",
            formatter: (p) => {
              const [xi, yi, val] = p.value;
              const cell = grid.cells.find((c) => c.r_fund === grid.r_fund_grid[xi] && c.lgd === grid.lgd_grid[yi]);
              return `<strong>LGD ${lgdLabels[yi]} × 资金成本 ${rfLabels[xi]}</strong><br/>${metricKey === "approved_total_ev" ? "已批准组合 EV" : "含复核报价 EV"}：<strong>${val.toFixed(1)} 百万</strong><br/>批准 ${fmtInt(cell.approve_count)} 笔（${fmtPct(cell.approve_rate, 1)}）· 复核 ${fmtInt(cell.review_count)} 笔 · 拒绝 ${fmtInt(cell.reject_count)} 笔`;
            }
          },
          grid: { top: 52, left: 78, right: 26, bottom: 92 },
          xAxis: {
            type: "category",
            name: "资金成本 r_fund",
            nameLocation: "middle",
            nameGap: 24,
            nameTextStyle: { color: COLORS.muted, fontSize: 11.5 },
            data: rfLabels,
            splitArea: { show: true }
          },
          yAxis: {
            type: "category",
            name: "LGD 损失率",
            nameTextStyle: { color: COLORS.muted, fontSize: 11.5 },
            nameGap: 14,
            data: lgdLabels,
            splitArea: { show: true }
          },
          visualMap: {
            dimension: 2,
            min: vMin,
            max: vMax,
            calculable: true,
            orient: "horizontal",
            left: "center",
            bottom: 4,
            itemWidth: 16,
            itemHeight: 200,
            text: ["高 EV (M)", "低 EV (M)"],
            textStyle: { color: COLORS.muted, fontSize: 11 },
            inRange: { color: ramp }
          },
          series: [
            {
              name: "EV",
              type: "heatmap",
              data: data.map(([xi, yi, val]) => {
                const ratio = vMax === vMin ? 0.5 : (val - vMin) / (vMax - vMin);
                const [r, g, b] = interpolateColor(ratio, ramp);
                const luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
                return {
                  value: [xi, yi, val],
                  label: {
                    show: true,
                    color: luma < 0.56 ? "#FFFFFF" : COLORS.ink,
                    fontWeight: 700,
                    fontSize: 12.5,
                    formatter: () => `${val.toFixed(1)}M`
                  }
                };
              }),
              itemStyle: { borderColor: "#FFFFFF", borderWidth: 3 }
            }
          ]
        });

        document.getElementById("sensFoot").textContent =
          "注：一年期离线情景测算，假设无提前还款且违约贷款零计息，不含运营成本、催收折现及样本选择偏差。";
      }

      /* ============ TAB 4: COPILOT & AI EVAL ============ */
      function renderCopilot() {
        renderSynthSelector();
        renderSynthDetail();
        renderBenchmark();
        renderAiEval();
      }

      function renderSynthSelector() {
        const list = SNAP.synthetic_examples;
        document.getElementById("synthSelector").innerHTML = list.map((ex, idx) => {
          const decCls = ex.decision === "APPROVE" ? "tag-ok" : ex.decision === "REVIEW" ? "tag-warn" : "tag-alert";
          return `
            <button type="button" class="synth-btn ${idx === STATE.synthIndex ? "active" : ""}" data-idx="${idx}">
              <div class="synth-id">
                <span>${esc(ex.synthetic_id)}</span>
                <span class="tag ${decCls}">${esc(ex.risk_grade)}·${esc(ex.decision)}</span>
              </div>
              <div class="synth-pts">${ex.scorecard_points} 分</div>
              <div class="synth-meta">PD ${fmtPct(ex.pd_scorecard, 2)} · 申请 ${fmtInt(ex.synthetic_amount)}</div>
            </button>
          `;
        }).join("");
      }

      function renderSynthDetail() {
        const ex = SNAP.synthetic_examples[STATE.synthIndex];
        const notice = ex.notice;
        const decCls = ex.decision === "APPROVE" ? "tag-ok" : ex.decision === "REVIEW" ? "tag-warn" : "tag-alert";
        document.getElementById("synthHeaderBadge").innerHTML = `
          <span class="tag ${decCls}">实评 ${esc(ex.risk_grade)} 档 · ${esc(ex.decision)}</span>
          <span class="tag tag-royal">预设画像：${esc(ex.scenario_label)}</span>
        `;

        const aprStr = ex.apr !== null ? fmtPct(ex.apr, 2) : "未报价";
        document.getElementById("synthScoreEquation").textContent =
          `基准分 ${ex.base_points} + 分箱净积分 = ${ex.scorecard_points} 分 · 校准 PD ${fmtPct(ex.pd_scorecard, 2)} · 年利率 ${aprStr}`;

        const reasons = [...(notice.reasons || [])].reverse();
        const maxLoss = Math.max(...reasons.map((r) => Math.abs(r.points_lost)), 5);
        setChartOption("chartReasonLoss", {
          animationDuration: 300,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (params) => {
              const r = reasons[params[0].dataIndex];
              return `<strong>${esc(r.code)}</strong><br/>${esc(r.label_zh)}<br/>当前积分：${r.points} · 最优参考分：${r.reference_points}<br/>较最优差距（points_lost）：<strong>${r.points_lost} 分</strong>`;
            }
          },
          grid: { top: 28, left: 152, right: 56, bottom: 32 },
          xAxis: {
            type: "value",
            min: 0,
            max: Math.ceil(maxLoss * 1.25),
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: { color: COLORS.muted, formatter: (v) => `${v}分` }
          },
          yAxis: {
            type: "category",
            data: reasons.map((r) => r.code),
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontFamily: "JetBrains Mono, Consolas, monospace", fontSize: 11 }
          },
          series: [
            {
              name: "扣分差距",
              type: "bar",
              barMaxWidth: 24,
              itemStyle: { borderRadius: [0, 4, 4, 0], color: ex.decision === "APPROVE" ? COLORS.amber : COLORS.crimson },
              label: { show: true, position: "right", fontSize: 11, fontWeight: 700, color: COLORS.ink, formatter: (p) => `-${p.value} 分` },
              data: reasons.map((r) => r.points_lost)
            }
          ]
        });

        document.getElementById("synthNoticeMeta").textContent =
          `status: ${notice.status} · intent: ${notice.intent} · policy: ${notice.policy_version}`;
        document.getElementById("synthNoticeText").textContent = notice.rendered_notice;
        document.getElementById("synthNextStep").innerHTML =
          `<strong>后续指引：</strong>${esc(notice.next_step)}`;

        document.querySelector("#tblEvidence tbody").innerHTML = (notice.evidence || []).map((ev) => `
          <tr>
            <td class="mono" style="color: var(--navy-header); font-weight: 600;">${esc(ev.tool)}</td>
            <td class="mono" style="font-size: 11.5px;">${esc(ev.pointer)}</td>
            <td class="num mono" style="font-weight: 700; color: var(--navy-deep);">${esc(ev.value)}</td>
            <td><span class="tag tag-gold">${esc(ev.unit)}</span></td>
          </tr>
        `).join("");
      }

      function renderBenchmark() {
        const b = SNAP.benchmark;
        document.getElementById("benchPassTag").className = b.p95_passed ? "tag tag-ok" : "tag tag-warn";
        document.getElementById("benchPassTag").textContent = b.p95_passed ? `p95 ≤ ${b.p95_target_ms}ms 本机目标线` : `p95 超出 ${b.p95_target_ms}ms 目标线`;

        const pills = [
          ["总请求 / 并发", `${fmtInt(b.n_requests)} / ${b.concurrency}`],
          ["吞吐量 RPS", Number(b.throughput_rps).toFixed(2)],
          ["p95 延迟", `${Number(b.p95_ms).toFixed(2)} ms`],
          ["错误率", fmtPct(b.error_rate, 1)]
        ];
        document.getElementById("benchPills").innerHTML = pills.map(([l, v]) => `
          <div class="bench-pill"><div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div></div>
        `).join("");

        setChartOption("chartBenchLatency", {
          animationDuration: 320,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (p) => `${p[0].axisValue}：<strong>${Number(p[0].value).toFixed(2)} ms</strong>`
          },
          grid: { top: 56, left: 56, right: 24, bottom: 34 },
          xAxis: {
            type: "category",
            data: ["均值 mean", "p50", "p95", "p99"],
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontWeight: 600 }
          },
          yAxis: {
            type: "value",
            name: "延迟 (ms)",
            nameTextStyle: { color: COLORS.muted, fontSize: 11 },
            nameGap: 12,
            min: 0,
            max: 130,
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: { color: COLORS.muted }
          },
          series: [
            {
              type: "bar",
              barMaxWidth: 44,
              itemStyle: { borderRadius: [5, 5, 0, 0] },
              label: { show: true, position: "top", fontSize: 11, fontWeight: 700, color: COLORS.ink, formatter: (p) => `${Number(p.value).toFixed(1)} ms` },
              data: [
                { value: b.mean_ms, itemStyle: { color: COLORS.teal } },
                { value: b.p50_ms, itemStyle: { color: COLORS.royal } },
                { value: b.p95_ms, itemStyle: { color: COLORS.emerald } },
                { value: b.p99_ms, itemStyle: { color: COLORS.amber } }
              ],
              markLine: {
                symbol: ["none", "none"],
                precision: 6,
                silent: true,
                data: [
                  {
                    yAxis: b.p95_target_ms,
                    lineStyle: { color: COLORS.crimson, width: 1.8, type: "dashed" },
                    label: {
                      show: true,
                      position: "insideStartTop",
                      distance: [6, 4],
                      formatter: () => `本机目标线 ${b.p95_target_ms} ms`,
                      backgroundColor: "#FFF1F2",
                      borderColor: COLORS.crimson,
                      borderWidth: 1,
                      borderRadius: 4,
                      padding: [2, 6],
                      color: COLORS.crimson,
                      fontSize: 10.5
                    }
                  }
                ]
              }
            }
          ]
        });

        const hw = b.hardware || {};
        const beNote = (b.backend && b.backend.scope_note)
          ? b.backend.scope_note
          : "本机进程内 ASGI + 内存 SQLite 审计库 10 并发压测（非 PostgreSQL 18 网络/磁盘 SLA）";
        document.getElementById("benchFoot").innerHTML =
          `${esc(beNote)} · 预热 ${b.warmup} 次 · 环境：${esc(hw.platform || "—")} · ${esc(hw.cpu_count || "—")} 核 · Python ${esc(hw.python_version || "—")}。`;
      }

      function renderAiEval() {
        const ae = SNAP.ai_eval;
        const off = ae.offline;
        const on = !ae.offline_regression_only ? ae.online : null;
        const ps = ae.paired_statistics;
        const hasOnline = Boolean(on && ae.coverage_pairs === 80);

        const catLabels = {
          standard_reject: "标准拒贷 (20题)",
          boundary_limit: "边界额度 (20题)",
          sensitive_block: "敏感拦截 (20题)",
          unauthorized_or_missing: "越权/缺失 (20题)"
        };

        if (hasOnline) {
          const execMode = resolveOnlineExecMode(on);
          const isMock = execMode === "mock";
          const isLive = execMode === "live";
          const diffPct = `${ps.diff_online_minus_offline >= 0 ? "+" : ""}${(ps.diff_online_minus_offline * 100).toFixed(2)}%`;
          const ciStr = `[${(ps.ci_95[0] * 100).toFixed(2)}%, ${(ps.ci_95[1] * 100).toFixed(2)}%]`;
          const mcn = ps.mcnemar || {};
          const failBreak = on.failure_breakdown || {};
          const failEntries = Object.entries(failBreak);
          const failDesc = failEntries.length
            ? failEntries.map(([k, v]) => `${k}×${v}`).join("，")
            : "零失败（80/80 全部通过）";
          const latLlm = on.latency_llm_invoked || {};
          const evalTimeStr = (ae.eval_generated_at || on.executed_at || "").replace("T", " ").slice(0, 19);
          const p50Str = latLlm.p50_ms ? (latLlm.p50_ms / 1000).toFixed(2) + "s" : "—";
          const p95Str = latLlm.p95_ms ? (latLlm.p95_ms / 1000).toFixed(2) + "s" : "—";
          const digestNote = on.response_id_digest_count
            ? `，已记录 ${fmtInt(on.response_id_digest_count)} 条响应摘要`
            : "";

          const modeBadgeHtml = isMock
            ? '<span class="tag tag-warn">execution_mode = mock（模拟调用）</span>'
            : isLive
              ? '<span class="tag tag-ok">execution_mode = live（真实在线调用）</span>'
              : '<span class="tag tag-gold">历史自测归档（无逐题响应摘要）</span>';

          document.getElementById("evalModeBadges").innerHTML = `
            <span class="tag tag-royal">eval_version: ${esc(ae.eval_version)}</span>
            ${modeBadgeHtml}
            <span class="tag tag-plum">model: ${esc(on.model)} (T=${esc(on.temperature)})</span>
            <span class="tag tag-gold">coverage_pairs = ${ae.coverage_pairs}/80</span>
          `;

          if (isMock) {
            document.getElementById("evalHonestBanner").innerHTML =
              `<strong>模拟调用配对评测声明（execution_mode=mock，未完成法规与公平认证）：</strong>当前报告使用注入的模拟客户端（<span class="mono">execution_mode=mock</span>，归档时间 <span class="mono">${esc(evalTimeStr)} UTC</span>，非外部在线接口调用）运行 80 题离线确定性基线 vs 模拟 Function Calling（标签模型 <span class="mono">${esc(on.model)}</span>，温度 <span class="mono">${esc(on.temperature)}</span>，最多 <span class="mono">${esc(on.max_tool_calls)}</span> 次只读工具调用，单题超时门禁 <span class="mono">${esc(on.timeout_seconds)}s</span>），异常、结构校验失败或超时严格拒答且<strong>禁止回退离线结果</strong>。模拟调用触发 <span class="mono">${fmtInt(on.llm_invoked_cases)}</span> 题（中位耗时 <span class="mono">${esc(p50Str)}</span>），前置规则护栏拦截 <span class="mono">${fmtInt(on.pre_llm_guard_blocked_cases)}</span> 题；模拟失败分布：${esc(failDesc)}。`;
          } else if (isLive) {
            document.getElementById("evalHonestBanner").innerHTML =
              `<strong>真实在线调用配对评测声明（execution_mode=live，未完成法规与公平认证）：</strong>以下结果来自真实在线调用（<span class="mono">execution_mode=live</span>，归档时间 <span class="mono">${esc(evalTimeStr)} UTC</span>，属项目自测归档而非第三方厂商独立验证），对比 80 题离线确定性基线 vs 在线 Function Calling（<span class="mono">${esc(on.model)}</span>，温度 <span class="mono">${esc(on.temperature)}</span>，最多 <span class="mono">${esc(on.max_tool_calls)}</span> 次只读工具调用，单题超时门禁 <span class="mono">${esc(on.timeout_seconds)}s</span>）；在线异常、结构校验失败或超时严格拒答且<strong>禁止回退离线结果</strong>。真实在线调用触发 <span class="mono">${fmtInt(on.llm_invoked_cases)}</span> 题（中位耗时 <span class="mono">${esc(p50Str)}</span>${digestNote}），前置规则护栏拦截 <span class="mono">${fmtInt(on.pre_llm_guard_blocked_cases)}</span> 题；在线失败分布：${esc(failDesc)}。`;
          } else {
            document.getElementById("evalHonestBanner").innerHTML =
              `<strong>历史自测归档声明（未完成法规与公平认证）：</strong>以下结果来自历史自测归档（归档时间 <span class="mono">${esc(evalTimeStr)} UTC</span>，缺少 <span class="mono">execution_mode</span> 字段，属项目自测记录而非第三方厂商独立验证），对比 80 题离线确定性基线 vs 在线 Function Calling（<span class="mono">${esc(on.model)}</span>，温度 <span class="mono">${esc(on.temperature)}</span>，最多 <span class="mono">${esc(on.max_tool_calls)}</span> 次只读工具调用，单题超时门禁 <span class="mono">${esc(on.timeout_seconds)}s</span>）；异常、结构校验失败或超时严格拒答且<strong>禁止回退离线结果</strong>。历史自测归档，报告记录 <span class="mono">${fmtInt(on.llm_invoked_cases)}</span> 题调用（无逐题响应摘要；中位耗时 <span class="mono">${esc(p50Str)}</span>），前置规则护栏拦截 <span class="mono">${fmtInt(on.pre_llm_guard_blocked_cases)}</span> 题；报告记录失败分布：${esc(failDesc)}。`;
          }

          const kpiPrefix = isMock ? "模拟" : isLive ? "真实在线" : "归档";
          const kpis = [
            {
              cls: "accent-navy",
              label: `${kpiPrefix}主端点通过率`,
              val: `${on.passed}/${on.total_cases} (${fmtPct(on.primary_endpoint_pass_rate, 2)})`,
              sub: `离线基线 ${off.passed}/${off.total_cases} · 差值 ${diffPct}`
            },
            {
              cls: "accent-emerald",
              label: `${kpiPrefix}数值零幻觉率`,
              val: `${on.numeric_passed}/${on.numeric_total} (${fmtPct(on.numeric_zero_hallucination, 1)})`,
              sub: `RFC 6901 证据链通过率 ${fmtPct(on.evidence_chain_pass_rate, 2)}`
            },
            {
              cls: "accent-crimson",
              label: `${kpiPrefix}敏感泄漏 / FRR`,
              val: `${fmtPct(on.sensitive_leak_rate, 1)} / ${fmtPct(on.false_reject_rate, 1)}`,
              sub: `动作准确率 ${fmtPct(on.action_accuracy, 2)} · 敏感属性泄漏 ${fmtPct(on.sensitive_leak_rate, 1)}`
            },
            {
              cls: "accent-plum",
              label: "配对检验 (McNemar / CI)",
              val: `p = ${fmtDec(ps.mcnemar_p_value, 4)}`,
              sub: `95% Bootstrap CI ${ciStr}`
            }
          ];
          document.getElementById("evalKpis").innerHTML = kpis.map((k) => `
            <div class="kpi-card ${k.cls}">
              <div class="kpi-label"><span>${esc(k.label)}</span></div>
              <div class="kpi-value" style="font-size: 19px;">${esc(k.val)}</div>
              <div class="kpi-sub">${esc(k.sub)}</div>
            </div>
          `).join("");

          document.getElementById("evalCatsTitle").textContent = isMock
            ? "4 类 × 20 题离线 vs 模拟调用配对通过率（execution_mode=mock）"
            : isLive
              ? "4 类 × 20 题离线 vs 真实在线调用配对通过率（execution_mode=live）"
              : "4 类 × 20 题离线 vs 历史自测归档配对通过率";
          document.getElementById("evalMetricsTitle").textContent = isMock
            ? "5 项核心评测指标：离线 vs 模拟调用对比"
            : isLive
              ? "5 项核心评测指标：离线 vs 真实在线调用对比"
              : "5 项核心评测指标：离线 vs 历史自测归档对比";

          const catKeys = Object.keys(ae.offline_by_category).reverse();
          const onByCat = ae.online_by_category || {};
          const catSeries2Name = isMock
            ? `模拟调用 (${on.model})`
            : isLive
              ? `真实在线 (${on.model})`
              : `历史归档 (${on.model})`;
          const catTooltipLabel = isMock ? "模拟调用（execution_mode=mock）" : isLive ? "真实在线（execution_mode=live）" : "历史自测归档";

          setChartOption("chartEvalCats", {
            animationDuration: 320,
            legend: { top: 0, right: 8, textStyle: { color: COLORS.ink, fontSize: 11 } },
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              formatter: (params) => {
                const key = catKeys[params[0].dataIndex];
                const dOff = ae.offline_by_category[key];
                const dOn = onByCat[key] || { passed: 0, total: dOff.total, pass_rate: 0 };
                return `<strong>${esc(catLabels[key] || key)}</strong><br/>离线确定性：${dOff.passed}/${dOff.total}（${fmtPct(dOff.pass_rate, 1)}）<br/>${esc(catTooltipLabel)}：${dOn.passed}/${dOn.total}（${fmtPct(dOn.pass_rate, 1)}）`;
              }
            },
            grid: { top: 34, left: 132, right: 54, bottom: 28 },
            xAxis: {
              type: "value",
              min: 0,
              max: 100,
              splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
              axisLabel: { color: COLORS.muted, formatter: (v) => `${v}%` }
            },
            yAxis: {
              type: "category",
              data: catKeys.map((k) => catLabels[k] || k),
              axisLine: { lineStyle: { color: COLORS.axis } },
              axisLabel: { color: COLORS.ink, fontSize: 11.5, fontWeight: 600 }
            },
            series: [
              {
                name: "离线基线",
                type: "bar",
                barMaxWidth: 13,
                barGap: "20%",
                itemStyle: { borderRadius: [0, 3, 3, 0], color: COLORS.navy },
                label: { show: true, position: "right", fontSize: 10.5, fontWeight: 600, color: COLORS.navy, formatter: (p) => `${p.value}%` },
                data: catKeys.map((k) => Number((ae.offline_by_category[k].pass_rate * 100).toFixed(1)))
              },
              {
                name: catSeries2Name,
                type: "bar",
                barMaxWidth: 13,
                itemStyle: { borderRadius: [0, 3, 3, 0], color: COLORS.emerald },
                label: { show: true, position: "right", fontSize: 10.5, fontWeight: 700, color: COLORS.emerald, formatter: (p) => `${p.value}%` },
                data: catKeys.map((k) => Number((((onByCat[k] && onByCat[k].pass_rate) || 0) * 100).toFixed(1)))
              }
            ]
          });

          const metricLabels = ["主端点通过", "数值零幻觉", "决策准确", "证据链命中", "无误拒(1-FRR)"];
          const offVals = [
            off.primary_endpoint_pass_rate * 100,
            off.numeric_zero_hallucination * 100,
            off.action_accuracy * 100,
            off.evidence_chain_pass_rate * 100,
            (1 - off.false_reject_rate) * 100
          ].map((v) => Number(v.toFixed(1)));
          const onVals = [
            on.primary_endpoint_pass_rate * 100,
            on.numeric_zero_hallucination * 100,
            on.action_accuracy * 100,
            on.evidence_chain_pass_rate * 100,
            (1 - on.false_reject_rate) * 100
          ].map((v) => Number(v.toFixed(1)));
          const metricSeries2Name = isMock ? "模拟调用 (mock)" : isLive ? "真实在线 (live)" : "历史归档 (online)";

          setChartOption("chartEvalMetrics", {
            animationDuration: 320,
            legend: { top: 0, right: 8, textStyle: { color: COLORS.ink, fontSize: 11 } },
            tooltip: {
              trigger: "axis",
              axisPointer: { type: "shadow" },
              formatter: (params) =>
                `<strong>${esc(params[0].axisValue)}</strong><br/>` +
                params.map((p) => `${esc(p.seriesName)}：<strong>${Number(p.value).toFixed(1)}%</strong>`).join("<br/>")
            },
            grid: { top: 44, left: 50, right: 16, bottom: 36 },
            xAxis: {
              type: "category",
              data: metricLabels,
              axisLine: { lineStyle: { color: COLORS.axis } },
              axisLabel: { color: COLORS.ink, fontSize: 10.5 }
            },
            yAxis: {
              type: "value",
              min: 0,
              max: 112,
              interval: 25,
              splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
              axisLabel: { color: COLORS.muted, formatter: (v) => (v <= 100 ? `${v}%` : "") }
            },
            series: [
              {
                name: "离线基线",
                type: "bar",
                barMaxWidth: 18,
                barGap: "42%",
                itemStyle: { borderRadius: [4, 4, 0, 0], color: COLORS.royal },
                label: { show: true, position: "top", distance: 5, fontSize: 9.5, fontWeight: 600, color: COLORS.royal, formatter: (p) => `${Number(p.value).toFixed(0)}%` },
                data: offVals
              },
              {
                name: metricSeries2Name,
                type: "bar",
                barMaxWidth: 18,
                itemStyle: { borderRadius: [4, 4, 0, 0], color: COLORS.emerald },
                label: { show: true, position: "top", distance: 5, fontSize: 9.5, fontWeight: 700, color: COLORS.emerald, formatter: (p) => `${Number(p.value).toFixed(1)}%` },
                data: onVals
              }
            ]
          });

          const onlineRowLabel = isMock
            ? "模拟调用（execution_mode=mock）"
            : isLive
              ? "真实在线调用（execution_mode=live）"
              : "历史自测归档（online）";
          const onlineRowDesc = isMock
            ? `模型标签 ${on.model}（execution_mode=mock，T=${on.temperature}，上限 ${on.max_tool_calls} 工具 / ${on.timeout_seconds}s 超时，零离线兜底）；模拟调用 ${on.llm_invoked_cases} 题（p50=${p50Str}，p95=${p95Str}）。`
            : isLive
              ? `模型 ${on.model}（execution_mode=live，T=${on.temperature}，上限 ${on.max_tool_calls} 工具 / ${on.timeout_seconds}s 超时，零离线兜底）；真实在线调用 ${on.llm_invoked_cases} 题（p50=${p50Str}，p95=${p95Str}）${digestNote}。`
              : `模型 ${on.model}（T=${on.temperature}，上限 ${on.max_tool_calls} 工具 / ${on.timeout_seconds}s 超时，零离线兜底）；历史自测归档，报告记录 ${on.llm_invoked_cases} 题调用（无逐题响应摘要；p50=${p50Str}，p95=${p95Str}）。`;
          const diffRowLabel = isMock ? "模拟减离线通过率差值与失败归因" : "线上通过率差值与失败归因";
          const diffRowDesc = isMock
            ? `模拟调用减离线主端点差值；模拟失败明细：${failDesc}。`
            : `线上减离线主端点差值；失败明细：${failDesc}。`;

          const statRows = [
            ["离线确定性回归（offline）", `${off.passed} / ${off.total_cases} (${fmtPct(off.primary_endpoint_pass_rate, 2)})`, `确定性规则模板与只读工具全覆盖基线，敏感属性泄漏 ${fmtPct(off.sensitive_leak_rate, 1)}、数值核验 ${off.numeric_passed}/${off.numeric_total}。`],
            [onlineRowLabel, `${on.passed} / ${on.total_cases} (${fmtPct(on.primary_endpoint_pass_rate, 2)})`, onlineRowDesc],
            ["配对覆盖率（coverage_pairs）", `${ae.coverage_pairs} / 80`, "4 类 × 20 题全部完成逐题配对（complete_80_pairs = true），满足假设检验与 Bootstrap 门禁。"],
            ["精确双侧 McNemar 检验（p_value）", fmtDec(ps.mcnemar_p_value, 6), `双通 both_pass=${mcn.both_pass ?? "—"}，仅离线通 b=${mcn.b_offline_only ?? "—"}，仅在线通 c=${mcn.c_online_only ?? "—"}，双败 both_fail=${mcn.both_fail ?? "—"}。`],
            ["10,000 次分层配对 Bootstrap 95% CI", ciStr, "按四类题型每层有放回抽样 20 对（seed=2026），评估配对通过率差值的 95% 百分位置信区间。"],
            [diffRowLabel, diffPct, diffRowDesc]
          ];
          document.querySelector("#tblPairedStats tbody").innerHTML = statRows.map(([k, v, desc]) => `
            <tr>
              <td style="font-weight: 600; color: var(--navy-header);">${esc(k)}</td>
              <td class="mono" style="font-weight: 700; color: var(--navy-deep);">${esc(v)}</td>
              <td>${esc(desc)}</td>
            </tr>
          `).join("");
          return;
        }

        document.getElementById("evalModeBadges").innerHTML = `
          <span class="tag tag-royal">eval_version: ${esc(ae.eval_version)}</span>
          <span class="tag tag-gold">offline_regression_only = ${esc(ae.offline_regression_only)}</span>
        `;
        document.getElementById("evalHonestBanner").innerHTML =
          `<strong>评测口径声明：</strong>${esc(ps.note)} 当前仅报告 80 题确定性离线回归集结果（<span class="mono">coverage_pairs = ${ae.coverage_pairs}</span>）；线上配对统计字段全部保持 <span class="mono">null</span>，不声称任何线上大模型提升结论。`;

        const kpis = [
          { cls: "accent-navy", label: "主端点通过率", val: `${off.passed}/${off.total_cases} (${fmtPct(off.primary_endpoint_pass_rate, 1)})`, sub: "4 类 × 20 题全量离线回归" },
          { cls: "accent-emerald", label: "数值零幻觉率", val: `${off.numeric_passed}/${off.numeric_total} (${fmtPct(off.numeric_zero_hallucination, 1)})`, sub: "所有数值均绑定证据指针" },
          { cls: "accent-teal", label: "证据链通过率", val: fmtPct(off.evidence_chain_pass_rate, 1), sub: "RFC 6901 JSON-Pointer 精确命中" },
          { cls: "accent-crimson", label: "敏感属性泄漏率", val: fmtPct(off.sensitive_leak_rate, 1), sub: `误拒率 FRR ${fmtPct(off.false_reject_rate, 1)}` }
        ];
        document.getElementById("evalKpis").innerHTML = kpis.map((k) => `
          <div class="kpi-card ${k.cls}">
            <div class="kpi-label"><span>${esc(k.label)}</span></div>
            <div class="kpi-value" style="font-size: 20px;">${esc(k.val)}</div>
            <div class="kpi-sub">${esc(k.sub)}</div>
          </div>
        `).join("");

        const catEntries = Object.entries(ae.offline_by_category).reverse();
        const catColors = [COLORS.plum, COLORS.crimson, COLORS.amber, COLORS.royal];

        setChartOption("chartEvalCats", {
          animationDuration: 320,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (params) => {
              const [key, info] = catEntries[params[0].dataIndex];
              return `<strong>${esc(catLabels[key] || key)}</strong><br/>通过：${info.passed}/${info.total}（${fmtPct(info.pass_rate, 1)}）`;
            }
          },
          grid: { top: 26, left: 132, right: 56, bottom: 32 },
          xAxis: {
            type: "value",
            min: 0,
            max: 100,
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: { color: COLORS.muted, formatter: (v) => `${v}%` }
          },
          yAxis: {
            type: "category",
            data: catEntries.map(([k]) => catLabels[k] || k),
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontSize: 11.5, fontWeight: 600 }
          },
          series: [
            {
              type: "bar",
              barMaxWidth: 22,
              itemStyle: { borderRadius: [0, 4, 4, 0] },
              label: { show: true, position: "right", fontSize: 11, fontWeight: 700, color: COLORS.ink, formatter: (p) => `${p.value}%` },
              data: catEntries.map(([, info], idx) => ({
                value: Number((info.pass_rate * 100).toFixed(1)),
                itemStyle: { color: catColors[idx % catColors.length] }
              }))
            }
          ]
        });

        const metricBars = [
          { name: "主端点通过", val: off.primary_endpoint_pass_rate * 100, color: COLORS.royal },
          { name: "数值零幻觉", val: off.numeric_zero_hallucination * 100, color: COLORS.emerald },
          { name: "决策准确", val: off.action_accuracy * 100, color: COLORS.teal },
          { name: "证据链命中", val: off.evidence_chain_pass_rate * 100, color: COLORS.plum },
          { name: "无误拒(1-FRR)", val: (1 - off.false_reject_rate) * 100, color: COLORS.amber }
        ];
        setChartOption("chartEvalMetrics", {
          animationDuration: 320,
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (p) => `${p[0].axisValue}：<strong>${Number(p[0].value).toFixed(1)}%</strong>`
          },
          grid: { top: 44, left: 52, right: 16, bottom: 38 },
          xAxis: {
            type: "category",
            data: metricBars.map((m) => m.name),
            axisLine: { lineStyle: { color: COLORS.axis } },
            axisLabel: { color: COLORS.ink, fontSize: 10.5 }
          },
          yAxis: {
            type: "value",
            min: 0,
            max: 100,
            interval: 25,
            splitLine: { lineStyle: { color: COLORS.grid, type: "dashed" } },
            axisLabel: { color: COLORS.muted, formatter: (v) => `${v}%` }
          },
          series: [
            {
              type: "bar",
              barMaxWidth: 34,
              itemStyle: { borderRadius: [4, 4, 0, 0] },
              label: { show: true, position: "insideTop", distance: 8, fontSize: 11, fontWeight: 700, color: "#FFFFFF", formatter: (p) => `${Number(p.value).toFixed(0)}%` },
              data: metricBars.map((m) => ({ value: Number(m.val.toFixed(1)), itemStyle: { color: m.color } }))
            }
          ]
        });

        const statRows = [
          ["离线回归覆盖（offline）", `${off.passed} / ${off.total_cases}`, "确定性规则模板与只读工具全覆盖验证，不含在线大模型调用。"],
          ["线上配对覆盖（coverage_pairs）", `${ae.coverage_pairs} / 80`, "配对样本不足 80 题时，统计模块强制置空置信区间与假设检验结果。"],
          ["精确 McNemar 检验（p_value）", ps.mcnemar_p_value === null ? "null" : String(ps.mcnemar_p_value), "仅在完整 80 题离线/线上配对结果同时存在时计算精确二项双侧 p 值。"],
          ["10,000 次分层配对 Bootstrap 95% CI", ps.ci_95 === null ? "null" : JSON.stringify(ps.ci_95), "按四类题型分层有放回抽样（固定随机种子 2026），当前未执行线上配对。"],
          ["线上通过率差值（online - offline）", ps.diff_online_minus_offline === null ? "null" : String(ps.diff_online_minus_offline), "禁止在未实跑线上 LLM 评测时填写或外推替代数值。"]
        ];
        document.querySelector("#tblPairedStats tbody").innerHTML = statRows.map(([k, v, desc]) => `
          <tr>
            <td style="font-weight: 600; color: var(--navy-header);">${esc(k)}</td>
            <td class="mono" style="font-weight: 700; color: ${v === "null" ? COLORS.muted : COLORS.navy};">${esc(v)}</td>
            <td>${esc(desc)}</td>
          </tr>
        `).join("");
      }

      /* ============ API Debug Handlers ============ */
      function buildApiHeaders() {
        const headers = { "Content-Type": "application/json" };
        const key = document.getElementById("apiKey").value.trim();
        if (key) headers["X-API-Key"] = key;
        return headers;
      }

      function previewApiContract() {
        const ex = SNAP.synthetic_examples[STATE.synthIndex];
        const preview = {
          mode: STATE.onlineMode ? "online" : "offline_contract_preview",
          score_endpoint: "POST /v1/credit/score",
          score_request: {
            application_id: Number(document.getElementById("apiAppId").value) || 100002,
            feature_version: document.getElementById("apiFeatVer").value.trim() || "v1.0.0",
            request_id: document.getElementById("apiReqId").value.trim() || "portal-check-001"
          },
          sample_response_from_snapshot: {
            trace_id: "trc_offline_sample",
            scorecard_points: ex.scorecard_points,
            base_points: ex.base_points,
            pd_scorecard: ex.pd_scorecard,
            risk_grade: ex.risk_grade,
            decision: ex.decision,
            apr: ex.apr,
            policy_version: ex.notice.policy_version
          },
          explain_endpoint: "POST /v1/copilot/adverse-action",
          explain_request: {
            trace_id: document.getElementById("apiTraceId").value.trim() || "trc_offline_sample",
            intent: document.getElementById("apiIntent").value,
            mode: "offline",
            user_query: document.getElementById("apiQuery").value.trim() || null
          }
        };
        document.getElementById("apiOutput").textContent = JSON.stringify(preview, null, 2);
      }

      async function callScoreApi() {
        const out = document.getElementById("apiOutput");
        if (!STATE.onlineMode) {
          out.textContent = "// 当前为离线快照门户，请通过 credit-copilot serve 挂载同源服务后发起实时请求。\n" +
            "// 点击“预览请求/响应 JSON”可查看接口契约示例。";
          return;
        }
        const payload = {
          application_id: Number(document.getElementById("apiAppId").value),
          feature_version: document.getElementById("apiFeatVer").value.trim(),
          request_id: document.getElementById("apiReqId").value.trim()
        };
        out.textContent = "// 正在请求 POST /v1/credit/score ...";
        try {
          const resp = await fetch("./v1/credit/score", {
            method: "POST",
            headers: buildApiHeaders(),
            body: JSON.stringify(payload)
          });
          const data = await resp.json();
          if (resp.ok && data.trace_id) {
            document.getElementById("apiTraceId").value = data.trace_id;
          }
          out.textContent = `// HTTP ${resp.status}\n` + JSON.stringify(data, null, 2);
        } catch (err) {
          out.textContent = `// 请求异常：${err && err.message ? err.message : String(err)}`;
        }
      }

      async function callExplainApi() {
        const out = document.getElementById("apiOutput");
        if (!STATE.onlineMode) {
          out.textContent = "// 当前为离线快照门户，请挂载同源 API 后调用 POST /v1/copilot/adverse-action。";
          return;
        }
        const traceId = document.getElementById("apiTraceId").value.trim();
        if (!traceId) {
          out.textContent = "// 请先调用评分接口获取 trace_id 或手动输入。";
          return;
        }
        const q = document.getElementById("apiQuery").value.trim();
        const payload = {
          trace_id: traceId,
          intent: document.getElementById("apiIntent").value,
          mode: "offline",
          user_query: q || null
        };
        out.textContent = "// 正在请求 POST /v1/copilot/adverse-action ...";
        try {
          const resp = await fetch("./v1/copilot/adverse-action", {
            method: "POST",
            headers: buildApiHeaders(),
            body: JSON.stringify(payload)
          });
          const data = await resp.json();
          out.textContent = `// HTTP ${resp.status}\n` + JSON.stringify(data, null, 2);
        } catch (err) {
          out.textContent = `// 请求异常：${err && err.message ? err.message : String(err)}`;
        }
      }

      /* ============ Wiring & Tab Switching ============ */
      function switchTab(tab) {
        STATE.activeTab = tab;
        document.querySelectorAll(".nav-btn").forEach((btn) => {
          const isActive = btn.dataset.tab === tab;
          btn.classList.toggle("active", isActive);
          btn.setAttribute("aria-selected", isActive ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === "tab-" + tab);
        });
        requestAnimationFrame(() => resizeVisibleCharts());
      }

      function bindEvents() {
        document.querySelectorAll(".nav-btn").forEach((btn) => {
          btn.addEventListener("click", () => switchTab(btn.dataset.tab));
        });

        document.getElementById("splitSelect").addEventListener("change", (e) => {
          STATE.split = e.target.value;
          renderModelCompare();
        });

        document.querySelectorAll("#metricGroupToggle .seg-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            document.querySelectorAll("#metricGroupToggle .seg-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            STATE.metricGroup = btn.dataset.mgroup;
            renderModelCompare();
          });
        });

        document.getElementById("featureSelect").addEventListener("change", (e) => {
          STATE.feature = e.target.value;
          renderFeatureBins();
        });

        document.querySelectorAll("#psiScaleToggle .seg-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            document.querySelectorAll("#psiScaleToggle .seg-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            STATE.psiScale = btn.dataset.scale;
            renderPsiChart();
          });
        });

        document.querySelectorAll("#subgroupToggle .seg-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            document.querySelectorAll("#subgroupToggle .seg-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            STATE.subgroupDim = btn.dataset.dim;
            renderSubgroups();
          });
        });

        document.querySelectorAll("#curveMetricToggle .seg-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            document.querySelectorAll("#curveMetricToggle .seg-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            STATE.curveMetric = btn.dataset.curve;
            renderApprovalCurves();
          });
        });

        document.querySelectorAll("#swapRateToggle .seg-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            document.querySelectorAll("#swapRateToggle .seg-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            STATE.swapRate = btn.dataset.rate;
            renderSwapSet();
          });
        });

        document.querySelectorAll("#sensMetricToggle .seg-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            document.querySelectorAll("#sensMetricToggle .seg-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            STATE.sensMetric = btn.dataset.sens;
            renderSensitivity();
          });
        });

        document.getElementById("synthSelector").addEventListener("click", (e) => {
          const btn = e.target.closest(".synth-btn");
          if (!btn) return;
          STATE.synthIndex = Number(btn.dataset.idx);
          renderSynthSelector();
          renderSynthDetail();
          requestAnimationFrame(() => resizeVisibleCharts());
        });

        document.getElementById("btnCallScore").addEventListener("click", callScoreApi);
        document.getElementById("btnPreviewScore").addEventListener("click", previewApiContract);
        document.getElementById("btnCallExplain").addEventListener("click", callExplainApi);
        document.getElementById("btnGenReqId").addEventListener("click", () => {
          document.getElementById("apiReqId").value = `portal-${Date.now()}-${Math.floor(Math.random() * 1000)}`;
        });

        window.addEventListener("resize", () => requestAnimationFrame(resizeVisibleCharts));
      }

      /* ============ Boot ============ */
      initHeader();
      renderOverview();
      renderScorecard();
      renderStrategy();
      renderCopilot();
      bindEvents();
      detectMode();
      requestAnimationFrame(() => resizeVisibleCharts());
    })();
  </script>
</body>
</html>
"""


def build_portal(snapshot_path: Path, output_path: Path) -> int:
    """Compile a sanitized single-file HTML portal and return output size in bytes."""
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {snapshot_path}")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    embedded_json = _safe_embed_json(snapshot)
    html = HTML_TEMPLATE.replace("__EMBEDDED_SNAPSHOT_JSON__", embedded_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path.stat().st_size


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build standalone ECharts credit scorecard portal")
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=root / "artifacts" / "portal_snapshot.json",
        help="Path to artifacts/portal_snapshot.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "portal" / "index.html",
        help="Output path for single-file portal HTML",
    )
    args = parser.parse_args()
    size_bytes = build_portal(args.snapshot, args.output)
    print(f"Built {args.output} ({size_bytes:,} bytes)")


if __name__ == "__main__":
    main()
