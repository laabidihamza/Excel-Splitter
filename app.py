import os
import re
from io import BytesIO
from typing import Optional, Tuple, Dict, Any

import pandas as pd
import streamlit as st


def load_env_file(path: str = "env.example") -> None:
    """
    Minimal env-file loader (no external dependencies).
    Loads KEY=VALUE lines into os.environ if the key is not already set.

    Note: In some environments, creating/committing a real `.env` may be blocked; `env.example`
    can be used as a template. The app will try loading `.env` first, then `env.example`.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except FileNotFoundError:
        return


def _normalize_col_name(name: str) -> str:
    """Normalize a column name for heuristic matching."""
    return re.sub(r"[\s\-_]+", "_", str(name).strip().lower())


def detect_date_column_by_common_names(df: pd.DataFrame) -> Optional[str]:
    """
    Detect the date column using common names first (case-insensitive, normalized).
    Returns the original column name if found, else None.
    """
    if df is None or df.empty:
        return None

    # Common date column names/variants.
    candidates = [
        "date",
        "txn_date",
        "transaction_date",
        "created_at",
        "createdon",
        "created_on",
        "timestamp",
        "time",
        "datetime",
        "order_date",
        "invoice_date",
        "payment_date",
        "posted_date",
        "settlement_date",
        "booking_date",
        "value_date",
        "effective_date",
        "event_date",
    ]
    candidate_set = set(_normalize_col_name(x) for x in candidates)

    for col in df.columns:
        if _normalize_col_name(col) in candidate_set:
            return col

    # Also allow substring matches like "transaction date" -> "transaction_date"
    for col in df.columns:
        n = _normalize_col_name(col)
        if any(n == c or n.endswith(f"_{c}") or n.startswith(f"{c}_") for c in candidate_set):
            return col

    return None


def infer_date_column_with_gemini(
    df: pd.DataFrame,
    api_key: str,
    model: str = "gemini-2.0-flash",
    sample_rows: int = 8,
) -> Optional[str]:
    """
    Use the official Google Gemini Python SDK to infer which column is most likely a date column.
    Gemini must return ONLY the column name (exactly as it appears in df.columns).
    """
    if not api_key:
        raise ValueError("Missing Gemini API key. Set GEMINI_API_KEY environment variable.")
    if df is None or df.empty:
        return None

    # Lazy import so the app can still run without Gemini installed until needed.
    try:
        from google import genai  # type: ignore
    except Exception as e:
        raise ImportError(
            "Gemini SDK not available. Install the official SDK package (google-genai)."
        ) from e

    cols = [str(c) for c in df.columns.tolist()]
    sample = df.head(sample_rows).to_dict(orient="records")

    prompt = (
        "You are a strict schema extractor.\n"
        "Task: Identify the single column name that most likely represents a DATE/TIMESTAMP.\n"
        "Rules:\n"
        "- Return ONLY one column name from the provided list.\n"
        "- Return it EXACTLY as it appears (case-sensitive).\n"
        "- No quotes, no punctuation, no extra text, no explanations.\n"
        "- If multiple date-like columns exist, choose the primary transaction/event date.\n\n"
        f"Column names: {cols}\n"
        f"Sample rows (JSON): {sample}\n\n"
        "Return ONLY the column name:"
    )

    client = genai.Client(api_key=api_key)

    # Keep response deterministic / short.
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "temperature": 0.0,
            "top_p": 1.0,
            "max_output_tokens": 20,
        },
    )

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        return None

    # Strictly map Gemini output back to a real column name.
    # Accept exact match; otherwise try stripping surrounding quotes/whitespace.
    cleaned = text.strip().strip('"').strip("'").strip()

    if cleaned in df.columns:
        return cleaned
    if text in df.columns:
        return text

    # Fallback: case-insensitive match to an existing column name.
    lower_map = {str(c).lower(): c for c in df.columns}
    if cleaned.lower() in lower_map:
        return lower_map[cleaned.lower()]

    return None


def detect_date_column(
    df: pd.DataFrame,
    api_key: Optional[str],
) -> Tuple[Optional[str], str]:
    """
    Detect date column using common names; if not found, call Gemini (if api_key provided).
    Returns (column_name_or_None, detection_method).
    """
    col = detect_date_column_by_common_names(df)
    if col is not None:
        return col, "common-name heuristic"

    if not api_key:
        return None, "no GEMINI_API_KEY (Gemini inference skipped)"

    col = infer_date_column_with_gemini(df, api_key=api_key)
    if col is not None:
        return col, "Gemini inference"

    return None, "Gemini inference (no valid column returned)"


def split_dataframe_by_dates(
    df: pd.DataFrame,
    date_col: str,
    date1: pd.Timestamp,
    date2: pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Convert date_col to datetime (errors='coerce'), sort, then split into:
    - before: date < date1
    - between: date1 <= date <= date2
    - after: date > date2
    Rows with NaT are included in 'before' to avoid dropping data.
    Returns (before_df, between_df, after_df, stats).
    """
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.sort_values(by=date_col, kind="mergesort", na_position="first")

    dt = work[date_col]
    mask_nat = dt.isna()
    mask_before = (dt < date1) | mask_nat
    mask_between = (dt >= date1) & (dt <= date2)
    mask_after = dt > date2

    before_df = work.loc[mask_before].copy()
    between_df = work.loc[mask_between].copy()
    after_df = work.loc[mask_after].copy()

    stats = {
        "total_rows": int(len(work)),
        "nat_rows": int(mask_nat.sum()),
        "before_rows": int(len(before_df)),
        "between_rows": int(len(between_df)),
        "after_rows": int(len(after_df)),
    }
    return before_df, between_df, after_df, stats


def dataframe_to_excel_bytes(
    df: pd.DataFrame,
    sheet_name: str = "Sheet1",
) -> BytesIO:
    """
    Export a DataFrame to an in-memory Excel file using BytesIO + ExcelWriter(openpyxl).
    """
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    buffer.seek(0)
    return buffer


@st.cache_data(show_spinner=False)
def load_excel_from_bytes(file_bytes: bytes, _filename: str) -> pd.DataFrame:
    """
    Load an Excel file from bytes using pandas. Cached to avoid re-reading on reruns.
    """
    bio = BytesIO(file_bytes)
    # Default: first sheet. Users can adjust by editing code if needed.
    df = pd.read_excel(bio)
    # Normalize columns to strings (pandas sometimes keeps non-str column labels).
    df.columns = [str(c) for c in df.columns]
    return df


def main() -> None:
    st.set_page_config(page_title="Excel Data Splitter", layout="wide")
    st.title("Excel Data Splitter")

    load_env_file(".env")
    load_env_file("env.example")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    col1, col2 = st.columns([1, 1])
    with col1:
        uploaded = st.file_uploader("Upload an Excel file (.xlsx or .xls)", type=["xlsx", "xls"])
    with col2:
        date1 = st.date_input("Date 1")
        date2 = st.date_input("Date 2")

    # Basic input validation
    inputs_ok = uploaded is not None and date1 is not None and date2 is not None and date1 <= date2
    if uploaded is not None and date1 is not None and date2 is not None and date1 > date2:
        st.error("Date 1 must be less than or equal to Date 2.")

    process = st.button("Process", disabled=not inputs_ok)

    if uploaded is None:
        st.info("Upload an Excel file to begin.")
        return

    # Load + preview (even before pressing Process), with friendly errors.
    try:
        file_bytes = uploaded.getvalue()
        if not file_bytes:
            st.error("The uploaded Excel file is empty or unreadable.")
            return
        df = load_excel_from_bytes(file_bytes, uploaded.name)
    except Exception as e:  # noqa: BLE001
        st.error(f"Invalid Excel file. Error: {e}")
        return

    if df is None or df.empty:
        st.error("The Excel file is valid but contains no data (empty sheet).")
        return

    st.subheader("Preview")
    st.dataframe(df.head(50), use_container_width=True)

    if not process:
        return

    # Detect date column
    with st.spinner("Detecting date column..."):
        try:
            date_col, method = detect_date_column(df, api_key=api_key or None)
        except Exception as e:  # noqa: BLE001
            st.error(f"Failed to detect date column via Gemini. Error: {e}")
            return

    if not date_col:
        st.error("No date column can be detected.")
        return

    st.success(f"Detected date column: {date_col} (via {method})")

    # Split
    d1 = pd.Timestamp(date1)
    d2 = pd.Timestamp(date2)

    try:
        before_df, between_df, after_df, stats = split_dataframe_by_dates(df, date_col, d1, d2)
    except Exception as e:  # noqa: BLE001
        st.error(f"Failed to split the Excel data. Error: {e}")
        return

    st.subheader("Split Summary")
    a, b, c, d = st.columns(4)
    a.metric("Total rows", stats["total_rows"])
    b.metric("Before Date 1", stats["before_rows"])
    c.metric("Between Dates", stats["between_rows"])
    d.metric("After Date 2", stats["after_rows"])
    if stats.get("nat_rows", 0) > 0:
        st.warning(
            f"{stats['nat_rows']} row(s) had invalid/unparseable dates in `{date_col}` and were included in "
            "**before_date_1.xlsx** to avoid dropping data."
        )

    # Export in-memory Excel files
    with st.spinner("Generating Excel downloads..."):
        try:
            before_bytes = dataframe_to_excel_bytes(before_df, sheet_name="before_date_1")
            between_bytes = dataframe_to_excel_bytes(between_df, sheet_name="between_dates")
            after_bytes = dataframe_to_excel_bytes(after_df, sheet_name="after_date_2")
        except Exception as e:  # noqa: BLE001
            st.error(f"Failed to generate Excel outputs. Error: {e}")
            return

    st.subheader("Downloads")
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Download before_date_1.xlsx",
            data=before_bytes.getvalue(),
            file_name="before_date_1.xlsx",
            mime=mime,
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Download between_dates.xlsx",
            data=between_bytes.getvalue(),
            file_name="between_dates.xlsx",
            mime=mime,
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="Download after_date_2.xlsx",
            data=after_bytes.getvalue(),
            file_name="after_date_2.xlsx",
            mime=mime,
            use_container_width=True,
        )


if __name__ == "__main__":
    main()


