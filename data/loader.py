"""
Data loader for empirical study spreadsheets.
Reads Expert_Survey_RawData.xlsx, Expert_Survey_Analysis.xlsx,
and Empirical_Study_Tables.xlsx from the RAGextend data directory.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from config import DATA_DIR


def load_expert_survey_raw() -> pd.DataFrame:
    """Load all expert panel responses (Round 1 raw data)."""
    path = DATA_DIR / "Expert_Survey_RawData.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"Expert survey raw data not found: {path}")
    return pd.read_excel(path, sheet_name="All_Responses")


def load_expert_survey_analysis() -> dict[str, pd.DataFrame]:
    """Load all sheets from Expert_Survey_Analysis.xlsx."""
    path = DATA_DIR / "Expert_Survey_Analysis.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"Expert survey analysis not found: {path}")
    return pd.read_excel(path, sheet_name=None)


def load_empirical_tables() -> dict[str, pd.DataFrame]:
    """Load Tables 2-6 and hypothesis test results from Empirical_Study_Tables.xlsx."""
    path = DATA_DIR / "Empirical_Study_Tables.xlsx"
    if not path.exists():
        return {}
    return pd.read_excel(path, sheet_name=None)


def delphi_convergence_status(series: pd.Series) -> str:
    """Compute Delphi convergence status from a response series (1-5 scale)."""
    s = series.dropna()
    if len(s) < 2:
        return "Insufficient"
    iqr = s.quantile(0.75) - s.quantile(0.25)
    pct_within_one = ((s - s.median()).abs() <= 1).mean()
    if iqr <= 1.0 and pct_within_one >= 0.75:
        return "Converged"
    if iqr <= 1.5 and pct_within_one >= 0.60:
        return "Moderate"
    return "Divergent"


def compute_delphi_summary(df: pd.DataFrame, item_cols: list[str]) -> pd.DataFrame:
    """
    Compute Round-1 Delphi convergence statistics for each item column.
    Returns DataFrame with Median, IQR, Status per item.
    """
    rows = []
    for col in item_cols:
        s = df[col].dropna()
        iqr = s.quantile(0.75) - s.quantile(0.25)
        rows.append({
            "Item": col,
            "N": len(s),
            "Median": round(s.median(), 2),
            "IQR": round(iqr, 2),
            "Mean": round(s.mean(), 3),
            "Status": delphi_convergence_status(s),
        })
    return pd.DataFrame(rows)


def build_document_chunks_from_case_book() -> list[dict]:
    """
    Build document chunks from the case book for ingestion into the vector store.
    Each chunk includes source_node attribution σ(c).
    """
    from data.case_book import CASE_BOOK
    chunks = []
    for case in CASE_BOOK:
        text = (
            f"Disruption Case: {case.name} ({case.year})\n"
            f"Origin tier: {case.tier_of_origin}, Impact tier: {case.tier_of_impact}\n"
            f"Propagation: {case.propagation_path}\n"
            f"Final severity: {case.final_severity_label} ({case.final_severity_crisp:.2f})\n"
            f"Notes: {case.notes}\n"
            f"Sources: {'; '.join(case.primary_sources)}"
        )
        for anchor in case.anchor_nodes:
            chunks.append({
                "text": text,
                "chunk_id": f"case_{case.case_id}_{anchor}",
                "source_node": anchor,
                "case_id": case.case_id,
                "doc_type": "case_book",
                "publication_date": case.year,
                "sub_context": case.sub_context,
            })
    return chunks


def build_document_chunks_from_risk_factors() -> list[dict]:
    """Build document chunks from the risk factor taxonomy."""
    from data.risk_factors import RISK_FACTORS
    chunks = []
    for rf in RISK_FACTORS:
        text = (
            f"Risk Factor: {rf.name}\n"
            f"Category: {rf.category}\n"
            f"Description: {rf.description}\n"
            f"Evidence tiers required: {rf.evidence_tier_signature}\n"
            f"Multi-tier factor: {rf.is_multitier}"
        )
        for anchor in rf.anchor_nodes:
            chunks.append({
                "text": text,
                "chunk_id": f"rf_{rf.factor_id}_{anchor}",
                "source_node": anchor,
                "factor_id": rf.factor_id,
                "doc_type": "risk_taxonomy",
                "publication_date": "2023",
                "sub_context": "Both",
            })
    return chunks
