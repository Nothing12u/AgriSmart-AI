import io

import pandas as pd
import pytest

from src import market_service as ms

CSV = """Arrival_Date,State,District,Market,Commodity,Variety,Min_Price,Max_Price,Modal_Price
01/12/2026,Andhra Pradesh,Guntur,Guntur,Chilli,Dry,9000,12000,10500
02/12/2026,Andhra Pradesh,Guntur,Guntur,Chilli,Dry,9100,12100,10700
01/12/2026,Andhra Pradesh,Guntur,Tenali,Chilli,Dry,8800,11000,10000
03/12/2026,Andhra Pradesh,Guntur,Tenali,Chilli,Dry,NA,NA,NA
"""


def test_import_handles_missing_prices_and_dedup(tmp_path):
    db = tmp_path / "m.sqlite"
    r = ms.import_csv(io.StringIO(CSV), path=db)
    assert r["rows_in_file"] == 4 and r["valid_rows"] == 3 and r["new_rows"] == 3
    assert ms.import_csv(io.StringIO(CSV), path=db)["new_rows"] == 0  # no duplicates
    df = ms.load_prices(db)
    assert df["date"].max() == pd.Timestamp("2026-12-02") and len(df) == 3


def test_trend_comparison_report(tmp_path):
    db = tmp_path / "m.sqlite"; ms.import_csv(io.StringIO(CSV), path=db)
    df = ms.load_prices(db)
    assert ms.price_trend(df)["latest_median_modal"] == 10500
    assert set(ms.market_comparison(df)["market"]) == {"Guntur", "Tenali"}
    assert b"modal_price" in ms.build_report_csv(df)
    assert ms.filter_prices(df, commodity="Chilli", markets=["Tenali"]).shape[0] == 1
    assert ms.price_trend(df.iloc[0:0]) == {}


def test_bad_files(tmp_path):
    with pytest.raises(ms.MarketError) as e:
        ms.import_csv(io.StringIO("a,b\n1,2\n"), path=tmp_path / "m.sqlite")
    assert e.value.kind == "format"
    with pytest.raises(ms.MarketError):
        ms.import_csv(io.StringIO(""), path=tmp_path / "m.sqlite")


def test_api_requires_config(monkeypatch):
    monkeypatch.delenv("DATA_GOV_API_KEY", raising=False); monkeypatch.delenv("DATA_GOV_RESOURCE_ID", raising=False)
    with pytest.raises(ms.MarketError) as e:
        ms.fetch_from_api()
    assert e.value.kind == "config"


def test_api_mocked_responses(monkeypatch, tmp_path):
    """HTTP mocked: verifies parsing/error mapping only; the real data.gov.in API was not reachable from the dev sandbox."""
    monkeypatch.setenv("DATA_GOV_API_KEY", "k"); monkeypatch.setenv("DATA_GOV_RESOURCE_ID", "rid")

    class R:
        def __init__(self, code, d=None): self.status_code, self._d = code, d
        def json(self): return self._d
    rec = [{"arrival_date": "01/12/2026", "state": "X", "district": "Y", "market": "Z", "commodity": "Rice", "variety": "A", "min_price": "1", "max_price": "3", "modal_price": "2"}]
    monkeypatch.setattr(ms.requests, "get", lambda *a, **k: R(200, {"records": rec}))
    assert ms.fetch_from_api(path=tmp_path / "a.sqlite")["new_rows"] == 1
    monkeypatch.setattr(ms.requests, "get", lambda *a, **k: R(403))
    with pytest.raises(ms.MarketError, match="API key"):
        ms.fetch_from_api(path=tmp_path / "a.sqlite")
