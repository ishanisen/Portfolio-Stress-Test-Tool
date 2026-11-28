import numpy as np
import pandas as pd
import pytest

from src.data_loader import check_prices_cover, holdings_path, load_holdings

GOOD = """ticker,name,sector,weight_pct_nav
MU,Micron,Tech,8.31
CAT,Caterpillar,Industrials,5.21
MRNA,Moderna,Health,-3.40
"""


def write(tmp_path, text, name="h.csv"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_loads_and_converts_percent_to_fraction(tmp_path):
    h = load_holdings(write(tmp_path, GOOD))
    assert h.tickers == ["MU", "CAT", "MRNA"]
    assert np.allclose(h.weights, [0.0831, 0.0521, -0.0340])


def test_gross_net_and_cash(tmp_path):
    h = load_holdings(write(tmp_path, GOOD))
    assert h.gross == pytest.approx(0.1692)
    assert h.net == pytest.approx(0.0831 + 0.0521 - 0.0340)
    assert h.cash == pytest.approx(1 - h.net)


def test_short_positions_stay_negative(tmp_path):
    assert load_holdings(write(tmp_path, GOOD)).weights[2] < 0


def test_tickers_are_cleaned_and_names_optional(tmp_path):
    h = load_holdings(write(tmp_path, "Ticker, Weight_Pct_NAV\n mu ,5\nsu.pa,-2\n"))
    assert h.tickers == ["MU", "SU.PA"] and h.names == ["", ""]


def test_percent_sign_in_weight_is_accepted(tmp_path):
    assert load_holdings(write(tmp_path, "ticker,weight_pct_nav\nMU,8.31%\n")).weights[0] == pytest.approx(0.0831)


def test_zero_weight_rows_are_dropped(tmp_path):
    h = load_holdings(write(tmp_path, "ticker,weight_pct_nav\nMU,5\nCAT,0\n"))
    assert h.tickers == ["MU"]


def test_duplicate_ticker_raises(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\nMU,5\nMU,3\n"))


def test_missing_weight_names_the_ticker_and_line(tmp_path):
    with pytest.raises(ValueError, match=r"WMT \(line 3\)"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\nMU,5\nWMT,\n"))


def test_missing_column_raises(tmp_path):
    with pytest.raises(ValueError, match="Missing required"):
        load_holdings(write(tmp_path, "ticker,weight\nMU,5\n"))


def test_blank_ticker_raises(tmp_path):
    with pytest.raises(ValueError, match="Blank ticker"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\n,5\n"))


def test_position_over_100_percent_raises(tmp_path):
    with pytest.raises(ValueError, match="100%"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\nMU,830\n"))


def test_fraction_weights_trigger_a_warning(tmp_path):
    with pytest.warns(UserWarning, match="fractions"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\nMU,0.083\nCAT,0.05\n"))


def test_gross_limit(tmp_path):
    p = write(tmp_path, "ticker,weight_pct_nav\nMU,90\nCAT,-80\n")
    with pytest.raises(ValueError, match="Gross exposure"):
        load_holdings(p, max_gross_pct=150)
    assert load_holdings(p, max_gross_pct=200).gross == pytest.approx(1.7)


def test_holdings_path(tmp_path):
    assert holdings_path(tmp_path, "long_short", "2026-10") == tmp_path / "holdings" / "long_short_2026-10.csv"


def test_check_prices_cover(tmp_path):
    h = load_holdings(write(tmp_path, GOOD))
    check_prices_cover(h, pd.DataFrame(columns=["MU", "CAT", "MRNA"]))
    with pytest.raises(ValueError, match="CAT"):
        check_prices_cover(h, pd.DataFrame(columns=["MU", "MRNA"]))

def test_excel_cp1252_file_loads(tmp_path):
    p = tmp_path / "h.csv"
    p.write_bytes("ticker,name,weight_pct_nav\nGLE.PA,Société Générale,5\n".encode("cp1252"))
    assert load_holdings(p).names == ["Société Générale"]


def test_utf8_file_with_bom_loads(tmp_path):
    p = tmp_path / "h.csv"
    p.write_bytes("ticker,name,weight_pct_nav\nGLE.PA,Société Générale,5\n".encode("utf-8-sig"))
    h = load_holdings(p)
    assert h.tickers == ["GLE.PA"] and h.names == ["Société Générale"]


def test_line_numbers_count_blank_lines(tmp_path):
    with pytest.raises(ValueError, match=r"WMT \(line 4\)"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\n\nMU,5\nWMT,\n"))


def test_blank_and_empty_comma_rows_are_skipped(tmp_path):
    h = load_holdings(write(tmp_path, "ticker,name,sector,weight_pct_nav\nMU,Micron,Tech,5\n\n,,,\n , , , \n"))
    assert h.tickers == ["MU"]


def test_row_with_weight_but_no_ticker_still_raises(tmp_path):
    with pytest.raises(ValueError, match=r"Blank ticker on line\(s\): \[3\]"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\nMU,5\n,3\n"))


def test_file_with_only_blank_rows_raises(tmp_path):
    with pytest.raises(ValueError, match="no rows"):
        load_holdings(write(tmp_path, "ticker,weight_pct_nav\n,\n\n"))
