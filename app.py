import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import os
from pathlib import Path
from scipy.stats import norm
from sp500_components import SP500_COMPONENTS
from nasdaq_components import NASDAQ_COMPONENTS
from breadth import fetch_pct_above_ma

BASE_DIR = Path(__file__).resolve().parent
B3_DATA_ROOT = Path(os.getenv("B3_DATA_ROOT", r"C:\B3\historico-arquivos\indices-b3"))


def filter_dataframe(df, selected_sector, search_term):
    filtered = df.copy()
    if selected_sector != "Todos":
        filtered = filtered[filtered["Setor"] == selected_sector]

    search_term = search_term.strip()
    if search_term:
        mask = (
            filtered["Ticker"].fillna("").str.contains(search_term, case=False, regex=False, na=False) |
            filtered["Empresa"].fillna("").str.contains(search_term, case=False, regex=False, na=False)
        )
        filtered = filtered[mask]

    return filtered


def resolve_data_file(filename, subdir, env_var):
    configured_path = os.getenv(env_var)
    candidates = []
    if configured_path:
        candidates.append(Path(configured_path))

    candidates.extend([
        BASE_DIR / "data" / subdir / filename,
        BASE_DIR / subdir / filename,
        BASE_DIR / filename,
        B3_DATA_ROOT / subdir / filename,
    ])

    for candidate in candidates:
        if candidate.exists():
            return candidate

    candidate_list = "\n".join(f"- {path}" for path in candidates)
    raise FileNotFoundError(
        f"Arquivo não encontrado para {filename}. Defina {env_var} ou use um destes caminhos:\n{candidate_list}"
    )


def load_b3_index_csv(filename, subdir, sector_map, env_var):
    path = resolve_data_file(filename, subdir, env_var)
    df = pd.read_csv(path, sep=";", skiprows=1, encoding="latin1", header=0, index_col=False)
    df = df.iloc[:, :5]
    df.columns = ["Ticker", "Empresa", "Tipo", "Qtde_Teorica", "Peso"]
    df = df[~df["Ticker"].str.contains("Quantidade|Redutor", na=False)]
    df = df.dropna(subset=["Ticker"])
    df["Ticker"] = df["Ticker"].str.strip()
    df["Peso"] = df["Peso"].astype(str).str.replace(",", ".").str.strip().astype(float)
    df["Setor"] = df["Ticker"].map(sector_map).fillna("Outros")
    df = df.sort_values("Peso", ascending=False).reset_index(drop=True)
    df.index += 1
    return df, path


REGIME_FILTER_OPTIONS = (
    "Todos",
    "Favorável + Neutro",
    "Somente Favorável",
)

REGIME_LABELS = {
    "favorable": "Favorável",
    "neutral": "Neutro",
    "weak": "Fraco",
}

RADAR_GROUPS = {
    "💻 Technology": ("AAPL", "GOOGL", "MSFT", "AMZN", "META"),
    "🔬 Semiconductors": ("NVDA", "AMD", "AVGO", "MU", "INTC", "MRVL", "TSM", "ARM", "QCOM"),
    "📐 Electronic Design Automation": ("CDNS", "SNPS"),
    "🏭 Semiconductors Equipments": ("AMAT", "LRCX", "KLAC"),
    "🖥️ Software": ("DDOG", "PLTR", "SHOP", "ADBE", "FIG", "CRM", "APP", "SNOW", "NOW", "MDB", "HUBS", "MNDY", "TEAM"),
    "🛡️ Cybersecurity": ("NET", "PANW", "CRWD", "ZS", "FTNT", "OKTA", "RBRK", "CHKP", "NTSK", "SAIL", "S", "QLYS", "VRNS", "TENB", "RPD"),
    "⚡ Electric Utilities": ("CEG", "VST", "TLN", "NRG", "DUK", "SO", "NEE", "D", "ETR", "XEL", "PEG", "AEE", "PCG", "PNW"),
    "🚢 LNG": ("LNG", "VG", "NEXT", "SRE", "ENB", "WMB", "KMI", "TRP", "ET", "DTM"),
    "🔌 Fuel Cells": ("BE", "FCEL", "PLUG", "BLDP"),
    "⚙️ Electrification": ("GEV", "ABBNY", "ETN", "SBGSY", "HTHIY", "SMERY", "MIELY", "WEGZY"),
    "🏢 Data Centers": ("VRT", "NVT", "FPS"),
    "❄️ HVAC": ("TT", "JCI", "CARR", "MOD", "AAON", "DKILY"),
    "💧 Water Treatment": ("ECL", "VLTO", "DD"),
    "⚛️ Nuclear Reactor Producers": ("SMR", "BWXT", "NNE", "NKLR", "IMSR", "OKLO", "FISN", "XE"),
    "☢️ Nuclear Cycle": ("CCJ", "SOLS", "UEC", "LEU", "UUUU", "YLLXF", "SILXY", "STDN"),
    "🥈 Silver Producers": ("BVN", "PAAS", "CDE", "AG", "HL", "EXK", "SVM"),
    "🧲 Rare Earth Producers": ("LYSCF", "MP", "USAR"),
    "🔋 Battery": ("ENS", "MVST", "ENVX", "AMPX", "FAC", "QS", "SLDP", "BYDDY", "PCRHY"),
    "🧪 Industrial Gases": ("LIN", "APD"),
    "✈️ Aerospace Engines": ("GE", "SAFRY", "RYCEY"),
    "🔩 Aerospace Components": ("HON", "PH", "HWM", "TDG", "HEI", "FTAI", "CW"),
    "🛸 EVTOL": ("JOBY", "ACHR", "EVEX", "EVTL", "EH", "BETA"),
    "🚀 Space": ("SPCX", "RKLB", "FLY", "ASTS", "ECHO", "IRDM", "GSAT", "LUNR", "RDW"),
    "🛰️ Earth Observation": ("PL", "BKSY", "SATL", "SPIR"),
    "💊 Pharmaceuticals": ("LLY", "JNJ", "MRK", "PFE", "BMY", "ABBV", "NVS", "AZN", "RHHBY", "NVO", "SNY", "TAK", "GSK"),
    "🧫 Biotechnology": ("AMGN", "GILD", "VRTX", "REGN", "RVMD", "BIIB", "ALNY", "INSM", "RXRX", "TWST"),
    "🤖 Biotechnology - Pure-play AI": ("RLAY", "ABCL", "SDGR", "RXRX", "ABSI", "GENB", "IAM", "EIKN"),
    "✂️ Biotechnology - CRISPR": ("CRSP", "BEAM", "NTLA"),
    "⚗️ Life Sciences Tools & Services": ("TMO", "DHR", "A", "WAT", "MTD", "ILMN", "RVTY"),
    "🥼 Contract Research Organization (CROs)": ("IQV", "ICLR", "MEDP", "FTRE", "CRL"),
    "🩺 Diagnostics": ("NTRA", "GH", "TEM", "CAI", "BLLN", "CDNA", "PSNL"),
    "⚛️ Quantum Computers": ("IONQ", "RGTI", "QBTS", "QUBT"),
    "👜 Luxury Retailers": ("LVMUY", "HESAY", "PPRUY", "CFRUY", "CPRI", "TPR"),
    "🚢 Containers": ("AMKBY", "MATX", "ZIM"),
    "🚛 Less Than Truckload (LTL)": ("ODFL", "XPO", "FDXF", "SAIA", "TFII", "ARCB"),
    "🎬 Streaming": ("NFLX", "DIS", "CMCSA", "SKYD", "FOX", "STRZ", "AMCX"),
    "🇧🇷 Brazilian Stocks": ("PETR4.SA", "VALE3.SA", "WEGE3.SA", "ITUB4.SA", "AXIA3.SA", "EGIE3.SA", "ENEV3.SA", "EQTL3.SA", "CPLE3.SA", "TAEE11.SA", "ALUP11.SA", "RENT3.SA", "VULC3.SA", "VIVA3.SA"),
    "📦 ETFs": (
        "VOO", "QQQM", "SCHD", "SPMO", "BOVA11.SA", "SMAL11.SA",
        "XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLC", "XLB", "XLRE",
        "SOXX", "SMH", "XBI", "IBB", "ITA", "XAR", "IGV",
    ),
}

# ADR -> ação na bolsa de origem. O valor de mercado do ADR no Yahoo vem em USD enquanto dívida,
# caixa e EBITDA vêm na moeda do balanço; a aba "Múltiplos" usa o valor de mercado da ação de origem
# para recalcular o EV/EBITDA. Ao adicionar um ADR novo ao RADAR_GROUPS, inclua-o aqui.
ADR_HOME_LISTINGS = {
    "ABBNY": "ABBN.SW",
    "AMKBY": "MAERSK-B.CO",
    "BYDDY": "1211.HK",
    "CFRUY": "CFR.SW",
    "DKILY": "6367.T",
    "HESAY": "RMS.PA",
    "HTHIY": "6501.T",
    "LVMUY": "MC.PA",
    "LYSCF": "LYC.AX",
    "MIELY": "6503.T",
    "PCRHY": "6752.T",
    "PPRUY": "KER.PA",
    "RYCEY": "RR.L",
    "SAFRY": "SAF.PA",
    "SBGSY": "SU.PA",
    "SILXY": "SLX.AX",
    "SMERY": "ENR.DE",
    "WEGZY": "WEGE3.SA",
    "YLLXF": "YCA.L",
}

RADAR_COMPANY_NAMES = {
    ticker: company
    for ticker, company, _, _ in (*SP500_COMPONENTS, *NASDAQ_COMPONENTS)
}
RADAR_COMPANY_NAMES.update({
    "AAON": "AAON, Inc.",
    "ABBNY": "ABB Ltd",
    "ABCL": "AbCellera Biologics Inc.",
    "ABSI": "Absci Corporation",
    "ACHR": "Archer Aviation Inc.",
    "AG": "First Majestic Silver Corp.",
    "ALUP11.SA": "Alupar Investimento S.A.",
    "AMCX": "AMC Networks Inc.",
    "AMKBY": "A.P. Møller - Mærsk A/S",
    "AMPX": "Amprius Technologies, Inc.",
    "APD": "Air Products and Chemicals, Inc.",
    "ARCB": "ArcBest Corporation",
    "ASTS": "AST SpaceMobile, Inc.",
    "AXIA3.SA": "Axia Energia S.A.",
    "AZN": "AstraZeneca PLC",
    "BBAS3.SA": "Banco do Brasil S.A.",
    "BE": "Bloom Energy Corporation",
    "BEAM": "Beam Therapeutics Inc.",
    "BETA": "Beta Technologies, Inc.",
    "BIO": "Bio-Rad Laboratories, Inc.",
    "BKSY": "BlackSky Technology Inc.",
    "BLDP": "Ballard Power Systems Inc.",
    "BLLN": "BillionToOne, Inc.",
    "BOVA11.SA": "iShares Ibovespa ETF",
    "BPAC11.SA": "BTG Pactual Unit",
    "BRKR": "Bruker Corporation",
    "BVN": "Compañía de Minas Buenaventura S.A.A.",
    "BWXT": "BWX Technologies, Inc.",
    "BYDDY": "BYD Company Limited",
    "CAI": "Caris Life Sciences, Inc.",
    "CCJ": "Cameco Corporation",
    "CDE": "Coeur Mining, Inc.",
    "CDNA": "CareDx, Inc.",
    "CFRUY": "Compagnie Financière Richemont SA",
    "CHKP": "Check Point Software Technologies Ltd.",
    "CPLE3.SA": "Copel",
    "CPRI": "Capri Holdings Limited",
    "CRSP": "CRISPR Therapeutics AG",
    "CW": "Curtiss-Wright Corporation",
    "DKILY": "Daikin Industries, Ltd.",
    "DTM": "DT Midstream, Inc.",
    "ECHO": "EchoStar Corporation",
    "EGIE3.SA": "Engie Brasil Energia S.A.",
    "EH": "EHang Holdings Limited",
    "EIKN": "Eikon Therapeutics, Inc.",
    "ENB": "Enbridge Inc.",
    "ENEV3.SA": "Eneva S.A.",
    "ENS": "EnerSys",
    "ENVX": "Enovix Corporation",
    "EQTL3.SA": "Equatorial Energia S.A.",
    "ET": "Energy Transfer LP",
    "EVEX": "Eve Holding, Inc.",
    "EVTL": "Vertical Aerospace Ltd.",
    "EXK": "Endeavour Silver Corp.",
    "FAC": "Factorial Energy Inc.",
    "FCEL": "FuelCell Energy, Inc.",
    "FIG": "Figma, Inc.",
    "FISN": "Deep Fission, Inc.",
    "FLY": "Firefly Aerospace, Inc.",
    "FPS": "Forgent Power Solutions, Inc.",
    "FTAI": "FTAI Aviation Ltd.",
    "FTRE": "Fortrea Holdings Inc.",
    "GENB": "Generate Biomedicines, Inc.",
    "GH": "Guardant Health, Inc.",
    "GSAT": "Globalstar, Inc.",
    "GSK": "GSK plc",
    "HEI": "HEICO Corporation",
    "HESAY": "Hermès International SCA",
    "HL": "Hecla Mining Company",
    "HTHIY": "Hitachi, Ltd.",
    "HUBS": "HubSpot, Inc.",
    "IAM": "Iambic Therapeutics, Inc.",
    "IBB": "iShares Biotechnology ETF",
    "ICLR": "ICON Public Limited Company",
    "IGV": "iShares Expanded Tech-Software Sector ETF",
    "ILMN": "Illumina, Inc.",
    "IMSR": "Terrestrial Energy Inc.",
    "INSM": "Insmed Incorporated",
    "IONQ": "IonQ, Inc.",
    "IRDM": "Iridium Communications Inc.",
    "ITA": "iShares U.S. Aerospace & Defense ETF",
    "ITUB4.SA": "Itaú Unibanco Holding S.A.",
    "JOBY": "Joby Aviation, Inc.",
    "LEU": "Centrus Energy Corp.",
    "LIN": "Linde plc",
    "LNG": "Cheniere Energy, Inc.",
    "LUNR": "Intuitive Machines, Inc.",
    "LVMUY": "LVMH Moët Hennessy Louis Vuitton SE",
    "LYSCF": "Lynas Rare Earths Limited",
    "MATX": "Matson, Inc.",
    "MDB": "MongoDB, Inc.",
    "MEDP": "Medpace Holdings, Inc.",
    "MIELY": "Mitsubishi Electric Corporation",
    "MNDY": "monday.com Ltd.",
    "MOD": "Modexus Solutions, Inc.",
    "MP": "MP Materials Corp.",
    "MVST": "Microvast Holdings, Inc.",
    "NET": "Cloudflare, Inc.",
    "NEXT": "NextDecade Corporation",
    "NKLR": "Terra Innovatum Global N.V.",
    "NNE": "NANO Nuclear Energy Inc.",
    "NTLA": "Intellia Therapeutics, Inc.",
    "NTRA": "Natera, Inc.",
    "NTSK": "Netskope, Inc.",
    "NVO": "Novo Nordisk A/S",
    "NVS": "Novartis AG",
    "NVT": "nVent Electric plc",
    "OKLO": "Oklo Inc.",
    "PAAS": "Pan American Silver Corp.",
    "PCRHY": "Panasonic Holdings Corporation",
    "PETR4.SA": "Petróleo Brasileiro S.A. — Petrobras",
    "PL": "Planet Labs PBC",
    "PLUG": "Plug Power Inc.",
    "PPRUY": "Kering SA",
    "PSNL": "Personalis, Inc.",
    "QBTS": "D-Wave Quantum Inc.",
    "QGEN": "Qiagen N.V.",
    "QLYS": "Qualys, Inc.",
    "QQQM": "Invesco NASDAQ 100 ETF",
    "QS": "QuantumScape Corporation",
    "QUBT": "Quantum Computing Inc.",
    "RBRK": "Rubrik, Inc.",
    "RDW": "Redwire Corporation",
    "RENT3.SA": "Localiza Rent a Car S.A.",
    "RGTI": "Rigetti Computing, Inc.",
    "RHHBY": "Roche Holding AG",
    "RLAY": "Relay Therapeutics, Inc.",
    "RPD": "Rapid7, Inc.",
    "RVMD": "Revolution Medicines, Inc.",
    "RXRX": "Recursion Pharmaceuticals, Inc.",
    "RYCEY": "Rolls-Royce Holdings plc",
    "S": "SentinelOne, Inc.",
    "SAFRY": "Safran SA",
    "SAIA": "Saia, Inc.",
    "SAIL": "SailPoint, Inc.",
    "SATL": "Satellogic Inc.",
    "SBGSY": "Schneider Electric S.E.",
    "SCHD": "Schwab U.S. Dividend Equity ETF",
    "SDGR": "Schrödinger, Inc.",
    "SILXY": "Silex Systems Limited",
    "SKYD": "Skydance Corporation",
    "SLDP": "Solid Power, Inc.",
    "SMAL11.SA": "iShares BM&FBOVESPA Small Cap ETF",
    "SMERY": "Siemens Energy AG",
    "SMH": "VanEck Semiconductor ETF",
    "SMR": "NuScale Power Corporation",
    "SNOW": "Snowflake Inc.",
    "SNY": "Sanofi",
    "SOLS": "Solstice Advanced Materials, Inc.",
    "SOXX": "iShares Semiconductor ETF",
    "SPIR": "Spire Global, Inc.",
    "SPMO": "Invesco S&P 500 Momentum ETF",
    "STDN": "Standard Nuclear, Inc.",
    "STRZ": "Starz Entertainment Corp.",
    "SVM": "Silvercorp Metals Inc.",
    "TAEE11.SA": "Taesa",
    "TAK": "Takeda Pharmaceutical Company Limited",
    "TEAM": "Atlassian Corporation",
    "TEM": "Tempus AI, Inc.",
    "TENB": "Tenable Holdings, Inc.",
    "TFII": "TFI International Inc.",
    "TLN": "Talen Energy Corporation",
    "TRP": "TC Energy Corporation",
    "TSM": "Taiwan Semiconductor Manufacturing Company Limited",
    "TWST": "Twist Bioscience Corporation",
    "TXG": "10x Genomics, Inc.",
    "UEC": "Uranium Energy Corp.",
    "USAR": "USA Rare Earth, Inc.",
    "UUUU": "Energy Fuels Inc.",
    "VALE3.SA": "Vale S.A.",
    "VG": "Venture Global, Inc.",
    "VIVA3.SA": "Vivara Participações S.A.",
    "VOO": "Vanguard S&P 500 ETF",
    "VRNS": "Varonis Systems, Inc.",
    "VULC3.SA": "Vulcabras S.A.",
    "WEGE3.SA": "WEG S.A.",
    "WEGZY": "WEG S.A. (ADR)",
    "XAR": "SPDR S&P Aerospace & Defense ETF",
    "XBI": "SPDR S&P Biotech ETF",
    "XE": "X-Energy, Inc.",
    "XLB": "Materials Select Sector SPDR Fund (Materiais)",
    "XLC": "Communication Services Select Sector SPDR Fund (Comunicação)",
    "XLE": "Energy Select Sector SPDR Fund (Energia)",
    "XLF": "Financial Select Sector SPDR Fund (Financeiro)",
    "XLI": "Industrial Select Sector SPDR Fund (Industrial)",
    "XLK": "Technology Select Sector SPDR Fund (Tecnologia)",
    "XLP": "Consumer Staples Select Sector SPDR Fund (Consumo básico)",
    "XLRE": "Real Estate Select Sector SPDR Fund (REITs)",
    "XLU": "Utilities Select Sector SPDR Fund (Utilities)",
    "XLV": "Health Care Select Sector SPDR Fund (Saúde)",
    "XLY": "Consumer Discretionary Select Sector SPDR Fund (Consumo discricionário)",
    "XPO": "XPO, Inc.",
    "YLLXF": "Yellow Cake plc",
    "ZIM": "ZIM Integrated Shipping Services Ltd.",
    "ZS": "Zscaler, Inc.",
})


@st.cache_data(ttl=3600)
def fetch_index_monthly_returns(index_ticker):
    raw = yf.download(index_ticker, period="max", interval="1d", auto_adjust=True, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna().resample("ME").last().pct_change().dropna() * 100


PAGES = {}


def apply_dark_chart_layout(fig, **kwargs):
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    layout.update(kwargs)
    fig.update_layout(**layout)
    return fig


def set_selected_ticker(ticker):
    clean = (ticker or "").strip().upper()
    if not clean:
        return
    st.session_state["selected_ticker"] = clean
    st.session_state["stock_analysis_ticker"] = clean
    st.session_state["ticker_stat"] = clean


def render_ticker_action_bar(ticker, label=None, key_prefix="nav"):
    clean = (ticker or "").strip().upper()
    if not clean:
        return
    with st.container(border=True):
        c_info, c_btn1, c_btn2 = st.columns([3, 1.5, 1.5])
        with c_info:
            desc = f" — {label}" if label else ""
            st.markdown(f"**Ativo selecionado:** `{clean}`{desc}")
        with c_btn1:
            if st.button("📈 Abrir em Stock Analysis", key=f"{key_prefix}_to_analysis_{clean}", width="stretch"):
                set_selected_ticker(clean)
                if "stock_analysis" in PAGES:
                    st.switch_page(PAGES["stock_analysis"])
        with c_btn2:
            if st.button("📊 Ver em Stock Statistics", key=f"{key_prefix}_to_stats_{clean}", width="stretch"):
                set_selected_ticker(clean)
                if "stock_statistics" in PAGES:
                    st.switch_page(PAGES["stock_statistics"])


def render_csv_download(df, filename, label="Baixar CSV", key=None):
    if df is None or df.empty:
        return
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key,
    )


@st.fragment
def render_index_returns_heatmap(index_ticker, index_label, note=None):
    monthly = fetch_index_monthly_returns(index_ticker)
    if monthly.empty:
        st.warning(f"Não foi possível baixar o histórico do {index_label} ({index_ticker}).")
        return

    available_years = monthly.index.year.nunique()
    heat_years = st.slider(
        f"Anos exibidos no heatmap do {index_label}",
        min_value=min(5, available_years),
        max_value=available_years,
        value=min(15, available_years),
        step=1,
        key=f"heat_years_{index_ticker}",
    )
    monthly_df = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "return": monthly.values,
    })
    pivot = monthly_df.pivot(index="year", columns="month", values="return")
    pivot = pivot.reindex(columns=range(1, 13))
    pivot.columns = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
    pivot = pivot.tail(heat_years)

    # Rentabilidade anual: produto dos retornos mensais (ano corrente = YTD)
    annual = pivot.apply(
        lambda row: ((1 + row.dropna() / 100).prod() - 1) * 100, axis=1
    )

    heat_colorscale = [
        [0.0,  "#b71c1c"],
        [0.35, "#ef5350"],
        [0.5,  "#1e1e2e"],
        [0.65, "#26a69a"],
        [1.0,  "#004d40"],
    ]
    table = pivot.copy()
    table["Ano"] = annual
    # Acumulado desde o início do primeiro ano exibido até o fim de cada ano
    cumulative = ((1 + annual / 100).cumprod() - 1) * 100
    table["Acumulado"] = cumulative

    # Cor normalizada por escala própria: retornos anuais e acumulados têm magnitude maior
    # que os mensais. Texto e hover exibem o valor real.
    monthly_scale = np.nanmax(np.abs(pivot.values)) or 1
    annual_scale = np.nanmax(np.abs(annual.values)) or 1
    cumulative_scale = np.nanmax(np.abs(cumulative.values)) or 1
    color = table.copy()
    color[pivot.columns] = pivot / monthly_scale
    color["Ano"] = annual / annual_scale
    color["Acumulado"] = cumulative / cumulative_scale

    fig_heat = go.Figure(go.Heatmap(
        z=color.values,
        x=table.columns.tolist(),
        y=table.index.tolist(),
        customdata=table.values,
        text=table.map(lambda v: f"{v:.1f}%" if pd.notna(v) else "").values,
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorscale=heat_colorscale,
        zmin=-1,
        zmax=1,
        zmid=0,
        showscale=False,
        hoverongaps=False,
        hovertemplate="Ano: %{y}<br>%{x}: %{customdata:.2f}%<extra></extra>",
    ))
    fig_heat.add_vline(x=11.5, line_width=3, line_color="#0b0e17")
    fig_heat.add_vline(x=12.5, line_width=3, line_color="#0b0e17")
    apply_dark_chart_layout(
        fig_heat,
        title=f"Rentabilidade Mensal, Anual e Acumulada (%) — {index_label} ({index_ticker})",
        xaxis_title="Mês",
        yaxis_title="Ano",
        yaxis=dict(tickmode="linear", dtick=1),
        height=max(300, 40 * len(pivot) + 100),
    )
    st.plotly_chart(fig_heat, width="stretch")
    st.caption("Variação do índice de preço (sem dividendos). O ano corrente na coluna \"Ano\" é o acumulado no ano (YTD). "
        f"A coluna \"Acumulado\" compõe os retornos desde o início de {table.index[0]} até o fim de cada ano."
        + (f" {note}" if note else ""))


@st.cache_data(ttl=1800)
def fetch_latest_month_returns(tickers):
    """Variação de cada ticker no mês mais recente: último fechamento vs. fechamento do mês anterior."""
    raw = yf.download(
        " ".join(tickers),
        period="3mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    closes = closes.dropna(how="all")
    if closes.empty:
        return pd.Series(dtype=float), None
    latest_month = closes.index[-1].to_period("M")
    month_start = latest_month.start_time
    returns = {}
    for ticker in tickers:
        if ticker not in closes.columns:
            continue
        series = closes[ticker].dropna()
        base = series[series.index < month_start]
        current = series[series.index >= month_start]
        if base.empty or current.empty:
            continue
        returns[ticker] = (current.iloc[-1] / base.iloc[-1] - 1) * 100
    return pd.Series(returns, dtype=float), latest_month


def render_sector_attribution(tickers, sectors, weights, index_label):
    st.subheader(f"Contribuição por Setor no Mês — {index_label}")
    returns, latest_month = fetch_latest_month_returns(tuple(tickers))
    if returns.empty:
        st.warning(f"Não foi possível calcular a variação mensal dos componentes do {index_label}.")
        return

    df = pd.DataFrame({"Ticker": tickers, "Setor": sectors, "Peso": weights})
    df["Retorno"] = df["Ticker"].map(returns)
    failed = int(df["Retorno"].isna().sum())
    df = df.dropna(subset=["Retorno"])
    total_weight = df["Peso"].sum()
    df["Peso x Retorno"] = df["Peso"] * df["Retorno"]

    # Variação do setor = média ponderada pelo peso; contribuição (p.p.) = peso do setor x variação do setor
    sector_df = df.groupby("Setor").agg(peso=("Peso", "sum"), ponderado=("Peso x Retorno", "sum"))
    sector_df["Peso no índice (%)"] = sector_df["peso"] / total_weight * 100
    sector_df["Variação do setor (%)"] = sector_df["ponderado"] / sector_df["peso"]
    sector_df["Contribuição (p.p.)"] = sector_df["ponderado"] / total_weight
    sector_df = sector_df.sort_values("Contribuição (p.p.)", ascending=False)
    sector_df = sector_df[["Peso no índice (%)", "Variação do setor (%)", "Contribuição (p.p.)"]].reset_index()

    estimated_return = sector_df["Contribuição (p.p.)"].sum()
    best = sector_df.iloc[0]
    worst = sector_df.iloc[-1]
    month_label = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"][latest_month.month - 1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mês de referência", f"{month_label}/{latest_month.year}", border=True)
    m2.metric("Variação estimada do índice", f"{estimated_return:+.2f}%", border=True)
    # Se todos os setores andaram na mesma direção, o extremo oposto é só a menor contribuição
    best_label = "Setor que mais ajudou" if best["Contribuição (p.p.)"] > 0 else "Setor que menos prejudicou"
    worst_label = "Setor que mais prejudicou" if worst["Contribuição (p.p.)"] < 0 else "Setor que menos ajudou"
    m3.metric(best_label, best["Setor"], f"{best['Contribuição (p.p.)']:+.2f} p.p.", border=True)
    m4.metric(worst_label, worst["Setor"], f"{worst['Contribuição (p.p.)']:+.2f} p.p.", border=True)

    col_bar, col_table = st.columns([3, 2])
    with col_bar:
        bar_df = sector_df.sort_values("Contribuição (p.p.)")
        fig_attr = go.Figure(go.Bar(
            x=bar_df["Contribuição (p.p.)"],
            y=bar_df["Setor"],
            orientation="h",
            marker_color=["#26a69a" if v >= 0 else "#ef5350" for v in bar_df["Contribuição (p.p.)"]],
            text=bar_df["Contribuição (p.p.)"].map(lambda v: f"{v:+.2f} p.p."),
            textposition="outside",
            cliponaxis=False,
            customdata=bar_df[["Variação do setor (%)", "Peso no índice (%)"]].values,
            hovertemplate=(
                "<b>%{y}</b><br>Contribuição: %{x:+.2f} p.p."
                "<br>Variação do setor: %{customdata[0]:+.2f}%"
                "<br>Peso no índice: %{customdata[1]:.1f}%<extra></extra>"
            ),
        ))
        # Folga nos dois lados do eixo para os rótulos "outside" não ficarem cortados
        x_min = min(0.0, bar_df["Contribuição (p.p.)"].min())
        x_max = max(0.0, bar_df["Contribuição (p.p.)"].max())
        x_pad = (x_max - x_min) * 0.3 or 0.1
        apply_dark_chart_layout(
            fig_attr,
            title=f"Contribuição para a variação do {index_label} — {month_label}/{latest_month.year}",
            xaxis_title="Contribuição (p.p.)",
            xaxis=dict(range=[x_min - (x_pad if x_min < 0 else 0), x_max + (x_pad if x_max > 0 else 0)]),
            yaxis=dict(automargin=True),
            height=max(350, 32 * len(bar_df) + 100),
        )
        st.plotly_chart(fig_attr, width="stretch")

    with col_table:
        def color_signed(v):
            return "color: #26a69a" if v >= 0 else "color: #ef5350"

        st.dataframe(
            sector_df.style.format({
                "Peso no índice (%)": "{:.1f}%",
                "Variação do setor (%)": "{:+.2f}%",
                "Contribuição (p.p.)": "{:+.2f}",
            }).map(color_signed, subset=["Variação do setor (%)", "Contribuição (p.p.)"]),
            width="stretch",
            hide_index=True,
            height=max(350, 35 * len(sector_df) + 40),
        )

    caption = (
        "Variação de cada ação desde o último fechamento do mês anterior. Variação do setor = média ponderada pelo peso; "
        "contribuição = peso do setor no índice × variação do setor. Os pesos são os da tabela de composição, então a "
        "variação estimada pode diferir um pouco da variação oficial do índice."
    )
    if failed:
        caption += f" {failed} ação(ões) sem dados foram ignoradas."
    st.caption(caption)


def currency_symbol_for_ticker(ticker):
    t = (ticker or "").strip().upper()
    if t.startswith("^"):
        return ""
    if t.endswith(".SA"):
        return "R$"
    if t.endswith(".L"):
        return "£"
    if t.endswith((".PA", ".DE", ".AS", ".MI", ".MC", ".BR")):
        return "€"
    if t.endswith(".T"):
        return "¥"
    if t.endswith(".SW"):
        return "CHF"
    if t.endswith(".HK"):
        return "HK$"
    if t.endswith(".CO"):
        return "DKK"
    if t.endswith(".AX"):
        return "A$"
    return "$"


def format_price(value, ticker):
    if pd.isna(value):
        return "—"
    sym = currency_symbol_for_ticker(ticker)
    return f"{sym} {value:.2f}" if sym else f"{value:,.2f}"


def infer_default_benchmark(download_tickers):
    has_brazil = any(ticker.endswith(".SA") for ticker in download_tickers)
    return "BOVA11.SA" if has_brazil else "SPY"


def classify_regime(score):
    if score >= 4:
        return "favorable"
    if score >= 2:
        return "neutral"
    return "weak"


def filter_by_regime(df, column, mode):
    if df.empty or mode == "Todos":
        return df
    if mode == "Favorável + Neutro":
        return df[df[column].isin(["Favorável", "Neutro"])].copy()
    return df[df[column] == "Favorável"].copy()


@st.cache_data(ttl=1800)
def fetch_universe_ohlcv(tickers_tuple, period):
    """Baixa Close e Volume de um universo inteiro uma única vez para reuso nos scanners."""
    if not tickers_tuple:
        return pd.DataFrame(), pd.DataFrame()
    raw = yf.download(
        " ".join(tickers_tuple),
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        return pd.DataFrame(), pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        close_df = raw["Close"]
        volume_df = raw["Volume"] if "Volume" in raw.columns.get_level_values(0) else pd.DataFrame(index=raw.index)
    else:
        close_df = raw[["Close"]].rename(columns={"Close": tickers_tuple[0]})
        volume_df = (
            raw[["Volume"]].rename(columns={"Volume": tickers_tuple[0]})
            if "Volume" in raw.columns
            else pd.DataFrame(index=raw.index)
        )

    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame(name=tickers_tuple[0])
    if isinstance(volume_df, pd.Series):
        volume_df = volume_df.to_frame(name=tickers_tuple[0])

    return close_df, volume_df


def compute_regime_snapshot_from_closes(closes, universe_rows, benchmark_ticker):
    if closes.empty:
        return {"market": {}, "sector_map": {}, "ticker_map": {}, "benchmark": benchmark_ticker}

    market = {}
    benchmark_series = closes[benchmark_ticker].dropna() if benchmark_ticker in closes.columns else pd.Series(dtype=float)
    if len(benchmark_series) >= 200:
        benchmark_close = float(benchmark_series.iloc[-1])
        benchmark_sma50 = float(benchmark_series.rolling(50).mean().iloc[-1])
        benchmark_sma200 = float(benchmark_series.rolling(200).mean().iloc[-1])
        benchmark_sma50_prev = float(benchmark_series.rolling(50).mean().iloc[-21]) if len(benchmark_series) >= 70 else np.nan
        benchmark_ret_63 = (benchmark_close / float(benchmark_series.iloc[-64]) - 1) * 100 if len(benchmark_series) >= 64 else np.nan
        market_score = (
            int(pd.notna(benchmark_sma50) and benchmark_close > benchmark_sma50) +
            int(pd.notna(benchmark_sma50) and pd.notna(benchmark_sma200) and benchmark_sma50 > benchmark_sma200) +
            int(pd.notna(benchmark_sma50_prev) and pd.notna(benchmark_sma50) and benchmark_sma50 > benchmark_sma50_prev)
        )
        market_regime = classify_regime(market_score + 1)
        market = {
            "label": REGIME_LABELS[market_regime],
            "close": round(benchmark_close, 2),
            "sma50": round(benchmark_sma50, 2),
            "sma200": round(benchmark_sma200, 2),
            "return_63d": round(float(benchmark_ret_63), 2) if pd.notna(benchmark_ret_63) else np.nan,
        }

    sector_members = {}
    for download_ticker, display_ticker, empresa, setor, peso in universe_rows:
        sector_members.setdefault(setor, []).append((download_ticker, display_ticker, empresa, peso))

    sector_map = {}
    ticker_map = {}

    benchmark_ret_63 = market.get("return_63d", np.nan)

    for setor, members in sector_members.items():
        valid_members = []
        above_50 = 0
        above_200 = 0
        ret_63_values = []

        for download_ticker, display_ticker, empresa, peso in members:
            if download_ticker not in closes.columns:
                continue
            series = closes[download_ticker].dropna()
            if len(series) < 200:
                continue

            close = float(series.iloc[-1])
            sma50 = float(series.rolling(50).mean().iloc[-1])
            sma200 = float(series.rolling(200).mean().iloc[-1])
            ret_63 = (close / float(series.iloc[-64]) - 1) * 100 if len(series) >= 64 else np.nan

            valid_members.append(display_ticker)
            above_50 += int(pd.notna(sma50) and close > sma50)
            above_200 += int(pd.notna(sma200) and close > sma200)
            if pd.notna(ret_63):
                ret_63_values.append(float(ret_63))

        if not valid_members:
            sector_map[setor] = {
                "Sector Regime": "N/D",
                "Breadth MM50 (%)": np.nan,
                "Breadth MM200 (%)": np.nan,
                "Setor 63d (%)": np.nan,
                "Setor vs Benchmark 63d (%)": np.nan,
            }
            continue

        breadth_50 = above_50 / len(valid_members) * 100
        breadth_200 = above_200 / len(valid_members) * 100
        sector_ret_63 = float(np.mean(ret_63_values)) if ret_63_values else np.nan
        sector_vs_benchmark = sector_ret_63 - benchmark_ret_63 if pd.notna(sector_ret_63) and pd.notna(benchmark_ret_63) else np.nan
        sector_score = (
            int(breadth_50 >= 60) +
            int(breadth_200 >= 45) +
            int(pd.notna(sector_vs_benchmark) and sector_vs_benchmark > 0)
        )
        sector_regime = classify_regime(sector_score + 1)
        sector_label = REGIME_LABELS[sector_regime]

        sector_map[setor] = {
            "Sector Regime": sector_label,
            "Breadth MM50 (%)": round(breadth_50, 1),
            "Breadth MM200 (%)": round(breadth_200, 1),
            "Setor 63d (%)": round(sector_ret_63, 2) if pd.notna(sector_ret_63) else np.nan,
            "Setor vs Benchmark 63d (%)": round(sector_vs_benchmark, 2) if pd.notna(sector_vs_benchmark) else np.nan,
        }

        for download_ticker, display_ticker, empresa, peso in members:
            market_label = market.get("label", "N/D")
            market_points = {"Favorável": 2, "Neutro": 1, "Fraco": 0}.get(market_label, 1)
            sector_points = {"Favorável": 2, "Neutro": 1, "Fraco": 0}.get(sector_label, 1)
            combined_score = market_points + sector_points
            ticker_map[display_ticker] = {
                "Market Regime": market_label,
                "Sector Regime": sector_label,
                "Regime": "Favorável" if combined_score >= 3 else ("Neutro" if combined_score >= 2 else "Fraco"),
                "Breadth MM50 (%)": sector_map[setor]["Breadth MM50 (%)"],
                "Breadth MM200 (%)": sector_map[setor]["Breadth MM200 (%)"],
                "Setor 63d (%)": sector_map[setor]["Setor 63d (%)"],
                "Setor vs Benchmark 63d (%)": sector_map[setor]["Setor vs Benchmark 63d (%)"],
            }

    return {
        "market": market,
        "sector_map": sector_map,
        "ticker_map": ticker_map,
        "benchmark": benchmark_ticker,
    }


@st.cache_data(ttl=1800)
def build_regime_snapshot(universe_rows, benchmark_ticker, period="1y"):
    tickers = [row[0] for row in universe_rows]
    download_list = tuple(dict.fromkeys([*tickers, benchmark_ticker]))
    closes, _ = fetch_universe_ohlcv(download_list, period)
    return compute_regime_snapshot_from_closes(closes, universe_rows, benchmark_ticker)


def compute_relative_strength_from_closes(closes, universe_rows, benchmark_ticker):
    if closes.empty:
        return pd.DataFrame(), [row[1] for row in universe_rows], np.nan

    benchmark_return = np.nan
    if benchmark_ticker in closes.columns:
        benchmark_series = closes[benchmark_ticker].dropna()
        if len(benchmark_series) >= 2:
            benchmark_return = (benchmark_series.iloc[-1] / benchmark_series.iloc[0] - 1) * 100

    rows = []
    failed = []

    for download_ticker, display_ticker, empresa, setor, peso in universe_rows:
        if download_ticker not in closes.columns:
            failed.append(display_ticker)
            continue

        series = closes[download_ticker].dropna()
        if len(series) < 2:
            failed.append(display_ticker)
            continue

        daily_returns = series.pct_change().dropna()
        ret = (series.iloc[-1] / series.iloc[0] - 1) * 100
        vol = daily_returns.std() * np.sqrt(252) * 100 if len(daily_returns) >= 2 else np.nan
        sma20 = series.rolling(20).mean().iloc[-1] if len(series) >= 20 else np.nan
        sma50 = series.rolling(50).mean().iloc[-1] if len(series) >= 50 else np.nan
        trend_score = int(pd.notna(sma20) and series.iloc[-1] > sma20) + int(
            pd.notna(sma20) and pd.notna(sma50) and sma20 > sma50
        )
        mom_21 = (series.iloc[-1] / series.iloc[-22] - 1) * 100 if len(series) >= 22 else np.nan
        dist_high = (series.iloc[-1] / series.max() - 1) * 100
        rs = ret - benchmark_return if pd.notna(benchmark_return) else np.nan

        rows.append({
            "Ticker": display_ticker,
            "Empresa": empresa,
            "Setor": setor,
            "Peso no índice": float(peso) if peso is not None else np.nan,
            "Preço": round(float(series.iloc[-1]), 2),
            "Retorno (%)": round(float(ret), 2),
            "RS vs Benchmark (%)": round(float(rs), 2) if pd.notna(rs) else np.nan,
            "Momentum 21d (%)": round(float(mom_21), 2) if pd.notna(mom_21) else np.nan,
            "Volatilidade Anualizada (%)": round(float(vol), 2) if pd.notna(vol) else np.nan,
            "Dist. da máxima (%)": round(float(dist_high), 2),
            "Trend Score": trend_score,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df, failed, benchmark_return

    rs_rank = df["RS vs Benchmark (%)"].rank(pct=True, na_option="bottom")
    ret_rank = df["Retorno (%)"].rank(pct=True, na_option="bottom")
    mom_rank = df["Momentum 21d (%)"].rank(pct=True, na_option="bottom")
    trend_rank = df["Trend Score"].rank(pct=True, na_option="bottom")
    vol_rank = 1 - df["Volatilidade Anualizada (%)"].rank(pct=True, na_option="bottom")

    df["Score RS"] = (
        0.35 * rs_rank +
        0.25 * ret_rank +
        0.20 * mom_rank +
        0.10 * trend_rank +
        0.10 * vol_rank
    ) * 100
    df["Score RS"] = df["Score RS"].round(1)
    df = df.sort_values(
        by=["Score RS", "RS vs Benchmark (%)", "Retorno (%)"],
        ascending=False,
    ).reset_index(drop=True)
    df.index += 1
    return df, failed, benchmark_return


@st.cache_data(ttl=1800)
def fetch_pullback_base_data(all_universe_rows, benchmark_ticker):
    """Baixa 2y do universo completo + benchmark uma única vez e pré-calcula métricas e regime."""
    tickers = [row[0] for row in all_universe_rows]
    download_list = tuple(dict.fromkeys([*tickers, benchmark_ticker]))
    close_df, volume_df = fetch_universe_ohlcv(download_list, "2y")

    if close_df.empty:
        empty_regime = {"market": {}, "sector_map": {}, "ticker_map": {}, "benchmark": benchmark_ticker}
        return pd.DataFrame(), [row[1] for row in all_universe_rows], empty_regime

    regime_snapshot = compute_regime_snapshot_from_closes(close_df, all_universe_rows, benchmark_ticker)

    rows = []
    failed = []

    for download_ticker, display_ticker, empresa, setor, peso in all_universe_rows:
        if download_ticker not in close_df.columns or download_ticker not in volume_df.columns:
            failed.append(display_ticker)
            continue

        price_series = close_df[download_ticker].dropna()
        volume_series = volume_df[download_ticker].dropna()

        if len(price_series) < 220 or len(volume_series) < 21:
            failed.append(display_ticker)
            continue

        df_asset = pd.concat(
            [price_series.rename("Close"), volume_series.rename("Volume")],
            axis=1,
            join="inner",
        ).dropna()

        if len(df_asset) < 220:
            failed.append(display_ticker)
            continue

        close = df_asset["Close"]
        volume = df_asset["Volume"]
        last_close = float(close.iloc[-1])
        sma20 = float(close.rolling(20).mean().iloc[-1])
        sma50 = float(close.rolling(50).mean().iloc[-1])
        sma200 = float(close.rolling(200).mean().iloc[-1])
        prev_close_5 = float(close.iloc[-6])
        high_63 = float(close.tail(63).max())

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss
        rsi = float((100 - (100 / (1 + rs))).iloc[-1])

        daily_returns = close.pct_change().dropna()
        volatility = float(daily_returns.tail(20).std() * np.sqrt(252) * 100) if len(daily_returns) >= 20 else np.nan
        avg_volume_20 = float(volume.rolling(20).mean().iloc[-1])
        rel_volume = float(volume.iloc[-1] / avg_volume_20) if avg_volume_20 > 0 else np.nan

        dist_sma20 = (last_close / sma20 - 1) * 100 if sma20 > 0 else np.nan
        dist_sma50 = (last_close / sma50 - 1) * 100 if sma50 > 0 else np.nan
        dist_high_63 = (last_close / high_63 - 1) * 100 if high_63 > 0 else np.nan
        pullback_5d = (last_close / prev_close_5 - 1) * 100 if prev_close_5 > 0 else np.nan

        uptrend = (
            last_close > sma200 and
            sma20 > sma50 > sma200 and
            close.tail(20).mean() > close.shift(20).tail(20).mean()
        )
        regime_info = regime_snapshot["ticker_map"].get(display_ticker, {})

        rows.append({
            "Ticker": display_ticker,
            "Empresa": empresa,
            "Setor": setor,
            "Peso no índice": float(peso) if peso is not None else np.nan,
            "Preço": round(last_close, 2),
            "MM20": round(sma20, 2),
            "MM50": round(sma50, 2),
            "MM200": round(sma200, 2),
            "Dist. MM20 (%)": round(dist_sma20, 2) if pd.notna(dist_sma20) else np.nan,
            "Dist. MM50 (%)": round(dist_sma50, 2) if pd.notna(dist_sma50) else np.nan,
            "Dist. Máx. 63d (%)": round(dist_high_63, 2) if pd.notna(dist_high_63) else np.nan,
            "Retorno 5d (%)": round(pullback_5d, 2) if pd.notna(pullback_5d) else np.nan,
            "RSI 14": round(rsi, 1) if pd.notna(rsi) else np.nan,
            "Volatilidade 20d (%)": round(volatility, 2) if pd.notna(volatility) else np.nan,
            "Volume Relativo": round(rel_volume, 2) if pd.notna(rel_volume) else np.nan,
            "Market Regime": regime_info.get("Market Regime", "N/D"),
            "Sector Regime": regime_info.get("Sector Regime", "N/D"),
            "Regime": regime_info.get("Regime", "N/D"),
            "_uptrend": uptrend,
            "_dist_sma20": dist_sma20,
            "_dist_sma50": dist_sma50,
            "_pullback_5d": pullback_5d,
            "_rsi": rsi,
            "_volatility": volatility,
            "_rel_volume": rel_volume,
        })

    return pd.DataFrame(rows), failed, regime_snapshot


def filter_pullback_candidates(base_df, selected_tickers, pullback_target, max_distance, min_rsi, max_rsi, max_volatility):
    if base_df.empty:
        return pd.DataFrame()

    df = base_df[base_df["Ticker"].isin(selected_tickers)].copy()
    if df.empty:
        return pd.DataFrame()

    if pullback_target == "MM20":
        target_distance = df["_dist_sma20"]
        near_target = target_distance.notna() & (target_distance >= -2) & (target_distance <= max_distance)
    else:
        target_distance = df["_dist_sma50"]
        near_target = target_distance.notna() & (target_distance >= -3) & (target_distance <= max_distance)

    mask = (
        df["_uptrend"] &
        near_target &
        df["_rsi"].notna() & (df["_rsi"] >= min_rsi) & (df["_rsi"] <= max_rsi) &
        df["_volatility"].notna() & (df["_volatility"] <= max_volatility) &
        df["_pullback_5d"].notna() & (df["_pullback_5d"] <= 2.5)
    )
    df = df[mask].copy()
    if df.empty:
        return pd.DataFrame()

    td = df["_dist_sma20"] if pullback_target == "MM20" else df["_dist_sma50"]
    rel_vol_bonus = (df["_rel_volume"].fillna(1.0) - 1.0).clip(lower=0, upper=1.5) * 6
    df["Score Pullback"] = (
        100
        - td.abs() * 5
        - (df["_volatility"] - 20).clip(lower=0) * 0.7
        - (df["_rsi"] - 55).clip(lower=0) * 1.2
        + (-df["_pullback_5d"]).clip(lower=0) * 2
        + rel_vol_bonus
    ).round(1)

    df = df.drop(columns=["_uptrend", "_dist_sma20", "_dist_sma50", "_pullback_5d", "_rsi", "_volatility", "_rel_volume"])
    df = df.sort_values(
        by=["Score Pullback", "Dist. Máx. 63d (%)", "Volume Relativo"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    df.index += 1
    return df


@st.cache_data(ttl=300)
def fetch_neighbourhood_data(period):
    all_tickers = tuple(dict.fromkeys(
        ticker for group_tickers in RADAR_GROUPS.values() for ticker in group_tickers
    ))
    raw = yf.download(
        " ".join(all_tickers),
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    columns = [
        "Setor", "Empresas listadas", "Com dados", "Subindo", "Caindo", "Estáveis",
        "Base rate de alta (%)", "Compounding (%)",
    ]
    if raw.empty or "Close" not in raw:
        return pd.DataFrame(columns=columns)

    close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame()
        close_df.columns = [all_tickers[0]]

    rows = []
    for group_name, group_tickers in RADAR_GROUPS.items():
        valid_tickers = []
        latest_returns = []

        for ticker in group_tickers:
            if ticker not in close_df.columns:
                continue
            daily_returns = close_df[ticker].dropna().pct_change(fill_method=None).dropna()
            if daily_returns.empty:
                continue
            valid_tickers.append(ticker)
            latest_returns.append(float(daily_returns.iloc[-1]))

        advances = sum(ret > 0 for ret in latest_returns)
        declines = sum(ret < 0 for ret in latest_returns)
        unchanged = len(latest_returns) - advances - declines
        base_rate = advances / len(latest_returns) * 100 if latest_returns else np.nan

        compounding = np.nan
        if valid_tickers:
            equal_weight_returns = (
                close_df[valid_tickers]
                .pct_change(fill_method=None)
                .mean(axis=1, skipna=True)
                .dropna()
            )
            if not equal_weight_returns.empty:
                compounding = ((1 + equal_weight_returns).prod() - 1) * 100

        rows.append({
            "Setor": group_name,
            "Empresas listadas": len(group_tickers),
            "Com dados": len(valid_tickers),
            "Subindo": advances,
            "Caindo": declines,
            "Estáveis": unchanged,
            "Base rate de alta (%)": round(float(base_rate), 1) if pd.notna(base_rate) else np.nan,
            "Compounding (%)": round(float(compounding), 2) if pd.notna(compounding) else np.nan,
        })

    return pd.DataFrame(rows, columns=columns)


st.set_page_config(page_title="Stock Screener", layout="wide")

# ── Composição dos índices B3 (carregada sob demanda via cache) ──────────────
# Mapeamento de setores para os componentes do Ibovespa
IBOV_SETORES = {
    "ABEV3":  "Consumo Básico",
    "ALOS3":  "Imobiliário",
    "ASAI3":  "Consumo Básico",
    "AURE3":  "Utilidades",
    "AXIA3":  "Utilidades",
    "AXIA6":  "Utilidades",
    "AXIA7":  "Utilidades",
    "AZZA3":  "Consumo Discricionário",
    "B3SA3":  "Financeiro",
    "BBAS3":  "Financeiro",
    "BBDC3":  "Financeiro",
    "BBDC4":  "Financeiro",
    "BBSE3":  "Financeiro",
    "BEEF3":  "Consumo Básico",
    "BPAC11": "Financeiro",
    "BRAP4":  "Materiais",
    "BRAV3":  "Energia",
    "BRKM5":  "Materiais",
    "CEAB3":  "Consumo Discricionário",
    "CMIG4":  "Utilidades",
    "CMIN3":  "Materiais",
    "COGN3":  "Consumo Discricionário",
    "CPFE3":  "Utilidades",
    "CPLE3":  "Utilidades",
    "CSAN3":  "Energia",
    "CSMG3":  "Utilidades",
    "CSNA3":  "Materiais",
    "CURY3":  "Imobiliário",
    "CXSE3":  "Financeiro",
    "CYRE3":  "Imobiliário",
    "CYRE4":  "Imobiliário",
    "DIRR3":  "Imobiliário",
    "EGIE3":  "Utilidades",
    "EMBJ3":  "Industrial",
    "ENEV3":  "Utilidades",
    "ENGI11": "Utilidades",
    "EQTL3":  "Utilidades",
    "FLRY3":  "Saúde",
    "GGBR4":  "Materiais",
    "GOAU4":  "Materiais",
    "HAPV3":  "Saúde",
    "HYPE3":  "Saúde",
    "IGTI11": "Imobiliário",
    "IRBR3":  "Financeiro",
    "ISAE4":  "Utilidades",
    "ITSA4":  "Financeiro",
    "ITUB4":  "Financeiro",
    "KLBN11": "Materiais",
    "LREN3":  "Consumo Discricionário",
    "MBRF3":  "Consumo Básico",
    "MGLU3":  "Consumo Discricionário",
    "MOTV3":  "Utilidades",
    "MRVE3":  "Imobiliário",
    "MULT3":  "Imobiliário",
    "NATU3":  "Consumo Básico",
    "PCAR3":  "Consumo Básico",
    "PETR3":  "Energia",
    "PETR4":  "Energia",
    "POMO4":  "Industrial",
    "PRIO3":  "Energia",
    "PSSA3":  "Financeiro",
    "RADL3":  "Saúde",
    "RAIL3":  "Industrial",
    "RAIZ4":  "Energia",
    "RDOR3":  "Saúde",
    "RECV3":  "Energia",
    "RENT3":  "Industrial",
    "RENT4":  "Industrial",
    "SANB11": "Financeiro",
    "SBSP3":  "Utilidades",
    "SLCE3":  "Consumo Básico",
    "SMFT3":  "Consumo Discricionário",
    "SUZB3":  "Materiais",
    "TAEE11": "Utilidades",
    "TEND3":  "Imobiliário",
    "TIMS3":  "Comunicações",
    "TOTS3":  "Tecnologia",
    "UGPA3":  "Energia",
    "USIM5":  "Materiais",
    "VALE3":  "Materiais",
    "VAMO3":  "Industrial",
    "VBBR3":  "Energia",
    "VIVA3":  "Consumo Discricionário",
    "VIVT3":  "Comunicações",
    "WEGE3":  "Industrial",
    "YDUQ3":  "Consumo Discricionário",
}


@st.cache_data
def load_ibov_data():
    return load_b3_index_csv(
        filename="IBOVESPA_2026_SET_DEZ.csv",
        subdir="ibovespa",
        sector_map=IBOV_SETORES,
        env_var="IBOV_CSV_PATH",
    )

SMLL_SETORES = {
    "ABCB4":  "Financeiro",
    "AGRO3":  "Consumo Básico",
    "ALOS3":  "Imobiliário",
    "ALPA4":  "Consumo Discricionário",
    "ALUP11": "Utilidades",
    "AMOB3":  "Consumo Discricionário",
    "ANIM3":  "Consumo Discricionário",
    "ARML3":  "Industrial",
    "ASAI3":  "Consumo Básico",
    "AUAU3":  "Consumo Discricionário",
    "AURE3":  "Utilidades",
    "AZZA3":  "Consumo Discricionário",
    "BEEF3":  "Consumo Básico",
    "BHIA3":  "Consumo Discricionário",
    "BLAU3":  "Saúde",
    "BMOB3":  "Tecnologia",
    "BPAN4":  "Financeiro",
    "BRAP4":  "Materiais",
    "BRAV3":  "Energia",
    "BRBI11": "Financeiro",
    "BRKM5":  "Materiais",
    "BRSR6":  "Financeiro",
    "CAML3":  "Consumo Básico",
    "CASH3":  "Tecnologia",
    "CBAV3":  "Materiais",
    "CEAB3":  "Consumo Discricionário",
    "COGN3":  "Consumo Discricionário",
    "CSAN3":  "Energia",
    "CSMG3":  "Utilidades",
    "CSNA3":  "Materiais",
    "CURY3":  "Imobiliário",
    "CVCB3":  "Consumo Discricionário",
    "CYRE3":  "Imobiliário",
    "CYRE4":  "Imobiliário",
    "DASA3":  "Saúde",
    "DESK3":  "Tecnologia",
    "DIRR3":  "Imobiliário",
    "DXCO3":  "Materiais",
    "ECOR3":  "Industrial",
    "EVEN3":  "Imobiliário",
    "EZTC3":  "Imobiliário",
    "FESA4":  "Materiais",
    "FLRY3":  "Saúde",
    "FRAS3":  "Industrial",
    "GFSA3":  "Imobiliário",
    "GGPS3":  "Industrial",
    "GMAT3":  "Consumo Básico",
    "GOAU4":  "Materiais",
    "GRND3":  "Consumo Discricionário",
    "GUAR3":  "Consumo Discricionário",
    "HAPV3":  "Saúde",
    "HBOR3":  "Imobiliário",
    "HBSA3":  "Industrial",
    "HYPE3":  "Saúde",
    "IGTI11": "Imobiliário",
    "INTB3":  "Tecnologia",
    "IRBR3":  "Financeiro",
    "JHSF3":  "Imobiliário",
    "JSLG3":  "Industrial",
    "KEPL3":  "Industrial",
    "LAVV3":  "Imobiliário",
    "LEVE3":  "Industrial",
    "LJQQ3":  "Consumo Discricionário",
    "LOGG3":  "Imobiliário",
    "LREN3":  "Consumo Discricionário",
    "LWSA3":  "Tecnologia",
    "MDIA3":  "Consumo Básico",
    "MDNE3":  "Imobiliário",
    "MGLU3":  "Consumo Discricionário",
    "MILS3":  "Industrial",
    "MOVI3":  "Industrial",
    "MRVE3":  "Imobiliário",
    "MULT3":  "Imobiliário",
    "MYPK3":  "Industrial",
    "NATU3":  "Consumo Básico",
    "ODPV3":  "Saúde",
    "ONCO3":  "Saúde",
    "OPCT3":  "Energia",
    "ORVR3":  "Utilidades",
    "PCAR3":  "Consumo Básico",
    "PGMN3":  "Saúde",
    "PINE4":  "Financeiro",
    "PLPL3":  "Imobiliário",
    "PNVL3":  "Saúde",
    "POMO3":  "Industrial",
    "POMO4":  "Industrial",
    "POSI3":  "Tecnologia",
    "PRNR3":  "Industrial",
    "QUAL3":  "Saúde",
    "RAIZ4":  "Energia",
    "RANI3":  "Materiais",
    "RAPT4":  "Industrial",
    "RCSL3":  "Industrial",
    "RCSL4":  "Industrial",
    "RECV3":  "Energia",
    "RIAA3":  "Consumo Discricionário",
    "SAPR11": "Utilidades",
    "SAUD3":  "Saúde",
    "SBFG3":  "Consumo Discricionário",
    "SEER3":  "Consumo Discricionário",
    "SIMH3":  "Industrial",
    "SLCE3":  "Consumo Básico",
    "SMFT3":  "Consumo Discricionário",
    "SMTO3":  "Consumo Básico",
    "SOJA3":  "Consumo Básico",
    "SYNE3":  "Imobiliário",
    "TAEE11": "Utilidades",
    "TEND3":  "Imobiliário",
    "TFCO4":  "Consumo Discricionário",
    "TGMA3":  "Industrial",
    "TOTS3":  "Tecnologia",
    "TTEN3":  "Consumo Básico",
    "TUPY3":  "Industrial",
    "UNIP6":  "Materiais",
    "USIM5":  "Materiais",
    "VAMO3":  "Industrial",
    "VIVA3":  "Consumo Discricionário",
    "VLID3":  "Tecnologia",
    "VTRU3":  "Consumo Discricionário",
    "VULC3":  "Consumo Discricionário",
    "YDUQ3":  "Consumo Discricionário",
}


@st.cache_data
def load_smll_data():
    return load_b3_index_csv(
        filename="SMLL_2026_SET_DEZ.csv",
        subdir="smll",
        sector_map=SMLL_SETORES,
        env_var="SMLL_CSV_PATH",
    )


@st.cache_data(ttl=300)
def fetch_stock_history(ticker, period, interval):
    download_kwargs = {
        "tickers": ticker,
        "interval": interval,
        "auto_adjust": True,
        "progress": False,
    }
    if period == "max":
        download_kwargs["start"] = "1900-01-01"
    else:
        download_kwargs["period"] = period

    df = yf.download(**download_kwargs)
    df.columns = df.columns.droplevel(1) if df.columns.nlevels > 1 else df.columns
    return df


@st.cache_data(ttl=300)
def fetch_comparison_data(tickers, period, interval):
    download_kwargs = {
        "tickers": " ".join(tickers),
        "interval": interval,
        "auto_adjust": True,
        "progress": False,
    }
    if period == "max":
        download_kwargs["start"] = "1900-01-01"
    else:
        download_kwargs["period"] = period

    raw = yf.download(**download_kwargs)
    if raw.empty:
        return pd.DataFrame()

    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if isinstance(closes, pd.Series):
        closes = closes.to_frame()
        closes.columns = [tickers[0]]
    elif not isinstance(raw.columns, pd.MultiIndex) and len(tickers) == 1:
        closes.columns = [tickers[0]]
    return closes


@st.cache_data(ttl=3600)
def fetch_max_history(ticker):
    df = yf.download(ticker, period="max", interval="1d", auto_adjust=True, progress=False)
    df.columns = df.columns.droplevel(1) if df.columns.nlevels > 1 else df.columns
    return df


# ── Página 1 — Stock Analysis ────────────────────────────────────────────────
def page_stock_analysis():
    st.title("Stock Analysis")
    default_ticker = st.session_state.get("selected_ticker", "PETR4.SA")
    if "stock_analysis_ticker" not in st.session_state:
        st.session_state["stock_analysis_ticker"] = default_ticker

    with st.container(border=True):
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            ticker = st.text_input("Ticker", key="stock_analysis_ticker").strip().upper()
        with col2:
            period = st.selectbox("Período", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"], index=3, key="sa_period")
        with col3:
            interval = st.selectbox("Intervalo", ["1d", "1wk", "1mo"], index=0, key="sa_interval")

    if not ticker:
        st.info("Digite um ticker para analisar (ex.: PETR4.SA, AAPL, NVDA).")
        return

    st.session_state["selected_ticker"] = ticker
    df = fetch_stock_history(ticker, period, interval)

    if df.empty:
        st.error(f"Nenhum dado encontrado para **{ticker}**. Verifique o ticker e tente novamente.")
        return
    if len(df) < 2:
        st.warning(f"Dados insuficientes para calcular variação e indicadores de **{ticker}**.")
        st.dataframe(df.sort_index(ascending=False), width="stretch")
        return

    last_price = df["Close"].iloc[-1]
    prev_price = df["Close"].iloc[-2]
    change = last_price - prev_price
    change_pct = (change / prev_price) * 100
    price_sym = currency_symbol_for_ticker(ticker)
    price_axis_label = f"Preço ({price_sym})" if price_sym else "Pontos"
    interval_meta = {
        "1d":  {"bars_per_year": 252, "unit": "pregões", "vol_window": 21, "roll_opts": [21, 63, 126, 252], "ret_label": "Diários", "ret_singular": "Diário"},
        "1wk": {"bars_per_year": 52,  "unit": "semanas", "vol_window": 12, "roll_opts": [4, 13, 26, 52],    "ret_label": "Semanais", "ret_singular": "Semanal"},
        "1mo": {"bars_per_year": 12,  "unit": "meses",   "vol_window": 6,  "roll_opts": [3, 6, 12, 24],     "ret_label": "Mensais",  "ret_singular": "Mensal"},
    }[interval]
    bars_per_year = interval_meta["bars_per_year"]
    unit_label = interval_meta["unit"]

    window_52w = min(bars_per_year, len(df))
    high_52w = df["High"].iloc[-window_52w:].max()
    low_52w = df["Low"].iloc[-window_52w:].min()
    pct_from_high = (last_price - high_52w) / high_52w * 100 if high_52w else np.nan
    pct_from_low = (last_price - low_52w) / low_52w * 100 if low_52w else np.nan

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Último preço", format_price(last_price, ticker), f"{change_pct:+.2f}%", border=True)
    m2.metric("Abertura", format_price(df["Open"].iloc[-1], ticker), border=True)
    m3.metric("Máxima (sessão)", format_price(df["High"].iloc[-1], ticker), border=True)
    m4.metric("Mínima (sessão)", format_price(df["Low"].iloc[-1], ticker), border=True)
    m5.metric(
        "Máx. 52 sem.",
        format_price(high_52w, ticker),
        f"{pct_from_high:.1f}% do topo" if pd.notna(pct_from_high) else "—",
        delta_color="off",
        border=True,
    )
    m6.metric(
        "Mín. 52 sem.",
        format_price(low_52w, ticker),
        f"+{pct_from_low:.1f}% da base" if pd.notna(pct_from_low) else "—",
        delta_color="off",
        border=True,
    )

    sub_tech, sub_bench, sub_season, sub_dd = st.tabs(
        ["Preço & Técnico", "vs Benchmarks", "Sazonalidade & Retornos", "Risco & Drawdown"],
        on_change="rerun",
    )

    if sub_tech.open:
        with sub_tech:
            @st.fragment
            def render_candlestick_fragment():
                overlays = st.pills(
                    "Indicadores no gráfico",
                    ["BB 2σ", "BB 3σ", "SMA 20", "MM 50", "MM 200"],
                    selection_mode="multi",
                    default=["BB 2σ", "SMA 20", "MM 50", "MM 200"],
                    key="sa_overlays",
                )

                bb_window = 20
                sma = df["Close"].rolling(bb_window).mean()
                std = df["Close"].rolling(bb_window).std()
                bb2_upper = sma + 2 * std
                bb2_lower = sma - 2 * std
                bb3_upper = sma + 3 * std
                bb3_lower = sma - 3 * std
                ma50 = df["Close"].rolling(50).mean()
                ma200 = df["Close"].rolling(200).mean()

                rsi_window = 14
                delta = df["Close"].diff()
                gain = delta.clip(lower=0).rolling(rsi_window).mean()
                loss = (-delta.clip(upper=0)).rolling(rsi_window).mean()
                rs = gain / loss
                rsi = 100 - (100 / (1 + rs))

                fig = make_subplots(
                    rows=2, cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.04,
                    row_heights=[0.74, 0.26],
                    subplot_titles=(f"Candlestick — {ticker}", f"RSI ({rsi_window}) — {ticker}"),
                )

                fig.add_trace(
                    go.Candlestick(
                        x=df.index,
                        open=df["Open"],
                        high=df["High"],
                        low=df["Low"],
                        close=df["Close"],
                        increasing_line_color="#26a69a",
                        decreasing_line_color="#ef5350",
                        name=ticker,
                    ),
                    row=1, col=1,
                )

                if "BB 3σ" in overlays:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=bb3_upper,
                        line=dict(color="rgba(255,165,0,0.45)", width=1, dash="dot"),
                        name="BB 3σ sup",
                    ), row=1, col=1)
                    fig.add_trace(go.Scatter(
                        x=df.index, y=bb3_lower,
                        line=dict(color="rgba(255,165,0,0.45)", width=1, dash="dot"),
                        fill="tonexty",
                        fillcolor="rgba(255,165,0,0.05)",
                        name="BB 3σ inf",
                    ), row=1, col=1)

                if "BB 2σ" in overlays:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=bb2_upper,
                        line=dict(color="rgba(100,149,237,0.75)", width=1),
                        name="BB 2σ sup",
                    ), row=1, col=1)
                    fig.add_trace(go.Scatter(
                        x=df.index, y=bb2_lower,
                        line=dict(color="rgba(100,149,237,0.75)", width=1),
                        fill="tonexty",
                        fillcolor="rgba(100,149,237,0.08)",
                        name="BB 2σ inf",
                    ), row=1, col=1)

                if "SMA 20" in overlays:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=sma,
                        line=dict(color="rgba(200,200,200,0.65)", width=1.1, dash="dash"),
                        name=f"SMA {bb_window}",
                    ), row=1, col=1)

                if "MM 50" in overlays:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=ma50,
                        line=dict(color="#f0a500", width=1.5),
                        name="MM 50",
                    ), row=1, col=1)

                if "MM 200" in overlays:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=ma200,
                        line=dict(color="#e040fb", width=1.5),
                        name="MM 200",
                    ), row=1, col=1)

                fig.add_trace(go.Scatter(
                    x=df.index, y=rsi,
                    line=dict(color="#29b6f6", width=1.5),
                    name="RSI 14",
                ), row=2, col=1)
                fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,83,80,0.1)", line_width=0, row=2, col=1)
                fig.add_hrect(y0=0,  y1=30,  fillcolor="rgba(38,166,154,0.1)", line_width=0, row=2, col=1)
                fig.add_hline(y=70, line_color="rgba(239,83,80,0.6)", line_width=1, line_dash="dash", row=2, col=1)
                fig.add_hline(y=30, line_color="rgba(38,166,154,0.6)", line_width=1, line_dash="dash", row=2, col=1)
                fig.add_hline(y=50, line_color="rgba(255,255,255,0.2)", line_width=1, row=2, col=1)

                apply_dark_chart_layout(
                    fig,
                    height=780,
                    xaxis_rangeslider_visible=False,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
                )
                fig.update_yaxes(title_text=price_axis_label, row=1, col=1)
                fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
                fig.update_xaxes(title_text="Data", row=2, col=1)
                if interval == "1d":
                    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

                st.plotly_chart(fig, width="stretch")

            render_candlestick_fragment()

            @st.fragment
            def render_momentum_fragment():
                mom_window = st.slider(
                    f"Janela do Momentum ({unit_label})",
                    min_value=5,
                    max_value=60,
                    value=14,
                    step=1,
                    key="sa_mom_window",
                )
                momentum = df["Close"].diff(mom_window)
                colors = ["#26a69a" if v >= 0 else "#ef5350" for v in momentum]

                fig_mom = go.Figure()
                fig_mom.add_trace(go.Bar(
                    x=df.index,
                    y=momentum,
                    marker_color=colors,
                    name=f"Momentum ({mom_window} {unit_label})",
                ))
                fig_mom.add_hline(y=0, line_color="rgba(255,255,255,0.3)", line_width=1)
                mom_y_title = f"Variação de preço ({price_sym})" if price_sym else "Variação (pts)"
                apply_dark_chart_layout(
                    fig_mom,
                    title=f"Momentum ({mom_window} {unit_label}) — {ticker}",
                    xaxis_title="Data",
                    yaxis_title=mom_y_title,
                    xaxis_rangeslider_visible=False,
                    height=300,
                )
                if interval == "1d":
                    fig_mom.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
                st.plotly_chart(fig_mom, width="stretch")

            render_momentum_fragment()

            vol_window = interval_meta["vol_window"]
            rolling_vol = df["Close"].pct_change().rolling(vol_window).std() * np.sqrt(bars_per_year) * 100

            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(
                x=df.index,
                y=rolling_vol,
                line=dict(color="#ffb74d", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(255,183,77,0.12)",
                name=f"Volatilidade {vol_window} {unit_label}",
                hovertemplate="Data: %{x|%d/%m/%Y}<br>Volatilidade: %{y:.2f}%<extra></extra>",
            ))
            apply_dark_chart_layout(
                fig_vol,
                title=f"Volatilidade Móvel ({vol_window} {unit_label}) — {ticker}",
                xaxis_title="Data",
                yaxis_title="Volatilidade anualizada (%)",
                xaxis_rangeslider_visible=False,
                height=300,
            )
            if interval == "1d":
                fig_vol.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
            st.plotly_chart(fig_vol, width="stretch")

    if sub_bench.open:
        with sub_bench:
            comparison_tickers = (ticker, "^BVSP", "^GSPC")
            with st.spinner("Baixando benchmarks (IBOVESPA e S&P 500)..."):
                comparison_closes = fetch_comparison_data(comparison_tickers, period, interval)

            if comparison_closes.empty:
                st.warning("Não foi possível obter os dados dos benchmarks para o período selecionado.")
            else:
                comparison_map = {
                    ticker: ticker,
                    "^BVSP": "IBOVESPA",
                    "^GSPC": "S&P 500",
                }
                line_colors = {
                    ticker: "#29b6f6",
                    "IBOVESPA": "#26a69a",
                    "S&P 500": "#ffb74d",
                }
                cumulative_series = []
                for source_ticker, label in comparison_map.items():
                    if source_ticker not in comparison_closes.columns:
                        continue
                    series = comparison_closes[source_ticker].dropna()
                    if len(series) < 2:
                        continue
                    cumulative_series.append(((series / series.iloc[0] - 1) * 100).rename(label))

                cumulative_df = (
                    pd.concat(cumulative_series, axis=1, sort=False).sort_index()
                    if cumulative_series
                    else pd.DataFrame()
                )
                cumulative_df = cumulative_df.dropna(how="all")

                if not cumulative_df.empty:
                    fig_cumret = go.Figure()
                    for column in cumulative_df.columns:
                        series = cumulative_df[column].dropna()
                        if series.empty:
                            continue
                        fig_cumret.add_trace(go.Scatter(
                            x=series.index,
                            y=series,
                            mode="lines",
                            line=dict(color=line_colors.get(column, "#ffffff"), width=1.8),
                            name=column,
                            hovertemplate="Data: %{x|%d/%m/%Y}<br>Retorno acumulado: %{y:.2f}%<extra></extra>",
                        ))

                    fig_cumret.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1)
                    apply_dark_chart_layout(
                        fig_cumret,
                        title=f"Retorno Acumulado — {ticker} vs IBOVESPA vs S&P 500",
                        xaxis_title="Data",
                        yaxis_title="Retorno acumulado (%)",
                        xaxis_rangeslider_visible=False,
                        height=360,
                        hovermode="x unified",
                    )
                    if interval == "1d":
                        fig_cumret.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
                    st.plotly_chart(fig_cumret, width="stretch")

                    @st.fragment
                    def render_rolling_returns_fragment():
                        rolling_return_window = st.selectbox(
                            f"Janela dos retornos móveis ({unit_label})",
                            interval_meta["roll_opts"],
                            index=1,
                            key=f"rolling_return_window_{interval}",
                        )
                        rolling_returns_df = pd.DataFrame(index=comparison_closes.index)
                        for source_ticker, label in comparison_map.items():
                            if source_ticker not in comparison_closes.columns:
                                continue
                            series = comparison_closes[source_ticker].dropna()
                            if len(series) <= rolling_return_window:
                                continue
                            rolling_returns_df[label] = (series / series.shift(rolling_return_window) - 1) * 100

                        rolling_returns_df = rolling_returns_df.dropna(how="all")
                        if rolling_returns_df.empty:
                            st.info(f"Período curto demais para janela móvel de {rolling_return_window} {unit_label}.")
                            return

                        fig_rollret = go.Figure()
                        for column in rolling_returns_df.columns:
                            series = rolling_returns_df[column].dropna()
                            if series.empty:
                                continue
                            fig_rollret.add_trace(go.Scatter(
                                x=series.index,
                                y=series,
                                mode="lines",
                                line=dict(color=line_colors.get(column, "#ffffff"), width=1.8),
                                name=column,
                                hovertemplate="Data: %{x|%d/%m/%Y}<br>Retorno móvel: %{y:.2f}%<extra></extra>",
                            ))

                        fig_rollret.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1)
                        apply_dark_chart_layout(
                            fig_rollret,
                            title=f"Retornos Móveis ({rolling_return_window} {unit_label}) — {ticker} vs IBOVESPA vs S&P 500",
                            xaxis_title="Data",
                            yaxis_title="Retorno móvel (%)",
                            xaxis_rangeslider_visible=False,
                            height=360,
                            hovermode="x unified",
                        )
                        if interval == "1d":
                            fig_rollret.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
                        st.plotly_chart(fig_rollret, width="stretch")

                    render_rolling_returns_fragment()

    if sub_season.open:
        with sub_season:
            monthly = df["Close"].resample("ME").last().pct_change() * 100
            monthly = monthly.dropna()
            if not monthly.empty:
                monthly_df = pd.DataFrame({
                    "year": monthly.index.year,
                    "month": monthly.index.month,
                    "return": monthly.values,
                })
                pivot = monthly_df.pivot(index="year", columns="month", values="return")
                pivot = pivot.reindex(columns=range(1, 13))
                pivot.columns = ["Jan","Fev","Mar","Abr","Mai","Jun","Jul","Ago","Set","Out","Nov","Dez"]
                annual = pivot.apply(
                    lambda row: ((1 + row.dropna() / 100).prod() - 1) * 100, axis=1
                )
                pivot["Ano"] = annual

                text_matrix = pivot.map(lambda v: f"{v:.1f}%" if pd.notna(v) else "")
                fig_heat = go.Figure(data=go.Heatmap(
                    z=pivot.values,
                    x=pivot.columns.tolist(),
                    y=pivot.index.tolist(),
                    text=text_matrix.values,
                    texttemplate="%{text}",
                    textfont=dict(size=11),
                    colorscale=[
                        [0.0,  "#b71c1c"],
                        [0.35, "#ef5350"],
                        [0.5,  "#1e1e2e"],
                        [0.65, "#26a69a"],
                        [1.0,  "#004d40"],
                    ],
                    zmid=0,
                    colorbar=dict(title="Ret. %", ticksuffix="%"),
                    hoverongaps=False,
                    hovertemplate="Ano: %{y}<br>Mês: %{x}<br>Retorno: %{z:.2f}%<extra></extra>",
                ))
                apply_dark_chart_layout(
                    fig_heat,
                    title=f"Rentabilidade Mensal (%) — {ticker}",
                    xaxis_title="Mês",
                    yaxis_title="Ano",
                    yaxis=dict(tickmode="linear", dtick=1),
                    height=max(300, 60 * len(pivot)),
                )
                st.plotly_chart(fig_heat, width="stretch")
            else:
                st.info("Período curto demais para montar o heatmap de rentabilidade mensal.")

            st.subheader(f"Estatísticas dos Retornos {interval_meta['ret_label']}")
            daily_returns = df["Close"].pct_change().dropna() * 100
            stats = pd.DataFrame([{
                "Média (%)":          daily_returns.mean(),
                "Mediana (%)":        daily_returns.median(),
                "Máxima (%)":         daily_returns.max(),
                "Mínima (%)":         daily_returns.min(),
                "Desvio-padrão (%)":  daily_returns.std(),
                "Curtose":            daily_returns.kurt(),
                "Assimetria":         daily_returns.skew(),
            }])
            st.dataframe(
                stats.style.format({
                    "Média (%)": "{:.4f}%",
                    "Mediana (%)": "{:.4f}%",
                    "Máxima (%)": "{:.4f}%",
                    "Mínima (%)": "{:.4f}%",
                    "Desvio-padrão (%)": "{:.4f}%",
                    "Curtose": "{:.4f}",
                    "Assimetria": "{:.4f}",
                }, na_rep="—"),
                width="stretch",
                hide_index=True,
            )

            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=daily_returns,
                nbinsx=60,
                marker_color="#29b6f6",
                marker_line=dict(color="#1a1a2e", width=0.5),
                opacity=0.85,
                name="Retornos",
            ))
            mu, sigma = daily_returns.mean(), daily_returns.std()
            ret_min = daily_returns.min()
            ret_max = daily_returns.max()
            if len(daily_returns) > 1 and pd.notna(sigma) and sigma > 0 and ret_max > ret_min:
                x_range = np.linspace(ret_min, ret_max, 300)
                bin_width = (ret_max - ret_min) / 60
                y_normal = norm.pdf(x_range, mu, sigma) * len(daily_returns) * bin_width
                fig_hist.add_trace(go.Scatter(
                    x=x_range, y=y_normal,
                    line=dict(color="#ff7043", width=2),
                    name="Dist. Normal",
                ))

            fig_hist.add_vline(x=daily_returns.mean(), line_color="#f0a500", line_width=1.5,
                               line_dash="dash", annotation_text="Média", annotation_position="top right")
            fig_hist.add_vline(x=daily_returns.median(), line_color="#ab47bc", line_width=1.5,
                               line_dash="dash", annotation_text="Mediana", annotation_position="top left")
            fig_hist.add_vline(x=0, line_color="rgba(255,255,255,0.3)", line_width=1)
            apply_dark_chart_layout(
                fig_hist,
                title=f"Distribuição dos Retornos {interval_meta['ret_label']} — {ticker}",
                xaxis_title=f"Retorno {interval_meta['ret_singular']} (%)",
                yaxis_title="Frequência",
                height=350,
                bargap=0.05,
            )
            st.plotly_chart(fig_hist, width="stretch")

            st.subheader("Referências de 52 semanas")
            unit_suffix = f" ({price_sym})" if price_sym else ""
            col_cur = f"Preço atual{unit_suffix}"
            col_hi = f"Máxima 52w{unit_suffix}"
            col_lo = f"Mínima 52w{unit_suffix}"
            tabela_52w = pd.DataFrame([{
                col_cur: last_price,
                col_hi: high_52w,
                col_lo: low_52w,
                "Dist. da máxima (%)": pct_from_high,
                "Dist. da mínima (%)": pct_from_low,
            }])
            st.dataframe(
                tabela_52w.style.format({
                    col_cur: "{:.2f}",
                    col_hi: "{:.2f}",
                    col_lo: "{:.2f}",
                    "Dist. da máxima (%)": "{:.2f}%",
                    "Dist. da mínima (%)": "{:+.2f}%",
                }, na_rep="—"),
                width="stretch",
                hide_index=True,
            )

    if sub_dd.open:
        with sub_dd:
            rolling_peak = df["Close"].cummax()
            drawdown = (df["Close"] / rolling_peak - 1) * 100
            max_drawdown = drawdown.min()

            st.subheader("Drawdown")
            st.caption(f"Máximo drawdown no período selecionado: {max_drawdown:.2f}%")

            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(
                x=df.index,
                y=drawdown,
                mode="lines",
                line=dict(color="#29b6f6", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(41,182,246,0.18)",
                name="Drawdown",
                hovertemplate="Data: %{x|%d/%m/%Y}<br>Drawdown: %{y:.2f}%<extra></extra>",
            ))
            fig_dd.add_hline(y=0, line_color="rgba(255,255,255,0.30)", line_width=1)
            fig_dd.add_hline(y=-10, line_color="rgba(240,165,0,0.45)", line_width=1, line_dash="dot")
            fig_dd.add_hline(y=-20, line_color="rgba(239,83,80,0.55)", line_width=1, line_dash="dot")
            fig_dd.add_hline(y=-30, line_color="rgba(224,64,251,0.55)", line_width=1, line_dash="dot")
            apply_dark_chart_layout(
                fig_dd,
                title=f"Underwater Plot — {ticker}",
                xaxis_title="Data",
                yaxis_title="Drawdown (%)",
                height=340,
            )
            if interval == "1d":
                fig_dd.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
            st.plotly_chart(fig_dd, width="stretch")

            dur_col = f"Duração média até o fundo ({unit_label})"
            rec_col = f"Recuperação média ({unit_label})"

            def summarize_drawdown_events(drawdown_series, thresholds):
                rows = []
                for threshold in thresholds:
                    episodes = []
                    in_event = False
                    start_idx = trough_idx = None
                    trough_val = 0

                    for pos, (_, dd) in enumerate(drawdown_series.items()):
                        if not in_event and dd <= -threshold:
                            in_event = True
                            start_idx = pos
                            trough_idx = pos
                            trough_val = dd
                            continue

                        if in_event:
                            if dd < trough_val:
                                trough_val = dd
                                trough_idx = pos

                            if dd >= 0:
                                episodes.append({
                                    "duration_to_trough": trough_idx - start_idx + 1,
                                    "recovery_time": pos - trough_idx,
                                    "max_drawdown": trough_val,
                                })
                                in_event = False
                                start_idx = trough_idx = None
                                trough_val = 0

                    if in_event:
                        episodes.append({
                            "duration_to_trough": trough_idx - start_idx + 1,
                            "recovery_time": np.nan,
                            "max_drawdown": trough_val,
                        })

                    if episodes:
                        durations = [ep["duration_to_trough"] for ep in episodes]
                        recovery = [ep["recovery_time"] for ep in episodes if pd.notna(ep["recovery_time"])]
                        rows.append({
                            "Drawdown >": f"{threshold:.0f}%",
                            "Eventos": len(episodes),
                            dur_col: round(float(np.mean(durations)), 1),
                            rec_col: round(float(np.mean(recovery)), 1) if recovery else np.nan,
                            "Pior evento (%)": round(float(min(ep["max_drawdown"] for ep in episodes)), 2),
                        })
                    else:
                        rows.append({
                            "Drawdown >": f"{threshold:.0f}%",
                            "Eventos": 0,
                            dur_col: np.nan,
                            rec_col: np.nan,
                            "Pior evento (%)": np.nan,
                        })

                return pd.DataFrame(rows)

            st.subheader("Resumo de Drawdowns")
            dd_summary = summarize_drawdown_events(drawdown, thresholds=[5, 10, 15])
            st.dataframe(
                dd_summary.style.format({
                    dur_col: "{:.1f}",
                    rec_col: "{:.1f}",
                    "Pior evento (%)": "{:.2f}%",
                }, na_rep="—"),
                width="stretch",
                hide_index=True,
            )

# ── Página 3 — ETFs (S&P 500, Nasdaq-100, Ibovespa, SMLL) ────────────────────
def build_us_components_df(components):
    df = pd.DataFrame(components, columns=["Ticker", "Empresa", "Setor", "Peso (%)"])
    df = df.sort_values("Peso (%)", ascending=False).reset_index(drop=True)
    df.index += 1  # ranking a partir de 1
    return df


def build_b3_components_df(df_b3):
    df = df_b3[["Ticker", "Empresa", "Tipo", "Setor", "Peso"]].rename(columns={"Peso": "Peso (%)"})
    df["Ticker Yahoo"] = df["Ticker"] + ".SA"
    return df


def get_etf_configs():
    df_ibov, ibov_path = load_ibov_data()
    df_smll, smll_path = load_smll_data()
    return {
        "SPY — S&P 500": dict(
            key="sp500",
            index_label="S&P 500",
            title="Composição do S&P 500",
            caption="Composição atualizada em 08/12/2026 · Pesos aproximados com base no SPY (SPDR S&P 500 ETF).",
            components=lambda: build_us_components_df(SP500_COMPONENTS),
            weight_decimals=4,
            bar_color="#29b6f6",
            search_placeholder="ex: AAPL, Microsoft...",
            default_sector="Information Technology",
            heatmap_ticker="^GSPC",
            heatmap_note=None,
        ),
        "QQQ — Nasdaq-100": dict(
            key="nasdaq",
            index_label="Nasdaq-100",
            title="Composição do Nasdaq-100",
            caption="Composição atualizada em 08/12/2026 · Pesos aproximados com base no QQQ (Invesco Nasdaq-100 ETF).",
            components=lambda: build_us_components_df(NASDAQ_COMPONENTS),
            weight_decimals=4,
            bar_color="#ab47bc",
            search_placeholder="ex: NVDA, Apple...",
            default_sector="Information Technology",
            heatmap_ticker="^NDX",
            heatmap_note=None,
        ),
        "BOVA11 — Ibovespa": dict(
            key="ibov",
            index_label="Ibovespa",
            title="Composição do IBOVESPA (BOVA11)",
            caption=f"Carteira teórica Set.–Dez. 2026 · Fonte: B3 · Arquivo: {ibov_path.name}",
            components=lambda: build_b3_components_df(df_ibov),
            weight_decimals=3,
            bar_color="#26a69a",
            search_placeholder="ex: PETR4, Petrobras...",
            default_sector=None,
            heatmap_ticker="^BVSP",
            heatmap_note=None,
        ),
        "SMAL11 — SMLL (Small Caps)": dict(
            key="smll",
            index_label="SMLL",
            title="Composição do SMLL (Small Caps)",
            caption=f"Carteira teórica Set.–Dez. 2026 · Fonte: B3 · Arquivo: {smll_path.name}",
            components=lambda: build_b3_components_df(df_smll),
            weight_decimals=3,
            bar_color="#f0a500",
            search_placeholder="ex: CURY3, Cyrela...",
            default_sector=None,
            heatmap_ticker="SMAL11.SA",
            heatmap_note="O índice SMLL não tem histórico no Yahoo Finance; o heatmap usa o ETF SMAL11 (iShares Small Cap) como proxy.",
        ),
    }


def get_scanner_universe_map():
    df_ibov, _ = load_ibov_data()
    df_smll, _ = load_smll_data()
    return {
        "S&P 500": tuple((ticker, ticker, empresa, setor, peso) for ticker, empresa, setor, peso in SP500_COMPONENTS),
        "Nasdaq-100": tuple((ticker, ticker, empresa, setor, peso) for ticker, empresa, setor, peso in NASDAQ_COMPONENTS),
        "IBOV": tuple(
            (f"{row['Ticker']}.SA", row["Ticker"], row["Empresa"], row["Setor"], row["Peso"])
            for _, row in df_ibov.iterrows()
        ),
        "SMLL": tuple(
            (f"{row['Ticker']}.SA", row["Ticker"], row["Empresa"], row["Setor"], row["Peso"])
            for _, row in df_smll.iterrows()
        ),
    }


@st.cache_data(ttl=3600)
def fetch_sector_performance(tickers_tuple, period):
    """tickers_tuple: (ticker Yahoo, ticker exibido, empresa, peso)."""
    raw = yf.download(
        " ".join(t[0] for t in tickers_tuple),
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    rows = []
    failed = []
    for yahoo_ticker, ticker, empresa, peso in tickers_tuple:
        if yahoo_ticker not in closes.columns:
            failed.append(ticker)
            continue
        series = closes[yahoo_ticker].dropna()
        if len(series) < 2:
            failed.append(ticker)
            continue
        val = (series.iloc[-1] - series.iloc[0]) / series.iloc[0] * 100
        rows.append({
            "Ticker":          ticker,
            "Empresa":         empresa,
            "Peso no índice":  peso,
            "Valorização (%)": round(float(val), 2),
        })
    df_out = pd.DataFrame(rows, columns=["Ticker", "Empresa", "Peso no índice", "Valorização (%)"])
    df_out = df_out.sort_values("Valorização (%)", ascending=False)
    df_out.index = range(1, len(df_out) + 1)
    return df_out, failed


@st.cache_data(ttl=3600)
def fetch_breadth(tickers_tuple, period):
    return fetch_pct_above_ma(list(tickers_tuple), period=period, ma_window=200)


def page_etfs():
    st.title("ETFs & Índices")
    etf_configs = get_etf_configs()

    with st.container(border=True):
        etf_choice = st.selectbox("Selecione o ETF / Índice", list(etf_configs), key="etf_choice")

    cfg = etf_configs[etf_choice]
    k = cfg["key"]
    index_label = cfg["index_label"]
    w_fmt = f"{{:.{cfg['weight_decimals']}f}}%"

    df_etf = cfg["components"]()
    if "Ticker Yahoo" not in df_etf.columns:
        df_etf["Ticker Yahoo"] = df_etf["Ticker"]
    display_columns = [c for c in df_etf.columns if c != "Ticker Yahoo"]

    st.subheader(cfg["title"])
    st.caption(cfg["caption"])

    total_componentes = len(df_etf)
    top1_ticker = df_etf.iloc[0]["Ticker"]
    top1_peso = df_etf.iloc[0]["Peso (%)"]
    top10_peso = df_etf.head(10)["Peso (%)"].sum()

    sector_weights = df_etf.groupby("Setor")["Peso (%)"].sum().sort_values(ascending=False)
    top_setor = sector_weights.index[0]
    top_setor_peso = sector_weights.iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total de componentes", total_componentes, border=True)
    m2.metric("Maior peso", top1_ticker, w_fmt.format(top1_peso), delta_color="off", border=True)
    m3.metric("Peso do Top 10", f"{top10_peso:.1f}%", border=True)
    m4.metric("Setor dominante", top_setor, f"{top_setor_peso:.1f}%", delta_color="off", border=True)

    sub_comp, sub_attr, sub_heat, sub_sector, sub_breadth = st.tabs(
        ["Composição", "Contribuição no Mês", "Rentabilidade Histórica", "Desempenho por Setor", "Market Breadth (MM200)"],
        on_change="rerun",
    )

    if sub_comp.open:
        with sub_comp:
            col_chart, col_pie = st.columns([3, 2])

            with col_chart:
                @st.fragment
                def render_etf_top_n_fragment():
                    top_n = st.slider(
                        "Exibir top N ações no gráfico",
                        min_value=10, max_value=min(50, total_componentes), value=20, step=5,
                        key=f"slider_{k}",
                    )
                    df_top = df_etf.head(top_n)
                    fig_bar = go.Figure(go.Bar(
                        x=df_top["Ticker"],
                        y=df_top["Peso (%)"],
                        marker_color=cfg["bar_color"],
                        text=df_top["Peso (%)"].map(w_fmt.format),
                        textposition="outside",
                        hovertemplate=f"<b>%{{x}}</b><br>%{{y:.{cfg['weight_decimals']}f}}%<extra></extra>",
                    ))
                    apply_dark_chart_layout(
                        fig_bar,
                        title=f"Top {top_n} ações por peso no {index_label}",
                        xaxis_title="Ticker",
                        yaxis_title="Peso (%)",
                        height=450,
                    )
                    st.plotly_chart(fig_bar, width="stretch")

                render_etf_top_n_fragment()

            with col_pie:
                fig_pie = go.Figure(go.Pie(
                    labels=sector_weights.index,
                    values=sector_weights.values,
                    hole=0.4,
                    textinfo="label+percent",
                    hovertemplate="<b>%{label}</b><br>%{value:.2f}%<extra></extra>",
                ))
                apply_dark_chart_layout(
                    fig_pie,
                    title="Peso por Setor",
                    height=450,
                    showlegend=False,
                )
                st.plotly_chart(fig_pie, width="stretch")

            st.markdown("---")

            @st.fragment
            def render_etf_table_fragment():
                col_f1, col_f2, col_f3 = st.columns([2, 3, 1])
                with col_f1:
                    setor_sel = st.selectbox(
                        "Filtrar por setor",
                        ["Todos"] + sorted(df_etf["Setor"].unique().tolist()),
                        key=f"setor_{k}",
                    )
                with col_f2:
                    busca = st.text_input(
                        "Buscar ticker ou empresa",
                        placeholder=cfg["search_placeholder"],
                        key=f"busca_{k}",
                    )

                df_filtered = filter_dataframe(df_etf, setor_sel, busca)
                with col_f3:
                    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                    render_csv_download(
                        df_filtered[display_columns],
                        filename=f"composicao_{k}.csv",
                        key=f"csv_etf_{k}",
                    )

                event = st.dataframe(
                    df_filtered[display_columns].style.format({"Peso (%)": w_fmt}),
                    width="stretch",
                    height=500,
                    on_select="rerun",
                    selection_mode="single-row",
                    key=f"df_etf_{k}",
                )
                st.caption(f"{len(df_filtered)} ação(ões) exibida(s) · Clique em uma linha para abrir o ativo em Stock Analysis/Statistics.")
                selected_rows = event.selection.rows if event and event.selection else []
                if selected_rows:
                    sel_row = df_filtered.iloc[selected_rows[0]]
                    render_ticker_action_bar(sel_row["Ticker Yahoo"], label=sel_row["Empresa"], key_prefix=f"etf_{k}")

            render_etf_table_fragment()

    if sub_attr.open:
        with sub_attr:
            render_sector_attribution(
                df_etf["Ticker Yahoo"].tolist(), df_etf["Setor"].tolist(), df_etf["Peso (%)"].tolist(), index_label
            )

    if sub_heat.open:
        with sub_heat:
            render_index_returns_heatmap(cfg["heatmap_ticker"], index_label, note=cfg["heatmap_note"])

    if sub_sector.open:
        with sub_sector:
            st.subheader("Valorização e Desvalorização por Setor")

            sectors_list = sorted(df_etf["Setor"].unique().tolist())
            default_sector = cfg["default_sector"]

            col_setor, col_period = st.columns([2, 2])
            with col_setor:
                setor_perf = st.selectbox(
                    "Setor",
                    sectors_list,
                    index=sectors_list.index(default_sector) if default_sector in sectors_list else 0,
                    key=f"setor_perf_{k}",
                )
            with col_period:
                period_opts = {
                    "YTD":     "ytd",
                    "1 mês":   "1mo",
                    "3 meses": "3mo",
                    "6 meses": "6mo",
                    "1 ano":   "1y",
                    "2 anos":  "2y",
                }
                period_label = st.selectbox(
                    "Período de referência",
                    list(period_opts.keys()),
                    index=4,
                    key=f"period_{k}",
                )

            setor_rows = df_etf[df_etf["Setor"] == setor_perf]
            setor_tickers = tuple(
                (row["Ticker Yahoo"], row["Ticker"], row["Empresa"], row["Peso (%)"])
                for _, row in setor_rows.iterrows()
            )
            yahoo_by_display = dict(zip(setor_rows["Ticker"], setor_rows["Ticker Yahoo"]))

            with st.spinner(f"Buscando cotações — {setor_perf}..."):
                df_sector_perf, failed_sector = fetch_sector_performance(setor_tickers, period_opts[period_label])

            def color_val(v):
                if pd.isna(v):
                    return ""
                color = "#26a69a" if v >= 0 else "#ef5350"
                return f"color: {color}; font-weight: bold"

            event_sec = st.dataframe(
                df_sector_perf.style
                    .format({"Peso no índice": w_fmt, "Valorização (%)": "{:+.2f}%"})
                    .map(color_val, subset=["Valorização (%)"]),
                width="stretch",
                height=560,
                on_select="rerun",
                selection_mode="single-row",
                key=f"df_sec_perf_{k}",
            )
            st.caption(f"{len(df_sector_perf)} ações · {setor_perf} · {period_label}")
            sel_sec_rows = event_sec.selection.rows if event_sec and event_sec.selection else []
            if sel_sec_rows:
                sel_row = df_sector_perf.iloc[sel_sec_rows[0]]
                yt = yahoo_by_display.get(sel_row["Ticker"], sel_row["Ticker"])
                render_ticker_action_bar(yt, label=sel_row["Empresa"], key_prefix=f"etf_sec_{k}")
            if failed_sector:
                st.warning(f"**{len(failed_sector)} ação(ões) sem dados:** {', '.join(failed_sector)}")

    if sub_breadth.open:
        with sub_breadth:
            st.subheader("Market Breadth — Ações acima da Média Móvel de 200")
            st.caption(
                f"Percentual de ações do {index_label} cotando acima da MM200. "
                "Acima de 70% indica mercado forte; abaixo de 30% indica mercado fraco."
            )

            breadth_period_map = {
                "6 meses": ("1y",  126),
                "1 ano":   ("2y",  252),
                "2 anos":  ("3y",  504),
                "5 anos":  ("6y", 1260),
            }
            breadth_period_label = st.selectbox(
                "Período de análise",
                list(breadth_period_map.keys()),
                index=1,
                key=f"breadth_period_{k}",
            )
            breadth_dl_period, breadth_display_days = breadth_period_map[breadth_period_label]

            with st.spinner(f"Calculando breadth do {index_label} ({breadth_period_label})..."):
                breadth_pct, breadth_above, breadth_total = fetch_breadth(
                    tuple(df_etf["Ticker Yahoo"].tolist()), breadth_dl_period
                )

            if breadth_pct.empty:
                st.error("Não foi possível calcular o breadth — sem dados suficientes para a MM200.")
            else:
                breadth_pct_disp = breadth_pct.tail(breadth_display_days)
                breadth_above_disp = breadth_above.tail(breadth_display_days)
                breadth_total_disp = breadth_total.tail(breadth_display_days)

                last_pct = float(breadth_pct_disp.iloc[-1])
                last_above = int(breadth_above_disp.iloc[-1])
                last_total = int(breadth_total_disp.iloc[-1])
                last_date = breadth_pct_disp.index[-1]

                bm1, bm2, bm3 = st.columns(3)
                bm1.metric("% acima da MM200", f"{last_pct:.1f}%", border=True)
                bm2.metric("Ações acima da MM200", f"{last_above}", border=True)
                bm3.metric("Total considerado", f"{last_total}", border=True)

                fig_breadth = go.Figure()
                fig_breadth.add_trace(go.Scatter(
                    x=breadth_pct_disp.index,
                    y=breadth_pct_disp.values,
                    mode="lines",
                    line=dict(color="#29b6f6", width=2),
                    name="% acima da MM200",
                    hovertemplate="<b>%{x|%d/%m/%Y}</b><br>%{y:.1f}%<extra></extra>",
                ))
                fig_breadth.add_hrect(y0=70, y1=100, fillcolor="#26a69a", opacity=0.10, line_width=0)
                fig_breadth.add_hrect(y0=0,  y1=30,  fillcolor="#ef5350", opacity=0.10, line_width=0)
                fig_breadth.add_hline(y=50, line_dash="dash", line_color="#888", line_width=1)
                apply_dark_chart_layout(
                    fig_breadth,
                    title=f"{index_label} — % de ações acima da Média Móvel de 200 dias ({breadth_period_label})",
                    xaxis_title="Data",
                    yaxis_title="% de ações",
                    height=480,
                    yaxis=dict(range=[0, 100]),
                )
                st.plotly_chart(fig_breadth, width="stretch")
                st.caption(f"Última leitura: {last_date.strftime('%d/%m/%Y')}")


# ── Página 5 — Ranking + Relative Strength ───────────────────────────────────
def page_ranking_rs():
    st.title("Ranking + Relative Strength")
    st.caption(
        "Ranqueia ativos por força relativa vs benchmark, retorno, momentum de 21 dias, "
        "tendência e volatilidade."
    )

    with st.expander("Para que serve esse rank e como ler o Score RS"):
        st.markdown(
            """
**Para que serve:** estreitar o campo de visão. Em vez de olhar 500 papéis, esta aba
ordena o universo escolhido pela força relativa recente e entrega os líderes — o ponto
de partida para você analisar um a um nas outras abas (Pullback Scanner para procurar
entrada, BB Breakout para ver extensão, Stock Analysis para o gráfico).

**Como o Score RS é montado:** cada métrica vira um percentil dentro do universo
filtrado, e as cinco entram com pesos fixos:

| Peso | Componente | O que mede |
|:---:|---|---|
| 35% | RS vs Benchmark | retorno do papel **menos** o do benchmark no período |
| 25% | Retorno | retorno absoluto no período |
| 20% | Momentum 21d | variação dos últimos 21 pregões |
| 10% | Trend Score | 0, 1 ou 2: preço > MM20, e MM20 > MM50 |
| 10% | Volatilidade | **invertida**: quanto menor a vol, mais pontos |

**Como interpretar:**

- **É um percentil, não uma nota absoluta.** Score 90 significa "se comportou melhor que
  90% dos outros da lista" — e só isso. Em mercado de queda, o primeiro colocado pode
  estar caindo menos que os demais e ainda assim caindo. Os cards "Líderes vs benchmark"
  e o regime do benchmark, logo abaixo, dão esse contexto.
- **A nota é relativa ao filtro atual.** Ao filtrar por setor, o ranking é recalculado
  só entre aqueles papéis: o primeiro colocado do pior setor continua sendo primeiro.
- **O período muda tudo.** Trocar de 1 mês para 1 ano reembaralha o ranking, porque
  altera a janela de todas as métricas menos o momentum de 21 dias.
- **É retrovisor.** 80% da nota é retorno passado, em três janelas. A premissa embutida
  é a de momentum — quem subiu tende a seguir subindo por um tempo —, que falha
  justamente nas viradas de ciclo e já coloca o papel na lista *depois* da alta.

**Não é sinal de compra.** Não há fundamento, valuation ou notícia no cálculo, nem
sugestão de entrada, alvo ou stop — só comportamento de preço passado.
            """
        )

    ranking_period_opts = {
        "1 mês": "1mo",
        "3 meses": "3mo",
        "6 meses": "6mo",
        "1 ano": "1y",
        "2 anos": "2y",
        "YTD": "ytd",
    }
    universe_map = get_scanner_universe_map()
    benchmark_options = {
        "S&P 500": {
            "SPY ETF": "SPY",
            "S&P 500 Index": "^GSPC",
        },
        "Nasdaq-100": {
            "QQQ ETF": "QQQ",
            "Nasdaq 100 Index": "^NDX",
        },
        "IBOV": {
            "BOVA11": "BOVA11.SA",
            "Ibovespa": "^BVSP",
        },
        "SMLL": {
            "SMAL11": "SMAL11.SA",
            "Ibovespa": "^BVSP",
        },
    }

    with st.container(border=True):
        col_u, col_p, col_b, col_n = st.columns([2, 2, 2, 1])
        with col_u:
            ranking_universe = st.selectbox(
                "Universo",
                list(universe_map.keys()),
                index=0,
                key="ranking_universe",
            )
        with col_p:
            ranking_period_label = st.selectbox(
                "Período",
                list(ranking_period_opts.keys()),
                index=2,
                key="ranking_period",
            )
        with col_b:
            ranking_benchmark_label = st.selectbox(
                "Benchmark",
                list(benchmark_options[ranking_universe].keys()),
                index=0,
                key=f"ranking_benchmark_{ranking_universe}",
            )
        with col_n:
            ranking_top_n = st.number_input(
                "Top N",
                min_value=10,
                max_value=100,
                value=25,
                step=5,
                key="ranking_top_n",
            )

        all_universe_rows = universe_map[ranking_universe]
        col_f1, col_f2, col_f3 = st.columns([2, 2, 3])
        with col_f1:
            ranking_sector = st.selectbox(
                "Filtrar por setor",
                ["Todos"] + sorted({row[3] for row in all_universe_rows}),
                key="ranking_sector",
            )
        with col_f2:
            ranking_regime_mode = st.selectbox(
                "Filtro de regime",
                REGIME_FILTER_OPTIONS,
                index=1,
                key="ranking_regime_mode",
            )
        with col_f3:
            ranking_search = st.text_input(
                "Buscar ticker ou empresa",
                placeholder="ex: AAPL, Petrobras...",
                key="ranking_search",
            )

    ranking_period = ranking_period_opts[ranking_period_label]
    ranking_benchmark = benchmark_options[ranking_universe][ranking_benchmark_label]
    yahoo_by_display = {row[1]: row[0] for row in all_universe_rows}

    filtered_rows = all_universe_rows
    if ranking_sector != "Todos":
        filtered_rows = tuple(row for row in filtered_rows if row[3] == ranking_sector)

    search_term = ranking_search.strip().lower()
    if search_term:
        filtered_rows = tuple(
            row for row in filtered_rows
            if search_term in row[1].lower() or search_term in row[2].lower()
        )

    if not filtered_rows:
        st.warning("Nenhum ativo corresponde aos filtros aplicados.")
        return

    full_download_list = tuple(dict.fromkeys([*(row[0] for row in all_universe_rows), ranking_benchmark]))
    with st.spinner(f"Calculando ranking de força relativa — {ranking_universe}..."):
        closes_rank, _ = fetch_universe_ohlcv(full_download_list, ranking_period)
        df_rank, failed_rank, benchmark_return = compute_relative_strength_from_closes(
            closes_rank,
            filtered_rows,
            ranking_benchmark,
        )
        if ranking_period in ("1y", "2y"):
            regime_snapshot = compute_regime_snapshot_from_closes(
                closes_rank, all_universe_rows, ranking_benchmark
            )
        else:
            regime_snapshot = build_regime_snapshot(all_universe_rows, ranking_benchmark)

    if df_rank.empty:
        st.error("Não foi possível montar o ranking com os filtros atuais.")
        return

    regime_df = pd.DataFrame.from_dict(regime_snapshot["ticker_map"], orient="index")
    if not regime_df.empty:
        regime_df.index.name = "Ticker"
        df_rank = df_rank.merge(regime_df, left_on="Ticker", right_index=True, how="left")

    for col in ["Market Regime", "Sector Regime", "Regime"]:
        if col not in df_rank.columns:
            df_rank[col] = "N/D"
        else:
            df_rank[col] = df_rank[col].fillna("N/D")

    df_rank = filter_by_regime(df_rank, "Regime", ranking_regime_mode).reset_index(drop=True)
    df_rank.index += 1
    market_label = regime_snapshot["market"].get("label", "N/D")

    if df_rank.empty:
        st.info(f"Nenhum ativo restou após aplicar o filtro de regime ({ranking_regime_mode}).")
        st.caption(f"Regime do benchmark {ranking_benchmark_label}: {market_label}")
        if failed_rank:
            failed_preview = ", ".join(failed_rank[:20])
            suffix = "..." if len(failed_rank) > 20 else ""
            st.warning(f"{len(failed_rank)} ativo(s) ficaram fora do ranking por falta de dados: {failed_preview}{suffix}")
        return

    def color_rank_value(v):
        if pd.isna(v):
            return ""
        return "color: #26a69a; font-weight: bold" if v >= 0 else "color: #ef5350; font-weight: bold"

    def color_regime(v):
        return {
            "Favorável": "color: #26a69a; font-weight: bold",
            "Neutro": "color: #ffb74d; font-weight: bold",
            "Fraco": "color: #ef5350; font-weight: bold",
        }.get(v, "")

    leaders = int((df_rank["RS vs Benchmark (%)"] > 0).sum())
    avg_rs_top10 = df_rank.head(min(10, len(df_rank)))["RS vs Benchmark (%)"].mean()
    avg_score_top10 = df_rank.head(min(10, len(df_rank)))["Score RS"].mean()
    favorable_count = int((df_rank["Regime"] == "Favorável").sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Ativos no ranking", len(df_rank), border=True)
    m2.metric(
        f"Retorno do {ranking_benchmark_label}",
        f"{benchmark_return:+.2f}%" if pd.notna(benchmark_return) else "N/D",
        border=True,
    )
    m3.metric("Líderes vs benchmark", f"{leaders}/{len(df_rank)}", border=True)
    m4.metric("Score médio Top 10", f"{avg_score_top10:.1f}" if pd.notna(avg_score_top10) else "N/D", border=True)
    m5.metric(
        f"Regime ({ranking_benchmark_label})",
        market_label,
        f"{favorable_count} favorável(is)",
        delta_color="off",
        border=True,
    )

    chart_cols = st.columns([3, 2])
    top_df = df_rank.head(min(int(ranking_top_n), len(df_rank))).copy()

    with chart_cols[0]:
        bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in top_df["RS vs Benchmark (%)"]]
        fig_rank_bar = go.Figure(go.Bar(
            x=top_df["Ticker"],
            y=top_df["RS vs Benchmark (%)"],
            marker_color=bar_colors,
            text=top_df["RS vs Benchmark (%)"].map(lambda v: f"{v:+.1f}%"),
            textposition="outside",
            customdata=top_df[["Empresa", "Retorno (%)", "Score RS"]],
            hovertemplate=(
                "<b>%{x}</b><br>%{customdata[0]}"
                "<br>RS: %{y:+.2f}%"
                "<br>Retorno: %{customdata[1]:+.2f}%"
                "<br>Score: %{customdata[2]:.1f}<extra></extra>"
            ),
        ))
        apply_dark_chart_layout(
            fig_rank_bar,
            title=f"Top {len(top_df)} por Força Relativa",
            xaxis_title="Ticker",
            yaxis_title="RS vs Benchmark (%)",
            height=420,
        )
        fig_rank_bar.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1)
        st.plotly_chart(fig_rank_bar, width="stretch")

    with chart_cols[1]:
        scatter_text = [ticker if i < min(12, len(df_rank)) else "" for i, ticker in enumerate(df_rank["Ticker"])]
        fig_scatter = go.Figure(go.Scatter(
            x=df_rank["Volatilidade Anualizada (%)"],
            y=df_rank["RS vs Benchmark (%)"],
            mode="markers+text",
            text=scatter_text,
            textposition="top center",
            customdata=df_rank[["Ticker", "Empresa", "Retorno (%)", "Score RS", "Setor"]],
            marker=dict(
                size=np.clip(df_rank["Score RS"].fillna(0), 18, 42),
                color=df_rank["Score RS"],
                colorscale="RdYlGn",
                showscale=True,
                colorbar=dict(title="Score"),
                line=dict(color="rgba(255,255,255,0.25)", width=1),
                opacity=0.85,
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>%{customdata[1]}"
                "<br>Setor: %{customdata[4]}"
                "<br>RS: %{y:+.2f}%"
                "<br>Vol: %{x:.2f}%"
                "<br>Retorno: %{customdata[2]:+.2f}%"
                "<br>Score: %{customdata[3]:.1f}<extra></extra>"
            ),
        ))
        apply_dark_chart_layout(
            fig_scatter,
            title="RS vs Volatilidade",
            xaxis_title="Volatilidade anualizada (%)",
            yaxis_title="RS vs Benchmark (%)",
            height=420,
        )
        fig_scatter.add_hline(y=0, line_color="rgba(255,255,255,0.25)", line_width=1)
        st.plotly_chart(fig_scatter, width="stretch")

    avg_rs_text = f"{avg_rs_top10:+.2f}%" if pd.notna(avg_rs_top10) else "N/D"
    cap_col, dl_col = st.columns([5, 1])
    with cap_col:
        st.caption(
            f"Média de RS do Top 10: {avg_rs_text} · "
            "Score RS = 35% força relativa + 25% retorno + 20% momentum 21d + "
            "10% tendência + 10% volatilidade invertida. Clique em uma linha para abrir o ativo."
        )
    display_cols = [
        "Ticker",
        "Empresa",
        "Setor",
        "Regime",
        "Sector Regime",
        "Preço",
        "Retorno (%)",
        "RS vs Benchmark (%)",
        "Momentum 21d (%)",
        "Volatilidade Anualizada (%)",
        "Dist. da máxima (%)",
        "Trend Score",
        "Score RS",
    ]
    with dl_col:
        render_csv_download(
            df_rank[display_cols],
            filename=f"ranking_rs_{ranking_universe.lower().replace(' ', '_')}.csv",
            key="csv_ranking_rs",
        )

    rank_col_cfg = {
        "Score RS": st.column_config.ProgressColumn("Score RS", min_value=0, max_value=100, format="%.1f"),
    }

    def style_rank_df(frame):
        return (
            frame[display_cols].style
                .format({
                    "Preço": "{:.2f}",
                    "Retorno (%)": "{:+.2f}%",
                    "RS vs Benchmark (%)": "{:+.2f}%",
                    "Momentum 21d (%)": "{:+.2f}%",
                    "Volatilidade Anualizada (%)": "{:.2f}%",
                    "Dist. da máxima (%)": "{:+.2f}%",
                }, na_rep="—")
                .map(color_rank_value, subset=[
                    "Retorno (%)",
                    "RS vs Benchmark (%)",
                    "Momentum 21d (%)",
                    "Dist. da máxima (%)",
                ])
                .map(color_regime, subset=["Regime", "Sector Regime"])
        )

    event_rank = st.dataframe(
        style_rank_df(top_df),
        width="stretch",
        height=520,
        column_config=rank_col_cfg,
        on_select="rerun",
        selection_mode="single-row",
        key="df_ranking_top",
    )
    sel_rank_rows = event_rank.selection.rows if event_rank and event_rank.selection else []
    if sel_rank_rows:
        sel = top_df.iloc[sel_rank_rows[0]]
        render_ticker_action_bar(
            yahoo_by_display.get(sel["Ticker"], sel["Ticker"]),
            label=sel["Empresa"],
            key_prefix="rank",
        )

    with st.expander("Ver ranking completo"):
        st.dataframe(style_rank_df(df_rank), width="stretch", height=700, column_config=rank_col_cfg)

    if failed_rank:
        failed_preview = ", ".join(failed_rank[:20])
        suffix = "..." if len(failed_rank) > 20 else ""
        st.warning(f"{len(failed_rank)} ativo(s) ficaram fora do ranking por falta de dados: {failed_preview}{suffix}")


# ── Página 6 — Pullback Scanner ──────────────────────────────────────────────
def page_pullback_scanner():
    st.title("Pullback Scanner")
    st.caption(
        "Procura ativos em tendência de alta que recuaram de forma controlada para a MM20/MM50, "
        "com RSI saudável e volatilidade limitada."
    )

    with st.expander("Para que serve esse scanner e como ler o Score Pullback"):
        st.markdown(
            """
**Para que serve:** achar quem está em tendência de alta e deu uma pausa perto da média,
em vez de perseguir o papel que acabou de disparar. É o complemento do Ranking + RS:
lá a pergunta é "quem está liderando", aqui é "quem está liderando **e** recuou".

**Diferença importante para o Ranking + RS:** aquele ordena o universo inteiro, e sempre
tem um primeiro colocado. Este aqui é um **filtro** — o papel precisa passar em cinco
testes ao mesmo tempo, e quem não passa simplesmente não aparece. Lista curta ou vazia
é informação, não falha: em correção ampla, quase nada satisfaz o filtro de tendência.

**Os cinco testes** (os valores entre parênteses são os padrões, ajustáveis acima):

| Teste | Critério |
|---|---|
| Tendência de alta | preço > MM200, com MM20 > MM50 > MM200, e as últimas 20 barras acima das 20 anteriores |
| Perto do alvo | distância da MM20 entre −2% e o máximo (5%) — pode estar um pouco abaixo da média |
| RSI saudável | RSI(14) na faixa (38 a 62): nem sobrevendido, nem esticado |
| Volatilidade | vol anualizada de 20 dias dentro do teto (45%) |
| Recuo controlado | retorno de 5 dias ≤ +2,5% — barra quem já disparou de novo |

Exige 220 pregões de histórico, por causa da MM200 — papel recém-listado fica de fora.

**Como o Score Pullback é montado:** começa em 100 e ajusta, **só entre os aprovados**:

- −5 por ponto percentual de distância da média alvo (colado na média pontua mais)
- −0,7 por ponto de volatilidade acima de 20%
- −1,2 por ponto de RSI acima de 55
- **+2** por ponto percentual de queda nos últimos 5 dias
- **+6** × volume relativo acima da média de 20 dias (limitado a 1,5×)

Repare no que os dois bônus significam: o score **prefere o recuo mais fundo e mais
recente**, desde que ainda dentro dos limites. É uma escolha de projeto, não uma verdade
de mercado — e ela empurra o topo da lista para os casos mais próximos da borda.

**O que ele não sabe:** por que o papel caiu. Resultado ruim, notícia, setor inteiro
derretendo — tudo isso chega aqui como "recuo controlado". No dia em que acontecem, um
pullback e o início de uma reversão são idênticos no gráfico; a diferença só aparece
depois. Os filtros de tendência reduzem esse risco, não o eliminam.

**Não é sinal de compra:** não há fundamento nem notícia no cálculo, e o scanner não
define entrada, stop nem alvo.
            """
        )

    pullback_universe_map = get_scanner_universe_map()

    with st.container(border=True):
        col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns([2, 1, 1, 1, 1])
        with col_p1:
            pullback_universe = st.selectbox(
                "Universo",
                list(pullback_universe_map.keys()),
                index=0,
                key="pullback_universe",
            )
        with col_p2:
            pullback_target = st.selectbox(
                "Alvo do recuo",
                ["MM20", "MM50"],
                index=0,
                key="pullback_target",
            )
        with col_p3:
            pullback_max_distance = st.number_input(
                "Dist. máx. alvo (%)",
                min_value=1.0,
                max_value=15.0,
                value=5.0,
                step=1.0,
                key="pullback_max_distance",
            )
        with col_p4:
            pullback_min_rsi = st.number_input(
                "RSI mín.",
                min_value=20,
                max_value=60,
                value=38,
                step=1,
                key="pullback_min_rsi",
            )
        with col_p5:
            pullback_max_rsi = st.number_input(
                "RSI máx.",
                min_value=45,
                max_value=80,
                value=62,
                step=1,
                key="pullback_max_rsi",
            )

        all_pullback_rows = pullback_universe_map[pullback_universe]
        col_pf1, col_pf2, col_pf3, col_pf4, col_pf5 = st.columns([2, 1.5, 1, 1, 2.5])
        with col_pf1:
            pullback_sector = st.selectbox(
                "Filtrar por setor",
                ["Todos"] + sorted({row[3] for row in all_pullback_rows}),
                key="pullback_sector",
            )
        with col_pf2:
            pullback_regime_mode = st.selectbox(
                "Filtro de regime",
                REGIME_FILTER_OPTIONS,
                index=1,
                key="pullback_regime_mode",
            )
        with col_pf3:
            pullback_max_vol = st.number_input(
                "Vol máx. 20d (%)",
                min_value=10.0,
                max_value=120.0,
                value=45.0,
                step=5.0,
                key="pullback_max_vol",
            )
        with col_pf4:
            pullback_top_n = st.number_input(
                "Top N",
                min_value=10,
                max_value=100,
                value=30,
                step=5,
                key="pullback_top_n",
            )
        with col_pf5:
            pullback_search = st.text_input(
                "Buscar ticker ou empresa",
                placeholder="ex: MSFT, Petrobras...",
                key="pullback_search",
            )

    if pullback_min_rsi >= pullback_max_rsi:
        st.warning("O RSI mínimo precisa ser menor que o RSI máximo.")
        return

    yahoo_by_display = {row[1]: row[0] for row in all_pullback_rows}
    filtered_pullback_rows = all_pullback_rows
    if pullback_sector != "Todos":
        filtered_pullback_rows = tuple(row for row in filtered_pullback_rows if row[3] == pullback_sector)

    pullback_search_term = pullback_search.strip().lower()
    if pullback_search_term:
        filtered_pullback_rows = tuple(
            row for row in filtered_pullback_rows
            if pullback_search_term in row[1].lower() or pullback_search_term in row[2].lower()
        )

    if not filtered_pullback_rows:
        st.warning("Nenhum ativo corresponde aos filtros aplicados.")
        return

    pullback_benchmark = infer_default_benchmark([row[0] for row in all_pullback_rows])
    with st.spinner(f"Escaneando pullbacks — {pullback_universe}..."):
        pullback_base_df, failed_all, pullback_regime = fetch_pullback_base_data(
            all_pullback_rows,
            pullback_benchmark,
        )

    selected_display_tickers = {row[1] for row in filtered_pullback_rows}
    failed_pullback = [t for t in failed_all if t in selected_display_tickers]
    df_pullback = filter_pullback_candidates(
        pullback_base_df,
        selected_display_tickers,
        pullback_target,
        float(pullback_max_distance),
        int(pullback_min_rsi),
        int(pullback_max_rsi),
        float(pullback_max_vol),
    )
    market_label = pullback_regime["market"].get("label", "N/D")

    if df_pullback.empty:
        st.info(
            "Nenhum ativo passou pelos critérios atuais. Tente ampliar a distância do alvo, "
            "abrir a faixa de RSI ou aumentar a volatilidade máxima."
        )
        if failed_pullback:
            failed_preview = ", ".join(failed_pullback[:20])
            suffix = "..." if len(failed_pullback) > 20 else ""
            st.warning(
                f"{len(failed_pullback)} ativo(s) ficaram fora do scanner por falta de histórico suficiente: "
                f"{failed_preview}{suffix}"
            )
        return

    df_pullback = filter_by_regime(df_pullback, "Regime", pullback_regime_mode).reset_index(drop=True)
    df_pullback.index += 1

    if df_pullback.empty:
        st.info(f"Nenhum pullback restou após aplicar o filtro de regime ({pullback_regime_mode}).")
        st.caption(f"Regime do benchmark {pullback_benchmark}: {market_label}")
        if failed_pullback:
            failed_preview = ", ".join(failed_pullback[:20])
            suffix = "..." if len(failed_pullback) > 20 else ""
            st.warning(
                f"{len(failed_pullback)} ativo(s) ficaram fora do scanner por falta de histórico suficiente: "
                f"{failed_preview}{suffix}"
            )
        return

    def color_pullback_value(v):
        if pd.isna(v):
            return ""
        return "color: #26a69a; font-weight: bold" if v >= 0 else "color: #ef5350; font-weight: bold"

    def color_pullback_regime(v):
        return {
            "Favorável": "color: #26a69a; font-weight: bold",
            "Neutro": "color: #ffb74d; font-weight: bold",
            "Fraco": "color: #ef5350; font-weight: bold",
        }.get(v, "")

    top_pullback = df_pullback.head(min(int(pullback_top_n), len(df_pullback))).copy()
    target_col = f"Dist. {pullback_target} (%)"
    avg_target_dist = top_pullback[target_col].mean()
    avg_rsi = top_pullback["RSI 14"].mean()
    avg_ret_5d = top_pullback["Retorno 5d (%)"].mean()
    favorable_pb = int((df_pullback["Regime"] == "Favorável").sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Candidatos", len(df_pullback), border=True)
    m2.metric(f"Dist. média {pullback_target}", f"{avg_target_dist:+.2f}%" if pd.notna(avg_target_dist) else "N/D", border=True)
    m3.metric("RSI médio", f"{avg_rsi:.1f}" if pd.notna(avg_rsi) else "N/D", border=True)
    m4.metric("Retorno médio 5d", f"{avg_ret_5d:+.2f}%" if pd.notna(avg_ret_5d) else "N/D", border=True)
    m5.metric(
        f"Regime ({pullback_benchmark})",
        market_label,
        f"{favorable_pb} favorável(is)",
        delta_color="off",
        border=True,
    )

    chart_cols = st.columns([3, 2])

    with chart_cols[0]:
        fig_pullback_bar = go.Figure(go.Bar(
            x=top_pullback["Ticker"],
            y=top_pullback["Score Pullback"],
            marker_color="#26a69a",
            text=top_pullback["Score Pullback"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
            customdata=top_pullback[["Empresa", target_col, "RSI 14", "Retorno 5d (%)"]],
            hovertemplate=(
                "<b>%{x}</b><br>%{customdata[0]}"
                "<br>Score: %{y:.1f}"
                f"<br>Dist. {pullback_target}: " + "%{customdata[1]:+.2f}%"
                "<br>RSI: %{customdata[2]:.1f}"
                "<br>Ret. 5d: %{customdata[3]:+.2f}%<extra></extra>"
            ),
        ))
        apply_dark_chart_layout(
            fig_pullback_bar,
            title=f"Top {len(top_pullback)} por Score de Pullback",
            xaxis_title="Ticker",
            yaxis_title="Score Pullback",
            height=420,
        )
        st.plotly_chart(fig_pullback_bar, width="stretch")

    with chart_cols[1]:
        fig_pullback_scatter = go.Figure(go.Scatter(
            x=top_pullback[target_col],
            y=top_pullback["RSI 14"],
            mode="markers+text",
            text=top_pullback["Ticker"],
            textposition="top center",
            customdata=top_pullback[["Empresa", "Retorno 5d (%)", "Volatilidade 20d (%)", "Score Pullback"]],
            marker=dict(
                size=np.clip(top_pullback["Score Pullback"].fillna(0) / 2.5, 14, 38),
                color=top_pullback["Retorno 5d (%)"],
                colorscale="RdYlGn",
                showscale=True,
                colorbar=dict(title="Ret. 5d"),
                line=dict(color="rgba(255,255,255,0.25)", width=1),
                opacity=0.85,
            ),
            hovertemplate=(
                "<b>%{text}</b><br>%{customdata[0]}"
                f"<br>Dist. {pullback_target}: " + "%{x:+.2f}%"
                "<br>RSI: %{y:.1f}"
                "<br>Ret. 5d: %{customdata[1]:+.2f}%"
                "<br>Vol. 20d: %{customdata[2]:.2f}%"
                "<br>Score: %{customdata[3]:.1f}<extra></extra>"
            ),
        ))
        apply_dark_chart_layout(
            fig_pullback_scatter,
            title=f"RSI vs Distância da {pullback_target}",
            xaxis_title=f"Distância da {pullback_target} (%)",
            yaxis_title="RSI 14",
            height=420,
        )
        fig_pullback_scatter.add_vline(x=0, line_color="rgba(255,255,255,0.25)", line_dash="dash")
        fig_pullback_scatter.add_hline(y=float(pullback_min_rsi), line_color="rgba(255,255,255,0.25)", line_dash="dash")
        fig_pullback_scatter.add_hline(y=float(pullback_max_rsi), line_color="rgba(255,255,255,0.25)", line_dash="dash")
        st.plotly_chart(fig_pullback_scatter, width="stretch")

    pullback_cols = [
        "Ticker",
        "Empresa",
        "Setor",
        "Regime",
        "Sector Regime",
        "Preço",
        "MM20",
        "MM50",
        "MM200",
        "Dist. MM20 (%)",
        "Dist. MM50 (%)",
        "Dist. Máx. 63d (%)",
        "Retorno 5d (%)",
        "RSI 14",
        "Volatilidade 20d (%)",
        "Volume Relativo",
        "Score Pullback",
    ]
    cap_col, dl_col = st.columns([5, 1])
    with cap_col:
        st.caption(
            f"Critérios ativos: preço > MM200, MM20 > MM50 > MM200, recuo perto da {pullback_target}, "
            f"RSI entre {int(pullback_min_rsi)} e {int(pullback_max_rsi)}, "
            f"volatilidade 20d <= {float(pullback_max_vol):.1f}%. Clique em uma linha para abrir o ativo."
        )
    with dl_col:
        render_csv_download(
            df_pullback[pullback_cols],
            filename=f"pullback_{pullback_universe.lower().replace(' ', '_')}.csv",
            key="csv_pullback",
        )

    max_pb_score = max(100.0, float(df_pullback["Score Pullback"].max()))
    pb_col_cfg = {
        "Score Pullback": st.column_config.ProgressColumn("Score Pullback", min_value=0, max_value=max_pb_score, format="%.1f"),
    }

    def style_pullback_df(frame):
        return (
            frame[pullback_cols].style
                .format({
                    "Preço": "{:.2f}",
                    "MM20": "{:.2f}",
                    "MM50": "{:.2f}",
                    "MM200": "{:.2f}",
                    "Dist. MM20 (%)": "{:+.2f}%",
                    "Dist. MM50 (%)": "{:+.2f}%",
                    "Dist. Máx. 63d (%)": "{:+.2f}%",
                    "Retorno 5d (%)": "{:+.2f}%",
                    "RSI 14": "{:.1f}",
                    "Volatilidade 20d (%)": "{:.2f}%",
                    "Volume Relativo": "{:.2f}x",
                }, na_rep="—")
                .map(color_pullback_value, subset=[
                    "Dist. MM20 (%)",
                    "Dist. MM50 (%)",
                    "Dist. Máx. 63d (%)",
                    "Retorno 5d (%)",
                ])
                .map(color_pullback_regime, subset=["Regime", "Sector Regime"])
        )

    event_pb = st.dataframe(
        style_pullback_df(top_pullback),
        width="stretch",
        height=520,
        column_config=pb_col_cfg,
        on_select="rerun",
        selection_mode="single-row",
        key="df_pullback_top",
    )
    sel_pb_rows = event_pb.selection.rows if event_pb and event_pb.selection else []
    if sel_pb_rows:
        sel = top_pullback.iloc[sel_pb_rows[0]]
        render_ticker_action_bar(
            yahoo_by_display.get(sel["Ticker"], sel["Ticker"]),
            label=sel["Empresa"],
            key_prefix="pb",
        )

    with st.expander("Ver scanner completo"):
        st.dataframe(style_pullback_df(df_pullback), width="stretch", height=700, column_config=pb_col_cfg)

    if failed_pullback:
        failed_preview = ", ".join(failed_pullback[:20])
        suffix = "..." if len(failed_pullback) > 20 else ""
        st.warning(
            f"{len(failed_pullback)} ativo(s) ficaram fora do scanner por falta de histórico suficiente: "
            f"{failed_preview}{suffix}"
        )


# ── Página 2 — Stock Statistics ──────────────────────────────────────────────
def page_stock_statistics():
    st.title("Stock Statistics")
    st.caption("Estatísticas históricas de retornos diários, comportamento pós-variação, sequências e simulação Buy the Dip.")

    default_ticker = st.session_state.get("selected_ticker", "PETR4.SA")
    if "ticker_stat" not in st.session_state:
        st.session_state["ticker_stat"] = default_ticker

    with st.container(border=True):
        ticker_stat = st.text_input("Ticker", key="ticker_stat").strip().upper()

    if not ticker_stat:
        st.info("Digite um ticker para analisar o histórico completo.")
        return

    st.session_state["selected_ticker"] = ticker_stat
    with st.spinner(f"Buscando histórico máximo de {ticker_stat}..."):
        df_stat = fetch_max_history(ticker_stat)

    if df_stat.empty:
        st.error(f"Nenhum dado encontrado para **{ticker_stat}**.")
        return

    ret = df_stat["Close"].pct_change().dropna() * 100
    if ret.empty:
        st.warning(f"Histórico insuficiente para calcular retornos de **{ticker_stat}**.")
        return

    total_dias = len(ret)
    data_inicio = df_stat.index[0].strftime("%d/%m/%Y")
    data_fim = df_stat.index[-1].strftime("%d/%m/%Y")
    st.caption(f"Período: {data_inicio} → {data_fim} · {total_dias} pregões")

    thresholds = [1, 2, 3, 4, 5]
    rows_pos, rows_neg = [], []
    for t in thresholds:
        dias_acima = (ret > t).sum()
        dias_abaixo = (ret < -t).sum()
        rows_pos.append({
            "Variação":               f"> +{t}%",
            "Dias":                   int(dias_acima),
            "% dos pregões":          dias_acima / total_dias * 100,
            "Freq. média (1 a cada)": f"{total_dias / dias_acima:.0f} dias" if dias_acima > 0 else "—",
        })
        rows_neg.append({
            "Variação":               f"< -{t}%",
            "Dias":                   int(dias_abaixo),
            "% dos pregões":          dias_abaixo / total_dias * 100,
            "Freq. média (1 a cada)": f"{total_dias / dias_abaixo:.0f} dias" if dias_abaixo > 0 else "—",
        })

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown("#### Altas")
        st.dataframe(
            pd.DataFrame(rows_pos).style
                .map(lambda _: "color: #26a69a; font-weight: bold", subset=["Variação"])
                .format({"% dos pregões": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )

    with col_neg:
        st.markdown("#### Baixas")
        st.dataframe(
            pd.DataFrame(rows_neg).style
                .map(lambda _: "color: #ef5350; font-weight: bold", subset=["Variação"])
                .format({"% dos pregões": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )

    def color_media(v):
        if pd.isna(v):
            return ""
        return "color: #26a69a" if v > 0 else ("color: #ef5350" if v < 0 else "")

    st.markdown("---")
    st.subheader("O que acontece depois de uma variação forte?")

    @st.fragment
    def render_forward_horizon_fragment():
        horizon_map = {"D+1": 1, "D+2": 2, "D+5": 5, "D+30": 30}
        selected_h = st.segmented_control(
            "Horizonte após a variação",
            list(horizon_map.keys()),
            default="D+1",
            required=True,
            key="stat_fwd_horizon",
        )
        days = horizon_map[selected_h]
        st.caption(f"Análise do retorno em {selected_h} após a ação variar acima/abaixo do limiar no dia de referência.")

        fwd_ret = ret.shift(-days)
        mean_col = f"Média {selected_h} (%)"
        pos_col = f"{selected_h} positivo (%)"
        neg_col = f"{selected_h} negativo (%)"
        rows_up, rows_down = [], []

        for t in thresholds:
            for mask, label, key, container in [
                (ret > t,  f"+{t}%", "Alta no dia (>)", rows_up),
                (ret < -t, f"-{t}%", "Queda no dia (<)", rows_down),
            ]:
                seguintes = fwd_ret[mask].dropna()
                n = len(seguintes)
                if n == 0:
                    continue
                container.append({
                    key:           label,
                    "Ocorrências": n,
                    mean_col:      round(float(seguintes.mean()), 3),
                    pos_col:       round(float((seguintes > 0).sum() / n * 100), 1),
                    neg_col:       round(float((seguintes < 0).sum() / n * 100), 1),
                })

        col_up, col_down = st.columns(2)
        for col_container, heading, rows_data in [
            (col_up, "#### Após alta", rows_up),
            (col_down, "#### Após queda", rows_down),
        ]:
            with col_container:
                st.markdown(heading)
                if not rows_data:
                    st.info("Sem ocorrências suficientes para esse critério.")
                else:
                    st.dataframe(
                        pd.DataFrame(rows_data).style
                            .map(color_media, subset=[mean_col])
                            .format({
                                mean_col: "{:+.3f}%",
                                pos_col: "{:.1f}%",
                                neg_col: "{:.1f}%",
                            }),
                        width="stretch",
                        hide_index=True,
                    )

    render_forward_horizon_fragment()

    # ── Maiores sequências de alta e baixa ───────────────────────────
    st.markdown("---")
    st.subheader("Maiores sequências consecutivas")

    def calc_streaks(series, up=True):
        """Retorna lista de (tamanho, data_inicio, data_fim) das sequências."""
        condition = series > 0 if up else series < 0
        streaks = []
        start = None
        count = 0
        for date, val in condition.items():
            if val:
                if count == 0:
                    start = date
                count += 1
            else:
                if count > 0:
                    streaks.append((count, start, date - pd.tseries.offsets.BDay(1)))
                count = 0
                start = None
        if count > 0:
            streaks.append((count, start, series.index[-1]))
        return sorted(streaks, key=lambda x: x[0], reverse=True)

    top_n_streaks = 10
    streaks_alta = calc_streaks(ret, up=True)[:top_n_streaks]
    streaks_baixa = calc_streaks(ret, up=False)[:top_n_streaks]

    def fmt_streak(streaks, label_col):
        return pd.DataFrame([{
            label_col:     i + 1,
            "Dias":        s[0],
            "Início":      s[1].date(),
            "Fim":         s[2].date(),
            "Ret. acum. (%)": round(
                float((ret.loc[s[1]:s[2]] / 100 + 1).prod() * 100 - 100), 2
            ),
        } for i, s in enumerate(streaks)])

    streak_date_cfg = {
        "Início": st.column_config.DateColumn("Início", format="DD/MM/YYYY"),
        "Fim": st.column_config.DateColumn("Fim", format="DD/MM/YYYY"),
    }

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("#### Maiores sequências de alta")
        df_s_alta = fmt_streak(streaks_alta, "Rank")
        if df_s_alta.empty:
            st.info("Sem sequências de alta no histórico.")
        else:
            st.dataframe(
                df_s_alta.style
                    .map(lambda _: "color: #26a69a; font-weight: bold", subset=["Dias"])
                    .format({"Ret. acum. (%)": "{:+.2f}%"}),
                width="stretch",
                hide_index=True,
                column_config=streak_date_cfg,
            )

    with col_s2:
        st.markdown("#### Maiores sequências de baixa")
        df_s_baixa = fmt_streak(streaks_baixa, "Rank")
        if df_s_baixa.empty:
            st.info("Sem sequências de baixa no histórico.")
        else:
            st.dataframe(
                df_s_baixa.style
                    .map(lambda _: "color: #ef5350; font-weight: bold", subset=["Dias"])
                    .format({"Ret. acum. (%)": "{:+.2f}%"}),
                width="stretch",
                hide_index=True,
                column_config=streak_date_cfg,
            )

    # ── Buy the Dip ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Simulação: Buy the Dip")

    @st.fragment
    def render_buy_the_dip_fragment():
        dip_col1, dip_col2 = st.columns([1, 3])
        with dip_col1:
            dip_threshold = st.slider(
                "Queda mínima do topo (%)", min_value=10, max_value=50, value=20, step=5,
                key="dip_threshold",
            )
        with dip_col2:
            st.caption(
                f"Identifica todos os dias em que o preço estava ≥ {dip_threshold}% abaixo "
                f"da máxima histórica acumulada até aquele momento. "
                f"Cada evento é separado por um cooldown de 63 pregões para evitar duplicatas."
            )

        close = df_stat["Close"]
        rolling_max = close.expanding().max()
        drawdown = (close - rolling_max) / rolling_max * 100

        cooldown = 63
        dip_dates = []
        last_trigger = -cooldown
        for i, (date, dd) in enumerate(drawdown.items()):
            if dd <= -dip_threshold and (i - last_trigger) > cooldown:
                dip_dates.append(date)
                last_trigger = i

        horizons = {
            "3 meses":  63,
            "6 meses":  126,
            "12 meses": 252,
            "24 meses": 504,
            "36 meses": 756,
        }

        if not dip_dates:
            st.info(f"Nenhuma queda de -{dip_threshold}% encontrada no histórico de {ticker_stat}.")
            return

        dip_sym = currency_symbol_for_ticker(ticker_stat)
        entry_price_col = f"Preço entrada ({dip_sym})" if dip_sym else "Preço entrada"
        rows_dip = []
        for d in dip_dates:
            idx = close.index.get_loc(d)
            entry_price = float(close.iloc[idx])
            dd_val = float(drawdown.iloc[idx])
            row = {
                "Data do dip":   d.date(),
                entry_price_col: round(entry_price, 2),
                "Drawdown (%)":  round(dd_val, 1),
            }
            for label, days in horizons.items():
                future_idx = idx + days
                if future_idx < len(close):
                    future_price = float(close.iloc[future_idx])
                    ret_fwd = (future_price - entry_price) / entry_price * 100
                    row[label] = round(ret_fwd, 2)
                else:
                    row[label] = None
            rows_dip.append(row)

        df_dip = pd.DataFrame(rows_dip)
        horizon_cols = list(horizons.keys())

        def color_fwd(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return ""
            return "color: #26a69a; font-weight: bold" if v >= 0 else "color: #ef5350; font-weight: bold"

        st.markdown(f"**{len(dip_dates)} evento(s) encontrado(s)**")
        st.dataframe(
            df_dip.style
                .map(color_fwd, subset=horizon_cols)
                .format(
                    {
                        entry_price_col: "{:.2f}",
                        "Drawdown (%)": "{:.1f}%",
                        **{c: "{:+.2f}%" for c in horizon_cols},
                    },
                    na_rep="—",
                ),
            width="stretch",
            hide_index=True,
            column_config={"Data do dip": st.column_config.DateColumn("Data do dip", format="DD/MM/YYYY")},
        )

        st.markdown("#### Resumo por horizonte")
        summary_rows = []
        for label in horizon_cols:
            col_data = df_dip[label].dropna()
            if col_data.empty:
                continue
            summary_rows.append({
                "Horizonte":          label,
                "Eventos c/ dados":   len(col_data),
                "Média (%)":          round(float(col_data.mean()), 2),
                "Mediana (%)":        round(float(col_data.median()), 2),
                "% positivos":        round(float((col_data > 0).sum() / len(col_data) * 100), 1),
                "% negativos":        round(float((col_data < 0).sum() / len(col_data) * 100), 1),
                "Melhor (%)":         round(float(col_data.max()), 2),
                "Pior (%)":           round(float(col_data.min()), 2),
            })

        if not summary_rows:
            st.info("Os eventos encontrados ainda não têm histórico futuro suficiente para os horizontes analisados.")
        else:
            df_summary = pd.DataFrame(summary_rows)
            st.dataframe(
                df_summary.style
                    .map(color_fwd, subset=["Média (%)", "Mediana (%)"])
                    .format({
                        "Média (%)":   "{:+.2f}%",
                        "Mediana (%)": "{:+.2f}%",
                        "% positivos": "{:.1f}%",
                        "% negativos": "{:.1f}%",
                        "Melhor (%)":  "{:+.2f}%",
                        "Pior (%)":    "{:+.2f}%",
                    }),
                width="stretch",
                hide_index=True,
            )

    render_buy_the_dip_fragment()


# ── Página 7 — BB Breakout Scanner (Radar) ───────────────────────────────────
@st.cache_data(ttl=300)
def fetch_radar_data(tickers, period, bb_window, benchmark_ticker):
    import datetime
    current_year = datetime.date.today().year
    ytd_start = f"{current_year}-01-01"

    raw = yf.download(
        " ".join(tickers),
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    raw_ytd = yf.download(
        " ".join(tickers),
        start=ytd_start,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if raw.empty or "Close" not in raw:
        return []

    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    closes_ytd = (
        raw_ytd["Close"]
        if (not raw_ytd.empty and isinstance(raw_ytd.columns, pd.MultiIndex))
        else (raw_ytd[["Close"]].rename(columns={"Close": tickers[0]}) if not raw_ytd.empty and "Close" in raw_ytd else pd.DataFrame())
    )
    regime_snapshot = build_regime_snapshot(
        tuple((ticker, ticker, ticker, "Radar", np.nan) for ticker in tickers),
        benchmark_ticker,
    )

    results = []
    for ticker in tickers:
        if ticker not in closes.columns:
            continue
        s = closes[ticker].dropna()
        if len(s) < max(bb_window, 2):
            continue
        sma = s.rolling(bb_window).mean()
        std = s.rolling(bb_window).std()
        up2 = sma + 2 * std
        lo2 = sma - 2 * std
        up3 = sma + 3 * std
        lo3 = sma - 3 * std

        price = s.iloc[-1]
        sma_val = sma.iloc[-1]
        up2_val = up2.iloc[-1]
        lo2_val = lo2.iloc[-1]
        up3_val = up3.iloc[-1]
        lo3_val = lo3.iloc[-1]
        chg = (s.iloc[-1] - s.iloc[-2]) / s.iloc[-2] * 100

        ytd_chg = float("nan")
        if ticker in closes_ytd.columns:
            s_ytd = closes_ytd[ticker].dropna()
            if len(s_ytd) >= 2:
                ytd_chg = (float(s_ytd.iloc[-1]) - float(s_ytd.iloc[0])) / float(s_ytd.iloc[0]) * 100

        broke_up3 = price > up3_val
        broke_up2 = price > up2_val and not broke_up3
        broke_lo3 = price < lo3_val
        broke_lo2 = price < lo2_val and not broke_lo3

        if broke_up3:
            status = "🔴 Acima BB 3σ"
            status_order = 0
        elif broke_up2:
            status = "🟠 Acima BB 2σ"
            status_order = 1
        elif broke_lo3:
            status = "🟣 Abaixo BB 3σ"
            status_order = 2
        elif broke_lo2:
            status = "🔵 Abaixo BB 2σ"
            status_order = 3
        else:
            status = "✅ Dentro das bandas"
            status_order = 4

        daily_ret = s.pct_change().dropna()
        vol_ann = round(float(daily_ret.std() * np.sqrt(252) * 100), 2)
        ret_period = round(float((s.iloc[-1] - s.iloc[0]) / s.iloc[0] * 100), 2)

        results.append({
            "Nome":          RADAR_COMPANY_NAMES.get(ticker, ticker),
            "Ticker":        ticker,
            "Preço":         round(float(price), 2),
            "Var. dia (%)":  round(float(chg), 2),
            "Var. YTD (%)":  round(ytd_chg, 2) if not pd.isna(ytd_chg) else None,
            "Retorno (%)":   ret_period,
            "Volatilidade (%)": vol_ann,
            "SMA":           round(float(sma_val), 2),
            "BB 2σ sup":     round(float(up2_val), 2),
            "BB 2σ inf":     round(float(lo2_val), 2),
            "BB 3σ sup":     round(float(up3_val), 2),
            "BB 3σ inf":     round(float(lo3_val), 2),
            "Regime":        regime_snapshot["ticker_map"].get(ticker, {}).get("Regime", "N/D"),
            "Status":        status,
            "_order":        status_order,
        })

    return sorted(results, key=lambda x: x["_order"])


def page_bb_breakout():
    st.title("Radar — Bollinger Band Breakout Scanner")
    st.caption("Monitora rompimentos de 2σ e 3σ das Bandas de Bollinger nos grupos temáticos.")

    all_group_names = list(RADAR_GROUPS.keys())
    with st.container(border=True):
        col_r1, col_r2, col_r3 = st.columns([1, 1, 1])
        with col_r1:
            radar_bb_window = st.number_input("Janela BB (dias)", min_value=5, max_value=100, value=20, key="radar_bb")
        with col_r2:
            radar_period = st.selectbox("Período de dados", ["3mo", "6mo", "1y"], index=1, key="radar_period")
        with col_r3:
            radar_regime_mode = st.selectbox(
                "Filtro de regime",
                REGIME_FILTER_OPTIONS,
                index=0,
                key="radar_regime_mode",
            )

        col_f1, col_f2, col_f3 = st.columns([3, 2, 1.5])
        with col_f1:
            selected_groups = st.multiselect(
                "Filtrar grupos (vazio = todos)",
                all_group_names,
                default=[],
                key="radar_selected_groups",
            )
        with col_f2:
            radar_search = st.text_input(
                "Buscar ticker ou empresa",
                placeholder="ex: NVDA, PETR4...",
                key="radar_search",
            ).strip().lower()
        with col_f3:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            only_alerts = st.toggle("Somente com alertas", value=False, key="radar_only_alerts")

    def color_status(v):
        if "3σ" in v:
            return "font-weight: bold; color: #e040fb" if "Abaixo" in v else "font-weight: bold; color: #ef5350"
        if "2σ" in v:
            return "font-weight: bold; color: #29b6f6" if "Abaixo" in v else "font-weight: bold; color: #f0a500"
        return "color: #26a69a"

    def color_chg(v):
        if pd.isna(v):
            return ""
        return "color: #26a69a" if v >= 0 else "color: #ef5350"

    def color_radar_regime(v):
        return {
            "Favorável": "color: #26a69a; font-weight: bold",
            "Neutro": "color: #ffb74d; font-weight: bold",
            "Fraco": "color: #ef5350; font-weight: bold",
        }.get(v, "")

    groups_to_scan = selected_groups if selected_groups else all_group_names
    group_payloads = []
    all_alerts = []
    total_assets = 0

    with st.spinner(f"Atualizando radar ({len(groups_to_scan)} grupo(s))..."):
        for group_name in groups_to_scan:
            group_tickers = RADAR_GROUPS[group_name]
            raw_group_results = fetch_radar_data(
                group_tickers,
                radar_period,
                radar_bb_window,
                infer_default_benchmark(group_tickers),
            )
            if not raw_group_results:
                group_payloads.append((group_name, "error", []))
                continue

            filtered_recs = filter_by_regime(
                pd.DataFrame(raw_group_results), "Regime", radar_regime_mode
            ).to_dict("records")

            if radar_search:
                filtered_recs = [
                    r for r in filtered_recs
                    if radar_search in r["Ticker"].lower() or radar_search in r["Nome"].lower()
                ]

            alerts = [r for r in filtered_recs if r["_order"] < 4]
            if only_alerts and not alerts:
                continue

            total_assets += len(filtered_recs)
            for r in alerts:
                all_alerts.append({"Grupo": group_name, **r})
            group_payloads.append((group_name, "ok" if filtered_recs else "empty", filtered_recs))

    # Resumo consolidado no topo
    k1, k2, k3 = st.columns(3)
    k1.metric("Grupos exibidos", len(group_payloads), border=True)
    k2.metric("Ativos monitorados", total_assets, border=True)
    k3.metric("Alertas BB (2σ / 3σ)", len(all_alerts), border=True)

    if all_alerts:
        with st.expander(f"Resumo de alertas rompidos ({len(all_alerts)})", expanded=True):
            df_all_alerts = pd.DataFrame([
                {k: v for k, v in r.items() if k != "_order"}
                for r in sorted(all_alerts, key=lambda x: x["_order"])
            ])
            alert_cols = ["Grupo", "Nome", "Ticker", "Status", "Regime", "Preço", "Var. dia (%)", "Var. YTD (%)", "Retorno (%)"]
            ev_alert = st.dataframe(
                df_all_alerts[alert_cols].style
                    .format({c: "{:.2f}" for c in ["Preço", "Var. dia (%)", "Var. YTD (%)", "Retorno (%)"]}, na_rep="—")
                    .map(color_status, subset=["Status"])
                    .map(color_chg, subset=["Var. dia (%)", "Var. YTD (%)"])
                    .map(color_radar_regime, subset=["Regime"]),
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="df_radar_all_alerts",
            )
            sel_alert = ev_alert.selection.rows if ev_alert and ev_alert.selection else []
            if sel_alert:
                row_sel = df_all_alerts.iloc[sel_alert[0]]
                render_ticker_action_bar(row_sel["Ticker"], label=row_sel["Nome"], key_prefix="radar_alert")
    else:
        st.success("Nenhum ativo rompeu as bandas de Bollinger com os filtros atuais.")

    st.markdown("---")
    expand_charts_by_default = len(group_payloads) <= 3

    for group_name, state, group_results in group_payloads:
        st.markdown(f"### {group_name}")
        if state == "error":
            st.error(f"Nenhum dado encontrado para {group_name}.")
        elif state == "empty":
            st.info(f"Nenhum ativo de {group_name} corresponde aos filtros ativos ({radar_regime_mode}).")
        else:
            alerts = [r for r in group_results if r["_order"] < 4]
            if alerts:
                alert_cols = st.columns(min(len(alerts), 4))
                for i, r in enumerate(alerts):
                    with alert_cols[i % 4]:
                        st.metric(
                            label=f"{r['Status']}  —  {r['Ticker']}",
                            value=format_price(r["Preço"], r["Ticker"]),
                            delta=f"{r['Var. dia (%)']:+.2f}%",
                            border=True,
                        )
            else:
                st.caption("Nenhum ativo rompeu as bandas de Bollinger no último pregão.")

            df_radar = pd.DataFrame([{k: v for k, v in r.items() if k != "_order"} for r in group_results])
            numeric_cols = [c for c in df_radar.columns if df_radar[c].dtype in ("float64", "int64")]
            st.dataframe(
                df_radar.style
                    .format({c: "{:.2f}" for c in numeric_cols}, na_rep="—")
                    .map(color_status, subset=["Status"])
                    .map(color_chg, subset=["Var. dia (%)", "Var. YTD (%)"])
                    .map(color_radar_regime, subset=["Regime"]),
                width="stretch",
                hide_index=True,
            )

            rr_df = df_radar[["Ticker", "Retorno (%)", "Volatilidade (%)"]].dropna()
            if not rr_df.empty:
                with st.expander(f"Gráfico Risco vs Retorno — {group_name}", expanded=expand_charts_by_default):
                    colors_rr = ["#26a69a" if v >= 0 else "#ef5350" for v in rr_df["Retorno (%)"]]
                    fig_rr = go.Figure()
                    fig_rr.add_trace(go.Scatter(
                        x=rr_df["Retorno (%)"],
                        y=rr_df["Volatilidade (%)"],
                        mode="markers+text",
                        text=rr_df["Ticker"],
                        textposition="top center",
                        textfont=dict(size=11),
                        marker=dict(color=colors_rr, size=10, line=dict(color="white", width=0.5)),
                        hovertemplate="<b>%{text}</b><br>Retorno: %{x:.2f}%<br>Volatilidade: %{y:.2f}%<extra></extra>",
                    ))
                    fig_rr.add_vline(x=0, line_color="rgba(255,255,255,0.2)", line_width=1)
                    apply_dark_chart_layout(
                        fig_rr,
                        title=f"Risco vs Retorno — {group_name} ({radar_period})",
                        xaxis_title="Retorno no período (%)",
                        yaxis_title="Volatilidade anualizada (%)",
                        height=380,
                    )
                    st.plotly_chart(fig_rr, width="stretch")

        st.markdown("---")

    st.caption(f"Atualizado a cada 5 min · BB({radar_bb_window}) · Período: {radar_period}")


# ── Página 8 — Neighbourhood ─────────────────────────────────────────────────
def page_neighbourhood():
    st.title("Neighbourhood")
    st.caption(
        "Resumo de participação e desempenho dos mesmos grupos monitorados no BB Breakout Scanner."
    )

    with st.container(border=True):
        col_np, col_dl = st.columns([4, 1])
        with col_np:
            neighbourhood_period_label = st.selectbox(
                "Período do compounding",
                ["3 meses", "6 meses", "1 ano"],
                index=2,
                key="neighbourhood_period",
            )
        neighbourhood_period = {
            "3 meses": "3mo",
            "6 meses": "6mo",
            "1 ano": "1y",
        }[neighbourhood_period_label]

    with st.spinner("Calculando participação dos setores..."):
        df_neighbourhood = fetch_neighbourhood_data(neighbourhood_period)

    if df_neighbourhood.empty:
        st.error("Não foi possível obter cotações para os grupos monitorados.")
        return

    with col_dl:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        render_csv_download(df_neighbourhood, filename=f"neighbourhood_{neighbourhood_period}.csv", key="csv_neighbourhood")

    total_listed = int(df_neighbourhood["Empresas listadas"].sum())
    total_with_data = int(df_neighbourhood["Com dados"].sum())
    total_advances = int(df_neighbourhood["Subindo"].sum())
    total_declines = int(df_neighbourhood["Caindo"].sum())
    overall_base_rate = total_advances / total_with_data * 100 if total_with_data else np.nan

    metric_cols = st.columns(5)
    metric_cols[0].metric("Setores", len(df_neighbourhood), border=True)
    metric_cols[1].metric("Empresas listadas", total_listed, border=True)
    metric_cols[2].metric("Subindo", total_advances, border=True)
    metric_cols[3].metric("Caindo", total_declines, border=True)
    metric_cols[4].metric(
        "Base rate geral",
        f"{overall_base_rate:.1f}%" if pd.notna(overall_base_rate) else "—",
        border=True,
    )

    def color_neighbourhood_metric(value):
        if pd.isna(value):
            return ""
        return "color: #26a69a; font-weight: bold" if value >= 0 else "color: #ef5350; font-weight: bold"

    st.dataframe(
        df_neighbourhood.style
            .format({"Compounding (%)": "{:+.2f}%"}, na_rep="—")
            .map(color_neighbourhood_metric, subset=["Compounding (%)"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Base rate de alta (%)": st.column_config.ProgressColumn(
                "Base rate de alta (%)", min_value=0, max_value=100, format="%.1f%%"
            ),
        },
    )
    st.caption(
        "Base rate é a proporção de empresas em alta no último pregão disponível. "
        "Compounding é o retorno acumulado de uma carteira igualmente ponderada do setor, "
        "com rebalanceamento diário, no período selecionado."
    )


# ── Página 9 — Múltiplos ─────────────────────────────────────────────────────
@st.cache_data(ttl=21600)
def fetch_multiples(tickers):
    from concurrent.futures import ThreadPoolExecutor

    fx_cache = {}

    def fx_rate(from_currency, to_currency):
        if from_currency == to_currency:
            return 1.0
        pair = f"{from_currency}{to_currency}=X"
        if pair not in fx_cache:
            try:
                fx_cache[pair] = float(yf.Ticker(pair).fast_info["last_price"])
            except Exception:
                fx_cache[pair] = None
        return fx_cache[pair]

    def market_cap_currency(source_info):
        currency = source_info.get("currency")
        return {"GBp": "GBP", "GBX": "GBP"}.get(currency, currency)

    def corrected_ev_ebitda(info, source_info, home_ticker, financial_currency):
        """EV/EBITDA com tudo na moeda do balanço: EV = valor de mercado convertido + dívida - caixa."""
        ebitda = info.get("ebitda")
        if not ebitda:
            return None, ""
        market_cap = source_info.get("marketCap")
        cap_currency = market_cap_currency(source_info)
        if not market_cap or not cap_currency:
            return None, ""
        rate = fx_rate(cap_currency, financial_currency)
        if rate is None:
            return None, ""
        enterprise_value = market_cap * rate + (info.get("totalDebt") or 0) - (info.get("totalCash") or 0)
        source = f"valor de mercado de {home_ticker}" if home_ticker else f"câmbio {cap_currency}→{financial_currency}"
        return enterprise_value / ebitda, f"EV/EBITDA corrigido via {source}"

    def fetch_info(ticker):
        import time
        for attempt in range(3):
            try:
                info = yf.Ticker(ticker).info
            except Exception:
                info = None
            if info and any(info.get(k) for k in ("currentPrice", "regularMarketPrice", "marketCap", "totalAssets")):
                return info
            time.sleep(2 * (attempt + 1))
        return None

    def fetch_one(ticker):
        info = fetch_info(ticker)
        if info is None:
            return ticker, None
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        eps = info.get("trailingEps")
        pe = info.get("trailingPE")
        if pe is None and price and eps:
            pe = price / eps
        if eps is not None and price:
            earnings_yield = eps / price * 100
        elif pe:
            earnings_yield = 100 / pe
        else:
            earnings_yield = None
        ev_ebitda = info.get("enterpriseToEbitda")
        if ev_ebitda is None and info.get("enterpriseValue") and info.get("ebitda"):
            ev_ebitda = info["enterpriseValue"] / info["ebitda"]
        quote_currency = info.get("currency")
        financial_currency = info.get("financialCurrency")
        home_ticker = ADR_HOME_LISTINGS.get(ticker)
        source_info = info
        if home_ticker:
            try:
                source_info = yf.Ticker(home_ticker).info
            except Exception:
                home_ticker = None
        market_cap = source_info.get("marketCap") or info.get("totalAssets")
        usd_rate = fx_rate(market_cap_currency(source_info), "USD") if market_cap else None
        market_cap_usd = market_cap * usd_rate if usd_rate else None
        cash_flow_rate = fx_rate(info.get("financialCurrency") or info.get("currency"), "USD")
        industry = info.get("industry") or ""
        is_bank = industry.startswith("Banks") or industry == "Capital Markets"
        operating_cf = None if is_bank else info.get("operatingCashflow")
        operating_cf_usd = operating_cf * cash_flow_rate if operating_cf is not None and cash_flow_rate else None
        free_cf = None if is_bank else info.get("freeCashflow")
        fcf_yield = (
            free_cf * cash_flow_rate / market_cap_usd * 100
            if free_cf is not None and cash_flow_rate and market_cap_usd and not info.get("totalAssets")
            else None
        )
        forward_pe = (source_info.get("forwardPE") if home_ticker else None) or info.get("forwardPE")
        total_debt = info.get("totalDebt")
        total_cash = info.get("totalCash") or 0
        net_debt = total_debt - total_cash if total_debt is not None else None
        ebitda = info.get("ebitda")
        net_debt_ebitda = net_debt / ebitda if net_debt is not None and ebitda and ebitda > 0 else None
        debt_to_equity = info.get("debtToEquity")
        book_value = info.get("bookValue")
        shares = info.get("sharesOutstanding")
        net_debt_equity = None
        leverage_note = ""
        if net_debt is not None and total_debt and debt_to_equity and debt_to_equity > 0:
            net_debt_equity = net_debt / (total_debt / (debt_to_equity / 100))
        elif book_value is not None and book_value < 0:
            leverage_note = "Patrimônio líquido negativo"
        elif (
            net_debt is not None and total_debt == 0 and book_value and shares
            and quote_currency == financial_currency
        ):
            net_debt_equity = net_debt / (book_value * shares)
        roe = info.get("returnOnEquity")
        if roe is not None and ((book_value is not None and book_value < 0) or (debt_to_equity is not None and debt_to_equity < 0)):
            roe = None
            leverage_note = "Patrimônio líquido negativo"
        roe = roe * 100 if roe is not None else None
        note = ""
        if (
            ev_ebitda is not None and quote_currency and financial_currency
            and quote_currency != financial_currency
        ) or ticker in ADR_HOME_LISTINGS:
            corrected, note = corrected_ev_ebitda(info, source_info, home_ticker, financial_currency or quote_currency)
            if corrected is not None:
                ev_ebitda = corrected
            elif ev_ebitda is not None:
                note = f"Balanço em {financial_currency}, cotação em {quote_currency}: EV/EBITDA pode estar distorcido"
        return ticker, {
            "Market cap (US$)": market_cap_usd,
            "FCO (US$)": operating_cf_usd,
            "P/L": pe,
            "P/L projetado": forward_pe,
            "L/P (%)": earnings_yield,
            "FCF yield (%)": fcf_yield,
            "EV/EBITDA": ev_ebitda,
            "ROE (%)": roe,
            "Dív. Líq./EBITDA": net_debt_ebitda,
            "Dív. Líq./Patrimônio": net_debt_equity,
            "Obs.": "; ".join(filter(None, [note, leverage_note])),
        }

    with ThreadPoolExecutor(max_workers=8) as executor:
        return dict(executor.map(fetch_one, tickers))


def page_multiples():
    st.title("Múltiplos — Empresas do BB Breakout Scanner")
    st.caption(
        "P/L = preço / lucro por ação dos últimos 12 meses. P/L projetado = preço / lucro por ação estimado "
        "pelos analistas para os próximos 12 meses. L/P (earnings yield) = lucro por ação / preço. "
        "EV/EBITDA = enterprise value / EBITDA dos últimos 12 meses. Dívida líquida = dívida total "
        "(inclui arrendamentos) − caixa e aplicações de curto prazo; Dív. Líq./Patrimônio usa o patrimônio "
        "líquido. ROE = lucro líquido dos últimos 12 meses / patrimônio líquido. FCO = fluxo de caixa operacional "
        "dos últimos 12 meses. FCF yield = free cash flow / valor de mercado. Fonte: Yahoo Finance."
    )

    all_multiple_tickers = tuple(dict.fromkeys(
        ticker for group_tickers in RADAR_GROUPS.values() for ticker in group_tickers
    ))
    with st.spinner(f"Buscando múltiplos de {len(all_multiple_tickers)} ativos..."):
        multiples = fetch_multiples(all_multiple_tickers)

    failed_tickers = [t for t in all_multiple_tickers if multiples.get(t) is None]
    if failed_tickers:
        col_warn, col_retry = st.columns([5, 1])
        col_warn.warning(
            f"O Yahoo Finance não respondeu para {len(failed_tickers)} ativos ({', '.join(failed_tickers[:12])}"
            f"{'…' if len(failed_tickers) > 12 else ''}); eles aparecem como \"Sem dados\"."
        )
        if col_retry.button("Buscar de novo", key="mult_refetch"):
            fetch_multiples.clear()
            st.rerun()

    def color_multiple(v):
        if pd.isna(v):
            return ""
        return "color: #ef5350" if v < 0 else ""

    def color_leverage(v):
        if pd.isna(v):
            return ""
        return "color: #26a69a" if v < 0 else ""

    def format_market_cap(v):
        if pd.isna(v):
            return "—"
        for divisor, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
            if abs(v) >= divisor:
                return f"{'−' if v < 0 else ''}US$ {abs(v) / divisor:.2f}{suffix}"
        return f"US$ {v:,.0f}"

    multiples_format = {"P/L": "{:.1f}x", "P/L projetado": "{:.1f}x", "L/P (%)": "{:.2f}%", "FCF yield (%)": "{:.2f}%", "EV/EBITDA": "{:.1f}x", "ROE (%)": "{:.1f}%"}
    leverage_format = {"Dív. Líq./EBITDA": "{:.2f}x", "Dív. Líq./Patrimônio": "{:.2f}x"}
    multiples_numeric_cols = ["Market cap (US$)", "FCO (US$)", "P/L", "P/L projetado", "L/P (%)", "FCF yield (%)", "EV/EBITDA", "ROE (%)", *leverage_format]
    multiples_column_config = {
        "Nome": st.column_config.Column(width=280, pinned=True),
        "Ticker": st.column_config.Column(width=90, pinned=True),
        "Grupo": st.column_config.Column(width=300, pinned=True),
        **{col: st.column_config.Column(width=170) for col in multiples_numeric_cols},
        "Obs.": st.column_config.Column(width=320),
    }

    # Monta todas as tabelas e o resumo uma única vez para alimentar as 3 sub-abas
    group_tables = {}
    group_medians = {}
    summary_rows = []
    all_rows_flat = []

    for group_name, group_tickers in RADAR_GROUPS.items():
        rows = []
        for ticker in group_tickers:
            data = multiples.get(ticker) or {
                "Market cap (US$)": None, "FCO (US$)": None, "P/L": None, "P/L projetado": None,
                "L/P (%)": None, "FCF yield (%)": None, "EV/EBITDA": None, "ROE (%)": None,
                "Dív. Líq./EBITDA": None, "Dív. Líq./Patrimônio": None, "Obs.": "Sem dados",
            }
            row_dict = {"Nome": RADAR_COMPANY_NAMES.get(ticker, ticker), "Ticker": ticker, **data}
            rows.append(row_dict)
            all_rows_flat.append({"Grupo": group_name, **row_dict})
        df_group = pd.DataFrame(rows)
        for col in multiples_numeric_cols:
            df_group[col] = pd.to_numeric(df_group[col], errors="coerce")

        median_row = {
            "Market cap (US$)": df_group["Market cap (US$)"].median(),
            "FCO (US$)": df_group["FCO (US$)"].median(),
            "P/L": df_group.loc[df_group["P/L"] > 0, "P/L"].median(),
            "P/L projetado": df_group.loc[df_group["P/L projetado"] > 0, "P/L projetado"].median(),
            "L/P (%)": df_group["L/P (%)"].median(),
            "FCF yield (%)": df_group["FCF yield (%)"].median(),
            "EV/EBITDA": df_group.loc[df_group["EV/EBITDA"] > 0, "EV/EBITDA"].median(),
            "ROE (%)": df_group["ROE (%)"].median(),
            **{col: df_group[col].median() for col in leverage_format},
        }
        group_tables[group_name] = df_group
        group_medians[group_name] = median_row
        summary_rows.append({"Grupo": group_name, **{k: median_row[k] for k in (*multiples_format, *leverage_format)}})

    df_summary_mult = pd.DataFrame(summary_rows)
    df_all_mult = pd.DataFrame(all_rows_flat)

    sub_summary, sub_mult, sub_report = st.tabs(["Resumo por Grupo", "Tabelas por Setor", "Relatório"])

    with sub_summary:
        h_col, dl_col = st.columns([5, 1])
        h_col.markdown("### Resumo — Mediana por grupo")
        with dl_col:
            render_csv_download(df_summary_mult, filename="multiplos_resumo_grupos.csv", key="csv_mult_summary")
        st.dataframe(
            df_summary_mult.style
                .format({**multiples_format, **leverage_format}, na_rep="—")
                .map(color_leverage, subset=list(leverage_format)),
            width="stretch",
            hide_index=True,
            height=680,
            column_config={k: v for k, v in multiples_column_config.items() if k in ("Grupo", *multiples_format, *leverage_format)},
        )
        st.caption(
            "Valores negativos (em vermelho) indicam prejuízo ou EBITDA negativo. A mediana de P/L, P/L projetado e EV/EBITDA "
            "considera apenas valores positivos; a de L/P considera todos. ETFs não têm EV/EBITDA. "
            "Dívida líquida negativa (em verde) = caixa líquido. Dados atualizados a cada 6 horas."
        )

    with sub_mult:
        with st.container(border=True):
            c_g, c_s, c_dl = st.columns([3, 2, 1])
            with c_g:
                mult_selected_groups = st.multiselect(
                    "Filtrar setores (vazio = todos)",
                    list(RADAR_GROUPS.keys()),
                    default=[],
                    key="mult_selected_groups",
                )
            with c_s:
                mult_search = st.text_input(
                    "Buscar ticker ou empresa",
                    placeholder="ex: NVDA, PETR4...",
                    key="mult_search",
                ).strip().lower()
            with c_dl:
                st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                render_csv_download(df_all_mult, filename="multiplos_completo.csv", key="csv_mult_all")

        groups_to_show = mult_selected_groups if mult_selected_groups else list(RADAR_GROUPS.keys())
        shown_any = False

        for group_name in groups_to_show:
            df_group = group_tables[group_name]
            if mult_search:
                mask = (
                    df_group["Ticker"].str.lower().str.contains(mult_search, regex=False, na=False) |
                    df_group["Nome"].str.lower().str.contains(mult_search, regex=False, na=False)
                )
                df_group = df_group[mask]
                if df_group.empty:
                    continue

            shown_any = True
            median_row = group_medians[group_name]
            st.markdown(f"### {group_name}")
            show_obs = df_group["Obs."].astype(bool).any()
            columns = ["Nome", "Ticker", "Market cap (US$)", "FCO (US$)", "P/L", "P/L projetado", "L/P (%)", "FCF yield (%)", "EV/EBITDA", "ROE (%)", *leverage_format] + (["Obs."] if show_obs else [])

            st.dataframe(
                df_group[columns].style
                    .format({**multiples_format, **leverage_format, "Market cap (US$)": format_market_cap, "FCO (US$)": format_market_cap}, na_rep="—")
                    .map(color_multiple, subset=[*multiples_format, "FCO (US$)"])
                    .map(color_leverage, subset=list(leverage_format)),
                width="stretch",
                hide_index=True,
                column_config={k: v for k, v in multiples_column_config.items() if k in columns},
            )
            median_parts = [
                f"{label}: {fmt}"
                for label, fmt in [
                    ("Market cap", format_market_cap(median_row["Market cap (US$)"])),
                    ("P/L", f"{median_row['P/L']:.1f}x" if pd.notna(median_row["P/L"]) else "—"),
                    ("P/L proj.", f"{median_row['P/L projetado']:.1f}x" if pd.notna(median_row["P/L projetado"]) else "—"),
                    ("EV/EBITDA", f"{median_row['EV/EBITDA']:.1f}x" if pd.notna(median_row["EV/EBITDA"]) else "—"),
                    ("FCF yield", f"{median_row['FCF yield (%)']:.2f}%" if pd.notna(median_row["FCF yield (%)"]) else "—"),
                    ("ROE", f"{median_row['ROE (%)']:.1f}%" if pd.notna(median_row["ROE (%)"]) else "—"),
                    ("Dív. Líq./EBITDA", f"{median_row['Dív. Líq./EBITDA']:.2f}x" if pd.notna(median_row["Dív. Líq./EBITDA"]) else "—"),
                ]
            ]
            st.caption("Mediana do grupo — " + " · ".join(median_parts))

        if not shown_any:
            st.info("Nenhuma empresa corresponde aos filtros aplicados.")

        st.caption(
            "Valores negativos (em vermelho) indicam prejuízo ou EBITDA negativo. A mediana de P/L, P/L projetado e EV/EBITDA "
            "considera apenas valores positivos; a de L/P considera todos. ETFs não têm EV/EBITDA. "
            "Market cap convertido para US$ pelo câmbio atual (ETFs mostram o patrimônio do fundo). "
            "Para ADRs e ações com balanço em outra moeda, o EV/EBITDA é recalculado com tudo na moeda do balanço. "
            "Dívida líquida negativa (em verde) = caixa líquido. Dados atualizados a cada 6 horas."
        )

    with sub_report:
        st.markdown("### Relatório — Ranking fundamentalista por setor")
        st.caption(
            "Para cada setor, as empresas são ordenadas da que tem os melhores múltiplos fundamentalistas para a pior. "
            "A análise do Claude lê a tabela de cada setor, monta o ranking pesando os indicadores de acordo com o "
            "setor e justifica cada posição; o ranking quantitativo, logo abaixo de cada setor, é calculado na hora."
        )

        score_metrics = {
            "P/L": False,
            "P/L projetado": False,
            "EV/EBITDA": False,
            "FCF yield (%)": True,
            "ROE (%)": True,
            "Dív. Líq./EBITDA": False,
            "Dív. Líq./Patrimônio": False,
        }
        price_multiples = {"P/L", "P/L projetado", "EV/EBITDA"}

        def quant_ranking(df):
            scores = pd.DataFrame(index=df.index)
            for col, higher_better in score_metrics.items():
                values = df[col].astype(float)
                if col in price_multiples:
                    values = values.where(values.isna() | (values > 0), float("inf"))
                elif col in leverage_format:
                    values = values.clip(lower=0)
                scores[col] = (values if higher_better else -values).rank(pct=True)
            available = scores.notna().sum(axis=1)
            out = df.copy()
            out["Nota (0-100)"] = (scores.mean(axis=1) * 100).where(available >= 3)
            out = out.sort_values("Nota (0-100)", ascending=False, na_position="last").reset_index(drop=True)
            out.insert(0, "Posição", [f"{i}º" if pd.notna(v) else "—" for i, v in enumerate(out["Nota (0-100)"], start=1)])
            return out

        report_groups = {g: df for g, df in group_tables.items() if "ETFs" not in g}
        selected_report_groups = st.multiselect(
            "Filtrar setores no relatório (vazio = todos)",
            list(report_groups.keys()),
            default=[],
            key="mult_report_groups",
        )
        active_report_groups = selected_report_groups if selected_report_groups else list(report_groups.keys())

        import json
        report_path = BASE_DIR / "multiples_report.json"
        try:
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved_report = {}
        ai_results = saved_report.get("setores", {})
        if ai_results:
            report_date = pd.to_datetime(saved_report.get("gerado_em")).strftime("%d/%m/%Y")
            st.info(
                f"Análise escrita pelo Claude em {report_date}, com os múltiplos dessa data. As justificativas citam "
                "os números daquele dia, que podem ter mudado desde então; o ranking quantitativo usa os dados de "
                "agora. Para atualizar a análise, peça ao Claude Code para refazer o relatório da aba Múltiplos."
            )
        else:
            st.info("Ainda não há análise salva. Peça ao Claude Code para gerar o relatório da aba Múltiplos.")

        def color_score(v):
            if pd.isna(v):
                return ""
            return "color: #26a69a" if v >= 66.7 else "color: #ef5350" if v < 33.3 else ""

        score_cols = ["Posição", "Nome", "Ticker", "Nota (0-100)", *score_metrics]
        score_column_config = {
            "Posição": st.column_config.Column(width=80, pinned=True),
            **{k: v for k, v in multiples_column_config.items() if k in ("Nome", "Ticker")},
            "Nota (0-100)": st.column_config.ProgressColumn("Nota (0-100)", min_value=0, max_value=100, format="%.0f", width=130),
            **{c: st.column_config.Column(width=150) for c in score_metrics},
        }

        for group_name in active_report_groups:
            df = report_groups[group_name]
            st.markdown(f"#### {group_name}")
            ranked = quant_ranking(df)
            ai = ai_results.get(group_name)
            if ai:
                st.markdown(f"**Análise do Claude:** {ai['resumo']}")
                names = dict(zip(df["Ticker"], df["Nome"]))
                ai_rows, seen = [], set()
                for item in ai["ranking"]:
                    ticker = item["ticker"].strip().upper()
                    if ticker in names and ticker not in seen:
                        seen.add(ticker)
                        ai_rows.append({"Ticker": ticker, "Justificativa": item["justificativa"]})
                ai_rows += [{"Ticker": t, "Justificativa": "Entrou no setor depois do relatório; ainda sem análise."} for t in names if t not in seen]
                df_ai = pd.DataFrame(ai_rows)
                df_ai.insert(0, "Posição", [f"{i}º" for i in range(1, len(df_ai) + 1)])
                df_ai.insert(1, "Nome", df_ai["Ticker"].map(names))
                quant_pos = dict(zip(ranked["Ticker"], ranked["Posição"]))
                df_ai["Rank quantitativo"] = df_ai["Ticker"].map(quant_pos)
                st.dataframe(
                    df_ai,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Posição": st.column_config.Column(width=80, pinned=True),
                        "Nome": st.column_config.Column(width=260, pinned=True),
                        "Ticker": st.column_config.Column(width=90),
                        "Justificativa": st.column_config.Column(width=700),
                        "Rank quantitativo": st.column_config.Column(width=140),
                    },
                )

            with st.expander("Ranking quantitativo", expanded=not ai):
                st.dataframe(
                    ranked[score_cols].style
                        .format({k: v for k, v in {**multiples_format, **leverage_format}.items() if k in score_cols}, na_rep="—")
                        .map(color_multiple, subset=[c for c in multiples_format if c in score_cols])
                        .map(color_leverage, subset=list(leverage_format))
                        .map(color_score, subset=["Nota (0-100)"]),
                    width="stretch",
                    hide_index=True,
                    column_config=score_column_config,
                )

        # ── Sugestão de Portfólio — 1 Empresa por Setor (Pesos Iguais) ───────
        st.markdown("---")
        n_sectors = len(report_groups)
        eq_weight_preview = 100.0 / n_sectors if n_sectors else 0.0
        st.markdown(f"### 🎯 Sugestão de Portfólio — 1 por Setor ({n_sectors} ativos, Pesos Iguais)")
        st.caption(
            f"Carteira igualitária ({eq_weight_preview:.2f}% por ação) selecionando a 1ª colocada de cada tabela de setor "
            "(ETFs excluídos). Usa o 1º lugar da análise LLM quando disponível para o setor e o 1º lugar do ranking "
            "quantitativo ao vivo para setores adicionados após o último relatório."
        )

        portfolio_metric_cols = ["P/L", "P/L projetado", "EV/EBITDA", "FCF yield (%)", "ROE (%)", "Dív. Líq./EBITDA"]
        port_rows = []
        quant_port_rows = []
        used_main_tickers = set()
        used_quant_tickers = set()

        for g_name, g_df in report_groups.items():
            if g_df.empty:
                continue
            ranked_g = quant_ranking(g_df)
            names_g = dict(zip(g_df["Ticker"], g_df["Nome"]))
            live_by_tk = g_df.set_index("Ticker").to_dict(orient="index")
            quant_pos_g = dict(zip(ranked_g["Ticker"], ranked_g["Posição"]))

            # 1) Seleção principal: 1º colocado da análise LLM que pertence ao setor (evitando duplicata entre setores);
            #    se o setor ainda não estiver no JSON, usa o 1º colocado do ranking quantitativo ao vivo.
            chosen_tk = None
            chosen_just = ""
            chosen_source = ""
            ai_g = ai_results.get(g_name)
            if ai_g and ai_g.get("ranking"):
                for item in ai_g["ranking"]:
                    tk = item["ticker"].strip().upper()
                    if tk in names_g and tk not in used_main_tickers:
                        chosen_tk = tk
                        chosen_just = item.get("justificativa", "")
                        chosen_source = "Análise LLM"
                        break

            if chosen_tk is None and not ranked_g.empty:
                for _, q_row in ranked_g.iterrows():
                    tk = q_row["Ticker"]
                    if tk not in used_main_tickers:
                        chosen_tk = tk
                        nota_val = q_row.get("Nota (0-100)")
                        nota_txt = f"nota {nota_val:.0f}/100" if pd.notna(nota_val) else "dados parciais"
                        chosen_just = f"1º no ranking quantitativo do setor ({nota_txt}); setor ainda sem análise LLM salva."
                        chosen_source = "Quantitativo (ao vivo)"
                        break

            if chosen_tk is not None:
                used_main_tickers.add(chosen_tk)
                live = live_by_tk.get(chosen_tk, {})
                port_rows.append({
                    "Setor": g_name,
                    "Nome": names_g.get(chosen_tk, chosen_tk),
                    "Ticker": chosen_tk,
                    "Origem": chosen_source,
                    **{c: live.get(c, np.nan) for c in portfolio_metric_cols},
                    "Rank quant. setor": quant_pos_g.get(chosen_tk, "—"),
                    "Justificativa": chosen_just,
                })

            # 2) Seleção puramente quantitativa: 1º do ranking quantitativo ao vivo em cada setor
            if not ranked_g.empty:
                for _, q_row in ranked_g.iterrows():
                    q_tk = q_row["Ticker"]
                    if q_tk not in used_quant_tickers:
                        used_quant_tickers.add(q_tk)
                        quant_port_rows.append({
                            "Setor": g_name,
                            "Nome": q_row["Nome"],
                            "Ticker": q_tk,
                            "Nota (0-100)": q_row.get("Nota (0-100)", np.nan),
                            **{c: q_row.get(c, np.nan) for c in score_metrics},
                        })
                        break

        if not port_rows:
            st.info("Sem dados disponíveis para montar o portfólio por setor.")
        else:
            df_port = pd.DataFrame(port_rows)
            equal_weight = 100.0 / len(df_port)
            df_port.insert(3, "Peso (%)", equal_weight)
            for c in portfolio_metric_cols:
                df_port[c] = pd.to_numeric(df_port[c], errors="coerce")

            med_fpe = df_port.loc[df_port["P/L projetado"] > 0, "P/L projetado"].median()
            med_ev = df_port.loc[df_port["EV/EBITDA"] > 0, "EV/EBITDA"].median()
            med_fcf = df_port["FCF yield (%)"].median()
            med_roe = df_port["ROE (%)"].median()
            llm_count = int((df_port["Origem"] == "Análise LLM").sum())
            quant_count = len(df_port) - llm_count

            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Ativos / Setores", f"{len(df_port)}", f"{equal_weight:.2f}% cada", delta_color="off", border=True)
            p2.metric("Origem da seleção", f"{llm_count} LLM", f"{quant_count} quantitativo" if quant_count else "100% LLM", delta_color="off", border=True)
            p3.metric("P/L proj. mediano", f"{med_fpe:.1f}x" if pd.notna(med_fpe) else "—", border=True)
            p4.metric("FCF yield mediano", f"{med_fcf:.2f}%" if pd.notna(med_fcf) else "—", border=True)
            p5.metric("ROE mediano", f"{med_roe:.1f}%" if pd.notna(med_roe) else "—", border=True)

            port_col_cfg = {
                "Setor": st.column_config.Column(width=230, pinned=True),
                "Nome": st.column_config.Column(width=230, pinned=True),
                "Ticker": st.column_config.Column(width=90, pinned=True),
                "Peso (%)": st.column_config.NumberColumn("Peso (%)", format="%.2f%%", width=95),
                "Origem": st.column_config.Column(width=155),
                **{c: st.column_config.Column(width=130) for c in portfolio_metric_cols},
                "Rank quant. setor": st.column_config.Column(width=130),
                "Justificativa": st.column_config.Column(width=520),
            }
            ev_port = st.dataframe(
                df_port.style
                    .format({k: v for k, v in {**multiples_format, **leverage_format}.items() if k in portfolio_metric_cols}, na_rep="—")
                    .map(color_multiple, subset=[c for c in multiples_format if c in portfolio_metric_cols])
                    .map(color_leverage, subset=["Dív. Líq./EBITDA"]),
                width="stretch",
                hide_index=True,
                height=650,
                column_config=port_col_cfg,
                on_select="rerun",
                selection_mode="single-row",
                key="df_mult_portfolio_sectors",
            )
            dl_c1, dl_c2 = st.columns([5, 1])
            dl_c1.caption(
                f"EV/EBITDA mediano da carteira: {f'{med_ev:.1f}x' if pd.notna(med_ev) else '—'} · "
                "Clique em uma linha para abrir o ativo em Stock Analysis/Statistics."
            )
            with dl_c2:
                render_csv_download(df_port, filename="portfolio_1_por_setor_multiplos.csv", key="csv_mult_portfolio_sectors")

            sel_port = ev_port.selection.rows if ev_port and ev_port.selection else []
            if sel_port:
                sel_p = df_port.iloc[sel_port[0]]
                render_ticker_action_bar(sel_p["Ticker"], label=sel_p["Nome"], key_prefix="mult_port")

        with st.expander("Portfólio 100% quantitativo — 1º de cada setor (calculado na hora, pesos iguais)", expanded=False):
            if not quant_port_rows:
                st.info("Sem dados suficientes para montar o portfólio quantitativo por setor.")
            else:
                df_q_sec = pd.DataFrame(quant_port_rows)
                df_q_sec.insert(3, "Peso (%)", 100.0 / len(df_q_sec))
                q_sec_cols = ["Setor", "Nome", "Ticker", "Peso (%)", "Nota (0-100)", *score_metrics]
                q_sec_col_cfg = {
                    "Setor": st.column_config.Column(width=230, pinned=True),
                    "Nome": st.column_config.Column(width=230, pinned=True),
                    "Ticker": st.column_config.Column(width=90, pinned=True),
                    "Peso (%)": st.column_config.NumberColumn("Peso (%)", format="%.2f%%", width=95),
                    "Nota (0-100)": st.column_config.ProgressColumn("Nota (0-100)", min_value=0, max_value=100, format="%.0f", width=130),
                    **{c: st.column_config.Column(width=140) for c in score_metrics},
                }
                st.dataframe(
                    df_q_sec[q_sec_cols].style
                        .format({k: v for k, v in {**multiples_format, **leverage_format}.items() if k in q_sec_cols}, na_rep="—")
                        .map(color_multiple, subset=[c for c in multiples_format if c in q_sec_cols])
                        .map(color_leverage, subset=list(leverage_format))
                        .map(color_score, subset=["Nota (0-100)"]),
                    width="stretch",
                    hide_index=True,
                    height=650,
                    column_config=q_sec_col_cfg,
                )
                render_csv_download(df_q_sec[q_sec_cols], filename="portfolio_1_por_setor_quantitativo.csv", key="csv_mult_portfolio_q_sec")

        st.caption(
            "Ranking quantitativo: em cada setor, cada indicador vira um percentil (0 = pior do grupo, 1 = melhor): "
            "P/L, P/L projetado, EV/EBITDA, Dív. Líq./EBITDA e Dív. Líq./Patrimônio quanto menores melhor; FCF yield e "
            "ROE quanto maiores melhor. P/L ou EV/EBITDA negativos contam como o pior valor do grupo, e toda empresa com caixa líquido empata como a melhor em endividamento. A nota é a média "
            "dos percentis × 100, com pesos iguais, e só é calculada com pelo menos 3 indicadores disponíveis. "
            "ETFs ficam de fora. Não é recomendação de investimento."
        )


# ── Página 10 — Relative Value ───────────────────────────────────────────────
@st.cache_data(ttl=900)
def fetch_pair_closes(long_ticker, short_ticker, period):
    raw = yf.download(
        f"{long_ticker} {short_ticker}", period=period, interval="1d", auto_adjust=True, progress=False,
    )
    if raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        return pd.DataFrame()
    return raw["Close"].reindex(columns=[long_ticker, short_ticker]).ffill().dropna()


def page_relative_value():
    st.title("Relative Value — Long/Short")
    st.caption(
        "Spread = preço do ativo comprado (long) / preço do ativo vendido (short). "
        "Spread subindo = o long está performando melhor que o short."
    )

    with st.container(border=True):
        col_long, col_short, col_period, col_window = st.columns([3, 3, 2, 2])
        with col_long:
            rv_long = st.text_input(
                "Comprado (long)", placeholder="ex: PETR4.SA, NVDA", key="rv_long_ticker",
            ).strip().upper()
        with col_short:
            rv_short = st.text_input(
                "Vendido (short)", placeholder="ex: VALE3.SA, AMD", key="rv_short_ticker",
            ).strip().upper()
        with col_period:
            rv_period_opts = {"6 meses": "6mo", "1 ano": "1y", "2 anos": "2y", "5 anos": "5y", "10 anos": "10y", "Máximo": "max"}
            rv_period_label = st.selectbox("Período", list(rv_period_opts), index=2, key="rv_period")
        with col_window:
            rv_window = int(st.number_input(
                "Janela da média (pregões)", min_value=10, max_value=500, value=60, step=10, key="rv_window",
            ))
        st.caption("Use o ticker do Yahoo Finance: ações da B3 com sufixo .SA (ex.: PETR4.SA).")

    if not rv_long or not rv_short:
        st.info("Digite os tickers do ativo comprado (long) e do vendido (short).")
        return
    if rv_long == rv_short:
        st.warning("Escolha ativos diferentes para o long e o short.")
        return

    with st.spinner("Baixando preços..."):
        pair = fetch_pair_closes(rv_long, rv_short, rv_period_opts[rv_period_label])

    if pair.empty or len(pair) < 2:
        st.error(f"Não foi possível obter preços em comum para {rv_long} e {rv_short}.")
        return

    spread = pair[rv_long] / pair[rv_short]
    spread_mean = spread.rolling(rv_window).mean()
    spread_std = spread.rolling(rv_window).std()
    zscore = (spread - spread_mean) / spread_std

    long_ret = (pair[rv_long].iloc[-1] / pair[rv_long].iloc[0] - 1) * 100
    short_ret = (pair[rv_short].iloc[-1] / pair[rv_short].iloc[0] - 1) * 100
    spread_ret = (spread.iloc[-1] / spread.iloc[0] - 1) * 100
    last_z = zscore.iloc[-1]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Spread atual", f"{spread.iloc[-1]:.4f}", border=True)
    m2.metric("Retorno do long/short", f"{spread_ret:+.2f}%", border=True)
    m3.metric(f"Retorno {rv_long}", f"{long_ret:+.2f}%", border=True)
    m4.metric(f"Retorno {rv_short}", f"{short_ret:+.2f}%", border=True)
    m5.metric(f"Z-score ({rv_window}p)", f"{last_z:+.2f}" if pd.notna(last_z) else "—", border=True)

    fig_rv = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06,
        subplot_titles=(f"Spread {rv_long} / {rv_short}", f"Z-score (janela de {rv_window} pregões)"),
    )
    for k, dash, color in ((2, "dot", "rgba(239,83,80,0.7)"), (1, "dash", "rgba(240,165,0,0.6)")):
        for sign in (1, -1):
            fig_rv.add_trace(go.Scatter(
                x=spread.index, y=spread_mean + sign * k * spread_std,
                mode="lines", line=dict(color=color, width=1, dash=dash),
                name=f"±{k}σ", legendgroup=f"{k}sigma", showlegend=sign == 1,
                hovertemplate=f"{'+' if sign == 1 else '−'}{k}σ: %{{y:.4f}}<extra></extra>",
            ), row=1, col=1)
    fig_rv.add_trace(go.Scatter(
        x=spread.index, y=spread_mean, mode="lines",
        line=dict(color="#9e9e9e", width=1.5), name=f"Média {rv_window}p",
        hovertemplate="Média: %{y:.4f}<extra></extra>",
    ), row=1, col=1)
    fig_rv.add_trace(go.Scatter(
        x=spread.index, y=spread, mode="lines",
        line=dict(color="#29b6f6", width=2), name="Spread",
        hovertemplate="Spread: %{y:.4f}<extra></extra>",
    ), row=1, col=1)

    fig_rv.add_trace(go.Scatter(
        x=zscore.index, y=zscore, mode="lines",
        line=dict(color="#ab47bc", width=1.5), name="Z-score", showlegend=False,
        hovertemplate="Z-score: %{y:+.2f}<extra></extra>",
    ), row=2, col=1)
    for level in (2, -2, 0):
        fig_rv.add_hline(
            y=level, line_dash="dot" if level else "solid", line_width=1, row=2, col=1,
            line_color="rgba(239,83,80,0.6)" if level else "rgba(255,255,255,0.3)",
        )

    apply_dark_chart_layout(
        fig_rv,
        height=650,
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig_rv, width="stretch")

    normalized = pair / pair.iloc[0] * 100
    fig_norm = go.Figure()
    fig_norm.add_trace(go.Scatter(
        x=normalized.index, y=normalized[rv_long], mode="lines",
        line=dict(color="#26a69a", width=2), name=f"{rv_long} (long)",
    ))
    fig_norm.add_trace(go.Scatter(
        x=normalized.index, y=normalized[rv_short], mode="lines",
        line=dict(color="#ef5350", width=2), name=f"{rv_short} (short)",
    ))
    apply_dark_chart_layout(
        fig_norm,
        title="Desempenho normalizado (base 100)",
        height=400,
        hovermode="x unified",
        yaxis_title="Base 100",
    )
    st.plotly_chart(fig_norm, width="stretch")

    caption = (
        "Z-score = (spread − média móvel) / desvio-padrão móvel. Acima de +2: spread esticado para cima "
        "(long caro vs. short); abaixo de −2: esticado para baixo. Preços ajustados por proventos."
    )
    if rv_long.endswith(".SA") != rv_short.endswith(".SA"):
        caption += " Atenção: os ativos estão em moedas diferentes, então o spread inclui a variação do câmbio."
    st.caption(caption)

# ── Página 4 — Comparação ETFs ───────────────────────────────────────────────
COMPARE_ETF_TICKERS = {
    "SPY — S&P 500": "SPY",
    "QQQ — Nasdaq-100": "QQQ",
    "BOVA11 — Ibovespa": "BOVA11.SA",
    "SMAL11 — SMLL (Small Caps)": "SMAL11.SA",
}


@st.cache_data(ttl=900)
def fetch_etf_pair_closes(ticker_a, ticker_b, period):
    raw = yf.download(f"{ticker_a} {ticker_b}", period=period, interval="1d", auto_adjust=True, progress=False)
    if raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        return pd.DataFrame()
    # Bolsas com feriados diferentes: mantém o último preço conhecido e exige preço dos dois
    return raw["Close"].reindex(columns=[ticker_a, ticker_b]).ffill().dropna()


def page_compare_etfs():
    st.title("Comparação de ETFs")
    st.caption(
        "Compara as ações que compõem dois ETFs e seu desempenho relativo. Composições do SPY e do QQQ pelas listas "
        "do S&P 500 e do Nasdaq-100, e do BOVA11 e do SMAL11 pelas carteiras teóricas da B3."
    )

    compare_etfs = {label: cfg["components"] for label, cfg in get_etf_configs().items()}
    etf_labels = list(compare_etfs)

    with st.container(border=True):
        col_a, col_b = st.columns(2)
        with col_a:
            cmp_a = st.selectbox("ETF 1", etf_labels, index=0, key="cmp_etf_a")
        with col_b:
            cmp_b = st.selectbox("ETF 2", etf_labels, index=1, key="cmp_etf_b")

    if cmp_a == cmp_b:
        st.warning("Escolha dois ETFs diferentes.")
        return

    name_a, name_b = cmp_a.split(" — ")[0], cmp_b.split(" — ")[0]
    df_a = compare_etfs[cmp_a]().drop_duplicates("Ticker").set_index("Ticker")
    df_b = compare_etfs[cmp_b]().drop_duplicates("Ticker").set_index("Ticker")
    common = df_a.index.intersection(df_b.index)
    only_a = df_a.index.difference(df_b.index)
    only_b = df_b.index.difference(df_a.index)
    weight_overlap = pd.concat([df_a.loc[common, "Peso (%)"], df_b.loc[common, "Peso (%)"]], axis=1).min(axis=1).sum()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"Ações no {name_a}", len(df_a), border=True)
    m2.metric(f"Ações no {name_b}", len(df_b), border=True)
    m3.metric("Em comum", len(common), border=True)
    m4.metric(f"Só no {name_a}", len(only_a), border=True)
    m5.metric(f"Só no {name_b}", len(only_b), border=True)
    st.caption(
        f"{len(common) / len(df_a):.1%} das ações do {name_a} estão no {name_b} e "
        f"{len(common) / len(df_b):.1%} das ações do {name_b} estão no {name_a}. "
        f"Sobreposição por peso (soma do menor peso de cada ação em comum): {weight_overlap:.1f}%."
    )

    fig_cmp = go.Figure(go.Bar(
        x=[len(only_a), len(common), len(only_b)],
        y=[f"Só no {name_a}", "Em comum", f"Só no {name_b}"],
        orientation="h",
        marker_color=["#29b6f6", "#26a69a", "#f0a500"],
        text=[len(only_a), len(common), len(only_b)],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}: %{x} ações<extra></extra>",
    ))
    apply_dark_chart_layout(
        fig_cmp,
        height=220,
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis_title="Número de ações",
        yaxis=dict(autorange="reversed", automargin=True),
    )
    st.plotly_chart(fig_cmp, width="stretch")

    weight_fmt = {f"Peso no {name_a} (%)": "{:.2f}", f"Peso no {name_b} (%)": "{:.2f}", "Peso (%)": "{:.2f}"}

    def holdings_table(df, tickers, weight_cols):
        out = df.loc[tickers, ["Empresa"]].copy()
        for col_name, source in weight_cols:
            out[col_name] = source.loc[tickers, "Peso (%)"]
        out = out.sort_values(weight_cols[0][0], ascending=False).reset_index()
        out.index += 1
        return out.style.format({k: v for k, v in weight_fmt.items() if k in out.columns})

    t_common, t_only_a, t_only_b = st.tabs([
        f"Em comum ({len(common)})", f"Só no {name_a} ({len(only_a)})", f"Só no {name_b} ({len(only_b)})",
    ])
    with t_common:
        if len(common):
            st.dataframe(holdings_table(
                df_a, common, [(f"Peso no {name_a} (%)", df_a), (f"Peso no {name_b} (%)", df_b)],
            ), width="stretch")
        else:
            st.info("Os dois ETFs não têm nenhuma ação em comum.")
    with t_only_a:
        if len(only_a):
            st.dataframe(holdings_table(df_a, only_a, [("Peso (%)", df_a)]), width="stretch")
        else:
            st.info(f"Todas as ações do {name_a} também estão no {name_b}.")
    with t_only_b:
        if len(only_b):
            st.dataframe(holdings_table(df_b, only_b, [("Peso (%)", df_b)]), width="stretch")
        else:
            st.info(f"Todas as ações do {name_b} também estão no {name_a}.")

    # ── Desempenho relativo ──────────────────────────────────────────
    st.divider()

    @st.fragment
    def render_etf_rel_perf_fragment():
        perf_period_opts = {"6 meses": "6mo", "1 ano": "1y", "2 anos": "2y", "5 anos": "5y", "10 anos": "10y", "Máximo": "max"}
        perf_period_label = st.selectbox("Período do desempenho relativo", list(perf_period_opts), index=1, key="cmp_period")
        yahoo_a, yahoo_b = COMPARE_ETF_TICKERS[cmp_a], COMPARE_ETF_TICKERS[cmp_b]
        with st.spinner("Baixando preços..."):
            pair_px = fetch_etf_pair_closes(yahoo_a, yahoo_b, perf_period_opts[perf_period_label])

        if pair_px.empty or len(pair_px) < 2:
            st.error(f"Não foi possível obter preços em comum para {name_a} e {name_b}.")
            return

        norm_df = pair_px / pair_px.iloc[0] * 100
        relative = norm_df[yahoo_a] / norm_df[yahoo_b] * 100
        ret_a = norm_df[yahoo_a].iloc[-1] - 100
        ret_b = norm_df[yahoo_b].iloc[-1] - 100
        ret_rel = relative.iloc[-1] - 100

        p1, p2, p3 = st.columns(3)
        p1.metric(f"Retorno {name_a}", f"{ret_a:+.2f}%", border=True)
        p2.metric(f"Retorno {name_b}", f"{ret_b:+.2f}%", border=True)
        p3.metric(f"{name_a} / {name_b}", f"{ret_rel:+.2f}%", border=True)

        fig_rel = make_subplots(
            rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.08,
            subplot_titles=("Base 100", f"{name_a} / {name_b} (base 100)"),
        )
        fig_rel.add_trace(go.Scatter(
            x=norm_df.index, y=norm_df[yahoo_a], mode="lines", line=dict(color="#29b6f6", width=2),
            name=name_a, hovertemplate=f"{name_a}: %{{y:.1f}}<extra></extra>",
        ), row=1, col=1)
        fig_rel.add_trace(go.Scatter(
            x=norm_df.index, y=norm_df[yahoo_b], mode="lines", line=dict(color="#f0a500", width=2),
            name=name_b, hovertemplate=f"{name_b}: %{{y:.1f}}<extra></extra>",
        ), row=1, col=1)
        fig_rel.add_trace(go.Scatter(
            x=relative.index, y=relative, mode="lines", line=dict(color="#ab47bc", width=1.5),
            name=f"{name_a} / {name_b}", showlegend=False,
            hovertemplate=f"{name_a} / {name_b}: %{{y:.1f}}<extra></extra>",
        ), row=2, col=1)
        fig_rel.add_hline(y=100, line_dash="dot", line_width=1, line_color="rgba(255,255,255,0.3)", row=2, col=1)
        apply_dark_chart_layout(
            fig_rel,
            title=f"Desempenho Relativo - {name_a} e {name_b}",
            height=600,
            margin=dict(l=10, r=10, t=90, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
            hovermode="x unified",
        )
        st.plotly_chart(fig_rel, width="stretch")

        rel_caption = (
            f"Preços ajustados por proventos. Linha de baixo acima de 100: {name_a} melhor que {name_b} "
            "desde o início do período; abaixo de 100: pior."
        )
        if yahoo_a.endswith(".SA") != yahoo_b.endswith(".SA"):
            rel_caption += " Atenção: os ETFs estão em moedas diferentes (R$ e US$), então a comparação não inclui o câmbio."
        st.caption(rel_caption)

    render_etf_rel_perf_fragment()


# ── Página 11 — Recomendações Analistas ──────────────────────────────────────
@st.cache_data(ttl=21600)
def fetch_analyst_recommendations(tickers):
    from concurrent.futures import ThreadPoolExecutor

    def fetch_one(ticker):
        try:
            tk = yf.Ticker(ticker)
            info = tk.info
        except Exception:
            return ticker, None
        if info.get("quoteType") == "ETF":
            return ticker, "ETF"
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        home_ticker = ADR_HOME_LISTINGS.get(ticker)
        source, source_info, note = tk, info, ""
        if home_ticker:
            try:
                source = yf.Ticker(home_ticker)
                source_info = source.info
                note = f"Recomendações e potencial de {home_ticker}"
            except Exception:
                source, source_info = tk, info
        counts = {"Compra forte": 0, "Compra": 0, "Manter": 0, "Venda": 0, "Venda forte": 0}
        try:
            recs = source.recommendations
            current = recs[recs["period"] == "0m"]
            if not current.empty:
                row = current.iloc[0]
                counts = {
                    "Compra forte": int(row.get("strongBuy", 0)),
                    "Compra": int(row.get("buy", 0)),
                    "Manter": int(row.get("hold", 0)),
                    "Venda": int(row.get("sell", 0)),
                    "Venda forte": int(row.get("strongSell", 0)),
                }
        except Exception:
            pass
        total = sum(counts.values())

        source_price = source_info.get("currentPrice") or source_info.get("regularMarketPrice")
        target_mean = source_info.get("targetMeanPrice")
        target_low = source_info.get("targetLowPrice")
        target_high = source_info.get("targetHighPrice")
        upside = target_mean / source_price * 100 - 100 if target_mean and source_price else None
        if home_ticker and price and source_price:
            scale = price / source_price
            target_mean, target_low, target_high = (
                v * scale if v else None for v in (target_mean, target_low, target_high)
            )

        return ticker, {
            **counts,
            "Analistas": total,
            "Moeda": info.get("currency") or "",
            "Preço atual": price,
            "Preço-alvo médio": target_mean,
            "Preço-alvo mín.": target_low,
            "Preço-alvo máx.": target_high,
            "Potencial (%)": upside,
            "Analistas (alvo)": source_info.get("numberOfAnalystOpinions"),
            "Obs.": note,
        }

    with ThreadPoolExecutor(max_workers=8) as executor:
        return dict(executor.map(fetch_one, tickers))


def page_analyst_recommendations():
    st.title("Recomendações Analistas — Empresas do BB Breakout Scanner")
    st.caption(
        "Quantos analistas recomendam comprar, manter ou vender cada ação no mês atual, e o preço-alvo de 12 meses "
        "do consenso. Fonte: Yahoo Finance."
    )

    all_analyst_tickers = tuple(dict.fromkeys(
        ticker for group_tickers in RADAR_GROUPS.values() for ticker in group_tickers
    ))
    with st.spinner(f"Buscando recomendações de {len(all_analyst_tickers)} ativos..."):
        analyst_data = fetch_analyst_recommendations(all_analyst_tickers)

    failed_analyst = [t for t in all_analyst_tickers if analyst_data.get(t) is None]
    if failed_analyst:
        col_warn, col_retry = st.columns([5, 1])
        col_warn.warning(
            f"O Yahoo Finance não respondeu para {len(failed_analyst)} ativos ({', '.join(failed_analyst[:12])}"
            f"{'…' if len(failed_analyst) > 12 else ''}); eles aparecem como \"Sem dados\"."
        )
        if col_retry.button("Buscar de novo", key="analyst_refetch"):
            fetch_analyst_recommendations.clear()
            st.rerun()

    rec_cols = ["Compra forte", "Compra", "Manter", "Venda", "Venda forte"]
    rec_weights = dict(zip(rec_cols, range(1, 6)))

    def consensus_label(score):
        if pd.isna(score):
            return "—"
        for limit, label in ((1.5, "Compra forte"), (2.5, "Compra"), (3.5, "Manter"), (4.5, "Venda")):
            if score < limit:
                return label
        return "Venda forte"

    def add_rec_stats(df):
        df["% Compra"] = (df["Compra forte"] + df["Compra"]) / df["Analistas"].where(df["Analistas"] > 0) * 100
        df["% Venda"] = (df["Venda"] + df["Venda forte"]) / df["Analistas"].where(df["Analistas"] > 0) * 100
        df["Nota (1-5)"] = sum(df[c] * w for c, w in rec_weights.items()) / df["Analistas"].where(df["Analistas"] > 0)
        df["Consenso"] = df["Nota (1-5)"].map(consensus_label)
        return df

    def color_signed(v):
        if pd.isna(v):
            return ""
        return "color: #26a69a" if v > 0 else "color: #ef5350" if v < 0 else ""

    def color_consensus(v):
        return {
            "Compra forte": "color: #26a69a; font-weight: bold",
            "Compra": "color: #26a69a",
            "Venda": "color: #ef5350",
            "Venda forte": "color: #ef5350; font-weight: bold",
        }.get(v, "")

    price_format = {"Preço atual": "{:,.2f}", "Preço-alvo médio": "{:,.2f}", "Preço-alvo mín.": "{:,.2f}", "Preço-alvo máx.": "{:,.2f}"}
    rec_format = {
        **{c: "{:.0f}" for c in [*rec_cols, "Analistas", "Analistas (alvo)"]},
        "% Venda": "{:.0f}%",
        "Nota (1-5)": "{:.2f}",
        "Potencial (%)": "{:+.1f}%",
        **price_format,
    }
    analyst_column_config = {
        "Nome": st.column_config.Column(width=260, pinned=True),
        "Ticker": st.column_config.Column(width=90, pinned=True),
        "Grupo": st.column_config.Column(width=300, pinned=True),
        **{c: st.column_config.Column(width=105) for c in [*rec_cols, "Analistas", "% Venda", "Nota (1-5)"]},
        "% Compra": st.column_config.ProgressColumn("% Compra", min_value=0, max_value=100, format="%.0f%%", width=130),
        "Consenso": st.column_config.Column(width=120),
        "Moeda": st.column_config.Column(width=75),
        **{c: st.column_config.Column(width=130) for c in [*price_format, "Potencial (%)", "Analistas (alvo)"]},
        "Obs.": st.column_config.Column(width=280),
    }
    empty_row = {
        **{c: 0 for c in rec_cols}, "Analistas": 0, "Moeda": "", "Preço atual": None,
        "Preço-alvo médio": None, "Preço-alvo mín.": None, "Preço-alvo máx.": None,
        "Potencial (%)": None, "Analistas (alvo)": None, "Obs.": "Sem dados",
    }

    summary_rows = []
    group_dfs = {}
    group_totals = {}
    all_rows_flat = []

    for group_name, group_tickers in RADAR_GROUPS.items():
        if "ETFs" in group_name:
            continue
        rows = []
        for ticker in group_tickers:
            data = analyst_data.get(ticker)
            if data == "ETF":
                continue
            row_dict = {"Nome": RADAR_COMPANY_NAMES.get(ticker, ticker), "Ticker": ticker, **(data or empty_row)}
            rows.append(row_dict)
        if not rows:
            continue
        df_group = pd.DataFrame(rows)
        for col in [*rec_cols, "Analistas", *price_format, "Potencial (%)", "Analistas (alvo)"]:
            df_group[col] = pd.to_numeric(df_group[col], errors="coerce")
        df_group.loc[df_group["Analistas"] == 0, "Obs."] = df_group["Obs."].replace("", "Sem cobertura de analistas")
        df_group = add_rec_stats(df_group)

        total_row = {
            "Nome": "Total / Mediana", "Ticker": "",
            **{c: df_group[c].sum() for c in [*rec_cols, "Analistas"]},
            "Moeda": "", "Potencial (%)": df_group["Potencial (%)"].median(),
            "Analistas (alvo)": df_group["Analistas (alvo)"].sum(), "Obs.": "",
        }
        df_total = add_rec_stats(pd.DataFrame([total_row]))
        total_s = df_total.iloc[0]
        group_dfs[group_name] = df_group
        group_totals[group_name] = total_s
        summary_rows.append({
            "Grupo": group_name,
            **{k: total_s[k] for k in [*rec_cols, "Analistas", "% Compra", "% Venda", "Nota (1-5)", "Consenso", "Potencial (%)"]},
        })
        df_flat = df_group.copy()
        df_flat.insert(0, "Grupo", group_name)
        all_rows_flat.append(df_flat)

    df_summary = pd.DataFrame(summary_rows)
    df_all_analysts = pd.concat(all_rows_flat, ignore_index=True) if all_rows_flat else pd.DataFrame()

    sub_sum, sub_det = st.tabs(["Resumo por Grupo", "Detalhes por Setor"])

    with sub_sum:
        h_col, dl_col = st.columns([5, 1])
        h_col.markdown("### Resumo por grupo")
        with dl_col:
            render_csv_download(df_summary, filename="recomendacoes_resumo_grupos.csv", key="csv_rec_summary")
        if df_summary.empty:
            st.info("Sem dados disponíveis para exibir o resumo.")
        else:
            st.dataframe(
                df_summary.style
                    .format({k: v for k, v in rec_format.items() if k in df_summary.columns}, na_rep="—")
                    .map(color_signed, subset=["Potencial (%)"])
                    .map(color_consensus, subset=["Consenso"]),
                width="stretch",
                hide_index=True,
                height=680,
                column_config={k: v for k, v in analyst_column_config.items() if k in df_summary.columns},
            )

    with sub_det:
        with st.container(border=True):
            c_g, c_s, c_dl = st.columns([3, 2, 1])
            with c_g:
                rec_selected_groups = st.multiselect(
                    "Filtrar setores (vazio = todos)",
                    list(group_dfs.keys()),
                    default=[],
                    key="rec_selected_groups",
                )
            with c_s:
                rec_search = st.text_input(
                    "Buscar ticker ou empresa",
                    placeholder="ex: LLY, NVDA, PETR4...",
                    key="rec_search",
                ).strip().lower()
            with c_dl:
                st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
                render_csv_download(df_all_analysts, filename="recomendacoes_completo.csv", key="csv_rec_all")

        groups_to_show = rec_selected_groups if rec_selected_groups else list(group_dfs.keys())
        shown_any = False

        for group_name in groups_to_show:
            df_group = group_dfs[group_name]
            if rec_search:
                mask = (
                    df_group["Ticker"].str.lower().str.contains(rec_search, regex=False, na=False) |
                    df_group["Nome"].str.lower().str.contains(rec_search, regex=False, na=False)
                )
                df_group = df_group[mask]
                if df_group.empty:
                    continue

            shown_any = True
            total_s = group_totals[group_name]
            st.markdown(f"### {group_name}")
            show_obs = df_group["Obs."].fillna("").astype(bool).any()
            columns = [
                "Nome", "Ticker", "Analistas", *rec_cols, "% Compra", "% Venda", "Nota (1-5)", "Consenso",
                "Moeda", "Preço atual", "Preço-alvo médio", "Preço-alvo mín.", "Preço-alvo máx.",
                "Potencial (%)", "Analistas (alvo)",
            ] + (["Obs."] if show_obs else [])
            st.dataframe(
                df_group[columns].style
                    .format({k: v for k, v in rec_format.items() if k in columns}, na_rep="—")
                    .map(color_signed, subset=["Potencial (%)"])
                    .map(color_consensus, subset=["Consenso"]),
                width="stretch",
                hide_index=True,
                column_config={k: v for k, v in analyst_column_config.items() if k in columns},
            )
            tot_analistas = int(total_s["Analistas"]) if pd.notna(total_s["Analistas"]) else 0
            pct_buy_txt = f"{total_s['% Compra']:.0f}%" if pd.notna(total_s["% Compra"]) else "—"
            pct_sell_txt = f"{total_s['% Venda']:.0f}%" if pd.notna(total_s["% Venda"]) else "—"
            pot_txt = f"{total_s['Potencial (%)']:+.1f}%" if pd.notna(total_s["Potencial (%)"]) else "—"
            st.caption(
                f"Total / Mediana do grupo — Analistas: {tot_analistas} · % Compra: {pct_buy_txt} · "
                f"% Venda: {pct_sell_txt} · Consenso: {total_s['Consenso']} · Potencial mediano: {pot_txt}"
            )

        if not shown_any:
            st.info("Nenhuma empresa corresponde aos filtros aplicados.")

    st.caption(
        "Analistas = número de recomendações no mês atual (Compra forte + Compra + Manter + Venda + Venda forte). "
        "Nota (1-5): média ponderada das recomendações, de 1 = Compra forte a 5 = Venda forte; o Consenso vem dessa nota "
        "(abaixo de 1,5 Compra forte, 1,5–2,5 Compra, 2,5–3,5 Manter, 3,5–4,5 Venda, acima Venda forte). "
        "Preço-alvo = consenso para 12 meses, na moeda da ação; Potencial = preço-alvo médio / preço atual − 1. "
        "Analistas (alvo) = quantos analistas publicaram preço-alvo, que pode ser diferente do número de recomendações. "
        "Nas ADRs de balcão mapeadas, as recomendações e o potencial são os da ação na bolsa de origem, e o preço-alvo "
        "é convertido para a escala da ADR. ETFs ficam de fora, porque não têm cobertura de analistas. Dados atualizados a cada 6 horas."
    )


# ── Navegação agrupada (Sidebar) ─────────────────────────────────────────────
PAGES.update({
    "stock_analysis": st.Page(page_stock_analysis, title="Stock Analysis", icon="📈", url_path="stock-analysis", default=True),
    "stock_statistics": st.Page(page_stock_statistics, title="Stock Statistics", icon="📊", url_path="stock-statistics"),
    "relative_value": st.Page(page_relative_value, title="Relative Value", icon="⚖️", url_path="relative-value"),
    "etfs": st.Page(page_etfs, title="ETFs", icon="📦", url_path="etfs"),
    "compare_etfs": st.Page(page_compare_etfs, title="Comparação ETFs", icon="🔀", url_path="comparacao-etfs"),
    "ranking_rs": st.Page(page_ranking_rs, title="Ranking + RS", icon="🏆", url_path="ranking-rs"),
    "pullback_scanner": st.Page(page_pullback_scanner, title="Pullback Scanner", icon="🎯", url_path="pullback-scanner"),
    "bb_breakout": st.Page(page_bb_breakout, title="BB Breakout Scanner", icon="📡", url_path="bb-breakout"),
    "neighbourhood": st.Page(page_neighbourhood, title="Neighbourhood", icon="🧭", url_path="neighbourhood"),
    "multiples": st.Page(page_multiples, title="Múltiplos", icon="💼", url_path="multiplos"),
    "analyst_recs": st.Page(page_analyst_recommendations, title="Recomendações Analistas", icon="📝", url_path="recomendacoes-analistas"),
})

nav = st.navigation(
    {
        "Análise Individual": [
            PAGES["stock_analysis"],
            PAGES["stock_statistics"],
            PAGES["relative_value"],
        ],
        "ETFs & Índices": [
            PAGES["etfs"],
            PAGES["compare_etfs"],
        ],
        "Scanners Técnicos": [
            PAGES["ranking_rs"],
            PAGES["pullback_scanner"],
        ],
        "Radar & Fundamentalista": [
            PAGES["bb_breakout"],
            PAGES["neighbourhood"],
            PAGES["multiples"],
            PAGES["analyst_recs"],
        ],
    },
    expanded=True,
)
nav.run()
