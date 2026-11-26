"""
Nasdaq-100 Index Components — Lista estática de referência
Composição e pesos do índice em 08/09/2026 — 102 papéis de 101 empresas
(Alphabet entra com duas classes de ação, GOOGL e GOOG).
Fontes cruzadas: slickcharts.com/nasdaq100 (pesos) e api.nasdaq.com (lista
oficial de componentes). Setores na nomenclatura GICS.

Cadência do índice: a composição é reconstituída uma vez por ano, após o
fechamento da terceira sexta-feira de dezembro — fora isso, só há substituição
forçada (aquisição, deslistagem, saída da Nasdaq). Já os pesos mudam todo dia
com o preço; o rebalanceamento trimestral apenas atualiza ações em circulação,
free float e os tetos de concentração do índice.
Ou seja: a lista de tickers envelhece devagar, os pesos envelhecem rápido.
"""

# (ticker, nome_da_empresa, setor, peso_pct)
NASDAQ_COMPONENTS = [
    # ── Information Technology — 57.58% ─────────────────────────────────
    ("NVDA",  "NVIDIA Corporation",                    "Information Technology", 13.05),
    ("AAPL",  "Apple Inc.",                            "Information Technology", 11.04),
    ("MSFT",  "Microsoft Corporation",                 "Information Technology",  8.73),
    ("AVGO",  "Broadcom Inc.",                         "Information Technology",  4.20),
    ("MU",    "Micron Technology, Inc.",               "Information Technology",  2.76),
    ("AMD",   "Advanced Micro Devices, Inc.",          "Information Technology",  1.98),
    ("ASML",  "ASML Holding N.V.",                     "Information Technology",  1.62),
    ("INTC",  "Intel Corporation",                     "Information Technology",  1.33),
    ("CSCO",  "Cisco Systems, Inc.",                   "Information Technology",  1.03),
    ("PLTR",  "Palantir Technologies Inc.",            "Information Technology",  0.99),
    ("LRCX",  "Lam Research Corporation",              "Information Technology",  0.96),
    ("AMAT",  "Applied Materials, Inc.",               "Information Technology",  0.89),
    ("ARM",   "Arm Holdings plc",                      "Information Technology",  0.67),
    ("PANW",  "Palo Alto Networks, Inc.",              "Information Technology",  0.66),
    ("SNDK",  "Sandisk Corporation",                   "Information Technology",  0.63),
    ("KLAC",  "KLA Corporation",                       "Information Technology",  0.59),
    ("TXN",   "Texas Instruments Incorporated",        "Information Technology",  0.56),
    ("CRWD",  "CrowdStrike Holdings, Inc.",            "Information Technology",  0.51),
    ("STX",   "Seagate Technology Holdings plc",       "Information Technology",  0.50),
    ("MRVL",  "Marvell Technology, Inc.",              "Information Technology",  0.49),
    ("QCOM",  "QUALCOMM Incorporated",                 "Information Technology",  0.45),
    ("ADI",   "Analog Devices, Inc.",                  "Information Technology",  0.42),
    ("WDC",   "Western Digital Corporation",           "Information Technology",  0.42),
    ("SHOP",  "Shopify Inc.",                          "Information Technology",  0.41),
    ("FTNT",  "Fortinet, Inc.",                        "Information Technology",  0.27),
    ("ADBE",  "Adobe Inc.",                            "Information Technology",  0.24),
    ("INTU",  "Intuit Inc.",                           "Information Technology",  0.21),
    ("LITE",  "Lumentum Holdings Inc.",                "Information Technology",  0.21),
    ("CDNS",  "Cadence Design Systems, Inc.",          "Information Technology",  0.19),
    ("DDOG",  "Datadog, Inc.",                         "Information Technology",  0.18),
    ("SNPS",  "Synopsys, Inc.",                        "Information Technology",  0.18),
    ("MPWR",  "Monolithic Power Systems, Inc.",        "Information Technology",  0.14),
    ("NXPI",  "NXP Semiconductors N.V.",               "Information Technology",  0.14),
    ("TER",   "Teradyne, Inc.",                        "Information Technology",  0.14),
    ("CRWV",  "CoreWeave, Inc.",                       "Information Technology",  0.13),
    ("MSTR",  "Strategy Inc",                          "Information Technology",  0.13),
    ("ALAB",  "Astera Labs, Inc.",                     "Information Technology",  0.12),
    ("ADSK",  "Autodesk, Inc.",                        "Information Technology",  0.11),
    ("WDAY",  "Workday, Inc.",                         "Information Technology",  0.11),
    ("MCHP",  "Microchip Technology Incorporated",     "Information Technology",  0.10),
    ("ROP",   "Roper Technologies, Inc.",              "Information Technology",  0.09),

    # ── Communication Services — 15.72% ─────────────────────────────────
    ("GOOGL", "Alphabet Inc. (Class A)",               "Communication Services",  5.09),
    ("GOOG",  "Alphabet Inc. (Class C)",               "Communication Services",  4.75),
    ("META",  "Meta Platforms, Inc.",                  "Communication Services",  3.76),
    ("NFLX",  "Netflix, Inc.",                         "Communication Services",  0.76),
    ("TMUS",  "T-Mobile US, Inc.",                     "Communication Services",  0.46),
    ("APP",   "AppLovin Corporation",                  "Communication Services",  0.25),
    ("CMCSA", "Comcast Corporation",                   "Communication Services",  0.22),
    ("WBD",   "Warner Bros. Discovery, Inc.",          "Communication Services",  0.17),
    ("NBIS",  "Nebius Group N.V.",                     "Communication Services",  0.16),
    ("TTWO",  "Take-Two Interactive Software, Inc.",   "Communication Services",  0.10),

    # ── Consumer Discretionary — 12.21% ─────────────────────────────────
    ("AMZN",  "Amazon.com, Inc.",                      "Consumer Discretionary",  6.63),
    ("TSLA",  "Tesla, Inc.",                           "Consumer Discretionary",  3.46),
    ("BKNG",  "Booking Holdings Inc.",                 "Consumer Discretionary",  0.33),
    ("SBUX",  "Starbucks Corporation",                 "Consumer Discretionary",  0.28),
    ("PDD",   "PDD Holdings Inc.",                     "Consumer Discretionary",  0.27),
    ("ABNB",  "Airbnb, Inc.",                          "Consumer Discretionary",  0.25),
    ("MELI",  "MercadoLibre, Inc.",                    "Consumer Discretionary",  0.23),
    ("DASH",  "DoorDash, Inc.",                        "Consumer Discretionary",  0.21),
    ("MAR",   "Marriott International, Inc.",          "Consumer Discretionary",  0.21),
    ("ORLY",  "O'Reilly Automotive, Inc.",             "Consumer Discretionary",  0.17),
    ("ROST",  "Ross Stores, Inc.",                     "Consumer Discretionary",  0.17),

    # ── Industrials — 6.73% ─────────────────────────────────────────────
    ("SPCX",  "Space Exploration Technologies Corp.",  "Industrials",  4.83),
    ("ADP",   "Automatic Data Processing, Inc.",       "Industrials",  0.26),
    ("CSX",   "CSX Corporation",                       "Industrials",  0.22),
    ("CTAS",  "Cintas Corporation",                    "Industrials",  0.19),
    ("HON",   "Honeywell International Inc.",          "Industrials",  0.16),
    ("PCAR",  "PACCAR Inc",                            "Industrials",  0.15),
    ("FAST",  "Fastenal Company",                      "Industrials",  0.14),
    ("HONA",  "Honeywell Aerospace Inc.",              "Industrials",  0.12),
    ("AXON",  "Axon Enterprise, Inc.",                 "Industrials",  0.10),
    ("FER",   "Ferrovial N.V.",                        "Industrials",  0.10),
    ("PAYX",  "Paychex, Inc.",                         "Industrials",  0.10),
    ("RKLB",  "Rocket Lab Corporation",                "Industrials",  0.10),
    ("TRI",   "Thomson Reuters Corporation",           "Industrials",  0.10),
    ("ODFL",  "Old Dominion Freight Line, Inc.",       "Industrials",  0.09),
    ("CPRT",  "Copart, Inc.",                          "Industrials",  0.07),

    # ── Consumer Staples — 4.10% ────────────────────────────────────────
    ("WMT",   "Walmart Inc.",                          "Consumer Staples",  2.01),
    ("COST",  "Costco Wholesale Corporation",          "Consumer Staples",  0.96),
    ("PEP",   "PepsiCo, Inc.",                         "Consumer Staples",  0.45),
    ("MNST",  "Monster Beverage Corporation",          "Consumer Staples",  0.20),
    ("MDLZ",  "Mondelez International, Inc.",          "Consumer Staples",  0.19),
    ("CCEP",  "Coca-Cola Europacific Partners PLC",    "Consumer Staples",  0.11),
    ("KDP",   "Keurig Dr Pepper Inc.",                 "Consumer Staples",  0.11),
    ("KHC",   "The Kraft Heinz Company",               "Consumer Staples",  0.07),

    # ── Health Care — 2.10% ─────────────────────────────────────────────
    ("AMGN",  "Amgen Inc.",                            "Health Care",  0.51),
    ("GILD",  "Gilead Sciences, Inc.",                 "Health Care",  0.44),
    ("VRTX",  "Vertex Pharmaceuticals Incorporated",   "Health Care",  0.32),
    ("ISRG",  "Intuitive Surgical, Inc.",              "Health Care",  0.30),
    ("REGN",  "Regeneron Pharmaceuticals, Inc.",       "Health Care",  0.20),
    ("IDXX",  "IDEXX Laboratories, Inc.",              "Health Care",  0.10),
    ("ALNY",  "Alnylam Pharmaceuticals, Inc.",         "Health Care",  0.08),
    ("DXCM",  "DexCom, Inc.",                          "Health Care",  0.08),
    ("GEHC",  "GE HealthCare Technologies Inc.",       "Health Care",  0.07),

    # ── Utilities — 0.64% ───────────────────────────────────────────────
    ("CEG",   "Constellation Energy Corporation",      "Utilities",  0.26),
    ("AEP",   "American Electric Power Company, Inc.", "Utilities",  0.16),
    ("EXC",   "Exelon Corporation",                    "Utilities",  0.11),
    ("XEL",   "Xcel Energy Inc.",                      "Utilities",  0.11),

    # ── Materials — 0.52% ───────────────────────────────────────────────
    ("LIN",   "Linde plc",                             "Materials",  0.52),

    # ── Energy — 0.28% ──────────────────────────────────────────────────
    ("BKR",   "Baker Hughes Company",                  "Energy",  0.15),
    ("FANG",  "Diamondback Energy, Inc.",              "Energy",  0.13),

    # ── Financials — 0.11% ──────────────────────────────────────────────
    ("PYPL",  "PayPal Holdings, Inc.",                 "Financials",  0.11),
]
