# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The market data this example's tools read, and the frames derived from it.

Adapted from the Knowledge Foundation market demo's market-analytics service: the pack, Parquet and DuckDB loading
are replaced by this example's CSV files in `data/`; the derived frames and everything the tools compute are unchanged.
`Pack` holds the settings, `MarketData` loads and derives the tables once.

Every timestamp inside is tz-naive UTC datetime64[ns]. cudf.pandas cannot hold a tz-aware column on the GPU: one such
column sends every operation on its frame back to pandas. So `utc_naive` normalizes the tables once here,
tools/__init__.py converts the arguments to naive UTC, and models.UtcDatetime restores the UTC offset ("Z") when a
result is serialized.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from datetime import date
from datetime import datetime
from datetime import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .models import InvalidRequest

FEATURES = ("adjusted_return_1d", "adjusted_return_5d", "realized_volatility_20d", "log_volume_deviation_20d")
SENTIMENT_SCORES = {"negative": -1, "neutral": 0, "positive": 1}
@dataclass(frozen=True)
class Universe:
    description: str
    query: str  # pandas query over the assets table (trusted configuration)


@dataclass(frozen=True)
class Pack:
    root: Path  # the example's data/ directory
    source_id: str
    database_name: str
    news_table: str | None  # None: no ticker-linked news, and the news tools are unavailable
    session_close: timedelta  # added to trading_date to timestamp a daily bar (UTC)
    universes: dict[str, Universe]
    graph_window: tuple[date, date]
    graph_mode: str  # full_correlation | sparse_declared_peers
    prediction: dict[str, Any]

    @classmethod
    def load(cls, root: Path) -> Pack:
        """This example's settings (scenario.json holds the same definitions in prose)."""
        return cls(
            root=root,
            source_id="market_data",
            database_name="market",
            news_table="company_news",
            session_close=timedelta(hours=21),
            universes={
                "all": Universe(description="every issuer", query="asset_id == asset_id"),
                "top_12": Universe(description="the 12 most liquid issuers", query="liquidity_rank <= 12"),
            },
            graph_window=(date(2026, 6, 1), date(2026, 8, 31)),
            graph_mode="sparse_declared_peers",
            prediction={
                "anchor": "2026-08-24T21:00:00+00:00",
                "horizon_sessions": 5,
                "population": "top_12",
                "templates": [
                    {
                        "id": "positive_return",
                        "pql": "PREDICT COUNT(return_outcomes.* WHERE return_outcomes.positive_return = true, 0, 5, days) > 0 "
                        "FOR EACH asset_entities.asset_id",
                    }
                ],
            },
        )

    def table(self, name: str) -> Path:
        return self.root / f"{name}.csv"


@dataclass(frozen=True)
class MarketData:
    """Everything the daily market tools read, derived once from the pack tables."""

    pack: Pack
    prices: pd.DataFrame  # asset_id, trading_date, timestamp, session, adjusted_close, volume, returns
    features: pd.DataFrame  # asset_id, timestamp and the four anomaly FEATURES
    news: pd.DataFrame  # news_id, asset_id, published_at, source_name, sentiment_label, session
    edges: pd.DataFrame  # source, target, correlation, weight (both directions)
    graph: nx.DiGraph
    universes: dict[str, tuple[str, ...]]
    aliases: dict[str, tuple[str, ...]]  # normalized asset id, ticker, name or name prefix -> asset ids
    # What the GPU engine keeps on the device between calls (tools/anomaly_gpu.py): the data never changes
    resident: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def load(cls, pack: Pack) -> MarketData:
        prices = _prices(pack)
        edges = _edges(pack, prices)
        return cls(
            pack=pack,
            prices=prices,
            features=_features(prices),
            news=_news(pack, prices),
            edges=edges,
            graph=nx.from_pandas_edgelist(edges, "source", "target", ["weight"], create_using=nx.DiGraph),
            universes=_universes(pack),
            aliases=_aliases(pack),
        )

    def universe(self, universe_id: str) -> tuple[str, ...]:
        try:
            return self.universes[universe_id]
        except KeyError:
            raise InvalidRequest(f"unknown universe {universe_id!r}; use one of {sorted(self.universes)}") from None

    def resolve_assets(self, references: list[str]) -> list[str]:
        """Map asset ids, tickers, company names or unique leading words of a name to asset ids, in order."""
        resolved: list[str] = []
        for reference in references:
            matches = self.aliases.get(_normalized(reference), ())
            if not matches:
                raise InvalidRequest(f"unknown asset {reference!r}")
            if len(matches) > 1:  # a shared leading word can match thousands of assets: name only a few
                examples = list(matches[:5])
                raise InvalidRequest(f"ambiguous asset {reference!r}: matches {len(matches)} assets, e.g. {examples}")
            if matches[0] not in resolved:
                resolved.append(matches[0])
        return resolved


def utc_naive(values: pd.Series) -> pd.Series:
    """Dates or timestamps as tz-naive UTC datetime64[ns], the worker's one timestamp model.

    pandas reads a parquet DATE as Python dates and a TIMESTAMP WITH TIME ZONE as tz-aware; cudf reads them as
    naive datetime64 (UTC). Both end up the same here.
    """
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        values = values.dt.tz_convert(None)
    return values.astype("datetime64[ns]")


def _prices(pack: Pack) -> pd.DataFrame:
    columns = ["asset_id", "trading_date", "adjusted_close", "volume", "total_return_1d"]
    prices = pd.read_csv(pack.table("daily_prices"), usecols=columns, parse_dates=["trading_date"])
    prices["trading_date"] = utc_naive(prices["trading_date"])
    prices = prices.sort_values(["asset_id", "trading_date"], ignore_index=True)
    prices["timestamp"] = prices["trading_date"] + pack.session_close
    prices["session"] = prices.groupby("asset_id").cumcount() + 1
    # Rows are sorted by asset, then date, so a shift or rolling window stays inside one asset exactly when the
    # asset has enough earlier sessions. `.where(session > n)` blanks the rows where it would not.
    previous_close = prices["adjusted_close"].shift(1).where(prices["session"] > 1)
    prices["adjusted_return_1d"] = prices["adjusted_close"] / previous_close - 1
    # The close a return over a window starting at this session is measured from, so "the N sessions ending D"
    # are N daily returns: the previous session's close, or this session's own for an asset's first session.
    prices["return_base"] = previous_close.fillna(prices["adjusted_close"])
    # A copy consolidates the columns added one by one: pandas selects rows from it about 3x faster.
    return prices.copy()


def _features(prices: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time price/volume features for the anomaly detector (price_volume_v1)."""
    session = prices["session"]
    # A session with no volume has no log volume (not -inf): it, and the 20 sessions it is a baseline for, drop out.
    volume = prices["volume"].astype("float64")
    log_volume = np.log(volume.where(volume > 0))
    prior_volume = log_volume.shift(1).rolling(20)  # the 20 sessions before this one
    prior_std = prior_volume.std().where(session > 20)
    features = pd.DataFrame(
        {
            "asset_id": prices["asset_id"],
            "timestamp": prices["timestamp"],
            "adjusted_return_1d": prices["total_return_1d"],
            "adjusted_return_5d": prices["adjusted_close"] / prices["adjusted_close"].shift(5).where(session > 5) - 1,
            "realized_volatility_20d": prices["total_return_1d"].rolling(20).std().where(session >= 20),
            "log_volume_deviation_20d": (log_volume - prior_volume.mean()) / prior_std,
        }
    )
    features = features[(prior_std > 0) & features[list(FEATURES)].notna().all(axis=1)]
    return features.astype(dict.fromkeys(FEATURES, "float32")).reset_index(drop=True)


def _news(pack: Pack, prices: pd.DataFrame) -> pd.DataFrame:
    if pack.news_table is None:  # the news tools report news_unavailable and never read it
        types = {"news_id": str, "asset_id": str, "published_at": "datetime64[ns]", "source_name": str}
        types |= {"sentiment_label": str, "session": "int64"}
        return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in types.items()})
    columns = ["news_id", "primary_asset_id", "published_at", "source_name", "sentiment_label"]
    news = pd.read_csv(pack.table(pack.news_table), usecols=columns, parse_dates=["published_at"]).rename(
        columns={"primary_asset_id": "asset_id"}
    )
    news["published_at"] = utc_naive(news["published_at"])
    # Align each article with its asset's first session at or after publication.
    news = pd.merge_asof(
        news.sort_values("published_at"),
        prices[["asset_id", "timestamp", "session"]].sort_values("timestamp"),
        left_on="published_at",
        right_on="timestamp",
        by="asset_id",
        direction="forward",
    )
    # 0 when no session follows the article (sessions start at 1). Not a nullable Int64: cudf.pandas cannot merge
    # it with the int64 price sessions.
    news["session"] = news["session"].fillna(0).astype("int64")
    return news.drop(columns="timestamp").sort_values(["published_at", "news_id"], ignore_index=True)


def _edges(pack: Pack, prices: pd.DataFrame) -> pd.DataFrame:
    """The return-correlation graph over the pack's window: every pair of assets, or only declared peers."""
    start, end = (datetime.combine(day, time()) for day in pack.graph_window)
    window = prices.loc[prices["trading_date"].between(start, end), ["trading_date", "asset_id", "total_return_1d"]]
    if pack.graph_mode == "sparse_declared_peers":
        edges = _peer_correlations(pack, window)
    else:
        edges = _all_correlations(window)
    edges = edges.assign(weight=edges["correlation"].abs().clip(lower=1e-6))
    return edges.sort_values(["source", "target"], ignore_index=True)


def _all_correlations(window: pd.DataFrame) -> pd.DataFrame:
    """Every pair of assets, from a dates x assets matrix: memory grows with the square of the assets."""
    returns = window.pivot(index="trading_date", columns="asset_id", values="total_return_1d")
    matrix = returns.corr().rename_axis(index="source")
    # var_name explicitly: pandas names the melted column after the columns axis, cudf.pandas does not.
    edges = matrix.reset_index().melt(id_vars="source", var_name="target", value_name="correlation")
    edges = edges.dropna(subset=["correlation"])
    return edges[edges["source"] != edges["target"]]


def _peer_correlations(pack: Pack, window: pd.DataFrame) -> pd.DataFrame:
    """Only the declared peers (both directions): memory grows with the pairs, not the square of the assets.

    The same Pearson correlation as DataFrame.corr, over the sessions where both assets have a return: each pair's
    returns are joined on the date, centered on the pair's own means, and summed.
    """
    declared = pd.read_csv(pack.table("asset_relationships"), usecols=["source_asset_id", "target_asset_id"])
    declared.columns = ["source", "target"]
    pairs = pd.concat([declared, declared.rename(columns={"source": "target", "target": "source"})]).drop_duplicates()
    pairs = pairs[pairs["source"] != pairs["target"]]
    returns = window.dropna(subset=["total_return_1d"])
    x = returns.rename(columns={"asset_id": "source", "total_return_1d": "x"})
    y = returns.rename(columns={"asset_id": "target", "total_return_1d": "y"})
    joined = pairs.merge(x, on="source").merge(y, on=["target", "trading_date"])
    keys = ["source", "target"]
    by_pair = joined.groupby(keys)
    dx = joined["x"] - by_pair["x"].transform("mean")
    dy = joined["y"] - by_pair["y"].transform("mean")
    sums = joined[keys].assign(xy=dx * dy, xx=dx * dx, yy=dy * dy).groupby(keys).sum()
    sums = sums[(sums["xx"] > 0) & (sums["yy"] > 0)]  # a single shared session or a flat series has no correlation
    correlation = sums["xy"] / np.sqrt(sums["xx"] * sums["yy"])
    return correlation.rename("correlation").reset_index()


def _universes(pack: Pack) -> dict[str, tuple[str, ...]]:
    assets = pd.read_csv(pack.table("assets"))
    return {
        name: tuple(sorted(assets.query(universe.query)["asset_id"])) for name, universe in pack.universes.items()
    }


def _aliases(pack: Pack) -> dict[str, tuple[str, ...]]:
    # An asset's id is its ticker in this data. A name's leading words also match: "Stioix" finds Stioix Semiconductors.
    rows = pd.read_csv(pack.table("assets"), usecols=["asset_id", "company_name"]).itertuples(index=False)
    exact: dict[str, set[str]] = {}
    prefixes: dict[str, set[str]] = {}
    for asset_id, company_name in rows:
        for name in [asset_id, company_name]:
            exact.setdefault(_normalized(name), set()).add(asset_id)
        words = _normalized(company_name).split()
        for count in range(1, len(words)):
            prefixes.setdefault(" ".join(words[:count]), set()).add(asset_id)
    # An id or full name wins over name prefixes.
    aliases = prefixes | exact
    return {alias: tuple(sorted(asset_ids)) for alias, asset_ids in aliases.items()}


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())
