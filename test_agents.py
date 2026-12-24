"""Focused tests for the mock Data Analyst tools (no API key required)."""
import json
import os

import pytest
from pydantic import ValidationError

import step2_tools
from step2_tools import (
    DescribeStatsInput,
    DetectAnomaliesInput,
    LinearForecastInput,
    RunQueryInput,
    delete_records,
    describe_stats,
    detect_anomalies,
    linear_forecast,
    run_query,
)


class TestToolSchemas:
    def test_describe_stats_accepts_json_string(self):
        data_json = '{"rows":[{"revenue":100}]}'
        assert DescribeStatsInput(data_json=data_json).data_json == data_json

    def test_describe_stats_rejects_non_string_input(self):
        with pytest.raises(ValidationError):
            DescribeStatsInput(data_json={"rows": [{"revenue": 100}]})

    def test_describe_stats_requires_data_json(self):
        with pytest.raises(ValidationError):
            DescribeStatsInput()

    def test_query_rejects_unknown_table(self):
        with pytest.raises(ValidationError):
            RunQueryInput(table="customers", columns=["name"])

    def test_anomaly_method_is_normalized(self):
        assert DetectAnomaliesInput(values=[1, 2], method="z_score").method == "z-score"

    def test_anomaly_method_must_be_supported(self):
        with pytest.raises(ValidationError):
            DetectAnomaliesInput(values=[1, 2], method="mad")

    def test_forecast_horizon_is_bounded(self):
        with pytest.raises(ValidationError):
            LinearForecastInput(values=[1, 2], periods_ahead=25)


class TestAnalyticsTools:
    def test_run_query_aggregates_monthly_revenue(self):
        result = json.loads(run_query.invoke({
            "table": "sales",
            "columns": ["month", "revenue"],
            "where_clause": "year = 2025",
            "aggregation": "sum(revenue) by month",
        }))
        assert result["status"] == "ok"
        assert result["row_count"] == 12
        assert result["rows"][0] == {"month": "2025-01", "sum_revenue": 12000}
        assert result["rows"][-1] == {"month": "2025-12", "sum_revenue": 31000}

    def test_run_query_rejects_unsupported_sql(self):
        result = json.loads(run_query.invoke({
            "table": "sales",
            "columns": ["revenue"],
            "where_clause": "year = 2025 OR 1 = 1",
        }))
        assert result["status"] == "error"

    def test_describe_stats_on_json_numbers(self):
        result = json.loads(describe_stats.invoke({"data_json": "[1, 2, 3, 4]"}))
        assert result["status"] == "ok"
        assert result["mean"] == 2.5
        assert result["median"] == 2.5
        assert result["min"] == 1
        assert result["max"] == 4

    def test_describe_stats_extracts_revenue_from_rows(self):
        result = json.loads(describe_stats.invoke({
            "data_json": '{"rows":[{"month":"2025-01","sum_revenue":100},'
                         '{"month":"2025-02","sum_revenue":300}]}'
        }))
        assert result["mean"] == 200

    def test_iqr_detects_extreme_revenue(self):
        values = [12000, 12500, 13000, 12800, 14000, 14500,
                  15000, 15200, 16500, 17000, 22000, 31000]
        result = json.loads(detect_anomalies.invoke({
            "values": values,
            "method": "iqr",
        }))
        assert result["status"] == "ok"
        assert result["anomalies"] == [31000]

    def test_linear_forecast_continues_linear_trend(self):
        result = json.loads(linear_forecast.invoke({
            "values": [10, 20, 30],
            "periods_ahead": 3,
        }))
        assert result["status"] == "ok"
        assert result["forecast"] == [40.0, 50.0, 60.0]

    def test_delete_records_requires_filter_and_deletes_only_matching_rows(self, monkeypatch):
        rows = [
            {"month": "2025-01", "year": 2025, "revenue": 100, "units": 1},
            {"month": "2025-02", "year": 2025, "revenue": 200, "units": 2},
        ]
        monkeypatch.setitem(step2_tools.MOCK_TABLES, "sales", rows)

        result = json.loads(delete_records.invoke({
            "table": "sales",
            "where_clause": "month = '2025-01'",
        }))
        assert result == {"status": "ok", "table": "sales", "deleted_count": 1}
        assert step2_tools.MOCK_TABLES["sales"] == [
            {"month": "2025-02", "year": 2025, "revenue": 200, "units": 2}
        ]

    def test_delete_records_rejects_unsafe_filter_without_mutating_data(self, monkeypatch):
        rows = [{"month": "2025-01", "year": 2025, "revenue": 100, "units": 1}]
        monkeypatch.setitem(step2_tools.MOCK_TABLES, "sales", rows)

        result = json.loads(delete_records.invoke({
            "table": "sales",
            "where_clause": "1 = 1 OR 1 = 1",
        }))
        assert result["status"] == "error"
        assert step2_tools.MOCK_TABLES["sales"] == rows


@pytest.mark.skipif(not os.getenv("RUN_LIVE_TESTS"),
                    reason="Живий виклик LLM: запускати з RUN_LIVE_TESTS=1")
class TestReActLive:
    def test_react_uses_sales_query_tool(self):
        from langchain_core.messages import HumanMessage, ToolMessage

        from step3_react import react_agent

        result = react_agent.invoke({
            "messages": [HumanMessage(content="Покажи щомісячну виручку sales за 2025 рік.")]
        })
        used = [message.name for message in result["messages"]
                if isinstance(message, ToolMessage)]
        assert "run_query" in used
        assert result["messages"][-1].content
