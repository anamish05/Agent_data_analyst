"""КРОК 2. Інструменти mock-аналітики продажів із Pydantic-валідацією.

Безпечні інструменти: run_query, describe_stats, detect_anomalies,
linear_forecast. delete_records змінює лише mock-дані та потребує HITL.

Запуск:  .venv/bin/python step2_tools.py
"""
import json
import re
from statistics import mean, median, pstdev
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator


MOCK_TABLES: dict[str, list[dict[str, Any]]] = {
    "sales": [
        {"month": f"2025-{month:02d}", "year": 2025, "revenue": revenue, "units": units}
        for month, revenue, units in zip(
            range(1, 13),
            [12000, 12500, 13000, 12800, 14000, 14500,
             15000, 15200, 16500, 17000, 22000, 31000],
            [120, 124, 131, 127, 140, 145, 151, 153, 164, 170, 218, 305],
        )
    ]
}

TABLE_COLUMNS = {"sales": {"month", "year", "revenue", "units"}}
WHERE_PATTERN = re.compile(
    r"""^\s*([A-Za-z_]\w*)\s*(=|!=|>=|<=|>|<)\s*
    (?:'([^']*)'|"([^"]*)"|([-+]?\d+(?:\.\d+)?))\s*$""",
    re.VERBOSE,
)
AGGREGATION_PATTERN = re.compile(
    r"^\s*(sum|avg|mean|count|min|max)\s*\(\s*([A-Za-z_]\w*|\*)\s*\)"
    r"(?:\s+by\s+([A-Za-z_]\w*))?\s*$",
    re.IGNORECASE,
)


def _parse_where_clause(where_clause: str | None, table: str):
    if not where_clause:
        return lambda row: row is not None
    match = WHERE_PATTERN.fullmatch(where_clause)
    if not match:
        raise ValueError(
            "where_clause must be one comparison, e.g. year = 2025 "
            "or month >= '2025-06'"
        )
    column, operator, single_quoted, double_quoted, number = match.groups()
    if column not in TABLE_COLUMNS[table]:
        raise ValueError(f"Unknown column in where_clause: {column}")
    raw_value = single_quoted if single_quoted is not None else double_quoted
    expected: Any = float(number) if number is not None and "." in number else (
        int(number) if number is not None else raw_value
    )

    def matches(row: dict[str, Any]) -> bool:
        actual = row[column]
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            left, right = float(actual), float(expected)
            if operator == "=":
                return left == right
            if operator == "!=":
                return left != right
            if operator == ">":
                return left > right
            if operator == ">=":
                return left >= right
            if operator == "<":
                return left < right
            return left <= right
        else:
            left, right = str(actual), str(expected)
        if operator == "=":
            return left == right
        if operator == "!=":
            return left != right
        if operator == ">":
            return left > right
        if operator == ">=":
            return left >= right
        if operator == "<":
            return left < right
        return left <= right

    return matches


class RunQueryInput(BaseModel):
    table: str = Field(..., description="Mock table name; currently 'sales'")
    columns: list[str] = Field(..., description="Columns to return or aggregate")
    where_clause: str | None = Field(
        None, description="One safe comparison, e.g. year = 2025"
    )
    aggregation: str | None = Field(
        None, description="Optional aggregation, e.g. 'sum(revenue) by month'"
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, value: str) -> str:
        if value not in TABLE_COLUMNS:
            raise ValueError(f"Unsupported table: {value}")
        return value


class DescribeStatsInput(BaseModel):
    data_json: str = Field(..., description="JSON array of numbers or row objects")


class DetectAnomaliesInput(BaseModel):
    values: list[float] = Field(..., min_length=2)
    method: str = Field(default="z-score", description="'z-score' or 'iqr'")

    @field_validator("method")
    @classmethod
    def validate_method(cls, value: str) -> str:
        normalized = value.lower().replace("_", "-")
        if normalized not in {"z-score", "iqr"}:
            raise ValueError("method must be 'z-score' or 'iqr'")
        return normalized


class LinearForecastInput(BaseModel):
    values: list[float] = Field(..., min_length=2)
    periods_ahead: int = Field(..., ge=1, le=24)


class DeleteRecordsInput(BaseModel):
    table: str = Field(..., description="Mock table name; currently 'sales'")
    where_clause: str = Field(
        ..., min_length=1, description="Required filter for records to delete"
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, value: str) -> str:
        if value not in TABLE_COLUMNS:
            raise ValueError(f"Unsupported table: {value}")
        return value


@tool(args_schema=RunQueryInput)
def run_query(
    table: str,
    columns: list[str],
    where_clause: str | None = None,
    aggregation: str | None = None,
) -> str:
    """Виконує безпечний SQL-подібний запит до mock-таблиці продажів."""
    try:
        valid_columns = TABLE_COLUMNS[table]
        if not columns or any(column not in valid_columns for column in columns):
            raise ValueError(f"columns must be selected from {sorted(valid_columns)}")
        predicate = _parse_where_clause(where_clause, table)
        rows = [row for row in MOCK_TABLES[table] if predicate(row)]

        if aggregation:
            match = AGGREGATION_PATTERN.fullmatch(aggregation)
            if not match:
                raise ValueError(
                    "Unsupported aggregation; use sum/avg/count/min/max(column) "
                    "optionally followed by 'by column'"
                )
            operation, value_column, group_column = match.groups()
            operation = operation.lower()
            if value_column != "*" and value_column not in valid_columns:
                raise ValueError(f"Unknown aggregation column: {value_column}")
            if group_column and group_column not in valid_columns:
                raise ValueError(f"Unknown grouping column: {group_column}")
            if value_column != "*" and value_column not in columns:
                raise ValueError("Include the aggregated column in columns")

            groups: dict[Any, list[dict[str, Any]]] = {}
            for row in rows:
                key = row[group_column] if group_column else None
                groups.setdefault(key, []).append(row)
            aggregated_rows = []
            for key, group_rows in groups.items():
                values = (
                    [row[value_column] for row in group_rows]
                    if value_column != "*"
                    else []
                )
                if operation == "count":
                    result = len(group_rows) if value_column == "*" else len(values)
                else:
                    if not values or not all(
                        isinstance(value, (int, float)) for value in values
                    ):
                        raise ValueError(f"{operation} requires a numeric column")
                    numeric_values = [float(value) for value in values]
                    result = {
                        "sum": sum(numeric_values),
                        "avg": mean(numeric_values),
                        "mean": mean(numeric_values),
                        "min": min(numeric_values),
                        "max": max(numeric_values),
                    }[operation]
                output = {group_column: key} if group_column else {}
                output[f"{operation}_{value_column.replace('*', 'rows')}"] = result
                aggregated_rows.append(output)
            result_rows = aggregated_rows
        else:
            result_rows = [{column: row[column] for column in columns} for row in rows]

        return json.dumps(
            {"status": "ok", "table": table, "rows": result_rows, "row_count": len(result_rows)},
            ensure_ascii=False,
        )
    except (KeyError, TypeError, ValueError) as error:
        return json.dumps({"status": "error", "table": table, "error": str(error)})


@tool(args_schema=DescribeStatsInput)
def describe_stats(data_json: str) -> str:
    """Обчислює mean, median, population std, min та max для JSON-даних."""
    try:
        data = json.loads(data_json)
        if isinstance(data, dict):
            data = data.get("rows")
        if not isinstance(data, list):
            raise ValueError("data_json must contain a JSON array or query result with rows")
        if data and isinstance(data[0], dict):
            column = "revenue" if "revenue" in data[0] else None
            values = [
                row[column] if column else next(
                    value for key, value in row.items()
                    if key != "year" and isinstance(value, (int, float))
                )
                for row in data
            ]
        else:
            values = data
        if not values or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in values
        ):
            raise ValueError("data_json must contain numeric values or numeric rows")
        numeric_values = [float(value) for value in values]
        return json.dumps({
            "status": "ok",
            "count": len(numeric_values),
            "mean": mean(numeric_values),
            "median": median(numeric_values),
            "std": pstdev(numeric_values),
            "min": min(numeric_values),
            "max": max(numeric_values),
        })
    except (json.JSONDecodeError, KeyError, StopIteration, TypeError, ValueError) as error:
        return json.dumps({"status": "error", "error": str(error)})


@tool(args_schema=DetectAnomaliesInput)
def detect_anomalies(values: list[float], method: str = "z-score") -> str:
    """Знаходить аномальні значення методом z-score або IQR."""
    if method == "iqr":
        ordered = sorted(values)
        midpoint = len(ordered) // 2
        lower_half = ordered[:midpoint]
        upper_half = ordered[(len(ordered) + 1) // 2:]
        q1, q3 = median(lower_half), median(upper_half)
        lower_bound, upper_bound = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        anomalies = [value for value in values if value < lower_bound or value > upper_bound]
        details = {"lower_bound": lower_bound, "upper_bound": upper_bound}
    else:
        average, deviation = mean(values), pstdev(values)
        scores = [0.0 if deviation == 0 else (value - average) / deviation for value in values]
        anomalies = [value for value, score in zip(values, scores) if abs(score) > 2]
        details = {"threshold": 2, "scores": scores}
    return json.dumps({
        "status": "ok", "method": method, "anomalies": anomalies, **details
    })


@tool(args_schema=LinearForecastInput)
def linear_forecast(values: list[float], periods_ahead: int) -> str:
    """Будує лінійний прогноз методом найменших квадратів."""
    count = len(values)
    x_mean = (count - 1) / 2
    y_mean = mean(values)
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    slope = sum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(values)
    ) / denominator
    intercept = y_mean - slope * x_mean
    forecasts = [
        intercept + slope * index
        for index in range(count, count + periods_ahead)
    ]
    return json.dumps({
        "status": "ok",
        "method": "linear least squares",
        "slope_per_period": slope,
        "forecast": forecasts,
    })


@tool(args_schema=DeleteRecordsInput)
def delete_records(table: str, where_clause: str) -> str:
    """Видаляє записи з mock-таблиці; ризикова дія, потребує підтвердження HITL."""
    try:
        predicate = _parse_where_clause(where_clause, table)
        before = len(MOCK_TABLES[table])
        MOCK_TABLES[table][:] = [
            row for row in MOCK_TABLES[table] if not predicate(row)
        ]
        return json.dumps({
            "status": "ok",
            "table": table,
            "deleted_count": before - len(MOCK_TABLES[table]),
        })
    except (KeyError, TypeError, ValueError) as error:
        return json.dumps({"status": "error", "table": table, "error": str(error)})


all_tools = [run_query, describe_stats, detect_anomalies, linear_forecast, delete_records]
safe_tools = [run_query, describe_stats, detect_anomalies, linear_forecast]


if __name__ == "__main__":
    print("Mock sales rows:", len(MOCK_TABLES["sales"]))
    print(run_query.invoke({
        "table": "sales", "columns": ["month", "revenue"],
        "where_clause": "year = 2025", "aggregation": "sum(revenue) by month",
    }))
    print(describe_stats.invoke({"data_json": "[12000, 12500, 13000, 12800]"}))
    print(detect_anomalies.invoke({
        "values": [12000, 12500, 13000, 12800, 14000, 14500,
                   15000, 15200, 16500, 17000, 22000, 31000],
        "method": "iqr",
    }))
    print(linear_forecast.invoke({
        "values": [12000, 12500, 13000, 12800], "periods_ahead": 3,
    }))
