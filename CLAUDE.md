# Project Rules & Workflow

## Overview

Python CLI script that processes raw intersection traffic events from JSON, validates and cleans the data, generates a summary report, and verifies everything with automated tests.

## Architecture & Conventions

- Use Python 3 standard library for the main script (`process_traffic.py`).
- Use `pytest` for automated tests (`test_process_traffic.py`).
- Keep code modular: separate loading, validation/normalization, aggregation, and report saving into clear functions.
- Add concise docstrings and type hints to every function: Goal ,INPUT values, OUTPUT values, edge cases, one short example

## Data Validation Rules

- Normalize `intersection_id` (strip spaces, uppercase) and `vehicle_type` (strip spaces, lowercase).
- Deduplicate events by `event_id` (keep the first valid occurrence; an invalid copy does not block a later valid one).
- Reject/log invalid records: missing `speed_kmh`, negative `speed_kmh`, `speed_kmh > 250` (sensor fault, reason `sensor_fault`), empty `intersection_id`.
- Flag speeding violations when `speed_kmh > 70`.

## Mandatory Self-Verification Loop

After creating or modifying any code:

1. Run `pytest -v` in the terminal.
2. Run `python process_traffic.py` and verify `report.json` is generated.
3. If any test fails or an edge case breaks, fix the code and re-run until all tests pass.
4. Provide a short Hebrew summary of: what was built, how many records were valid/rejected, and which edge cases are covered by tests.
