#!/usr/bin/env python3
"""Rebuild out/coverage_cap.csv (T12) from out/windows.f64.gz (lab artifact; SHA in windows_index.json)."""
import tables
tables.coverage_cap(tables.Data())
print("coverage_cap.csv written")
