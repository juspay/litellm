import { describe, expect, it } from "vitest";

import { errorClasses, errorSeries, errorTotals, UNKNOWN_ERROR_CLASS, type ErrorStat } from "./errorStats";

const stat = (timeBucket: string, errorClass: string, count: number): ErrorStat => ({
  time_bucket: timeBucket,
  extracted_error: errorClass,
  count,
});

describe("error totals", () => {
  it("sums each error class across buckets and lists the most frequent first", () => {
    const stats = [
      stat("2026-01-01T00:00:00Z", "RateLimitError", 5),
      stat("2026-01-01T00:02:00Z", "RateLimitError", 3),
      stat("2026-01-01T00:00:00Z", "AuthenticationError", 9),
    ];

    expect(errorTotals(stats)).toEqual([
      { name: "AuthenticationError", value: 9 },
      { name: "RateLimitError", value: 8 },
    ]);
  });

  it("groups rows the proxy could not classify under one unknown bucket", () => {
    const stats = [stat("2026-01-01T00:00:00Z", "", 2), stat("2026-01-01T00:00:00Z", "", 4)];

    expect(errorTotals(stats)).toEqual([{ name: UNKNOWN_ERROR_CLASS, value: 6 }]);
  });

  it("reports no classes when there were no failures", () => {
    expect(errorTotals([])).toEqual([]);
    expect(errorClasses([])).toEqual([]);
  });
});

describe("error series", () => {
  it("gives every class its own column and fills a bucket a class missed with zero", () => {
    const stats = [
      stat("2026-01-01T00:00:00Z", "RateLimitError", 5),
      stat("2026-01-01T00:02:00Z", "AuthenticationError", 3),
    ];

    const rows = errorSeries(stats);

    expect(rows).toHaveLength(2);
    expect(rows[0]).toMatchObject({ RateLimitError: 5, AuthenticationError: 0 });
    expect(rows[1]).toMatchObject({ RateLimitError: 0, AuthenticationError: 3 });
  });

  it("orders buckets by time regardless of how the proxy ordered the rows", () => {
    const stats = [
      stat("2026-01-01T00:04:00Z", "RateLimitError", 1),
      stat("2026-01-01T00:00:00Z", "RateLimitError", 2),
    ];

    expect(errorSeries(stats).map((row) => row.RateLimitError)).toEqual([2, 1]);
  });

  it("drops a row whose timestamp cannot be placed on a time axis", () => {
    const stats = [stat("", "RateLimitError", 7), stat("2026-01-01T00:00:00Z", "RateLimitError", 2)];

    const rows = errorSeries(stats);

    expect(rows).toHaveLength(1);
    expect(rows[0].RateLimitError).toBe(2);
  });

  it("adds up rows that land in the same bucket for the same class", () => {
    const stats = [
      stat("2026-01-01T00:00:00Z", "RateLimitError", 2),
      stat("2026-01-01T00:00:00Z", "RateLimitError", 3),
    ];

    expect(errorSeries(stats)[0].RateLimitError).toBe(5);
  });
});
