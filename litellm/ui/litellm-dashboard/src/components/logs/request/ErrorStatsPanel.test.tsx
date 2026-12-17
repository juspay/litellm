import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import ErrorStatsPanel from "./ErrorStatsPanel";
import type { ErrorStat } from "./errorStats";

const stats: readonly ErrorStat[] = [
  { time_bucket: "2026-01-01T00:00:00Z", extracted_error: "RateLimitError", count: 5 },
  { time_bucket: "2026-01-01T00:00:00Z", extracted_error: "AuthenticationError", count: 9 },
];

describe("ErrorStatsPanel", () => {
  it("lists each error class with its total, most frequent first", () => {
    render(<ErrorStatsPanel stats={stats} timeBucketSize="5 minutes" />);

    const rows = screen.getAllByRole("row").slice(1);
    expect(rows.map((row) => row.textContent)).toEqual(["AuthenticationError9", "RateLimitError5"]);
  });

  it("names the bucket width the counts were grouped in", () => {
    render(<ErrorStatsPanel stats={stats} timeBucketSize="5 minutes" />);

    expect(screen.getByText(/5 minutes/)).toBeInTheDocument();
  });

  it("hides everything when there were no failures", () => {
    const { container } = render(<ErrorStatsPanel stats={[]} timeBucketSize="5 minutes" />);

    expect(container).toBeEmptyDOMElement();
  });

  it("lets a reader drop a class from the chart without hiding its total", () => {
    render(<ErrorStatsPanel stats={stats} timeBucketSize="5 minutes" />);

    fireEvent.click(screen.getByRole("button", { name: "AuthenticationError" }));

    expect(screen.getByRole("button", { name: "AuthenticationError" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText("AuthenticationError")).toBeInTheDocument();
  });

  it("reports the class whose count is clicked so the table can narrow to it", () => {
    const onSelectionChange = vi.fn();
    render(
      <ErrorStatsPanel stats={stats} timeBucketSize="5 minutes" onSelectionChange={onSelectionChange} />,
    );

    fireEvent.click(screen.getByRole("button", { name: "9" }));

    expect(onSelectionChange).toHaveBeenCalledWith(["AuthenticationError"]);
  });

  it("reports the remaining classes when a selected count is clicked again", () => {
    const onSelectionChange = vi.fn();
    render(
      <ErrorStatsPanel
        stats={stats}
        timeBucketSize="5 minutes"
        selected={["AuthenticationError", "RateLimitError"]}
        onSelectionChange={onSelectionChange}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "9" }));

    expect(onSelectionChange).toHaveBeenCalledWith(["RateLimitError"]);
  });

  it("marks only the classes the table is narrowed to", () => {
    render(
      <ErrorStatsPanel stats={stats} timeBucketSize="5 minutes" selected={["RateLimitError"]} />,
    );

    expect(screen.getByRole("button", { name: "5" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "9" })).toHaveAttribute("aria-pressed", "false");
  });
});
