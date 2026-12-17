import { describe, expect, it } from "vitest";
import { buildDailyChartData, buildMonthlyChartData, buildWeeklyChartData } from "./user_agent_activity_charts";

const extract = (tag: string) => tag.replace("User-Agent: ", "");

describe("user activity chart buckets", () => {
  it("puts each day's users in the column for their agent and zeroes the days with no traffic", () => {
    const today = new Date().toISOString().split("T")[0];

    const rows = buildDailyChartData(
      ["User-Agent: Chrome", "User-Agent: Firefox"],
      [{ tag: "User-Agent: Chrome", active_users: 4, date: today }],
      extract,
    );

    const todayRow = rows[rows.length - 1];
    expect(todayRow).toEqual({ date: today, Chrome: 4, Firefox: 0 });
    expect(rows).toHaveLength(7);
  });

  it("matches week buckets by the label the proxy sent, not by row order", () => {
    const rows = buildWeeklyChartData(
      ["User-Agent: Chrome"],
      [
        { tag: "User-Agent: Chrome", active_users: 9, date: "Week 3 (Jan 15)" },
        { tag: "User-Agent: Chrome", active_users: 4, date: "Week 7 (Feb 12)" },
      ],
      extract,
      // A label that is not "Week N" would shift every row if the label were parsed by position.
      (number) => `Period ${number}`,
    );

    expect(rows.map((row) => row.week)).toEqual([
      "Period 1",
      "Period 2",
      "Period 3",
      "Period 4",
      "Period 5",
      "Period 6",
      "Period 7",
    ]);
    expect(rows[2].Chrome).toBe(9);
    expect(rows[6].Chrome).toBe(4);
    expect(rows[0].Chrome).toBe(0);
  });

  it("keeps one row per month label the proxy returned and totals each agent in it", () => {
    const rows = buildMonthlyChartData(
      ["User-Agent: Chrome", "User-Agent: Firefox"],
      [
        { tag: "User-Agent: Chrome", active_users: 3, date: "Dec 2025" },
        { tag: "User-Agent: Firefox", active_users: 5, date: "Dec 2025" },
        { tag: "User-Agent: Chrome", active_users: 7, date: "Jan 2026" },
      ],
      extract,
    );

    expect(rows).toEqual([
      { month: "Dec 2025", Chrome: 3, Firefox: 5 },
      { month: "Jan 2026", Chrome: 7, Firefox: 0 },
    ]);
  });

  it("does not invent a bucket for a week label the chart never asked for", () => {
    const rows = buildWeeklyChartData(
      ["User-Agent: Chrome"],
      [{ tag: "User-Agent: Chrome", active_users: 9, date: "Unbucketed" }],
      extract,
      (number) => `Week ${number}`,
    );

    expect(rows).toHaveLength(7);
    expect(rows.every((row) => row.Chrome === 0)).toBe(true);
  });
});
