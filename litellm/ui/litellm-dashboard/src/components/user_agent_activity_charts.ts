export interface TagActiveUsersPoint {
  tag: string;
  active_users: number;
  date: string;
}

type ChartRow = Record<string, string | number>;

type ExtractUserAgent = (tag: string) => string;

const DAYS = 7;

const WEEKS = 7;

const zeroed = (row: ChartRow, tags: readonly string[], extractUserAgent: ExtractUserAgent): ChartRow =>
  Object.assign(
    row,
    Object.fromEntries(tags.map((tag) => [extractUserAgent(tag), 0])),
  );

/** One row per day for the last week, with a column per tag. */
export const buildDailyChartData = (
  tags: readonly string[],
  points: readonly TagActiveUsersPoint[],
  extractUserAgent: ExtractUserAgent,
): ChartRow[] => {
  const endDate = new Date();
  return Array.from({ length: DAYS }, (_, index) => {
    const date = new Date(endDate);
    date.setDate(date.getDate() - (DAYS - 1 - index));
    const dateStr = date.toISOString().split("T")[0];
    const dayRow = zeroed({ date: dateStr }, tags, extractUserAgent);
    points
      .filter((point) => point.date === dateStr)
      .forEach((point) => {
        dayRow[extractUserAgent(point.tag)] = point.active_users;
      });
    return dayRow;
  });
};

/** One row per week for the last seven weeks, keyed by the localised "Week N" label. */
export const buildWeeklyChartData = (
  tags: readonly string[],
  points: readonly TagActiveUsersPoint[],
  extractUserAgent: ExtractUserAgent,
  weekLabel: (number: string) => string,
): ChartRow[] => {
  const rows = Array.from({ length: WEEKS }, (_, index) =>
    zeroed({ week: weekLabel(String(index + 1)) }, tags, extractUserAgent),
  );
  points.forEach((point) => {
    const weekMatch = point.date.match(/Week (\d+)/);
    if (!weekMatch) return;
    const row = rows.find((candidate) => candidate.week === weekLabel(weekMatch[1]));
    if (row) row[extractUserAgent(point.tag)] = point.active_users;
  });
  return rows;
};

/** One row per month, keyed by the label the proxy returned rather than one recomputed here. */
export const buildMonthlyChartData = (
  tags: readonly string[],
  points: readonly TagActiveUsersPoint[],
  extractUserAgent: ExtractUserAgent,
): ChartRow[] =>
  Array.from(new Set(points.map((point) => point.date))).map((monthLabel) => {
    const monthRow = zeroed({ month: monthLabel }, tags, extractUserAgent);
    points
      .filter((point) => point.date === monthLabel)
      .forEach((point) => {
        monthRow[extractUserAgent(point.tag)] = point.active_users;
      });
    return monthRow;
  });
