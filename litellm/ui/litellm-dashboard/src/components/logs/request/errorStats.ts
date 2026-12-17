export type ErrorStat = {
  time_bucket: string;
  extracted_error: string;
  count: number;
};

export type ErrorStats = {
  time_bucket_size: string;
  data: readonly ErrorStat[];
};

export const UNKNOWN_ERROR_CLASS = "Unknown Error";

export type ErrorTotal = { name: string; value: number };

const errorClassOf = (stat: ErrorStat): string => stat.extracted_error || UNKNOWN_ERROR_CLASS;

const totalsByClass = (stats: readonly ErrorStat[]): Map<string, number> =>
  stats.reduce((acc, stat) => {
    const name = errorClassOf(stat);
    return new Map(acc).set(name, (acc.get(name) ?? 0) + stat.count);
  }, new Map<string, number>());

/** Total failures per error class, most frequent first. */
export const errorTotals = (stats: readonly ErrorStat[]): readonly ErrorTotal[] =>
  Array.from(totalsByClass(stats).entries())
    .map(([name, value]) => ({ name, value }))
    .sort((left, right) => right.value - left.value);

/** The error classes present in the data, which are also the series a chart can draw. */
export const errorClasses = (stats: readonly ErrorStat[]): readonly string[] =>
  Array.from(new Set(stats.map(errorClassOf)));

export type ErrorSeriesRow = Record<string, number | string> & { bucket: number; label: string };

/**
 * One row per time bucket, with a column per error class so each class draws its own band.
 *
 * The proxy returns only buckets that saw failures, so a class absent from a bucket contributes 0
 * rather than leaving a gap. A row whose timestamp cannot be parsed is dropped, since it has no place
 * on a time axis.
 */
export const errorSeries = (stats: readonly ErrorStat[]): readonly ErrorSeriesRow[] => {
  const classes = errorClasses(stats);
  const placed = stats
    .map((stat) => ({ ...stat, bucket: Date.parse(stat.time_bucket) }))
    .filter((stat) => !Number.isNaN(stat.bucket));
  const buckets = Array.from(new Set(placed.map((stat) => stat.bucket))).sort((left, right) => left - right);

  return buckets.map((bucket) => {
    const inBucket = placed.filter((stat) => stat.bucket === bucket);
    const counts = Object.fromEntries(
      classes.map((name) => [name, inBucket.filter((stat) => errorClassOf(stat) === name).reduce((sum, stat) => sum + stat.count, 0)]),
    );
    return {
      bucket,
      label: new Date(bucket).toLocaleString([], {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      }),
      ...counts,
    };
  });
};
