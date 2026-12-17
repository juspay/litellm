"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { AreaChart } from "@/components/shared/charts";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { errorClasses, errorSeries, errorTotals, type ErrorStat } from "./errorStats";

export default function ErrorStatsPanel({
  stats,
  timeBucketSize,
  selected = [],
  onSelectionChange,
}: {
  stats: readonly ErrorStat[];
  timeBucketSize: string;
  /** Error classes the table below is currently narrowed to. */
  selected?: readonly string[];
  onSelectionChange?: (classes: readonly string[]) => void;
}) {
  const { t } = useTranslation();
  const [hidden, setHidden] = useState<readonly string[]>([]);
  const totals = errorTotals(stats);
  const series = errorSeries(stats);
  const classes = errorClasses(stats);
  const visible = classes.filter((name) => !hidden.includes(name));

  if (totals.length === 0) return null;

  const toggle = (name: string) =>
    setHidden((current) => (current.includes(name) ? current.filter((item) => item !== name) : [...current, name]));

  const select = (name: string) =>
    onSelectionChange?.(selected.includes(name) ? selected.filter((item) => item !== name) : [...selected, name]);

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("logs.request.errorStats.title")}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-muted-foreground">
              <th className="pb-2 font-medium">{t("logs.request.errorStats.errorClass")}</th>
              <th className="pb-2 text-right font-medium">{t("logs.request.errorStats.count")}</th>
            </tr>
          </thead>
          <tbody>
            {totals.map((total) => (
              <tr key={total.name} className="border-t">
                <td className="py-2">
                  <button
                    type="button"
                    aria-pressed={!hidden.includes(total.name)}
                    className="text-left hover:underline"
                    onClick={() => toggle(total.name)}
                  >
                    {total.name}
                  </button>
                </td>
                <td className="py-2 text-right">
                  <button
                    type="button"
                    aria-pressed={selected.includes(total.name)}
                    className="tabular-nums hover:underline"
                    onClick={() => select(total.name)}
                  >
                    {total.value}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        {series.length > 0 && visible.length > 0 && (
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <h4 className="text-sm font-medium">{t("logs.request.errorStats.overTime")}</h4>
              <Badge variant="secondary">
                {t("logs.request.errorStats.bucketSize", { size: timeBucketSize })}
              </Badge>
            </div>
            <AreaChart data={series} index="label" categories={visible} className="h-72" yAxisWidth={40} />
          </div>
        )}
      </CardContent>
    </Card>
  );
}
