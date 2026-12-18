"use client";

import { useEffect, useMemo, useState } from "react";
import { BarChart3, Clock, Maximize2, Minimize2, RefreshCw } from "lucide-react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import {
  AnalyticsSkeleton,
  BudgetBar,
  CacheTable,
  FailureTable,
  HeatmapTable,
  IconButton,
  MetricsTable,
  SectionPanel,
  Stat,
  ToggleGroup,
  ToggleSwitch,
  rateColor,
  rateText,
} from "./AnalyticsPanels";
import AnalyticsGraphs from "./AnalyticsGraphs";
import { useAnalyticsData } from "./useAnalyticsData";
import {
  AnalyticsWindow,
  LabelRow,
  MetricKey,
  aggregateBreakdown,
  aggregateTeams,
  buildHeatmap,
  buildWallboardData,
  cacheHitRate,
  costPerMillionTokens,
  dateTotals,
  formatCount,
  formatDollars,
  formatSpend,
  periodDeltas,
  projectThirtyDay,
  selectWindow,
  shiftDay,
  successRate,
  utcDayString,
  WINDOW_DAYS,
} from "./analyticsData";
import { AUTO_REFRESH_MS, DIM_OPTIONS, DimKey, METRIC_OPTIONS, TOP_N, WINDOW_OPTIONS } from "./analyticsConfig";

export default function AnalyticsView() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const [windowKey, setWindowKey] = useState<AnalyticsWindow>("30d");
  const [metric, setMetric] = useState<MetricKey>("spend");
  const [keyMetric, setKeyMetric] = useState<MetricKey>("spend");
  const [cacheDim, setCacheDim] = useState<DimKey>("models");
  const [failDim, setFailDim] = useState<DimKey>("models");
  const [showGraphs, setShowGraphs] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(true);

  const { days, keyInfo, teamNames, updatedAt, loading, error, refresh } = useAnalyticsData(
    accessToken,
    windowKey,
    autoRefresh ? AUTO_REFRESH_MS : null,
  );

  useEffect(() => {
    if (!isFullscreen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setIsFullscreen(false);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [isFullscreen]);

  const today = utcDayString(updatedAt ?? new Date());
  const windowed = useMemo(() => selectWindow(days, windowKey, today), [days, windowKey, today]);
  const board = useMemo(() => buildWallboardData(windowed, TOP_N), [windowed]);
  const totals = useMemo(() => dateTotals(windowed), [windowed]);
  const projected = useMemo(() => projectThirtyDay(totals, WINDOW_DAYS[windowKey]), [totals, windowKey]);
  const prevWindowed = useMemo(
    () => selectWindow(days, windowKey, shiftDay(today, -WINDOW_DAYS[windowKey])),
    [days, windowKey, today],
  );
  const deltas = useMemo(() => periodDeltas(totals, dateTotals(prevWindowed)), [totals, prevWindowed]);
  const keyRows = useMemo(() => aggregateBreakdown(windowed, "api_keys"), [windowed]);
  const teamRows = useMemo(() => aggregateTeams(windowed), [windowed]);
  const modelGroupRows = useMemo(() => aggregateBreakdown(windowed, "model_groups"), [windowed]);
  const keyHeatmap = useMemo(() => buildHeatmap(windowed, "api_keys", TOP_N), [windowed]);
  const cacheRows = useMemo(() => aggregateBreakdown(windowed, cacheDim), [windowed, cacheDim]);
  const failureRows = useMemo(() => aggregateBreakdown(windowed, failDim), [windowed, failDim]);
  const cacheRate = cacheHitRate(totals);
  const perTokenCost = costPerMillionTokens(totals);
  const windowOptions = WINDOW_OPTIONS.map((option) => ({
    ...option,
    label: t(`analyticsWallboard.windows.${option.value}`),
  }));
  const metricOptions = METRIC_OPTIONS.map((option) => ({
    ...option,
    label: t(`analyticsWallboard.metrics.${option.value}`),
  }));
  const dimOptions = DIM_OPTIONS.map((option) => ({
    ...option,
    label: t(`analyticsWallboard.dimensions.${option.value}`),
  }));

  const shortHash = (id: string): string => (id.length > 12 ? `${id.slice(0, 8)}...` : id);
  const keyLabel = (row: LabelRow): string => keyInfo.get(row.id)?.alias ?? row.alias ?? shortHash(row.id);
  const teamLabel = (row: LabelRow): string =>
    teamNames.get(row.id) ??
    row.alias ??
    (row.id === "Unassigned" ? t("analyticsWallboard.unassigned") : shortHash(row.id));
  const idLabel = (row: LabelRow): string => row.alias ?? row.id;
  const toggleFullscreen = () => setIsFullscreen((value) => !value);

  return (
    <div
      className={
        isFullscreen
          ? "fixed inset-0 z-overlay overflow-y-auto bg-white px-[50px] py-6 text-gray-900"
          : "min-h-screen bg-white px-4 py-6 text-gray-900"
      }
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-2xl font-semibold text-gray-900">{t("analyticsWallboard.title")}</h1>
        <div className="flex flex-wrap items-center gap-2">
          <ToggleGroup options={windowOptions} value={windowKey} onChange={setWindowKey} />
          <span className="mx-1 h-5 w-px bg-gray-200" aria-hidden="true" />
          <IconButton
            title={t(isFullscreen ? "analyticsWallboard.exitFullscreen" : "analyticsWallboard.fullscreen")}
            onClick={toggleFullscreen}
          >
            {isFullscreen ? <Minimize2 /> : <Maximize2 />}
          </IconButton>
          <IconButton title={t("analyticsWallboard.refreshNow")} onClick={refresh} spin={loading}>
            <RefreshCw />
          </IconButton>
          <ToggleSwitch
            checked={autoRefresh}
            onChange={setAutoRefresh}
            label={t("analyticsWallboard.autoRefreshInterval")}
            title={t("analyticsWallboard.autoRefresh")}
            icon={<Clock className="text-base" />}
          />
          <ToggleSwitch
            checked={showGraphs}
            onChange={setShowGraphs}
            label={t("analyticsWallboard.graphs")}
            title={t("analyticsWallboard.graphToggle")}
            icon={<BarChart3 className="text-base" />}
          />
        </div>
      </div>

      {error ? <div className="mb-4 rounded-lg border border-red-200 bg-red-50 p-5 text-red-700">{error}</div> : null}

      {loading ? (
        <AnalyticsSkeleton variant={showGraphs ? "graphs" : "tables"} />
      ) : (
        <>
          <div className="mb-4 grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
            <Stat
              label={t("analyticsWallboard.stats.totalTokens")}
              value={formatCount(totals.total_tokens)}
              sub={t("analyticsWallboard.stats.inputOutput", {
                input: formatCount(totals.prompt_tokens),
                output: formatCount(totals.completion_tokens),
              })}
              delta={deltas.total_tokens}
            />
            <Stat
              label={t("analyticsWallboard.stats.totalSpend")}
              value={formatSpend(totals.spend)}
              sub={
                perTokenCost === null
                  ? undefined
                  : t("analyticsWallboard.stats.perMillion", { cost: formatDollars(perTokenCost) })
              }
              delta={deltas.spend}
            />
            <Stat
              label={t("analyticsWallboard.stats.requests")}
              value={formatCount(totals.api_requests)}
              sub={t("analyticsWallboard.stats.requestBreakdown", {
                successful: formatCount(totals.successful_requests),
                failed: formatCount(totals.failed_requests),
              })}
              delta={deltas.api_requests}
            />
            <Stat
              label={t("analyticsWallboard.stats.cache")}
              value={formatCount(totals.cache_read_input_tokens + totals.cache_creation_input_tokens)}
              sub={t("analyticsWallboard.stats.cacheBreakdown", {
                read: formatCount(totals.cache_read_input_tokens),
                write: formatCount(totals.cache_creation_input_tokens),
              })}
              delta={deltas.cache}
            />
            <Stat
              label={t("analyticsWallboard.stats.cacheHitRate")}
              value={cacheRate === null ? "-" : `${cacheRate.toFixed(1)}%`}
              sub={t("analyticsWallboard.stats.servedFromCache", {
                count: formatCount(totals.cache_read_input_tokens),
              })}
            />
            <Stat
              label={t("analyticsWallboard.stats.projected30d")}
              value={formatCount(projected.total_tokens)}
              sub={t("analyticsWallboard.stats.projectedSpend", { spend: formatSpend(projected.spend) })}
            />
          </div>

          {showGraphs ? (
            <AnalyticsGraphs results={windowed} />
          ) : (
            <>
              <div className="mb-4 grid gap-4 xl:grid-cols-2">
                <SectionPanel title={t("analyticsWallboard.sections.topModels", { count: TOP_N })}>
                  <table className="mt-3 w-full text-sm tabular-nums">
                    <thead>
                      <tr className="text-left text-gray-500">
                        <th className="py-1.5 pr-2 font-medium">{t("analyticsWallboard.table.model")}</th>
                        <th className="py-1.5 pr-2 text-right font-medium">{t("analyticsWallboard.table.spend")}</th>
                        <th className="py-1.5 pr-2 text-right font-medium">
                          {t("analyticsWallboard.table.costPerMillion")}
                        </th>
                        <th className="py-1.5 pr-2 text-right font-medium">{t("analyticsWallboard.table.input")}</th>
                        <th className="py-1.5 pr-2 text-right font-medium">{t("analyticsWallboard.table.output")}</th>
                        <th className="py-1.5 pr-2 text-right font-medium">{t("analyticsWallboard.table.requests")}</th>
                        <th className="py-1.5 text-right font-medium">{t("analyticsWallboard.table.okRate")}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {board.rows.map((row) => {
                        const cost = costPerMillionTokens(row.metrics);
                        return (
                          <tr key={row.id} className="border-t border-gray-200">
                            <td className="max-w-[240px] truncate py-1.5 pr-2 text-gray-900" title={row.id}>
                              {row.id}
                            </td>
                            <td className="py-1.5 pr-2 text-right text-gray-900">{formatSpend(row.metrics.spend)}</td>
                            <td className="py-1.5 pr-2 text-right text-gray-500">
                              {cost === null ? "-" : formatDollars(cost)}
                            </td>
                            <td className="py-1.5 pr-2 text-right text-gray-500">
                              {formatCount(row.metrics.prompt_tokens)}
                            </td>
                            <td className="py-1.5 pr-2 text-right text-gray-500">
                              {formatCount(row.metrics.completion_tokens)}
                            </td>
                            <td className="py-1.5 pr-2 text-right text-gray-500">
                              {formatCount(row.metrics.api_requests)}
                            </td>
                            <td className={`py-1.5 text-right ${rateColor(successRate(row.metrics))}`}>
                              {rateText(successRate(row.metrics))}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </SectionPanel>

                <SectionPanel
                  title={t("analyticsWallboard.sections.usageDayModel")}
                  right={<ToggleGroup options={metricOptions} value={metric} onChange={setMetric} />}
                >
                  <HeatmapTable
                    data={board}
                    metric={metric}
                    labelOf={idLabel}
                    nameHeader={t("analyticsWallboard.table.model")}
                    footerLabel={t("analyticsWallboard.sections.allModels")}
                  />
                </SectionPanel>
              </div>

              <div className="mb-4 grid gap-4 items-start xl:grid-cols-2">
                <SectionPanel title={t("analyticsWallboard.sections.topKeys")}>
                  <MetricsTable
                    rows={keyRows}
                    labelOf={keyLabel}
                    extraHeader={t("analyticsWallboard.table.budget")}
                    extra={(row) => (
                      <BudgetBar spend={row.metrics.spend} maxBudget={keyInfo.get(row.id)?.maxBudget ?? null} />
                    )}
                  />
                </SectionPanel>
                <SectionPanel title={t("analyticsWallboard.sections.spendTeam")}>
                  <MetricsTable rows={teamRows} labelOf={teamLabel} />
                </SectionPanel>
              </div>

              <div className="mb-4 grid gap-4 items-start xl:grid-cols-2">
                <SectionPanel title={t("analyticsWallboard.sections.modelGroupRollup")}>
                  <MetricsTable rows={modelGroupRows} labelOf={idLabel} />
                </SectionPanel>
                <SectionPanel
                  title={t("analyticsWallboard.sections.usageDayKey")}
                  right={<ToggleGroup options={metricOptions} value={keyMetric} onChange={setKeyMetric} />}
                >
                  <HeatmapTable
                    data={keyHeatmap}
                    metric={keyMetric}
                    labelOf={keyLabel}
                    footerLabel={t("analyticsWallboard.sections.allKeys")}
                  />
                </SectionPanel>
              </div>

              <div className="mb-4 grid gap-4 items-start xl:grid-cols-2">
                <SectionPanel
                  title={t("analyticsWallboard.sections.cacheLeaderboard")}
                  right={<ToggleGroup options={dimOptions} value={cacheDim} onChange={setCacheDim} />}
                >
                  <CacheTable rows={cacheRows} labelOf={cacheDim === "api_keys" ? keyLabel : idLabel} />
                </SectionPanel>
                <SectionPanel
                  title={t("analyticsWallboard.sections.failuresWorst")}
                  right={<ToggleGroup options={dimOptions} value={failDim} onChange={setFailDim} />}
                >
                  <FailureTable rows={failureRows} labelOf={failDim === "api_keys" ? keyLabel : idLabel} />
                </SectionPanel>
              </div>
            </>
          )}
        </>
      )}

      <div className="text-xs text-gray-500">
        {updatedAt === null
          ? t("analyticsWallboard.loading")
          : t("analyticsWallboard.lastUpdated", {
              time: updatedAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
              count: windowed.length,
              date: today,
            })}
      </div>
    </div>
  );
}
