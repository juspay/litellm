"use client";

import { AreaChart } from "../shared/charts/area_chart";
import { BarChart } from "../shared/charts/bar_chart";
import type { ChartColor } from "../shared/charts/colors";
import { LineChart } from "../shared/charts/line_chart";

export type ChartKind = "area" | "line" | "bar";

export type ChartSeriesPoint = Record<string, string | number>;

export interface ChartSeries {
  name: string;
  data: number[];
}

export const buildChartSeries = (data: ChartSeriesPoint[], categories: string[]): ChartSeries[] =>
  categories.map((category) => ({
    name: category,
    data: data.map((point) => Number(point[category] ?? 0)),
  }));

export interface ChartOptionsInput {
  labels: string[];
  colors: ChartColor[];
  type: ChartKind;
  valueFormatter: (value: number) => string;
  showLegend: boolean;
  stacked: boolean;
}

export const buildChartOptions = ({
  labels,
  colors,
  type,
  valueFormatter,
  showLegend,
  stacked,
}: ChartOptionsInput) => ({
  chart: {
    type,
    stacked,
    toolbar: { show: false },
    fontFamily: "Inter, system-ui, sans-serif",
    background: "transparent",
    animations: { enabled: true, easing: "easeinout" as const, speed: 400 },
  },
  colors,
  dataLabels: { enabled: false },
  stroke: { curve: "smooth" as const, width: type === "bar" ? 1 : 2 },
  ...(type === "area"
    ? {
        fill: {
          type: "gradient" as const,
          gradient: { shadeIntensity: 1, opacityFrom: 0.7, opacityTo: 0.2, stops: [0, 90, 100] },
        },
      }
    : {}),
  ...(type === "bar" ? { plotOptions: { bar: { borderRadius: 2, columnWidth: "60%" } } } : {}),
  xaxis: {
    categories: labels,
    labels: {
      rotate: -45,
      trim: true,
      maxHeight: 80,
      style: { colors: "#6b7280", fontSize: "11px" },
    },
  },
  yaxis: { labels: { formatter: (value: number) => valueFormatter(value) } },
  tooltip: { shared: true, intersect: false, y: { formatter: (value: number) => valueFormatter(value) } },
  legend: { show: showLegend, position: "top" as const, horizontalAlign: "right" as const },
  grid: { borderColor: "#e5e7eb", strokeDashArray: 3 },
  theme: { mode: "light" as const },
});

export interface TrendChartProps {
  type: ChartKind;
  data: ChartSeriesPoint[];
  index: string;
  categories: string[];
  colors: ChartColor[];
  valueFormatter: (value: number) => string;
  showLegend?: boolean;
  stacked?: boolean;
  height?: number;
}

export const TrendChart = ({
  type,
  data,
  index,
  categories,
  colors,
  valueFormatter,
  showLegend = true,
  stacked = false,
  height = 224,
}: TrendChartProps) => {
  const labels = data.map((point) => String(point[index]));
  const series = buildChartSeries(data, categories);
  const optionsInput: ChartOptionsInput = { labels, colors, type, valueFormatter, showLegend, stacked };
  const options = buildChartOptions(optionsInput);
  const chartData = data.map((point, rowIndex) => ({
    ...point,
    ...Object.fromEntries(series.map((entry) => [entry.name, entry.data[rowIndex] ?? 0])),
  }));
  const sharedProps = {
    data: chartData,
    index,
    categories,
    colors: options.colors,
    valueFormatter: options.yaxis.labels.formatter,
    showLegend: options.legend.show,
    style: { height },
  };

  if (type === "area") return <AreaChart {...sharedProps} />;
  if (type === "bar") return <BarChart {...sharedProps} stack={options.chart.stacked} />;
  return <LineChart {...sharedProps} curveType="monotone" />;
};
