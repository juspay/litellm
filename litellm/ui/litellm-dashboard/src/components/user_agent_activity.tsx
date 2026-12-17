import type { ParseKeys } from "i18next";
import React, { useState, useEffect } from "react";
import { useTranslation } from "react-i18next";
import { Bot, Users } from "lucide-react";
import {
  Combobox,
  ComboboxChip,
  ComboboxChips,
  ComboboxChipsInput,
  ComboboxClear,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxItem,
  ComboboxList,
  ComboboxValue,
  useComboboxAnchor,
} from "@/components/ui/combobox";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { Switch } from "@/components/ui/switch";
import { Input } from "@/components/ui/input";
import { DataTablePagination } from "@/components/shared/DataTable";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { BarChart, STACKED_USAGE_PALETTE } from "@/components/shared/charts";
import { ChartSkeleton, Panel, Segmented, Stat } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { userAgentSummaryCall, tagDauCall, tagWauCall, tagMauCall, tagDistinctCall, leaderboardCall } from "./networking";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow, NUMERIC_CELL_CLASS } from "@/components/ui/table";
import PerUserUsage from "./per_user_usage";
import type { DateRangePickerValue } from "@/components/shared/date_picker_types";

type ActivityView = "active-users" | "per-user";
type ActivePeriod = "dau" | "wau" | "mau";

const VIEW_OPTIONS = [
  { value: "active-users", labelKey: "usage.userAgentActivity.viewOptions.activeUsers" },
  { value: "per-user", labelKey: "usage.userAgentActivity.viewOptions.perUser" },
] as const satisfies readonly { value: ActivityView; labelKey: ParseKeys }[];

const PERIOD_OPTIONS = [
  { value: "dau", label: "DAU" },
  { value: "wau", label: "WAU" },
  { value: "mau", label: "MAU" },
] as const satisfies readonly { value: ActivePeriod; label: string }[];

const SUMMARY_SLOTS = 4;

const SELF_HOSTED_PROVIDER = "hosted_vllm";

const DEFAULT_MAU_MONTHS = 7;

// New interfaces for the updated API response
interface TagActiveUsersResponse {
  tag: string;
  active_users: number;
  date: string;
  period_start?: string;
  period_end?: string;
}

interface ActiveUsersAnalyticsResponse {
  results: TagActiveUsersResponse[];
}

interface TagSummaryMetrics {
  tag: string;
  unique_users: number;
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  total_tokens: number;
  total_spend: number;
}

interface TagSummaryResponse {
  results: TagSummaryMetrics[];
}

interface DistinctTagResponse {
  tag: string;
}

interface LeaderboardUser {
  user_id: string;
  user_email: string | null;
  request_count: number;
}

interface LeaderboardResponse {
  results: LeaderboardUser[];
  total_count: number;
}

const LEADERBOARD_COLUMNS = ["rank", "user", "requests"] as const;

const LEADERBOARD_PAGE_SIZE = 25;

const MAU_MONTH_OPTIONS = Array.from({ length: 12 }, (_, index) => index + 1);

function matchesLeaderboardSearch(user: LeaderboardUser, search: string): boolean {
  const needle = search.trim().toLowerCase();
  if (needle.length === 0) return true;
  return (user.user_email ?? "").toLowerCase().includes(needle) || user.user_id.toLowerCase().includes(needle);
}

function LeaderboardTable({ users, loading }: { users: LeaderboardUser[]; loading: boolean }) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(LEADERBOARD_PAGE_SIZE);

  const matching = users.filter((user) => matchesLeaderboardSearch(user, search));
  const pageCount = Math.max(1, Math.ceil(matching.length / pageSize));
  const visiblePage = Math.min(page, pageCount - 1);
  const visible = matching.slice(visiblePage * pageSize, (visiblePage + 1) * pageSize);

  if (loading) return <ChartSkeleton className="h-32" />;

  return (
    <div className="grid gap-3">
      <Input
        value={search}
        onChange={(event) => {
          setSearch(event.target.value);
          setPage(0);
        }}
        placeholder={t("usage.userAgentActivity.leaderboard.search")}
        aria-label={t("usage.userAgentActivity.leaderboard.search")}
        className="max-w-sm"
      />
      {matching.length === 0 ? (
        <div className="flex h-32 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
          {t(users.length === 0 ? "usage.userAgentActivity.leaderboard.empty" : "usage.userAgentActivity.leaderboard.noMatches")}
        </div>
      ) : (
        <>
          <Table>
            <TableHeader>
              <TableRow>
                {LEADERBOARD_COLUMNS.map((column) => (
                  <TableHead key={column} className={column === "requests" ? "text-right" : undefined}>
                    {t(`usage.userAgentActivity.leaderboard.columns.${column}`)}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {visible.map((user, index) => (
                <TableRow key={user.user_id}>
                  <TableCell className="w-16 tabular-nums">{visiblePage * pageSize + index + 1}</TableCell>
                  <TableCell className="max-w-0 truncate" title={user.user_email ?? user.user_id}>
                    {user.user_email ?? user.user_id}
                  </TableCell>
                  <TableCell className={NUMERIC_CELL_CLASS}>{formatAbbreviatedNumber(user.request_count)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <DataTablePagination
            page={visiblePage}
            pageSize={pageSize}
            rowCount={matching.length}
            onPageChange={setPage}
            onPageSizeChange={(next) => {
              setPageSize(next);
              setPage(0);
            }}
          />
        </>
      )}
    </div>
  );
}

/** YYYY-MM-DD in the viewer's timezone, so a picked day means that day rather than the UTC one. */
const formatLocalDate = (value: Date | undefined): string | undefined => {
  if (!value) return undefined;
  const year = value.getFullYear();
  const month = String(value.getMonth() + 1).padStart(2, "0");
  const day = String(value.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
};

// Helper function to extract user agent from tag
const extractUserAgent = (tag: string): string => {
  if (tag.startsWith("User-Agent: ")) {
    return tag.replace("User-Agent: ", "");
  }
  return tag;
};

// Format numbers with K, M abbreviations
const formatAbbreviatedNumber = (value: number, decimalPlaces: number = 0): string => {
  if (value >= 1000000) return (value / 1000000).toFixed(decimalPlaces) + "M";
  if (value >= 1000) return (value / 1000).toFixed(decimalPlaces) + "K";
  return value.toFixed(decimalPlaces);
};

interface ActiveUserChart {
  value: ActivePeriod;
  title: string;
  loading: boolean;
  data: Record<string, unknown>[];
  index: string;
  tags: string[];
}

function ActiveUsersChart({ chart }: { chart: ActiveUserChart }) {
  const { t } = useTranslation();
  if (chart.loading) return <ChartSkeleton className="h-72" />;
  if (chart.tags.length === 0) {
    return (
      <div className="flex h-72 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        {t("usage.userAgentActivity.noActiveUsers")}
      </div>
    );
  }
  return (
    <BarChart
      data={chart.data}
      index={chart.index}
      categories={chart.tags.map(extractUserAgent)}
      colors={STACKED_USAGE_PALETTE}
      valueFormatter={(value: number) => formatAbbreviatedNumber(value)}
      yAxisWidth={48}
      maxBarSize={48}
      showLegend={true}
      stack={true}
      className="h-72"
    />
  );
}

interface UserAgentActivityProps {
  accessToken: string | null;
  userRole: string | null;
  dateValue: DateRangePickerValue;
  onDateChange?: (value: DateRangePickerValue) => void; // Optional - not used anymore
  /** Tags to pre-select, e.g. an agent's user-agent tags when opened from the Overview's Top agents. */
  initialTags?: readonly string[];
  selectedTags?: readonly string[];
  onSelectedTagsChange?: (tags: readonly string[]) => void;
}

const UserAgentActivity: React.FC<UserAgentActivityProps> = ({
  accessToken,
  userRole,
  dateValue,
  onDateChange,
  initialTags,
  selectedTags: selectedTagsProp,
  onSelectedTagsChange,
}) => {
  const { t } = useTranslation();
  const anchor = useComboboxAnchor();
  // Maximum number of categories to show in charts to prevent color palette overflow
  const MAX_CATEGORIES = 10;

  // Separate state for each endpoint
  const [dauData, setDauData] = useState<ActiveUsersAnalyticsResponse>({ results: [] });
  const [wauData, setWauData] = useState<ActiveUsersAnalyticsResponse>({ results: [] });
  const [mauData, setMauData] = useState<ActiveUsersAnalyticsResponse>({ results: [] });
  const [summaryData, setSummaryData] = useState<TagSummaryResponse>({ results: [] });

  const [userAgentFilter] = useState<string>("");

  // Tag filtering state
  const [availableTags, setAvailableTags] = useState<string[]>([]);
  const [localSelectedTags, setLocalSelectedTags] = useState<string[]>(() => [...(initialTags ?? [])]);
  const selectedTags = selectedTagsProp ?? localSelectedTags;
  const updateSelectedTags = (next: string[]) => {
    if (onSelectedTagsChange) {
      onSelectedTagsChange(next);
      return;
    }
    setLocalSelectedTags(next);
  };
  const [tagsLoading, setTagsLoading] = useState(false);

  // Separate loading states for each endpoint
  const [dauLoading, setDauLoading] = useState(false);
  const [wauLoading, setWauLoading] = useState(false);
  const [mauLoading, setMauLoading] = useState(false);
  const [summaryLoading, setSummaryLoading] = useState(false);

  const [leaderboardData, setLeaderboardData] = useState<LeaderboardResponse>({ results: [], total_count: 0 });
  const [leaderboardLoading, setLeaderboardLoading] = useState(false);
  const [selfHostedOnly, setSelfHostedOnly] = useState(false);
  const providerFilter = selfHostedOnly ? SELF_HOSTED_PROVIDER : undefined;

  const [activityView, setActivityView] = useState<ActivityView>("active-users");
  const [period, setPeriod] = useState<ActivePeriod>("dau");
  const [mauMonths, setMauMonths] = useState<number>(DEFAULT_MAU_MONTHS);

  const fetchAvailableTags = async () => {
    if (!accessToken) return;

    setTagsLoading(true);
    try {
      const data = await tagDistinctCall(accessToken);
      setAvailableTags(data.results.map((item: DistinctTagResponse) => item.tag));
    } catch (error) {
      console.error("Failed to fetch available tags:", error);
    } finally {
      setTagsLoading(false);
    }
  };

  const fetchDauData = async () => {
    if (!accessToken) return;

    setDauLoading(true);
    try {
      const data = await tagDauCall(accessToken, {
        startDate: formatLocalDate(dateValue.from),
        endDate: formatLocalDate(dateValue.to),
        tagFilter: userAgentFilter || undefined,
        tagFilters: selectedTags.length > 0 ? [...selectedTags] : undefined,
        customLlmProvider: providerFilter,
      });
      setDauData(data);
    } catch (error) {
      console.error("Failed to fetch DAU data:", error);
    } finally {
      setDauLoading(false);
    }
  };

  const fetchWauData = async () => {
    if (!accessToken) return;

    setWauLoading(true);
    try {
      const data = await tagWauCall(accessToken, {
        tagFilter: userAgentFilter || undefined,
        tagFilters: selectedTags.length > 0 ? [...selectedTags] : undefined,
        customLlmProvider: providerFilter,
      });
      setWauData(data);
    } catch (error) {
      console.error("Failed to fetch WAU data:", error);
    } finally {
      setWauLoading(false);
    }
  };

  const fetchMauData = async () => {
    if (!accessToken) return;

    setMauLoading(true);
    try {
      const data = await tagMauCall(accessToken, mauMonths, {
        tagFilter: userAgentFilter || undefined,
        tagFilters: selectedTags.length > 0 ? [...selectedTags] : undefined,
        customLlmProvider: providerFilter,
      });
      setMauData(data);
    } catch (error) {
      console.error("Failed to fetch MAU data:", error);
    } finally {
      setMauLoading(false);
    }
  };

  const fetchSummaryData = async () => {
    if (!accessToken || !dateValue.from || !dateValue.to) return;

    setSummaryLoading(true);
    try {
      const summary = await userAgentSummaryCall(accessToken, dateValue.from, dateValue.to, {
        tagFilters: selectedTags.length > 0 ? [...selectedTags] : undefined,
        customLlmProvider: providerFilter,
      });
      setSummaryData(summary);
    } catch (error) {
      console.error("Failed to fetch user agent summary data:", error);
    } finally {
      setSummaryLoading(false);
    }
  };

  const fetchLeaderboardData = async () => {
    if (!accessToken) return;

    setLeaderboardLoading(true);
    try {
      const data = await leaderboardCall({
        accessToken,
        startDate: formatLocalDate(dateValue.from),
        endDate: formatLocalDate(dateValue.to),
        customLlmProvider: providerFilter,
      });
      setLeaderboardData(data);
    } catch (error) {
      console.error("Failed to fetch leaderboard data:", error);
    } finally {
      setLeaderboardLoading(false);
    }
  };

  // Effect to fetch available tags on mount
  useEffect(() => {
    fetchAvailableTags();
  }, [accessToken]);

  // DAU follows the date picker, WAU is always the last seven weeks, MAU the last mauMonths months.
  useEffect(() => {
    if (!accessToken) return;

    const timeoutId = setTimeout(() => {
      fetchDauData();
      fetchWauData();
      fetchMauData();
    }, 50);

    return () => clearTimeout(timeoutId);
  }, [accessToken, dateValue, userAgentFilter, selectedTags, providerFilter, mauMonths]);

  // Effect for summary data (depends on date picker)
  useEffect(() => {
    if (!dateValue.from || !dateValue.to) return;

    const timeoutId = setTimeout(() => {
      fetchSummaryData();
    }, 50);

    return () => clearTimeout(timeoutId);
  }, [accessToken, dateValue, selectedTags, providerFilter]);

  // Effect for leaderboard data
  useEffect(() => {
    if (!accessToken) return;

    const timeoutId = setTimeout(() => {
      fetchLeaderboardData();
    }, 50);

    return () => clearTimeout(timeoutId);
  }, [accessToken, dateValue, providerFilter]);

  // Helper function to truncate user agent name (used with Ant Design Tooltip)
  const truncateUserAgent = (userAgent: string): string => {
    if (userAgent.length > 15) {
      return userAgent.substring(0, 15) + "...";
    }
    return userAgent;
  };

  // Get all user agents for each chart type based on their specific data
  const getAllTagsForData = (data: TagActiveUsersResponse[]) => {
    // Aggregate total active users per tag
    const tagTotals = data.reduce(
      (acc, item) => {
        acc[item.tag] = (acc[item.tag] || 0) + item.active_users;
        return acc;
      },
      {} as Record<string, number>,
    );

    // Sort by total active users and return all tags
    return Object.entries(tagTotals)
      .sort(([, a], [, b]) => b - a)
      .map(([tag]) => tag);
  };

  const allDauTags = getAllTagsForData(dauData.results).slice(0, MAX_CATEGORIES);
  const allWauTags = getAllTagsForData(wauData.results).slice(0, MAX_CATEGORIES);
  const allMauTags = getAllTagsForData(mauData.results).slice(0, MAX_CATEGORIES);

  // Prepare daily chart data (DAU) - always show last 7 days
  const generateDailyChartData = () => {
    const chartData: any[] = [];
    const endDate = new Date();

    // Generate all 7 days
    for (let i = 6; i >= 0; i--) {
      const date = new Date(endDate);
      date.setDate(date.getDate() - i);
      const dateStr = date.toISOString().split("T")[0]; // YYYY-MM-DD format

      const dayEntry: any = { date: dateStr };

      // Initialize all user agents to 0
      allDauTags.forEach((tag) => {
        const userAgent = extractUserAgent(tag);
        dayEntry[userAgent] = 0;
      });

      chartData.push(dayEntry);
    }

    // Fill in actual data
    dauData.results.forEach((item) => {
      const userAgent = extractUserAgent(item.tag);
      const dayEntry = chartData.find((d) => d.date === item.date);
      if (dayEntry) {
        dayEntry[userAgent] = item.active_users;
      }
    });

    return chartData;
  };

  const dailyChartData = generateDailyChartData();

  // Prepare weekly chart data (WAU) - always show all 7 weeks
  const generateWeeklyChartData = () => {
    const chartData: any[] = [];

    // Generate all 7 weeks (Week 1 through Week 7)
    for (let weekNum = 1; weekNum <= 7; weekNum++) {
      const weekEntry: any = { week: t("usage.userAgentActivity.weekLabel", { number: weekNum }) };

      // Initialize all user agents to 0
      allWauTags.forEach((tag) => {
        const userAgent = extractUserAgent(tag);
        weekEntry[userAgent] = 0;
      });

      chartData.push(weekEntry);
    }

    // Fill in actual data
    wauData.results.forEach((item) => {
      const userAgent = extractUserAgent(item.tag);
      // Extract week number from the date field (e.g., "Week 1 (Jul 27)" -> "Week 1")
      const weekMatch = item.date.match(/Week (\d+)/);
      if (weekMatch) {
        const weekLabel = t("usage.userAgentActivity.weekLabel", { number: weekMatch[1] });
        const weekEntry = chartData.find((d) => d.week === weekLabel);
        if (weekEntry) {
          weekEntry[userAgent] = item.active_users;
        }
      }
    });

    return chartData;
  };

  const weeklyChartData = generateWeeklyChartData();

  // The proxy labels MAU buckets with the month and year ("Dec 2025"), so the chart keys off the
  // labels it returned rather than recomputing them here, which would drift from the SQL.
  const generateMonthlyChartData = () => {
    const monthLabels = Array.from(new Set(mauData.results.map((item) => item.date)));
    return monthLabels.map((monthLabel) => {
      const monthEntry: Record<string, string | number> = { month: monthLabel };
      mauData.results
        .filter((item) => item.date === monthLabel)
        .forEach((item) => {
          monthEntry[extractUserAgent(item.tag)] = item.active_users;
        });
      allMauTags.forEach((tag) => {
        const userAgent = extractUserAgent(tag);
        if (!(userAgent in monthEntry)) monthEntry[userAgent] = 0;
      });
      return monthEntry;
    });
  };

  const monthlyChartData = generateMonthlyChartData();

  const activeUserCharts: readonly ActiveUserChart[] = [
    {
      value: "dau",
      title: t("usage.userAgentActivity.charts.dau"),
      loading: dauLoading,
      data: dailyChartData,
      index: "date",
      tags: allDauTags,
    },
    {
      value: "wau",
      title: t("usage.userAgentActivity.charts.wau"),
      loading: wauLoading,
      data: weeklyChartData,
      index: "week",
      tags: allWauTags,
    },
    {
      value: "mau",
      title: t("usage.userAgentActivity.charts.mau"),
      loading: mauLoading,
      data: monthlyChartData,
      index: "month",
      tags: allMauTags,
    },
  ];

  const summaryRows = (summaryData.results || []).slice(0, SUMMARY_SLOTS);

  return (
    <div className="grid gap-3">
      <Panel
        icon={Bot}
        title={t("usage.userAgentActivity.summary.title")}
        subtitle={t("usage.userAgentActivity.summary.subtitle")}
        action={
          <div className="flex w-full flex-col items-stretch gap-2 sm:w-auto sm:flex-row sm:items-center sm:gap-4">
            <div className="flex items-center gap-2">
              <Switch
                id="self-hosted-only"
                checked={selfHostedOnly}
                onCheckedChange={setSelfHostedOnly}
                size="sm"
              />
              <label htmlFor="self-hosted-only" className="whitespace-nowrap text-xs text-muted-foreground">
                {t("usage.userAgentActivity.filter.selfHostedOnly")}
              </label>
            </div>
            <div className="flex w-full items-center gap-2 sm:w-96">
              <label className="shrink-0 text-xs text-muted-foreground">
                {t("usage.userAgentActivity.filter.label")}
              </label>
            <Combobox multiple items={availableTags} value={[...selectedTags]} onValueChange={updateSelectedTags}>
              <ComboboxChips render={<div ref={anchor} />} className="min-w-0 flex-1" aria-busy={tagsLoading}>
                <ComboboxValue>
                  {(selected: string[]) =>
                    selected.map((tag) => (
                      <ComboboxChip key={tag} aria-label={extractUserAgent(tag)}>
                        {truncateUserAgent(extractUserAgent(tag))}
                      </ComboboxChip>
                    ))
                  }
                </ComboboxValue>
                <ComboboxChipsInput
                  placeholder={t("usage.userAgentActivity.filter.placeholder")}
                  aria-label={t("usage.userAgentActivity.filter.placeholder")}
                />
                {selectedTags.length > 0 && <ComboboxClear aria-label={t("usage.userAgentActivity.filter.clear")} />}
              </ComboboxChips>
              <ComboboxContent anchor={anchor}>
                <ComboboxEmpty>{t("usage.userAgentActivity.filter.empty")}</ComboboxEmpty>
                <ComboboxList>
                  {(tag: string) => {
                    const userAgent = extractUserAgent(tag);
                    return (
                      <ComboboxItem key={tag} value={tag} title={userAgent}>
                        {userAgent.length > 50 ? `${userAgent.substring(0, 50)}...` : userAgent}
                      </ComboboxItem>
                    );
                  }}
                </ComboboxList>
              </ComboboxContent>
            </Combobox>
            </div>
          </div>
        }
      >
        {summaryLoading ? (
          <ChartSkeleton className="h-32" />
        ) : (
          <div className="grid grid-cols-1 overflow-hidden rounded-lg border sm:grid-cols-2 lg:grid-cols-4 lg:divide-x">
            {summaryRows.map((tag, index) => {
              const userAgent = extractUserAgent(tag.tag);
              return (
                <SummaryCell
                  key={index}
                  name={
                    <Tooltip>
                      <TooltipTrigger
                        render={
                          <h4 className="truncate text-sm font-medium text-foreground">
                            {truncateUserAgent(userAgent)}
                          </h4>
                        }
                      />
                      <TooltipContent side="top">{userAgent}</TooltipContent>
                    </Tooltip>
                  }
                  successRequests={formatAbbreviatedNumber(tag.successful_requests)}
                  totalTokens={formatAbbreviatedNumber(tag.total_tokens)}
                  totalCost={`$${formatAbbreviatedNumber(tag.total_spend, 4)}`}
                />
              );
            })}
            {Array.from({ length: Math.max(0, SUMMARY_SLOTS - summaryRows.length) }).map((_, index) => (
              <SummaryCell
                key={`empty-${index}`}
                name={
                  <h4 className="truncate text-sm font-medium text-muted-foreground">
                    {t("usage.userAgentActivity.summary.noData")}
                  </h4>
                }
                successRequests="-"
                totalTokens="-"
                totalCost="-"
              />
            ))}
          </div>
        )}
      </Panel>

      <Panel
        icon={Users}
        title={t("usage.userAgentActivity.leaderboard.title")}
        subtitle={t("usage.userAgentActivity.leaderboard.subtitle")}
        action={
          <Stat
            label={t("usage.userAgentActivity.leaderboard.activeUsers")}
            value={formatAbbreviatedNumber(leaderboardData.total_count)}
            pending={leaderboardLoading}
            exact={String(leaderboardData.total_count)}
          />
        }
      >
        <LeaderboardTable users={leaderboardData.results} loading={leaderboardLoading} />
      </Panel>

      {/* DAU/WAU/MAU vs Per User Usage. Every view stays mounted so switching does not reset its state. */}
      <Panel
        icon={Users}
        title={
          activityView === "active-users"
            ? t("usage.userAgentActivity.activity.activeUsersTitle")
            : t("usage.userAgentActivity.activity.perUserTitle")
        }
        subtitle={
          activityView === "active-users"
            ? t("usage.userAgentActivity.activity.activeUsersSubtitle")
            : t("usage.userAgentActivity.activity.perUserSubtitle")
        }
        action={
          <>
            {activityView === "active-users" && (
              <Segmented
                label={t("usage.userAgentActivity.activity.periodLabel")}
                value={period}
                options={PERIOD_OPTIONS}
                onChange={setPeriod}
              />
            )}
            <Segmented
              label={t("usage.userAgentActivity.activity.viewLabel")}
              value={activityView}
              options={VIEW_OPTIONS.map(({ value, labelKey }) => ({ value, label: t(labelKey) }))}
              onChange={setActivityView}
            />
          </>
        }
      >
        <div hidden={activityView !== "active-users"}>
          {activityView === "active-users" && period === "mau" && (
            <div className="mb-3 flex items-center gap-2">
              <label htmlFor="mau-months" className="text-xs text-muted-foreground">
                {t("usage.userAgentActivity.activity.monthsLabel")}
              </label>
              <Select value={String(mauMonths)} onValueChange={(next) => setMauMonths(Number(next))}>
                <SelectTrigger id="mau-months" className="h-8 w-40">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {MAU_MONTH_OPTIONS.map((monthCount) => (
                    <SelectItem key={monthCount} value={String(monthCount)}>
                      {t("usage.userAgentActivity.activity.monthsOption", { count: monthCount })}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )}
          {activeUserCharts.map((chart) => (
            <div key={chart.value} hidden={period !== chart.value}>
              <h4 className="mb-2 text-xs text-muted-foreground">{chart.title}</h4>
              <ActiveUsersChart chart={chart} />
            </div>
          ))}
        </div>
        <div hidden={activityView !== "per-user"}>
          <PerUserUsage
            accessToken={accessToken}
            selectedTags={selectedTags}
            formatAbbreviatedNumber={formatAbbreviatedNumber}
          />
        </div>
      </Panel>
    </div>
  );
};

function SummaryCell({
  name,
  successRequests,
  totalTokens,
  totalCost,
}: {
  name: React.ReactNode;
  successRequests: string;
  totalTokens: string;
  totalCost: string;
}) {
  const { t } = useTranslation();
  const rows = [
    { label: t("usage.userAgentActivity.summary.successRequests"), value: successRequests },
    { label: t("usage.userAgentActivity.summary.totalTokens"), value: totalTokens },
    { label: t("usage.userAgentActivity.summary.totalCost"), value: totalCost },
  ];
  return (
    <div className="min-w-0 border-b px-4 py-3.5 last:border-b-0 lg:border-b-0">
      {name}
      <dl className="mt-3 grid gap-1.5">
        {rows.map((row) => (
          <div key={row.label} className="flex items-baseline justify-between gap-3">
            <dt className="text-xs text-muted-foreground">{row.label}</dt>
            <dd className="text-sm font-semibold tracking-tight tabular-nums text-foreground">{row.value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

export default UserAgentActivity;
