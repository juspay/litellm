import { useState } from "react";
import { useTranslation } from "react-i18next";
import { DataTablePagination } from "@/components/shared/DataTable";
import { ChartSkeleton } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { Input } from "@/components/ui/input";
import { NUMERIC_CELL_CLASS, Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { formatAbbreviatedNumber } from "./number_format";

export interface LeaderboardUser {
  user_id: string;
  user_email: string | null;
  request_count: number;
}

export interface LeaderboardResponse {
  results: LeaderboardUser[];
  total_count: number;
}

const LEADERBOARD_COLUMNS = ["rank", "user", "requests"] as const;

const LEADERBOARD_PAGE_SIZE = 25;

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

export default LeaderboardTable;
