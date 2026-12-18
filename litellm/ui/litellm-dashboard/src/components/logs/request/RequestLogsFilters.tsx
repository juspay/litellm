"use client";

import type { ParseKeys } from "i18next";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { useInfiniteKeyAliases } from "@/app/(dashboard)/hooks/keys/useKeyAliases";
import { useInfiniteModelInfo } from "@/app/(dashboard)/hooks/models/useModels";
import { useInfiniteSpendLogEndUsers } from "@/app/(dashboard)/hooks/spendLogs/useSpendLogEndUsers";
import { useInfiniteSpendLogUsers } from "@/app/(dashboard)/hooks/spendLogs/useSpendLogUsers";
import { DataTableFilterField } from "@/components/shared/DataTable";
import { MultiSelect, type MultiSelectOption } from "@/components/shared/MultiSelect";
import { PaginatedMultiSelect } from "@/components/shared/PaginatedMultiSelect";
import type { SearchSelectOption } from "@/components/shared/SearchSelect";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

import type { Team } from "../../key_team_helpers/key_list";
import { CREDENTIAL_LABELS, ERROR_CODE_OPTIONS, requestSpanTypeItems } from "../constants";
import { getKeyAliasStatus, keyAliasValue, type KeyAliasStatus } from "./keyAliasStatus";
import { LOG_FILTER_IDS, type LogsWindow } from "./useLogFilterLogic";

const ALL_VALUE = "all";

interface FilterItem {
  value: string;
  labelKey: ParseKeys;
}

const STATUS_FILTER_ITEMS: readonly FilterItem[] = [
  { value: "success", labelKey: "logs.request.filters.statusOptions.success" },
  { value: "failure", labelKey: "logs.request.filters.statusOptions.failure" },
];

const CACHE_FILTER_ITEMS: readonly FilterItem[] = [
  { value: "hit", labelKey: "logs.request.filters.cacheOptions.hit" },
  { value: "miss", labelKey: "logs.request.filters.cacheOptions.miss" },
];

const CREDENTIAL_FILTER_ITEMS: readonly FilterItem[] = [
  { value: ALL_VALUE, labelKey: "logs.request.filters.allCredentials" },
  ...Object.entries(CREDENTIAL_LABELS).map(([value, labelKey]) => ({ value, labelKey })),
];

const PAGE_SIZE = 50;

const asString = (value: unknown): string => (typeof value === "string" ? value : "");
const asStringList = (value: unknown): string[] => {
  if (Array.isArray(value)) return value.filter((item): item is string => typeof item === "string");
  return typeof value === "string" && value !== "" ? [value] : [];
};
const emptyToUndefined = (value: string): string | undefined => (value === "" ? undefined : value);

const KEY_STATUS_BADGE_LABELS = {
  active: "apiKeys.keyTableColumns.status.active",
  expired: "apiKeys.keyTableColumns.status.expired",
  blocked: "apiKeys.keyTableColumns.status.blocked",
} as const satisfies Record<Exclude<KeyAliasStatus, "unknown">, ParseKeys>;

const KEY_STATUS_BADGE_CLASSES = {
  active: "bg-success/10 text-success",
  expired: "bg-warning/10 text-warning",
  blocked: "bg-destructive/10 text-destructive",
} as const;

interface MultiValueFieldProps {
  value: string[];
  onChange: (value: string[]) => void;
}

function TeamFilterField({ value, onChange, teams }: MultiValueFieldProps & { teams: Team[] }) {
  const { t } = useTranslation();
  const options = useMemo<MultiSelectOption[]>(
    () =>
      teams.map((team) => ({
        label: team.team_alias || team.team_id,
        value: team.team_id,
        description: team.team_id,
      })),
    [teams],
  );

  return (
    <DataTableFilterField label={t("logs.request.filters.teamId")}>
      <MultiSelect
        options={options}
        value={value}
        onValueChange={onChange}
        placeholder={t("logs.request.filters.teamPlaceholder")}
        emptyText={t("logs.request.filters.noTeams")}
      />
    </DataTableFilterField>
  );
}

function KeyAliasFilterField({ value, onChange, teamId }: MultiValueFieldProps & { teamId?: string }) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteKeyAliases(
    PAGE_SIZE,
    emptyToUndefined(search),
    teamId,
  );

  const options = useMemo<SearchSelectOption[]>(() => {
    const seen = new Set<string>();
    return (data?.pages ?? []).flatMap((page) =>
      page.aliases.flatMap((alias) => {
        const aliasValue = keyAliasValue(alias);
        if (!aliasValue || seen.has(aliasValue)) return [];
        seen.add(aliasValue);
        const status = getKeyAliasStatus(alias);
        return [
          {
            label: aliasValue,
            value: aliasValue,
            badge:
              status === "unknown" ? undefined : (
                <Badge
                  variant={status === "blocked" ? "destructive" : "secondary"}
                  className={`shrink-0 text-[10px] ${KEY_STATUS_BADGE_CLASSES[status]}`}
                >
                  {t(KEY_STATUS_BADGE_LABELS[status])}
                </Badge>
              ),
          },
        ];
      }),
    );
  }, [data, t]);

  return (
    <DataTableFilterField label={t("logs.request.filters.keyAlias")}>
      <PaginatedMultiSelect
        options={options}
        value={value}
        onValueChange={onChange}
        onSearchChange={setSearch}
        onLoadMore={() => void fetchNextPage()}
        hasNextPage={hasNextPage}
        isLoading={isLoading}
        isFetchingNextPage={isFetchingNextPage}
        placeholder={t("logs.request.filters.keyAliasPlaceholder")}
        emptyText={t("logs.request.filters.noKeyAliases")}
        clearAllLabel={t("shared.multiSelect.clearAll")}
      />
    </DataTableFilterField>
  );
}

function ModelFilterField({ value, onChange }: MultiValueFieldProps) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteModelInfo(
    PAGE_SIZE,
    emptyToUndefined(search),
  );

  const options = useMemo<SearchSelectOption[]>(() => {
    const seen = new Set<string>();
    return (data?.pages ?? []).flatMap((page) =>
      page.data.flatMap((model) => {
        const modelId = model.model_info?.id ?? "";
        const modelName = model.model_name ?? "";
        const apiBase = model.litellm_params?.api_base;
        if (!modelId || seen.has(modelId)) return [];
        seen.add(modelId);
        return [
          {
            label: modelName ? `${modelName} (${modelId})` : modelId,
            value: modelId,
            sublabel:
              typeof apiBase === "string" && apiBase !== ""
                ? `${t("logs.detail.content.apiBase")}: ${apiBase}`
                : undefined,
          },
        ];
      }),
    );
  }, [data, t]);

  return (
    <DataTableFilterField label={t("logs.request.filters.model")}>
      <PaginatedMultiSelect
        options={options}
        value={value}
        onValueChange={onChange}
        onSearchChange={setSearch}
        onLoadMore={() => void fetchNextPage()}
        hasNextPage={hasNextPage}
        isLoading={isLoading}
        isFetchingNextPage={isFetchingNextPage}
        placeholder={t("logs.request.filters.modelPlaceholder")}
        emptyText={t("logs.request.filters.noModels")}
        clearAllLabel={t("shared.multiSelect.clearAll")}
      />
    </DataTableFilterField>
  );
}

function UserIdFilterField({ value, onChange, logsWindow }: MultiValueFieldProps & { logsWindow: LogsWindow }) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteSpendLogUsers(
    logsWindow,
    PAGE_SIZE,
    emptyToUndefined(search),
  );

  const options = useMemo<SearchSelectOption[]>(() => {
    const seen = new Set<string>();
    return (data?.pages ?? []).flatMap((page) =>
      page.data.flatMap((userId) => {
        if (!userId || seen.has(userId)) return [];
        seen.add(userId);
        return [{ label: userId, value: userId }];
      }),
    );
  }, [data]);

  return (
    <DataTableFilterField label={t("logs.request.filters.userId")}>
      <PaginatedMultiSelect
        options={options}
        value={value}
        onValueChange={onChange}
        onSearchChange={setSearch}
        onLoadMore={() => void fetchNextPage()}
        hasNextPage={hasNextPage}
        isLoading={isLoading}
        isFetchingNextPage={isFetchingNextPage}
        placeholder={t("logs.request.filters.userPlaceholder")}
        emptyText={t("logs.request.filters.noUsers")}
        clearAllLabel={t("shared.multiSelect.clearAll")}
      />
    </DataTableFilterField>
  );
}

function EndUserFilterField({ value, onChange, logsWindow }: MultiValueFieldProps & { logsWindow: LogsWindow }) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteSpendLogEndUsers(
    logsWindow,
    PAGE_SIZE,
    emptyToUndefined(search),
  );

  const options = useMemo<SearchSelectOption[]>(() => {
    const seen = new Set<string>();
    return (data?.pages ?? []).flatMap((page) =>
      page.data.flatMap((endUser) => {
        if (!endUser || seen.has(endUser)) return [];
        seen.add(endUser);
        return [{ label: endUser, value: endUser }];
      }),
    );
  }, [data]);

  return (
    <DataTableFilterField label={t("logs.request.filters.endUser")}>
      <PaginatedMultiSelect
        options={options}
        value={value}
        onValueChange={onChange}
        onSearchChange={setSearch}
        onLoadMore={() => void fetchNextPage()}
        hasNextPage={hasNextPage}
        isLoading={isLoading}
        isFetchingNextPage={isFetchingNextPage}
        placeholder={t("logs.request.filters.endUserPlaceholder")}
        emptyText={t("logs.request.filters.noEndUsers")}
        clearAllLabel={t("shared.multiSelect.clearAll")}
      />
    </DataTableFilterField>
  );
}

function ErrorCodeFilterField({ value, onChange }: MultiValueFieldProps) {
  const { t } = useTranslation();
  const options = useMemo<MultiSelectOption[]>(
    () => ERROR_CODE_OPTIONS.map(({ labelKey, value: code }) => ({ label: t(labelKey), value: code })),
    [t],
  );

  return (
    <DataTableFilterField label={t("logs.request.filters.errorCode")}>
      <MultiSelect
        options={options}
        value={value}
        onValueChange={onChange}
        placeholder={t("logs.request.filters.errorCodePlaceholder")}
        emptyText={t("logs.request.filters.noErrorCodes")}
        allowCustomValues
        splitCustomValuesOnCommas={false}
        formatCustomOptionLabel={(code) => t("logs.request.filters.customErrorCode", { code })}
      />
    </DataTableFilterField>
  );
}

interface RequestLogsFiltersProps {
  get: (columnId: string) => unknown;
  set: (columnId: string, value: unknown) => void;
  teams: Team[];
  logsWindow: LogsWindow;
}

export function RequestLogsFilters({ get, set, teams, logsWindow }: RequestLogsFiltersProps) {
  const { t } = useTranslation();
  const valueOf = (id: string): string => asString(get(id));
  const valuesOf = (id: string): string[] => asStringList(get(id));
  const setter = (id: string) => (next: string | undefined) => set(id, next);
  const multiSetter = (id: string) => (next: string[]) => set(id, next.length > 0 ? next : undefined);
  const withLabel = ({ value, labelKey }: FilterItem) => ({ value, label: t(labelKey) });
  const spanTypeItems = [{ value: ALL_VALUE, label: t("logs.request.filters.allTypes") }, ...requestSpanTypeItems(t)];
  const statusItems = STATUS_FILTER_ITEMS.map(withLabel);
  const cacheItems = CACHE_FILTER_ITEMS.map(withLabel);
  const credentialItems = CREDENTIAL_FILTER_ITEMS.map(withLabel);

  return (
    <>
      <TeamFilterField
        value={valuesOf(LOG_FILTER_IDS.TEAM_ID)}
        onChange={multiSetter(LOG_FILTER_IDS.TEAM_ID)}
        teams={teams}
      />

      <DataTableFilterField label={t("logs.request.filters.spanType")}>
        <Select
          items={spanTypeItems}
          value={valueOf(LOG_FILTER_IDS.SPAN_TYPE) === "" ? ALL_VALUE : valueOf(LOG_FILTER_IDS.SPAN_TYPE)}
          onValueChange={(next) =>
            set(LOG_FILTER_IDS.SPAN_TYPE, next === null || next === ALL_VALUE ? undefined : next)
          }
        >
          <SelectTrigger className="w-full">
            <SelectValue placeholder={t("logs.request.filters.allTypes")} />
          </SelectTrigger>
          <SelectContent>
            {spanTypeItems.map((item) => (
              <SelectItem key={item.value} value={item.value}>
                {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </DataTableFilterField>

      <DataTableFilterField label={t("logs.request.filters.status")}>
        <MultiSelect
          options={statusItems}
          value={valuesOf(LOG_FILTER_IDS.STATUS)}
          onValueChange={multiSetter(LOG_FILTER_IDS.STATUS)}
          placeholder={t("logs.request.filters.allStatuses")}
        />
      </DataTableFilterField>

      <DataTableFilterField label={t("logs.request.filters.cache")}>
        <MultiSelect
          options={cacheItems}
          value={valuesOf(LOG_FILTER_IDS.CACHE_STATUS)}
          onValueChange={multiSetter(LOG_FILTER_IDS.CACHE_STATUS)}
          placeholder={t("logs.request.filters.allRequests")}
        />
      </DataTableFilterField>

      <DataTableFilterField label={t("logs.request.filters.credential")}>
        <Select
          items={credentialItems}
          value={valueOf(LOG_FILTER_IDS.CREDENTIAL) === "" ? ALL_VALUE : valueOf(LOG_FILTER_IDS.CREDENTIAL)}
          onValueChange={(next) =>
            set(LOG_FILTER_IDS.CREDENTIAL, next === null || next === ALL_VALUE ? undefined : next)
          }
        >
          <SelectTrigger className="w-full">
            <SelectValue placeholder={t("logs.request.filters.allCredentials")} />
          </SelectTrigger>
          <SelectContent>
            {credentialItems.map((item) => (
              <SelectItem key={item.value} value={item.value}>
                {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </DataTableFilterField>

      <KeyAliasFilterField
        value={valuesOf(LOG_FILTER_IDS.KEY_ALIAS)}
        onChange={multiSetter(LOG_FILTER_IDS.KEY_ALIAS)}
        teamId={valuesOf(LOG_FILTER_IDS.TEAM_ID)[0]}
      />

      <UserIdFilterField
        value={valuesOf(LOG_FILTER_IDS.USER_ID)}
        onChange={multiSetter(LOG_FILTER_IDS.USER_ID)}
        logsWindow={logsWindow}
      />

      <EndUserFilterField
        value={valuesOf(LOG_FILTER_IDS.END_USER)}
        onChange={multiSetter(LOG_FILTER_IDS.END_USER)}
        logsWindow={logsWindow}
      />

      <ErrorCodeFilterField
        value={valuesOf(LOG_FILTER_IDS.ERROR_CODE)}
        onChange={multiSetter(LOG_FILTER_IDS.ERROR_CODE)}
      />

      <DataTableFilterField label={t("logs.request.filters.errorMessage")}>
        <Input
          value={valueOf(LOG_FILTER_IDS.ERROR_MESSAGE)}
          onChange={(event) => set(LOG_FILTER_IDS.ERROR_MESSAGE, emptyToUndefined(event.target.value))}
          placeholder={t("logs.request.filters.errorMessagePlaceholder")}
        />
      </DataTableFilterField>

      <DataTableFilterField label={t("logs.request.filters.keyHash")}>
        <Input
          value={valueOf(LOG_FILTER_IDS.KEY_HASH)}
          onChange={(event) => set(LOG_FILTER_IDS.KEY_HASH, emptyToUndefined(event.target.value))}
          placeholder={t("logs.request.filters.keyHashPlaceholder")}
        />
      </DataTableFilterField>

      <DataTableFilterField label={t("logs.request.filters.sessionId")}>
        <Input
          value={valueOf(LOG_FILTER_IDS.SESSION_ID)}
          onChange={(event) => set(LOG_FILTER_IDS.SESSION_ID, emptyToUndefined(event.target.value))}
          placeholder={t("logs.request.filters.sessionIdPlaceholder")}
        />
      </DataTableFilterField>

      <ModelFilterField value={valuesOf(LOG_FILTER_IDS.MODEL_ID)} onChange={multiSetter(LOG_FILTER_IDS.MODEL_ID)} />

      <DataTableFilterField label={t("logs.request.filters.publicModelOrSearchTool")}>
        <MultiSelect
          options={[]}
          value={valuesOf(LOG_FILTER_IDS.PUBLIC_MODEL_OR_SEARCH_TOOL)}
          onValueChange={multiSetter(LOG_FILTER_IDS.PUBLIC_MODEL_OR_SEARCH_TOOL)}
          placeholder={t("logs.request.filters.publicModelOrSearchToolPlaceholder")}
          allowCustomValues
          splitCustomValuesOnCommas={false}
        />
      </DataTableFilterField>
    </>
  );
}
