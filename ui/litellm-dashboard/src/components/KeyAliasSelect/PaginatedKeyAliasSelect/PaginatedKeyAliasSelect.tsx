import { useInfiniteKeyAliases } from "@/app/(dashboard)/hooks/keys/useKeyAliases";
import { LoadingOutlined } from "@ant-design/icons";
import { useDebouncedState } from "@tanstack/react-pacer/debouncer";
import { Select, Tag } from "antd";
import { useMemo, useState, type UIEvent } from "react";
import {
  KEY_STATUS_COLOR,
  KEY_STATUS_LABEL,
  getKeyStatus,
  type KeyStatus,
} from "../keyStatus";

export interface PaginatedKeyAliasSelectProps {
  value?: string | string[];
  onChange?: (value: string | string[]) => void;
  placeholder?: string;
  style?: React.CSSProperties;
  pageSize?: number;
  allowClear?: boolean;
  disabled?: boolean;
  allFilters?: { [key: string]: string | string[] };
}

const SCROLL_THRESHOLD = 0.8;
const DEBOUNCE_MS = 300;

export const PaginatedKeyAliasSelect = ({
  value,
  onChange,
  placeholder = "Select a key alias",
  style,
  pageSize = 50,
  allowClear = true,
  disabled = false,
  allFilters,
}: PaginatedKeyAliasSelectProps) => {
  const [searchInput, setSearchInput] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useDebouncedState("", {
    wait: DEBOUNCE_MS,
  });

  const teamIdRaw = allFilters?.["Team ID"];
  const teamId = Array.isArray(teamIdRaw) ? teamIdRaw[0] : teamIdRaw || undefined;

  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteKeyAliases(
    pageSize,
    debouncedSearch || undefined,
    teamId,
  );

  const options = useMemo(() => {
    if (!data?.pages) return [];

    const seen = new Set<string>();
    const result: {
      label: React.ReactNode;
      value: string;
      status: KeyStatus;
    }[] = [];

    for (const page of data.pages) {
      for (const alias of page.aliases) {
        const aliasStr = alias.key_alias;
        if (!aliasStr || seen.has(aliasStr)) continue;
        seen.add(aliasStr);
        const status = getKeyStatus(alias);
        result.push({
          label: (
            <div className="flex items-center justify-between gap-2">
              <span className="truncate">{aliasStr}</span>
              {status !== "unknown" && (
                <span
                  className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${KEY_STATUS_COLOR[status]}`}
                >
                  {KEY_STATUS_LABEL[status]}
                </span>
              )}
            </div>
          ),
          value: aliasStr,
          status,
        });
      }
    }

    return result;
  }, [data]);

  const handlePopupScroll = (e: UIEvent<HTMLDivElement>) => {
    const target = e.currentTarget;
    const scrollRatio = (target.scrollTop + target.clientHeight) / target.scrollHeight;

    if (scrollRatio >= SCROLL_THRESHOLD && hasNextPage && !isFetchingNextPage) {
      fetchNextPage();
    }
  };

  const handleSearch = (value: string) => {
    setSearchInput(value);
    setDebouncedSearch(value);
  };

  const selectedValues = useMemo(() => {
    if (Array.isArray(value)) return value;
    return value ? [value] : [];
  }, [value]);

  const handleChange = (v: string[]) => {
    onChange?.(v);
  };

  const tagRender = (props: { label: React.ReactNode; value: string; closable: boolean; onClose: () => void }) => {
    const { label, value: aliasValue, closable, onClose } = props;
    const matched = options.find((o) => o.value === aliasValue);
    const status = matched?.status ?? "unknown";
    return (
      <Tag
        closable={closable}
        onClose={onClose}
        className={`flex items-center gap-1 ${KEY_STATUS_COLOR[status]}`}
      >
        {typeof label === "string" ? label : aliasValue}
      </Tag>
    );
  };

  return (
    <Select
      mode="multiple"
      maxTagCount="responsive"
      tagRender={tagRender}
      value={selectedValues}
      onChange={handleChange}
      placeholder={placeholder}
      style={{ width: "100%", ...style }}
      allowClear={allowClear}
      disabled={disabled}
      showSearch
      filterOption={false}
      onSearch={handleSearch}
      searchValue={searchInput}
      onPopupScroll={handlePopupScroll}
      loading={isLoading}
      notFoundContent={isLoading ? <LoadingOutlined spin /> : "No key aliases found"}
      options={options}
      popupMatchSelectWidth={false}
      popupRender={(menu) => (
        <>
          {menu}
          {isFetchingNextPage && (
            <div style={{ textAlign: "center", padding: 8 }}>
              <LoadingOutlined spin />
            </div>
          )}
        </>
      )}
    />
  );
};
