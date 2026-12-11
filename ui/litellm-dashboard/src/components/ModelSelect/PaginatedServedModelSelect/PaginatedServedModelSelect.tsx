import { useInfiniteModelInfo } from "@/app/(dashboard)/hooks/models/useModels";
import { LoadingOutlined } from "@ant-design/icons";
import { useDebouncedState } from "@tanstack/react-pacer/debouncer";
import { Select } from "antd";
import { useMemo, useState, type UIEvent } from "react";

export interface PaginatedServedModelSelectProps {
  value?: string | string[];
  onChange?: (value: string | string[]) => void;
  placeholder?: string;
  style?: React.CSSProperties;
  pageSize?: number;
  allowClear?: boolean;
  disabled?: boolean;
}

const SCROLL_THRESHOLD = 0.8;
const DEBOUNCE_MS = 300;

export const PaginatedServedModelSelect = ({
  value,
  onChange,
  placeholder = "Select a served model name",
  style,
  pageSize = 50,
  allowClear = true,
  disabled = false,
}: PaginatedServedModelSelectProps) => {
  const [searchInput, setSearchInput] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useDebouncedState("", {
    wait: DEBOUNCE_MS,
  });

  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteModelInfo(
    pageSize,
    debouncedSearch || undefined,
  );

  const options = useMemo(() => {
    if (!data?.pages) return [];

    const seen = new Set<string>();
    const result: { label: string; value: string }[] = [];

    for (const page of data.pages) {
      for (const model of page.data) {
        const litellmParams = (model.litellm_params ?? {}) as Record<string, unknown>;
        const servedModel =
          typeof litellmParams.model === "string" && litellmParams.model
            ? litellmParams.model
            : model.model_name ?? "";
        if (!servedModel || seen.has(servedModel)) continue;
        seen.add(servedModel);
        result.push({ label: servedModel, value: servedModel });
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

  return (
    <Select
      mode="multiple"
      maxTagCount="responsive"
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
      notFoundContent={isLoading ? <LoadingOutlined spin /> : "No served model names found"}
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
