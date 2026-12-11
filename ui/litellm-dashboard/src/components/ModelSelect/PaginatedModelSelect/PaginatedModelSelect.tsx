import { useInfiniteModelInfo } from "@/app/(dashboard)/hooks/models/useModels";
import { LoadingOutlined } from "@ant-design/icons";
import { useDebouncedState } from "@tanstack/react-pacer/debouncer";
import { Select, Space, Typography } from "antd";
import { useMemo, useState, type UIEvent } from "react";

const { Text } = Typography;

export interface PaginatedModelSelectProps {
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

export const PaginatedModelSelect = ({
  value,
  onChange,
  placeholder = "Select a model",
  style,
  pageSize = 50,
  allowClear = true,
  disabled = false,
}: PaginatedModelSelectProps) => {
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
    const result: {
      label: string;
      value: string;
      modelName: string;
      modelId: string;
      apiBase?: string;
      servedModelName?: string;
    }[] = [];

    for (const page of data.pages) {
      for (const model of page.data) {
        const modelId = model.model_info?.id ?? "";
        const modelName = model.model_name ?? "";
        const publicModelName = model.model_info?.team_public_model_name || modelName;
        const litellmParams = (model.litellm_params ?? {}) as Record<string, unknown>;
        const apiBase =
          typeof litellmParams.api_base === "string" && litellmParams.api_base
            ? litellmParams.api_base
            : undefined;
        const servedModelName =
          typeof litellmParams.model === "string" && litellmParams.model ? litellmParams.model : undefined;

        if (!modelId || seen.has(modelId)) continue;
        seen.add(modelId);

        result.push({
          label: publicModelName ? `${publicModelName} (${modelId})` : modelId,
          value: modelId,
          modelName,
          modelId,
          apiBase,
          servedModelName,
        });
      }
    }

    return result;
  }, [data]);

  const optionRender = (option: {
    data: { label: string; modelId: string; apiBase?: string; servedModelName?: string };
  }) => {
    const { label, modelId, apiBase, servedModelName } = option.data;

    return (
      <Space direction="vertical">
        {label ? (
          <Space direction="horizontal">
            <Text strong>Public Model Name:</Text>
            <Text ellipsis>{label}</Text>
          </Space>
        ) : null}
        {servedModelName ? (
          <Space direction="horizontal">
            <Text strong>Served Model Name:</Text>
            <Text ellipsis>{servedModelName}</Text>
          </Space>
        ) : null}
        <Text ellipsis type="secondary">
          Model ID: {modelId}
        </Text>
        {apiBase ? (
          <Text ellipsis type="secondary">
            API base: {apiBase}
          </Text>
        ) : null}
      </Space>
    );
  };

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
      notFoundContent={isLoading ? <LoadingOutlined spin /> : "No models found"}
      options={options}
      optionRender={optionRender}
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
