import { useInfiniteTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { LoadingOutlined } from "@ant-design/icons";
import { useDebouncedState } from "@tanstack/react-pacer/debouncer";
import { Select, Typography } from "antd";
import { useMemo, useState, type UIEvent } from "react";
import type { FilterOptionCustomComponentProps } from "../molecules/filter";
import { Team } from "../key_team_helpers/key_list";

const { Text } = Typography;

const SCROLL_THRESHOLD = 0.8;
const DEBOUNCE_MS = 300;

const FilterTeamDropdown: React.FC<FilterOptionCustomComponentProps> = ({ value, onChange }) => {
  const [searchInput, setSearchInput] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useDebouncedState("", {
    wait: DEBOUNCE_MS,
  });

  const { data, fetchNextPage, hasNextPage, isFetchingNextPage, isLoading } = useInfiniteTeams(
    20,
    debouncedSearch || undefined,
    null,
  );

  const teams = useMemo(() => {
    if (!data?.pages) return [];
    const seen = new Set<string>();
    const result: Team[] = [];
    for (const page of data.pages) {
      for (const team of page.teams) {
        if (seen.has(team.team_id)) continue;
        seen.add(team.team_id);
        result.push(team);
      }
    }
    return result;
  }, [data]);

  const options = useMemo(
    () =>
      teams.map((team) => ({
        label: (
          <span>
            <span className="font-medium">{team.team_alias}</span>{" "}
            <Text type="secondary">({team.team_id})</Text>
          </span>
        ),
        value: team.team_id,
      })),
    [teams],
  );

  const handlePopupScroll = (e: UIEvent<HTMLDivElement>) => {
    const target = e.currentTarget;
    const scrollRatio = (target.scrollTop + target.clientHeight) / target.scrollHeight;
    if (scrollRatio >= SCROLL_THRESHOLD && hasNextPage && !isFetchingNextPage) {
      fetchNextPage();
    }
  };

  const handleSearch = (val: string) => {
    setSearchInput(val);
    setDebouncedSearch(val);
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
      showSearch
      placeholder="Search or select teams"
      value={selectedValues}
      onChange={handleChange}
      allowClear
      filterOption={false}
      onSearch={handleSearch}
      searchValue={searchInput}
      onPopupScroll={handlePopupScroll}
      loading={isLoading}
      notFoundContent={isLoading ? <LoadingOutlined spin /> : "No teams found"}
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

export default FilterTeamDropdown;
