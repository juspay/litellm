import FilterTeamDropdown from "../common_components/FilterTeamDropdown";
import { PaginatedKeyAliasSelect } from "../KeyAliasSelect/PaginatedKeyAliasSelect/PaginatedKeyAliasSelect";
import { PaginatedModelSelect } from "../ModelSelect/PaginatedModelSelect/PaginatedModelSelect";
import { PaginatedServedModelSelect } from "../ModelSelect/PaginatedServedModelSelect/PaginatedServedModelSelect";
import { PaginatedUserEmailSelect } from "../UserSelect/PaginatedUserEmailSelect/PaginatedUserEmailSelect";
import { FilterOption } from "../molecules/filter";
import { ERROR_CODE_OPTIONS } from "./constants";

export function getLogFilterOptions(accessToken: string): FilterOption[] {
  return [
    {
      name: "Team ID",
      label: "Team ID",
      customComponent: FilterTeamDropdown,
    },
    {
      name: "Status",
      label: "Status",
      isSearchable: false,
      multi: true,
      options: [
        { label: "Success", value: "success" },
        { label: "Failure", value: "failure" },
      ],
    },
    {
      name: "Key Alias",
      label: "Key Alias",
      customComponent: PaginatedKeyAliasSelect,
    },
    {
      name: "Error Code",
      label: "Error Code",
      isSearchable: true,
      multi: true,
      searchFn: async (searchText: string) => {
        if (!searchText) return ERROR_CODE_OPTIONS;
        const lower = searchText.toLowerCase();
        const filtered = ERROR_CODE_OPTIONS.filter((opt) => opt.label.toLowerCase().includes(lower));
        const isExactValue = ERROR_CODE_OPTIONS.some((opt) => opt.value === searchText.trim());
        if (!isExactValue && searchText.trim()) {
          filtered.push({ label: `Use custom code: ${searchText.trim()}`, value: searchText.trim() });
        }
        return filtered;
      },
    },
    {
      name: "Error Message",
      label: "Error Message",
      isSearchable: false,
    },
    {
      name: "Key Hash",
      label: "Key Hash",
      isSearchable: false,
    },
    {
      name: "Model",
      label: "Public Model Name",
      customComponent: PaginatedModelSelect,
    },
    {
      name: "Served Model Name",
      label: "Served Model Name",
      customComponent: PaginatedServedModelSelect,
    },
    {
      name: "User Email",
      label: "User Email",
      customComponent: PaginatedUserEmailSelect,
    },
  ];
}
