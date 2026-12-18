import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { chooseSelectOption, renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import type { Team } from "../../key_team_helpers/key_list";
import { ERROR_CODE_OPTIONS } from "../constants";
import { LOG_FILTER_IDS } from "./useLogFilterLogic";
import { RequestLogsFilters } from "./RequestLogsFilters";

vi.mock("@/app/(dashboard)/hooks/keys/useKeyAliases", () => ({
  useInfiniteKeyAliases: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/models/useModels", () => ({
  useInfiniteModelInfo: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/spendLogs/useSpendLogUsers", () => ({
  useInfiniteSpendLogUsers: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/spendLogs/useSpendLogEndUsers", () => ({
  useInfiniteSpendLogEndUsers: vi.fn(),
}));

import { useInfiniteSpendLogEndUsers } from "@/app/(dashboard)/hooks/spendLogs/useSpendLogEndUsers";
import { useInfiniteSpendLogUsers } from "@/app/(dashboard)/hooks/spendLogs/useSpendLogUsers";
import { useInfiniteKeyAliases } from "@/app/(dashboard)/hooks/keys/useKeyAliases";
import { useInfiniteModelInfo } from "@/app/(dashboard)/hooks/models/useModels";

const emptyInfiniteQuery = {
  data: { pages: [], pageParams: [] },
  fetchNextPage: vi.fn(),
  hasNextPage: false,
  isFetchingNextPage: false,
  isLoading: false,
};

const LOGS_WINDOW = { start_date: "2026-07-23 00:00:00", end_date: "2026-07-24 00:00:00" };

type FilterState = Record<string, string | string[] | undefined>;

function renderFilters(filters: FilterState = {}, teams: Team[] = []) {
  const set = vi.fn();
  renderWithProviders(
    <RequestLogsFilters get={(id: string) => filters[id]} set={set} teams={teams} logsWindow={LOGS_WINDOW} />,
  );
  return { set };
}

function StatefulFilters({
  teams = [],
  onChange = vi.fn(),
}: {
  teams?: Team[];
  onChange?: (id: string, value: unknown) => void;
}) {
  const [filters, setFilters] = useState<Record<string, unknown>>({});
  return (
    <RequestLogsFilters
      get={(id: string) => filters[id]}
      set={(id: string, value: unknown) => {
        setFilters((previous) => ({ ...previous, [id]: value }));
        onChange(id, value);
      }}
      teams={teams}
      logsWindow={LOGS_WINDOW}
    />
  );
}

describe("RequestLogsFilters", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
    vi.mocked(useInfiniteKeyAliases).mockReturnValue(
      emptyInfiniteQuery as unknown as ReturnType<typeof useInfiniteKeyAliases>,
    );
    vi.mocked(useInfiniteModelInfo).mockReturnValue(
      emptyInfiniteQuery as unknown as ReturnType<typeof useInfiniteModelInfo>,
    );
    vi.mocked(useInfiniteSpendLogUsers).mockReturnValue(
      emptyInfiniteQuery as unknown as ReturnType<typeof useInfiniteSpendLogUsers>,
    );
    vi.mocked(useInfiniteSpendLogEndUsers).mockReturnValue(
      emptyInfiniteQuery as unknown as ReturnType<typeof useInfiniteSpendLogEndUsers>,
    );
  });

  it("renders every backend-supported filter field", async () => {
    renderFilters();

    for (const label of [
      "Team ID",
      "Span Type",
      "Status",
      "Cache",
      "Credential",
      "Key Alias",
      "User ID",
      "End User",
      "Error Code",
      "Error Message",
      "Key Hash",
      "Session ID",
      "Model",
      "Public model / search tool",
    ]) {
      expect(await screen.findByText(label)).toBeInTheDocument();
    }
  });

  it("places User ID between Key Alias and End User", async () => {
    renderFilters();

    const labels = ["Key Alias", "User ID", "End User"].map((label) => screen.getByText(label));
    expect(labels[0].compareDocumentPosition(labels[1]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(labels[1].compareDocumentPosition(labels[2]) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("selects an internal user value from the caller's visible spend logs", async () => {
    vi.mocked(useInfiniteSpendLogUsers).mockReturnValue({
      ...emptyInfiniteQuery,
      data: {
        pages: [
          {
            data: ["alice@example.com"],
            meta: { page: 1, page_size: 50, has_more: false },
            links: { self: "", next: null },
          },
        ],
        pageParams: [1],
      },
    } as unknown as ReturnType<typeof useInfiniteSpendLogUsers>);
    const user = userEvent.setup();
    const { set } = renderFilters();

    await chooseSelectOption(user, await screen.findByPlaceholderText("Search an internal user"), "alice@example.com");

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.USER_ID, ["alice@example.com"]);
  });

  it("pushes the User ID picker query to the paginated user lookup", async () => {
    const user = userEvent.setup();
    renderFilters();

    const input = await screen.findByPlaceholderText("Search an internal user");
    await user.click(input);
    fireEvent.change(input, { target: { value: "alice@example.com" } });

    await waitFor(() => expect(useInfiniteSpendLogUsers).toHaveBeenCalledWith(LOGS_WINDOW, 50, "alice@example.com"));
  });

  it("loads the next page when the User ID list is scrolled near the end", async () => {
    const fetchNextPage = vi.fn();
    vi.mocked(useInfiniteSpendLogUsers).mockReturnValue({
      ...emptyInfiniteQuery,
      fetchNextPage,
      hasNextPage: true,
      data: {
        pages: [
          {
            data: ["alice@example.com"],
            meta: { page: 1, page_size: 50, has_more: true },
            links: { self: "", next: "?page=2" },
          },
        ],
        pageParams: [1],
      },
    } as unknown as ReturnType<typeof useInfiniteSpendLogUsers>);
    const user = userEvent.setup();
    renderFilters();

    await user.click(await screen.findByPlaceholderText("Search an internal user"));
    const list = await screen.findByTestId("paginated-multi-select-list");
    Object.defineProperty(list, "scrollTop", { value: 90, configurable: true });
    Object.defineProperty(list, "clientHeight", { value: 10, configurable: true });
    Object.defineProperty(list, "scrollHeight", { value: 100, configurable: true });
    list.dispatchEvent(new Event("scroll", { bubbles: true }));

    await waitFor(() => expect(fetchNextPage).toHaveBeenCalled());
  });

  it("scopes the Key Alias lookup to the first selected team", async () => {
    renderFilters({ [LOG_FILTER_IDS.TEAM_ID]: ["team-42", "team-other"] });

    await waitFor(() => expect(useInfiniteKeyAliases).toHaveBeenCalled());
    expect(useInfiniteKeyAliases).toHaveBeenCalledWith(50, undefined, "team-42");
  });

  it("leaves the Key Alias lookup unscoped when no team is selected", async () => {
    renderFilters();

    await waitFor(() => expect(useInfiniteKeyAliases).toHaveBeenCalled());
    expect(useInfiniteKeyAliases).toHaveBeenCalledWith(50, undefined, undefined);
  });

  it("does not leak the team scope into the Model lookup", async () => {
    renderFilters({ [LOG_FILTER_IDS.TEAM_ID]: "team-42" });

    await waitFor(() => expect(useInfiniteModelInfo).toHaveBeenCalled());
    expect(useInfiniteModelInfo).toHaveBeenCalledWith(50, undefined);
  });

  it("asks the server for a bounded page of end users scoped to the visible time window", async () => {
    renderFilters();

    await waitFor(() => expect(useInfiniteSpendLogEndUsers).toHaveBeenCalled());
    expect(useInfiniteSpendLogEndUsers).toHaveBeenCalledWith(LOGS_WINDOW, 50, undefined);
  });

  it("pushes the End User query to the server rather than filtering a preloaded list", async () => {
    const user = userEvent.setup();
    renderFilters();

    const input = await screen.findByPlaceholderText("Search an end user");
    await user.click(input);
    fireEvent.change(input, { target: { value: "acme" } });

    await waitFor(() => expect(useInfiniteSpendLogEndUsers).toHaveBeenCalledWith(LOGS_WINDOW, 50, "acme"));
  });

  it("renders only the end users the current page returned", async () => {
    vi.mocked(useInfiniteSpendLogEndUsers).mockReturnValue({
      ...emptyInfiniteQuery,
      data: {
        pages: [
          {
            data: ["cust-a", "cust-b"],
            meta: { page: 1, page_size: 50, has_more: true },
            links: { self: "", next: "?page=2" },
          },
        ],
        pageParams: [1],
      },
    } as unknown as ReturnType<typeof useInfiniteSpendLogEndUsers>);
    const user = userEvent.setup();
    renderFilters();

    await user.click(await screen.findByPlaceholderText("Search an end user"));

    expect(await screen.findByText("cust-a")).toBeInTheDocument();
    expect(screen.getByText("cust-b")).toBeInTheDocument();
  });

  it("loads the next page when the End User list is scrolled near the end", async () => {
    const fetchNextPage = vi.fn();
    vi.mocked(useInfiniteSpendLogEndUsers).mockReturnValue({
      ...emptyInfiniteQuery,
      fetchNextPage,
      hasNextPage: true,
      data: {
        pages: [
          { data: ["cust-a"], meta: { page: 1, page_size: 50, has_more: true }, links: { self: "", next: "?page=2" } },
        ],
        pageParams: [1],
      },
    } as unknown as ReturnType<typeof useInfiniteSpendLogEndUsers>);
    const user = userEvent.setup();
    renderFilters();

    await user.click(await screen.findByPlaceholderText("Search an end user"));
    const list = await screen.findByTestId("paginated-multi-select-list");
    Object.defineProperty(list, "scrollTop", { value: 90, configurable: true });
    Object.defineProperty(list, "clientHeight", { value: 10, configurable: true });
    Object.defineProperty(list, "scrollHeight", { value: 100, configurable: true });
    list.dispatchEvent(new Event("scroll", { bubbles: true }));

    await waitFor(() => expect(fetchNextPage).toHaveBeenCalled());
  });

  it("scopes the End User lookup to the window the logs table is showing", async () => {
    const otherWindow = { start_date: "2026-01-01 00:00:00", end_date: "2026-01-02 00:00:00" };
    renderWithProviders(<RequestLogsFilters get={() => undefined} set={vi.fn()} teams={[]} logsWindow={otherWindow} />);

    await waitFor(() => expect(useInfiniteSpendLogEndUsers).toHaveBeenCalledWith(otherWindow, 50, undefined));
  });

  it.each([
    ["", "All Statuses"],
    ["success", "Success"],
    ["failure", "Failure"],
  ])("shows the human label on the Status trigger for %s", async (status, label) => {
    renderFilters(status === "" ? {} : { [LOG_FILTER_IDS.STATUS]: status });

    expect(
      status === "" ? await screen.findByPlaceholderText(label) : await screen.findByText(label),
    ).toBeInTheDocument();
  });

  it.each([
    ["", "All Requests"],
    ["hit", "Cache Hit"],
    ["miss", "Cache Miss"],
  ])("shows the human label on the Cache trigger for %s", async (cacheState, label) => {
    renderFilters(cacheState === "" ? {} : { [LOG_FILTER_IDS.CACHE_STATUS]: cacheState });

    expect(
      cacheState === "" ? await screen.findByPlaceholderText(label) : await screen.findByText(label),
    ).toBeInTheDocument();
  });

  it.each([
    ["", "All Credentials"],
    ["true", "Client OAuth token"],
    ["false", "Configured key"],
  ])("shows the human label on the Credential trigger for %s", async (credential, label) => {
    renderFilters(credential === "" ? {} : { [LOG_FILTER_IDS.CREDENTIAL]: credential });

    expect(await screen.findByText(label)).toBeInTheDocument();
  });

  it.each([
    ["", "All Types"],
    ["llm", "LLM"],
    ["agent", "Agent"],
    ["mcp", "MCP"],
    ["batch", "Batch"],
  ])("shows the human label on the Span Type trigger for %s", async (spanType, label) => {
    renderFilters(spanType === "" ? {} : { [LOG_FILTER_IDS.SPAN_TYPE]: spanType });

    expect(await screen.findByText(label)).toBeInTheDocument();
  });

  it("selecting Batch sets the span_type filter", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters();

    await user.click(await screen.findByText("All Types"));
    await user.click(await screen.findByRole("option", { name: "Batch" }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.SPAN_TYPE, "batch");
  });

  it("selecting All Types clears the span_type filter", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters({ [LOG_FILTER_IDS.SPAN_TYPE]: "batch" });

    await user.click(await screen.findByText("Batch"));
    await user.click(await screen.findByRole("option", { name: "All Types" }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.SPAN_TYPE, undefined);
  });

  it.each([
    ["Cache Hit", "hit"],
    ["Cache Miss", "miss"],
  ])("selecting %s sets the cache filter to %s", async (label, expected) => {
    const user = userEvent.setup();
    const { set } = renderFilters();

    await user.click(await screen.findByPlaceholderText("All Requests"));
    await user.click(await screen.findByRole("option", { name: label }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.CACHE_STATUS, [expected]);
  });

  it.each([
    ["Client OAuth token", "true"],
    ["Configured key", "false"],
  ])("selecting %s sets the credential filter to %s", async (label, expected) => {
    const user = userEvent.setup();
    const { set } = renderFilters();

    await user.click(await screen.findByText("All Credentials"));
    await user.click(await screen.findByRole("option", { name: label }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.CREDENTIAL, expected);
  });

  it("selecting All Credentials clears the credential filter", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters({ [LOG_FILTER_IDS.CREDENTIAL]: "true" });

    await user.click(await screen.findByText("Client OAuth token"));
    await user.click(await screen.findByRole("option", { name: "All Credentials" }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.CREDENTIAL, undefined);
  });

  it("stores the raw status code when a labeled error code is picked", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters();

    await user.click(await screen.findByPlaceholderText("Select or type an error code"));
    await user.click(await screen.findByRole("option", { name: "429 - Rate Limited" }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.ERROR_CODE, ["429"]);
  });

  it("offers every error code again after one was picked", async () => {
    const user = userEvent.setup();
    renderWithProviders(<StatefulFilters />);

    const input = await screen.findByPlaceholderText("Select or type an error code");
    await user.click(input);
    await user.click(await screen.findByRole("option", { name: "429 - Rate Limited" }));
    await user.click(input);

    expect(await screen.findAllByRole("option")).toHaveLength(ERROR_CODE_OPTIONS.length);
    expect(screen.queryByText(/^Use custom code:/)).not.toBeInTheDocument();
  });

  it("filters by an error code the list does not offer", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters();

    const input = await screen.findByPlaceholderText("Select or type an error code");
    await user.click(input);
    await user.type(input, "418");
    await user.click(await screen.findByRole("option", { name: "Use custom code: 418" }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.ERROR_CODE, ["418"]);
  });

  it("clears the cache selection through the undefined filter contract", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters({ [LOG_FILTER_IDS.CACHE_STATUS]: ["hit"] });

    await user.click(screen.getByRole("button", { name: "Clear all" }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.CACHE_STATUS, undefined);
  });

  it("clears the raw Error Code combobox through the undefined filter contract", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters({ [LOG_FILTER_IDS.ERROR_CODE]: ["429"] });

    await user.click(screen.getByRole("button", { name: "Clear all" }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.ERROR_CODE, undefined);
  });

  it("keeps comma-bearing team values atomic across cumulative selections", async () => {
    const user = userEvent.setup();
    const set = vi.fn();
    const teams = [
      { team_id: "team-a", team_alias: "Alpha" },
      { team_id: "team,b", team_alias: "Comma Team" },
    ] as Team[];
    renderWithProviders(<StatefulFilters teams={teams} onChange={set} />);

    const input = await screen.findByPlaceholderText("Search or select a team");
    await user.click(input);
    await user.click(await screen.findByText("Alpha"));
    await user.click(input);
    await user.click(await screen.findByText("Comma Team"));

    expect(set).toHaveBeenLastCalledWith(LOG_FILTER_IDS.TEAM_ID, ["team-a", "team,b"]);
    expect(screen.getByLabelText("Alpha")).toBeInTheDocument();
    expect(screen.getByLabelText("Comma Team")).toBeInTheDocument();
  });

  it("shows supplied alias statuses and leaves legacy string aliases badge-free", async () => {
    vi.mocked(useInfiniteKeyAliases).mockReturnValue({
      ...emptyInfiniteQuery,
      data: {
        pages: [
          {
            aliases: [
              "legacy-alias",
              { key_alias: "active-alias", blocked: false, expires: null },
              { key_alias: "blocked-alias", blocked: true, expires: "2020-01-01T00:00:00Z" },
              { key_alias: "expired-alias", blocked: false, expires: new Date("2020-01-01T00:00:00Z") },
            ],
            total_count: 4,
            current_page: 1,
            total_pages: 1,
            size: 50,
          },
        ],
        pageParams: [1],
      },
    } as unknown as ReturnType<typeof useInfiniteKeyAliases>);
    const user = userEvent.setup();
    const { set } = renderFilters();

    await user.click(await screen.findByPlaceholderText("Search a key alias"));

    const legacyOption = await screen.findByRole("option", { name: "legacy-alias" });
    expect(within(legacyOption).queryByText(/Active|Blocked|Expired/)).not.toBeInTheDocument();
    expect(within(screen.getByRole("option", { name: /active-alias/ })).getByText("Active")).toBeInTheDocument();
    const blockedOption = screen.getByRole("option", { name: /blocked-alias/ });
    expect(within(blockedOption).getByText("Blocked")).toBeInTheDocument();
    expect(within(blockedOption).queryByText("Expired")).not.toBeInTheDocument();
    expect(within(screen.getByRole("option", { name: /expired-alias/ })).getByText("Expired")).toBeInTheDocument();

    await user.click(screen.getByRole("option", { name: /active-alias/ }));
    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.KEY_ALIAS, ["active-alias"]);
  });

  it("uses only the server-provided API base as the model option sublabel", async () => {
    vi.mocked(useInfiniteModelInfo).mockReturnValue({
      ...emptyInfiniteQuery,
      data: {
        pages: [
          {
            data: [
              {
                model_name: "GPT-4",
                model_info: { id: "model-1" },
                litellm_params: { api_base: "https://gateway.example.com:8443/v1" },
              },
              {
                model_name: "Claude",
                model_info: { id: "model-2" },
                litellm_params: { model: "anthropic/claude" },
              },
            ],
            total_count: 2,
            current_page: 1,
            total_pages: 1,
            size: 50,
          },
        ],
        pageParams: [1],
      },
    } as unknown as ReturnType<typeof useInfiniteModelInfo>);
    const user = userEvent.setup();
    renderFilters();

    await user.click(await screen.findByPlaceholderText("Search a model"));

    const withApiBase = await screen.findByRole("option", { name: /model-1/ });
    expect(within(withApiBase).getByText("GPT-4 (model-1)")).toBeInTheDocument();
    expect(within(withApiBase).getByText("API Base: https://gateway.example.com:8443/v1")).toBeInTheDocument();
    const withoutApiBase = screen.getByRole("option", { name: /model-2/ });
    expect(within(withoutApiBase).getByText("Claude (model-2)")).toBeInTheDocument();
    expect(within(withoutApiBase).queryByText(/API Base/)).not.toBeInTheDocument();
  });

  it("adds a custom public model containing a comma as one filter value", async () => {
    const user = userEvent.setup();
    const { set } = renderFilters();

    const input = await screen.findByPlaceholderText("Enter public model or search tool…");
    await user.click(input);
    await user.type(input, "public,model");
    await user.click(await screen.findByRole("option", { name: 'Create "public,model"' }));

    expect(set).toHaveBeenCalledWith(LOG_FILTER_IDS.PUBLIC_MODEL_OR_SEARCH_TOOL, ["public,model"]);
  });
});
